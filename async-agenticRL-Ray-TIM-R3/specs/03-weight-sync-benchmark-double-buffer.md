# Codex task: benchmark weight sync, then make the send path faster (double-buffered buckets, optional multi-source and delta sync)

You are working in the LoongSage repository (package `coda/`), an agentic RL framework on Ray, Megatron-Core and SGLang. After every training step, LoongSage pushes the new weights from the Megatron trainer workers to the SGLang rollout engines through TransferMesh (`coda/transfer_mesh/`). The transport is CUDA IPC when sender and receiver share a GPU, and NCCL broadcast otherwise.

Your job:

1. Build a benchmark that measures weight-sync time and bandwidth for the IPC (colocated) and NCCL (disaggregated) paths, with a bucket-size sweep.
2. Implement double-buffered buckets so filling the next bucket overlaps with sending the previous one.
3. Optionally, implement multi-source broadcast and delta (sparse) sync.
4. Report GB/s and the end-to-end step-time savings.

Read before writing any code:

- `docs/en/transfer-mesh.md` (all of it)
- `coda/transfer_mesh/channel.py` (`TransferMeshChannel`, `send`, `_flush_bucket`, `_send_ipc`, `_send_nccl`, `_recv_ipc`, `_recv_nccl`, `get_iterator`, `close`, `ChannelMeta`, `_get_or_recreate_channel`), `topology.py`, `protocol.py`, `_c10d_compat.py`
- `coda/backends/megatron/megatron_actor_worker.py`: `update_weights` (line ~412), which iterates `self.bridge.export_hf_weights(self.model)` and calls `send_channel.send((name, tensor))`, then `send(None, flush=True)`
- `coda/backends/sglang/engine.py`: `update_weights_from_channel` (line ~263, cache flush, `begin_weight_update`, `update_weights_from_tensor` with the channel loader, `end_weight_update`) and `coda/backends/sglang/channel_loader.py`
- `coda/controller/trainer.py`: `_init_channel_meta` (line ~236), `_update_weights` (~271) and `_sync_weights_after_train` (~414, `time_marker("update_weights")`)
- `coda/controller/rollout_manager.py` (`async_update_weights`) and `coda/controller/train_manager.py`
- `docker/patch/sglang-*.patch`: our SGLang changes for channel loading; know what the receiver does before changing the protocol
- `tests/ut/transfer_mesh/` (`test_channel.py`, `test_channel_multiprocess.py`, `test_protocol.py`, `test_topology.py`)
- `docs/en/fully-async-mode.md` (the `NCCL_CUMEM_ENABLE` note for same-node train/rollout)

## 1. Current behaviour (verified)

- **Bucket size.** `ChannelMeta.buffer_size_bytes` defaults to 1 GiB and is not exposed in YAML config; `_init_channel_meta` never sets it.
- **Allocation per bucket.** `send()` copies each tensor's bytes into a flat uint8 GPU bucket. When the next tensor does not fit, it calls `_flush_bucket()` and allocates a new bucket with `torch.empty(max(buffer_size_bytes, tensor_bytes))` inside `_classic_ipc_segments()` (classic, non-expandable segments so IPC handles stay importable). After a flush, the bucket is dropped (`self._buffer = None`) and `torch.cuda.ipc_collect()` runs. There is no buffer reuse.
- **`_flush_bucket` order.** It broadcasts a pickled `MetaFrame` on a Gloo group (`broadcast_object_list`), then sends IPC handles over Gloo `dist.send` to same-GPU receivers, then runs `dist.broadcast(payload)` on the NCCL data group, only when `rank == src_rank`. Everything is synchronous. Filling the next bucket does not start until the previous broadcast has been issued, and nothing overlaps.
- **Single source.** In the disaggregated layout, only `src_rank` broadcasts the payload to all cross-GPU receivers, while the other trainer ranks still run `export_hf_weights`, which gathers TP/PP shards. Find out exactly which ranks feed the bucket and which ranks send, by reading `export_hf_weights` usage, `_compute_rank`, and how non-src ranks behave in `send()` and `_flush_bucket()`. Write that down in your report before optimizing.
- **Receiver copies.** It allocates a buffer for each NCCL bucket, unpacks tensors by `TensorSpec`, and `clone()`s each one. With IPC it opens the sender's memory through `UntypedStorage._new_shared_cuda` and clones out of it.
- **Timing.** The only end-to-end number today is the `update_weights` time marker (`timing/update_weights`). It includes the SGLang cache flush and the begin/end weight-update session.

## 2. Part A: benchmark first (no behaviour change)

Add `tools/weight_sync_bench/`.

1. **`micro_bench.py`, transport only.** It runs as one Ray job or with `torchrun`, in one Modal container with up to 8 GPUs. It spawns S sender processes and R receiver processes that use `create_sender_channel` / `create_receiver_channel` directly, and streams a synthetic tensor set shaped like a real model.
   - Shapes come from the `safetensors` index of a HuggingFace checkpoint (`--hf-model-path`), so they match `export_hf_weights` names and sizes. Model sets: Qwen3-4B (about 8 GB bf16) and Qwen3-30B-A3B (about 61 GB bf16).
   - Topologies:
     - **IPC:** sender and receiver on the same GPU, 1:1, for every GPU.
     - **NCCL:** 4 sender GPUs and 4 receiver GPUs on the same node (NVLink).
     - **NCCL, 1 sender to 7 receivers.**
   - Sweep `buffer_size_bytes` over {64 MiB, 128, 256, 512 MiB, 1 GiB, 2 GiB}.
   - Measure, with CUDA events and `time.perf_counter` around `torch.cuda.synchronize()`, after 2 warm-up iterations, as the median of 5:
     - total time;
     - effective GB/s (model bytes divided by time);
     - time split into memcpy-into-bucket, metadata broadcast, payload send, and receiver unpack+clone;
     - peak GPU memory on sender and receiver (`torch.cuda.max_memory_allocated`).
   - Verify every received tensor: compare per-tensor checksums (fp64 sum and a sampled hash) between sender and receiver. Never report a number from an unverified run.
2. **`e2e_bench.md` plus config overrides, the end-to-end path.** Run the real trainer for 5 steps with `run_mode` and settings that keep rollout cheap (small `num_prompts_per_step`, short responses), and record `timing/update_weights` and `timing/step` for:
   - colocated Qwen3-4B on 8 GPUs (IPC path);
   - fully async 4+4 Qwen3-4B (`colocate=false`, NCCL path); keep `NCCL_CUMEM_ENABLE` aligned on both sides as `fully-async-mode.md` describes;
   - optionally Qwen3-30B-A3B colocated, if memory allows (see spec 02 for an H100 config).

   Split `timing/update_weights` into export+send (trainer side) and receive+load (SGLang side) by adding fine-grained timers: `time_marker` or `time_tracker` inside `MegatronActorWorker.update_weights` and around the `update_weights_from_tensor` request in `engine.py`. Log them as `timing/update_weights/export_send`, `timing/update_weights/sglang_load` and `timing/update_weights/cache_flush`.
3. **Expose the bucket size.** Add `transfer_mesh.buffer_size_bytes: 1073741824` to `conf/default.yaml`. Pass it into `ChannelMeta` in `_init_channel_meta` and keep the default identical.

## 3. Part B: double-buffered buckets (main deliverable)

Add `transfer_mesh.num_buffers: 1` (1 = today's behaviour) and allow 2 (or N ≥ 2).

Design requirements:

- **Preallocate.** Allocate `num_buffers` buckets of `buffer_size_bytes` once per sync (or keep them across syncs behind `transfer_mesh.keep_buffers: false`, since the colocated path offloads memory after the sync), using `_classic_ipc_segments()`. A tensor bigger than the bucket still gets a one-off dedicated buffer, as today.
- **Separate streams.** Copy into bucket i on the current stream. Record a CUDA event when the copy is done. Issue the send of bucket i on a dedicated communication stream that waits on that event. NCCL: launch `dist.broadcast(..., async_op=True)` on the comm stream (`with torch.cuda.stream(comm_stream)`) and keep the `Work` handle. Meanwhile, the producer (the `export_hf_weights` generator) keeps filling bucket i+1.
- **Reuse rule (correctness-critical).** A bucket may be overwritten only when (a) its NCCL broadcast has completed (`work.wait()`, or its event has completed) and (b) every IPC receiver has finished cloning it. Today (b) holds only because buckets are never reused. Add an explicit ack: after the receiver finishes `clone()`ing a bucket's tensors and synchronizes its stream, it sends a small ack (int64 bucket sequence number) to the sender over the Gloo group. The sender waits for all acks for bucket i before reusing it. Wait for acks lazily, only when it needs the buffer.
- **Protocol.** `MetaFrame` gets a `seq: int` (bucket sequence number) and a `buffer_slot: int`. Keep the wire format backward-compatible when `num_buffers == 1`. Update `protocol.py` and its tests.
- **Ordering and deadlocks.** `export_hf_weights` runs its own collectives (TP/PP all-gathers) on Megatron's process groups, while our sends run on TransferMesh's own Gloo/NCCL groups. Make sure every sender rank issues TransferMesh collectives in the same order, and that no rank blocks on an ack while a peer waits inside an export collective. Explain in a code comment why the schedule cannot deadlock, and add a multiprocess test that would hang (with a timeout) if it could.
- **Memory.** Peak bucket memory becomes `num_buffers × buffer_size_bytes`. Log it. In colocated mode, check it fits next to the not-yet-offloaded model; drop to `num_buffers=1` with a warning if a configured memory budget (`transfer_mesh.max_bucket_memory_bytes`) would be exceeded.
- **Receiver side.** Double-buffer the NCCL receive buffers the same way, so unpacking and cloning bucket i overlaps with receiving bucket i+1, and do not allocate a fresh receive tensor per bucket. Keep the `get_iterator` contract the SGLang loader relies on: complete tensors with the exact name and shape, and an independent copy.
- **End of stream.** The `send(None, flush=True)` path must drain every outstanding send and ack before returning, so `update_weights` cannot return while data is still in flight.

Tests (`tests/ut/transfer_mesh/`, multiprocess on CPU with Gloo where possible; mark GPU-only tests):

- `num_buffers=1` produces a wire trace byte-identical to today's.
- With `num_buffers=2`, a 500-tensor random set of mixed dtypes (including one tensor bigger than the bucket) arrives bit-exact over the IPC path, the NCCL path and a mixed topology.
- A slow receiver (inject a sleep before the ack) never sees its bucket overwritten. Assert with checksums.
- A deadlock test with a timeout.

Benchmark again with `num_buffers ∈ {1, 2, 3}` × bucket sizes, on both the micro bench and the e2e runs.

## 4. Part C (optional, in this order)

1. **Multi-source broadcast.** In the disaggregated layout, spread payload sending across trainer ranks instead of one `src_rank`. After `export_hf_weights`, each tensor is available on the ranks that gathered it. Assign buckets round-robin to sender ranks, each with its own broadcast source on the NCCL data group (or a per-source group), and put the source in the `MetaFrame`. Controlled by `transfer_mesh.multi_source: false`. Benchmark the 4→4 topology.
2. **Delta sync.** Read slime's reference implementation (`slime/backends/megatron_utils/update_weight/update_weight_from_disk_delta.py` in github.com/THUDM/slime) and summarize its approach in your report before you design anything.
   - Prototype `transfer_mesh.delta: {enable: false, mode: dense_xor|topk_sparse, density: 0.01}`. The sender keeps the previous synced copy of each tensor (in CPU pinned memory, or on GPU if memory allows) and sends either the bitwise difference (lossless, compressible) or the top-k changed elements as indices + values, which is lossy and must be followed by a periodic full sync every `full_sync_interval` steps.
   - The receiver applies it in the channel loader, which may need a change in our SGLang patch; keep that change minimal and documented.
   - Lossless mode must reproduce the exact weights; prove it with the checksum check.
   - Lossy mode must report the max abs error and the effect on `train/is_approx_k3_kl`.
   - If the SGLang-side change is not feasible within the patch, stop at a micro-bench prototype and say so.

## 5. Execution environment (Modal)

- **Hardware.** One container with 8× H100 80 GB (Modal's per-container maximum). Both topologies fit inside it: colocated across 8 GPUs, or a 4+4 split. Weight sync inside one node goes over NVLink, so state that the cross-node InfiniBand numbers are out of scope.
- **Image.** Use the published LoongSage image (patched SGLang and Megatron); do not pip-install SGLang. If `modal/loongsage_app.py` does not exist, create it: it starts a single-node Ray head, runs a command, and writes results to a `modal.Volume`.
- **Smoke first.** The micro bench runs without SGLang or Megatron (TransferMesh only), so iterate on it first, cheaply. Run e2e only once the micro bench is verified.

## 6. Constraints

- With every new flag at its default, behaviour and wire format must be identical to today. All existing `tests/ut/transfer_mesh` tests must pass unchanged.
- Correctness before speed: every benchmark run verifies checksums, and a run that fails verification is reported as a failure, not as a number.
- No changes to Megatron's export (`bridge.export_hf_weights`) or to SGLang beyond what Part C strictly needs.
- Read the actual code paths before optimizing. If something in this spec is wrong about the code, follow the code and list the discrepancy.
- Do not fabricate measurements.

## 7. Deliverables

1. The benchmark tools, the config exposure, the double-buffer implementation, tests (`pytest tests/ut -q` green; paste the summary line), and Part C if done.
2. `docs/en/transfer-mesh-benchmarks.md` with:
   - the method;
   - micro-bench tables of GB/s × bucket size × topology × `num_buffers`, with the phase breakdown and peak memory;
   - the e2e table of `timing/update_weights` (and its sub-timers) and `timing/step` before/after, for colocated and 4+4;
   - plots, made with `tools/weight_sync_bench/plot.py`;
   - a recommendation for default `buffer_size_bytes` and `num_buffers` on H100.
3. Update `docs/en/transfer-mesh.md` for the new flags, the ack protocol and the stream schedule.
4. A final report: files changed, tests, runs completed (with commands), the speedup with its confidence (median and spread), deviations from this spec, and open questions.
