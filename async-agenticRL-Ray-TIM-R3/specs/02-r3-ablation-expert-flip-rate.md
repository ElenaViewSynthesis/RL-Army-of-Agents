# Codex task: R3 ablation on Qwen3-30B-A3B with an "expert-flip rate" metric

You are working in the LoongSage repository (package `coda/`), an agentic RL framework on Ray, Megatron-Core and SGLang. LoongSage supports Rollout Routing Replay (R3, arXiv:2510.11370). For MoE models, SGLang records which experts each MoE layer picked for every token during rollout, and the Megatron training forward replays exactly those experts.

Your job:

1. Add a metric that measures how often the trainer's own top-k expert choice differs from the rollout's recorded choice (the expert-flip rate). Make it available both with replay on and with replay off.
2. Run a 2×2 ablation on Qwen3-30B-A3B: R3 on/off × IS correction on/off.
3. Produce the figure relating flip rate, `train/is_approx_k3_kl` and reward.

Read before writing any code:

- `docs/en/train-inference-consistency.md` (§2 R3, §5 IS correction, §6 metrics) and `docs/en/training-algorithms.md`
- `coda/backends/sglang/engine.py` (line ~455: `enable_return_routed_experts` follows `trainer.use_rollout_routing_replay`)
- `coda/agentflow/agent_flow.py` (line 110: `self.r3_enabled = config.trainer.use_rollout_routing_replay`) and `coda/agentflow/router/parser.py`: `deserialize_routed_experts`, `_decode_response_r3`, `_append_routed_experts`, and the routed-experts slicing on think-trim
- `coda/data_factory/data_processor.py`: `put_dp_shards_to_ray` slices `rollout_routed_experts[ts:te]` per segment row
- `coda/backends/megatron/model.py`: `collect_replay_routers`, `_routing_replay_layer_map`, `setup_routing_replay` (line ~242), and the call sites at lines ~446, ~458, ~566, ~577, ~608 (forward-only vs. train forward, `REPLAY_FORWARD` / `REPLAY_BACKWARD`)
- `coda/backends/megatron/cp_utils.py`: `prepare_routing_replay_data` (CP/TP alignment of the routing tensor)
- `coda/backends/megatron/megatron_actor_worker.py`: line ~50 (forces `moe_enable_routing_replay`) and lines ~570-590 (how `train/is_approx_k3_kl` is reduced and logged; copy this pattern for the new metric)
- `coda/backends/megatron/monkey_patch.py` (~line 494, `_patch_ernie55_routing_replay`): an example of wrapping `RouterReplay.get_replay_topk(scores, topk, default_compute_topk=...)`
- Megatron-Core in the image: `megatron/core/transformer/moe/router_replay.py` and the `TopKRouter` routing code that calls it. Read the installed version; the API is your ground truth.
- `coda/algorithms/is_correction.py` (where `train/is_approx_k3_kl` is computed)
- `tests/ut/backends/megatron/test_routing_replay.py`
- `conf/qwen3_30b_a3b/gsm8k_h20_1node.yaml` and `conf/default.yaml`

## 1. Current behaviour (verified)

- **R3 is all or nothing.** `trainer.use_rollout_routing_replay` turns on SGLang capture (`enable_return_routed_experts`), router-side collection (`r3_enabled`) and Megatron replay (`moe_enable_routing_replay` plus `setup_routing_replay`). You cannot capture without replaying, so today the R3-off arm has no rollout routing to compare against.
- **How replay works.** `setup_routing_replay` reshapes each row to `[seq_len, num_moe_layers, topk]`, packs it with `prepare_routing_replay_data`, calls `router_replay.set_target_indices(packed[:, column])` per live router, then sets `RouterReplayAction.REPLAY_FORWARD`. For activation recompute in backward it uses `REPLAY_BACKWARD`.
- **Row layout.** Routing rows cover every token of a row (prompt and response). The parser appends a synthetic terminal row; read `_decode_response_r3` and `put_dp_shards_to_ray` to get the exact alignment between token positions and routing rows before you compare anything.

## 2. Design (required)

### 2.1 Config

```yaml
trainer:
  use_rollout_routing_replay: false    # unchanged meaning: replay rollout routing in training
  rollout_routing_capture: null        # null = follow use_rollout_routing_replay; true = capture without replay
  routing_metrics:
    enable: false                      # compute the expert-flip metrics (needs capture)
    passes: [old_log_probs]            # which forward passes to measure: old_log_probs | train
    per_layer: true                    # also log one flip rate per MoE layer
```

- Validation in `Trainer._validate_config`: `routing_metrics.enable` requires capture (explicit or implied). `use_rollout_routing_replay=true` with `rollout_routing_capture=false` is an error.
- Derive one boolean, `capture = rollout_routing_capture if not None else use_rollout_routing_replay`, in one place, and use it for `enable_return_routed_experts` in `engine.py` and for `r3_enabled` in `agent_flow.py`. Replay stays keyed on `use_rollout_routing_replay`.
- When capture is on but replay is off, Megatron still has to build `RouterReplay` objects so it can receive target indices (`moe_enable_routing_replay=True`), but routing must stay natural. See §2.2.

### 2.2 Measuring flips

Hook `RouterReplay.get_replay_topk` (or, if the installed Megatron routes through another function, the narrowest place where natural top-k and replay targets are both visible). Do this with a monkey patch in `monkey_patch.py`, following `_patch_ernie55_routing_replay`, and make it idempotent and a no-op when metrics are off.

- Add a module-level mode, `coda_routing_mode ∈ {off, replay, monitor}`, plus a flag saying whether the current pass is measured.
  - **replay** (R3 on): compute the natural top-k with `default_compute_topk(scores, k)` before returning the replayed indices. Compare, and return the replayed result unchanged.
  - **monitor** (capture on, replay off): the targets are set, but return the natural result unchanged. Compare natural with targets.
- Comparison per (token, layer):
  - `flip = set(natural_topk) != set(rollout_topk)`, order-insensitive. Use a sort on both, then `any(dim=-1)`.
  - `overlap = |natural ∩ rollout| / k`.
- Accumulate per-layer numerator and denominator on the `RouterReplay` instance, or in a side registry keyed by the layer id from `collect_replay_routers`, as GPU tensors. No `.item()` inside the forward.
- Exclude padding positions and the synthetic terminal row. Split counts into prompt tokens and response tokens (loss_mask = 1). The packed layout lets you build a per-token mask on the CPU side next to `prepare_routing_replay_data` and pass it to the patch through the same per-micro-batch setup.
- Measure only during the passes in `routing_metrics.passes`. Default to `old_log_probs` (the forward-only recompute, one pass per step), which is cheap and never double-counts. Never count during `REPLAY_BACKWARD` recompute.

Distributed reduction (be careful, and write it down in code comments):

- Each MoE layer lives on exactly one pipeline stage, so per-layer counts are disjoint across PP. Reduce over PP by summing the per-layer vectors, or gather them to the logging rank.
- Tokens are split across DP and CP, so sum over DP × CP.
- TP: if sequence parallel is on, each TP rank routes a different slice of tokens, so sum. If it is off, every TP rank sees the same tokens, so count on `tp_rank == 0` only.
- Expert parallelism does not change who routes (routing happens before dispatch), but confirm this in the installed code.

Log, once per step, from the same place `train/is_approx_k3_kl` is finalized:

- `train/routing/flip_rate` (all MoE layers, response tokens)
- `train/routing/flip_rate_prompt`
- `train/routing/expert_overlap`
- `train/routing/flip_rate_layer_{i}` (if `per_layer`)
- `train/routing/tokens_measured`

Add a helper that dumps per-layer, per-step values to a CSV under the run's log dir, for plotting.

Overhead: the natural top-k in replay mode is one extra `topk` per MoE layer during the measured pass. Measure the step-time overhead and report it.

### 2.3 Unit tests (CPU-only, extend `tests/ut/backends/megatron/test_routing_replay.py`)

1. Patched `get_replay_topk` in replay mode returns exactly the replayed indices and scores (the result is unchanged versus unpatched).
2. Monitor mode returns exactly the natural result.
3. Flip counting on hand-built scores: identical sets in a different order give flip = 0; one differing expert gives flip = 1 and overlap = (k-1)/k.
4. Masking: padding and the terminal row are not counted, and the prompt/response split is correct.
5. Turning metrics off leaves routing and outputs bit-identical. Compare tensors.
6. The reduction helper with a fake process-group topology (mock `mpu` getters) for SP on and off.

## 3. Hardware and config (8× H100 80 GB, one Modal container)

The reference config `conf/qwen3_30b_a3b/gsm8k_h20_1node.yaml` targets 8× H20 96 GB: colocated, SGLang TP8, Megatron TP4 PP2, micro_batch 8, `max_response_len_per_trajectory: 32768`. Create `conf/qwen3_30b_a3b/gsm8k_h100_1node.yaml` for 80 GB cards:

- GSM8K answers are short with `enable_thinking: false`, so cap `max_response_len_per_trajectory` at 4096.
- Turn on `megatron.optimizer.optimizer_cpu_offload: true` (and chunked state offload if needed). Lower `micro_batch_size` or `max_tokens_per_gpu`. Consider `expert_model_parallel_size` > 1 with a matching TP/PP if memory requires it, and document the final choice.
- Set `rollout.sglang_args.mem_fraction_static` so colocated SGLang and the offloaded trainer fit. Find the value with a 3-step smoke run and record peak memory per GPU.
- `num_prompts_per_step: 32`, `num_trajectories_per_prompt: 8`, `mini_batch_size: 64`, unless memory or time force changes. Document any change.

Modal: at most 8 GPUs in one container. Use the published LoongSage image (it carries patched SGLang and Megatron), not a pip install. If `modal/loongsage_app.py` does not exist, create it: it starts a single-node Ray head, runs `python -m coda.controller.trainer --config-name ... overrides`, and writes logs and checkpoints to a `modal.Volume`. Pre-download the model and dataset to the volume in a separate CPU function.

## 4. Experiment

Four runs, 150 steps each, with the same seed, the same data order and the same SGLang/Megatron versions. Metrics are always on, and capture is always on, so every arm can be measured:

| Run | `use_rollout_routing_replay` | `rollout_routing_capture` | `algorithm.is_correction` |
| --- | --- | --- | --- |
| R0 | false | true | off |
| R1 | false | true | on (token, clip, 0.5 / 2.0) |
| R2 | true | (implied) | off |
| R3 | true | (implied) | on (token, clip, 0.5 / 2.0) |

Collect for every step: `train/routing/flip_rate*`, `expert_overlap`, `train/is_approx_k3_kl`, `train/is_clip_ratio`, reward mean, `is_correct` rate, grad norm, response length, entropy if logged, and step time.

What the arms mean:

- In R0 and R1, flip rate is the real routing drift that training runs under.
- In R2 and R3, it is the drift R3 removes (natural routing vs. the replayed routing).

Plots (`tools/r3_ablation/plot.py`, reading MLflow/W&B exports or the CSV from §2.2):

1. Flip rate over steps, one line per run.
2. Per-layer flip rate heat map (layer × step) for R0.
3. Scatter of `is_approx_k3_kl` against flip rate across steps, coloured by run.
4. Reward and accuracy over steps, one line per run.
5. A bar chart of measured metric overhead.

If budget allows, a second seed for R0 and R2.

## 5. Constraints

- With every new flag at its default, behaviour must be byte-identical to today. The existing R3 tests must pass.
- Never change routing decisions in any mode. The patch only observes.
- No host-device syncs inside the MoE forward. Reduce once per step.
- Read the installed Megatron-Core and SGLang code for exact APIs. If anything here contradicts it, follow the code and list the discrepancy.
- Do not fabricate numbers. If a run crashes (for example OOM), report the error, the memory numbers and the change you made.

## 6. Deliverables

1. Code: the capture/replay split, the metric patch, the reduction and logging, the H100 config, and tests (`pytest tests/ut -q` green; paste the summary line).
2. `docs/en/routing-drift-metrics.md`: the definitions, flags, the distributed-reduction rules and how to read the plots.
3. `docs/en/r3-ablation-results.md`: the figures, a results table at steps 50, 100 and 150, the measured overhead, and a short analysis covering how large drift is without R3, which layers drift most, whether drift tracks k3 KL, and whether R3 changes reward or stability.
4. A final report: files changed, the tests, the runs completed (with commands), deviations from this spec, and open questions.
