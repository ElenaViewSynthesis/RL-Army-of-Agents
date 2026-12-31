# Qwen3.6-35B-A3B recipes

| Recipe | Task | Hardware | Status |
| --- | --- | --- | --- |
| [`swe_long_ctx_h100_1node.yaml`](swe_long_ctx_h100_1node.yaml) | mini-swe on R2E-Gym, 128k-token trajectories, Modal sandboxes | 8× H100 80 GB, colocated | Not run yet. The memory estimate below says it does not fit as written. |

Launch, once the model and dataset are in the volume:

```bash
bash examples/start.sh qwen3.6_35b_a3b/swe_long_ctx_h100_1node \
  hf_model_path=/vol/models/Qwen3.6-35B-A3B \
  data_source.dataset.prompt_data_path=/vol/datasets/R2E-Gym-Subset
```

## The model

`Qwen/Qwen3.6-35B-A3B` is a `Qwen3_5MoeForConditionalGeneration` (`model_type: qwen3_5_moe`), a vision-language MoE:

- 40 decoder layers in a 3:1 pattern: 30 gated DeltaNet (linear attention) layers, then 1 full-attention layer, repeated (`full_attention_interval: 4`).
- 256 routed experts per layer, top-8, plus one shared expert; hidden size 2048; expert FFN size 512.
- Gated DeltaNet: 16 key heads and 32 value heads, head size 128. Full attention: 16 query heads, 2 KV heads, head size 256, with an output gate.
- Vocabulary 248,320; `max_position_embeddings` 262,144; mRoPE; a 27-block vision tower.
- About 35.1B parameters in total: 32.2B in routed experts, 2.9B everything else.

### Weights: BF16, not FP8

The recipe trains and serves the BF16 checkpoint. `Qwen/Qwen3.6-35B-A3B-FP8` stores e4m3 weights in 128×128 blocks with BF16 `weight_scale_inv` scales. LoongSage's quantized-checkpoint path (`coda/utils/quant_formats.py`, `infer_scheme`) only handles power-of-two scales: e8m0, or fp32 with `scale_fmt: ue8m0`. So every trained tensor of the FP8 checkpoint is an "unsupported quantized layout", and weight sync could not re-encode the format SGLang would serve.

The processor is the same either way. Every processor file (`tokenizer.json`, `tokenizer_config.json`, `vocab.json`, `merges.txt`, `chat_template.jinja`, `preprocessor_config.json`, `video_preprocessor_config.json`) has the same hash in both repositories, so `AutoProcessor.from_pretrained("Qwen/Qwen3.6-35B-A3B-FP8")` returns the processor this recipe uses.

## Support in the pinned stack

The image pins Megatron-Bridge at `17530a274`, Megatron-LM at `2ab6361e4` and SGLang at `b7b58a5153` (`docker/Dockerfile`).

- **Megatron-Bridge.** `src/megatron/bridge/models/qwen_vl/qwen35_vl_bridge.py` registers `Qwen35VLMoEBridge` for `Qwen3_5MoeForConditionalGeneration` (`model_type="qwen3_5_moe"`). Its docstring names Qwen3.6-35B-A3B (40 language layers) next to Qwen3.5-397B-A17B. The bridge maps the hybrid GDN and attention layers, the routed and shared experts, the vision tower, QK layernorm, the zero-centered RMSNorm of the GDN output, and mRoPE. The same file registers `Qwen35VLBridge` for the dense `Qwen3_5ForConditionalGeneration`.
- **SGLang.** `python/sglang/srt/models/qwen3_5.py` (with `qwen3_5_text.py` and `qwen3_5_mtp.py`).
- **LoongSage.** `megatron.model.*` keys in a recipe are set one by one on the Bridge's model config (`megatron_train_worker.py`, the `convert_overrides` loop), and a name that config doesn't declare raises. That is how `linear_cp_mode` below reaches Megatron.

## mRoPE

Qwen3.6 uses interleaved multimodal RoPE with sections `[11, 11, 10]` (Qwen3-VL uses `[24, 20, 20]`) and `partial_rotary_factor: 0.25`. Position ids are 3-D (time, height, width). For text tokens all three rows are the same running index; image tokens get grid positions.

- **In the Bridge.** `modeling_qwen35/hybrid_model.py` wraps rotary embedding in `_HybridMultimodalRotaryEmbedding`. Its `forward` reads the current forward's position ids from a context variable and raises if there are none ("Qwen3.5 Hybrid mRoPE requires the current forward's position_ids"). Under CP it accepts ids that are already CP-sharded: packed THD ids always follow the local tokens, and only full-sequence ids are sliced.
- **In LoongSage** (`coda/backends/megatron/model.py`, `_get_position_ids`):
  - With CP 1 it passes `position_ids=None` and the model derives mRoPE from `input_ids` itself.
  - With CP > 1 it builds rank-local packed position ids with `prepare_packed_mrope_position_ids`, using the Bridge's Qwen3-VL `get_rope_index` (`_make_rope_index_fn`), and asserts they line up token for token with the CP-local packed tokens.
- **Not verified for Qwen3.6.** That `get_rope_index` path was written for Qwen3-VL. For text-only SWE trajectories the ids are a plain running index, so it should hold. A wrong id would show up as a large `train/is_approx_k3_kl` at step 1. Check that in the smoke run before trusting longer runs, and before turning on images.

## Context parallelism in the gated DeltaNet layers

Thirty of the forty layers are gated DeltaNet, so long context only works if they support CP. In the pinned Megatron-LM they do: `megatron/core/ssm/gated_delta_net/gdn.py` and `TransformerConfig.linear_cp_mode`.

- **`linear_cp_mode: headwise`** splits the linear-attention heads across CP ranks. Each rank then runs the full sequence for its share of heads, and all-to-alls move between the sequence split and the head split. That needs heads divisible by TP × CP:
  - TP 2 × CP 4 = 8: 32 value heads → 4 per rank, 16 key heads → 2 per rank.
  - TP 2 × CP 2 would also divide (8 and 4 per rank).
- **`linear_cp_mode: chunkwise`** keeps the sequence split across ranks instead. It needs the FLA kernels (`gdn_kernel_backend: fla`) and is the mode Megatron picks by default for dev GDN layers when `linear_cp_mode` is unset.
- **Kernel constraint.** Transformer Engine's GDN kernel requires static headwise CP. `gdn.py` raises otherwise: "Transformer Engine GDN requires static headwise context parallelism; use gdn_kernel_backend='fla' for chunkwise or dynamic CP." The recipe sets `headwise` explicitly, so it holds whichever backend is chosen.
- **Full-attention layers.** The 10 full-attention layers use Megatron's ordinary attention CP (default `cp_comm_type`, a P2P ring), with `cp_partition_mode: zigzag` so causal work is balanced across ranks.

## Sequence parallelism

LoongSage turns Megatron sequence parallelism on automatically: `coda/backends/megatron/megatron_train_worker.py:81` sets `sequence_parallel = tensor_model_parallel_size > 1` and then `CUDA_DEVICE_MAX_CONNECTIONS=1`. A recipe never sets it by hand.

With TP 2, the parts of each layer that TP doesn't split (norms, dropout, residual adds, and the activations saved between layers) are split along the sequence across the two TP ranks. Megatron all-gathers before the tensor-parallel matmuls and reduce-scatters after them. Together with CP 4, each GPU holds 1/8 of a sequence's layer-boundary activations: 131,072 / 4 = 32,768 tokens after CP, and 16,384 after SP.

## Expert parallelism

`expert_model_parallel_size: 8` with `expert_tensor_parallel_size: 1` puts 32 of the 256 experts on each GPU, unsplit. LoongSage forces `moe_token_dispatcher_type: alltoall` and `moe_router_load_balancing_type: none` (`megatron_train_worker.py`, "Forced parameters"). With R3 on, the experts SGLang chose during rollout are replayed in training (`trainer.use_rollout_routing_replay: true`).

## `max_tokens_per_gpu`

`trainer.max_tokens_per_gpu: 32768` is the token budget per GPU in one micro-batch. Under CP the budget for a whole micro-batch is `max_tokens_per_gpu × context_parallel_size` (`coda/backends/megatron/data.py:480`, `max_budget`). That is 32,768 × 4 = 131,072, so one full 128k trajectory fits in one micro-batch, 32,768 tokens per CP rank.

A single trajectory longer than that budget is rejected with an error (`data.py`, around line 531), which is why `rollout.sglang_args.context_length` is also 131,072. `megatron.model.max_seqlen_per_dp_cp_rank` defaults to the same value and only exists to pass Megatron-Core's sequence-packing check.

**This value sets the biggest memory term.** The logits for one micro-batch take tokens per GPU × (vocabulary / TP) values: 32,768 × 124,160 in fp32 with the FP32 LM head, about 15.2 GiB. With 8 GPUs and a 131,072-token budget, that product is the same for every TP and CP split.

## Memory: the recipe as written does not fit

These are estimates worked out from the model config and the recipe, not measurements (interactive page: https://claude.ai/artifact/2N2N1hT5famHU2wsY6UkWd).

| Setting | Weights (bf16) | Gradients (fp32) | Activations and runtime (assumed) | Logits | Entropy-metric temporaries | Peak per GPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| As written (FP32 LM head) | 10.2 | 20.4 | 11.0 | 15.2 | 49.3 | **106.0 GiB** |
| `use_fp32_lm_head: false` | 10.2 | 20.4 | 11.0 | 7.6 | 26.5 | **75.7 GiB** |
| Entropy metric in no-grad chunks (code change) | 10.2 | 20.4 | 11.0 | 15.2 | 0 | **56.7 GiB** |

An 80 GB H100 holds 79.6 GiB.

**Why the entropy temporaries are so large.** The loss (`coda/backends/megatron/loss.py`) always computes an entropy metric on `output_tensor.clone()`. Inside `_VocabParallelEntropy` (`logits_utils.py`), the clone, a softmax tensor and the product `softmax * logits` all exist at once, plus a boolean `isneginf` mask. That is three logit-sized tensors and a quarter of one more, while the original logits are still alive. With `entropy_coef: 0` the graph is freed when the loss returns, but the peak has already happened.

**Host memory.** The CPU-offloaded optimizer (fp32 master weights plus Adam moments) needs about 49 GiB per GPU and 392 GiB for all eight. The Modal launcher asks for 64 GB of RAM per GPU (477 GiB in all), so it fits.

Either fix the peak before the first run (turn off the FP32 LM head, or compute the entropy metric in chunks under `torch.no_grad()`), or measure it in a 2-step smoke run.

## Weight sync for this recipe

TransferMesh (`coda/transfer_mesh/channel.py`) pushes the weights after every step. `partition_receivers` matches each SGLang TP worker to a trainer rank on the same `(ip, gpu_id)`:

- **Colocated (this recipe).** Every GPU holds one trainer rank and one SGLang worker (8 trainer ranks, and 2 engines × TP 4 on the same 8 GPUs). Every receiver therefore has a same-GPU sender and takes the CUDA IPC path, with no copy over the wire.
- **NCCL receive path.** Used only by a receiver with no same-GPU sender, for example with `colocate: false` or fully async 4 + 4. In `get_iterator`, the receiver first gets the bucket's `MetaFrame` (tensor names, shapes, dtypes, byte offsets) through `broadcast_object_list` on the metadata group. Then `_recv_nccl` receives the payload:

  ```python
  def _recv_nccl(self, numel: int, dtype: torch.dtype) -> torch.Tensor:
      """Receive tensor via NCCL broadcast from data group."""
      tensor = torch.empty(numel, dtype=dtype, device=self._local_device)
      if self._nccl_data_group is not None:
          _ = dist.broadcast(tensor, src=self.src_rank, group=self._nccl_data_group)
      return tensor
  ```

  It allocates a fresh uint8 buffer the size of the bucket (`payload_numel` bytes) on every call and joins the broadcast from `src_rank`, the one trainer rank that sends the whole model to all cross-GPU receivers. `get_iterator` then slices each tensor out of the buffer by its `TensorSpec`, views it as its dtype and shape, and `clone()`s it before handing it to SGLang's loader. Both the per-bucket allocation and the single source are what `specs/03-weight-sync-benchmark-double-buffer.md` sets out to measure and improve.
- **The 1 GiB bucket.** `ChannelMeta.buffer_size_bytes`, 1 GiB by default, is hard-coded and not in the YAML config.

## Team episodes and the team reward

This section explains the multi-agent example that `specs/01-trainable-subagents-role-grpo.md` §5 builds on. It is TRL's `AsyncGRPOTrainer` example, kept unchanged in [`references/trl_async_grpo_s3_aggregation/`](../../references/trl_async_grpo_s3_aggregation/) (TRL commit `d2e3f00`), a replication of the s3 information-aggregation experiment (arXiv 2611.08615). The formulas below are the ones that code implements: `harness/task.py` and `async_grpo_s3_aggregation.py`.

### One rollout is one team episode

- **The task.** N = 4 agents, all sampling from the same policy (Qwen3-0.6B). Each holds one private number between 1 and 99, written in English words. The team must return all four numbers in ascending order. No agent can solve it alone, so the only way to score is to message teammates and read their messages.
- **The episode.** `harness/team.py` runs the four agents asynchronously on token ids. They have three tools on an in-memory board: `message`, `read_messages` and `check_notifications`. Each request is one `generate_one_turn` of up to 1,024 tokens. New messages arrive as notifications at request boundaries. An agent that has not answered when the work phase ends is asked once for its final answer.
- **One TRL rollout.** `TeamRolloutLoop.generate_one` runs a whole team episode and returns one `Rollout`. It holds every agent's sampled stretches as `TurnRecord`s and one reward for the team. Each agent's turns chain into one training row, so a team gives N rows.
- **One group.** G = 8 team episodes on the same problem form one GRPO group (`num_generations = 8`). The numbers are the same within a group; the agent names and teammate orders differ.

### Equation 1: the team reward

$$R = S \cdot \Bigl(1 - \lambda \cdot \min\bigl(1, \tfrac{\sum_i |\tau_i|}{N L}\bigr)\Bigr)$$

- $S \in \{0, 1\}$ is 1 if **any** agent's final list is correct.
- $|\tau_i|$ is the number of tokens agent $i$ generated.
- $L = 8192 + 1024 = 9216$ is each agent's token allowance (work plus final answer), so $N L$ is the team's allowance.
- $\lambda = 0.25$.

In code: `team_reward(success, tokens, n, allowance, lam=0.25)`, which returns `(1 - lam * min(1, tokens / (n * allowance))) if success else 0.0`.

So a correct team earns between 0.75 and 1.0, depending on how much of its allowance it used, and a failed team earns 0. Failures pay no token cost, so a correct answer always beats a failure. Example: a correct team that generated 18,432 tokens used 18,432 / (4 × 9,216) = 0.5 of its allowance and earns R = 1 − 0.25 × 0.5 = 0.875. Every agent in the team shares this one reward; there is no individual-correctness bonus.

### Equation 2: the team-relative advantage

Within a group of G = 8 teams on one problem:

$$A_g = \frac{R_g - \operatorname{mean}_{g'} R_{g'}}{\operatorname{std}_{g'} R_{g'} + 10^{-8}}$$

This is TRL's default group-standardized advantage. TRL drops a group in which every team scored the same, since its advantage is zero everywhere (the paper keeps it with advantage 0). Every row of team $g$, one per agent, gets the same $A_g$.

### Equation 3: the loss, one weight per team

$$\mathcal{L}(\theta) = -\frac{1}{|B|} \sum_{g \in B} \frac{1}{|T_g|} \sum_{t \in T_g} m_t \, \rho_t \, A_g, \qquad \rho_t = \frac{\pi_\theta(o_t)}{\mu(o_t)}, \qquad m_t = \mathbb{1}[0.2 \le \rho_t \le 5.0]$$

- $B$ is the set of teams in one optimizer update, and $T_g$ is the set of trained tokens of team $g$ (all four agents' sampled tokens).
- $\mu$ is the vLLM sampler's probability for the token, so $\rho_t$ covers both the trainer/sampler mismatch and staleness. Tokens whose ratio falls outside $[0.2, 5.0]$ are masked out (`vllm_importance_sampling_clip_min/max`).
- PPO clipping is off (`epsilon = 1`, `epsilon_high = 1e9`), so the clipped surrogate reduces to $\rho_t A_g$.

**How the code gets exactly Equation 3.** TRL's own loss is a token mean over the whole update: $-\frac{1}{n}\sum_{\text{tokens}} m_t \rho_t A$, with $n$ = `num_items_in_batch`, the trained tokens across all micro-batches. Two overrides turn that into a mean over teams of per-team token means:

1. `TeamRolloutLoop.compute_advantages` divides each team's advantage by its trained-token count: $A_g \to A_g / |T_g|$.
2. `TeamTrainer.compute_loss` multiplies the advantages by $n / |B|$. It counts $|B|$ as the update's rows divided by N, since each team gives N rows. The trainer fetches all of an update's micro-batches before the first forward, so $|B|$ is known.

Substituting both into TRL's token mean:

$$-\frac{1}{n} \sum_{g} \sum_{t \in T_g} m_t \rho_t \cdot \frac{A_g}{|T_g|} \cdot \frac{n}{|B|} = -\frac{1}{|B|} \sum_{g} \frac{1}{|T_g|} \sum_{t \in T_g} m_t \rho_t A_g$$

which is Equation 3. The result is that every team counts equally, whether it was long or short and however its rows were packed into micro-batches. Under TRL's plain token mean, long teams would dominate.

### How this differs from `role_grpo` in spec 01

- **The TRL example:** one reward and one advantage per team, and every agent's row gets the same weight.
- **`role_grpo` (spec 01):** each worker also gets its own reward, mixed as $r = w \cdot \text{team} + (1 - w) \cdot \text{own}$. Planner rows and worker rows are normalized in separate groups.
- **On the TRL backend:** per-worker credit is only possible if the installed TRL lets rows of one rollout carry different advantages, and spec 01 asks Codex to check that.
