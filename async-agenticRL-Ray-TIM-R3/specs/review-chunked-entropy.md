# Devin review: chunked no-grad entropy metric in the LoongSage loss

You are reviewing one change in the LoongSage folder of this monorepo (`async-agenticRL-Ray-TIM-R3/`, package `coda/`), an agentic RL framework on Ray, Megatron-Core and SGLang. The change makes the always-on entropy metric in the training loss use far less GPU memory. Review it for correctness, distributed safety, numerics and test quality. **Do not change code or push commits: report findings.**

## Why the change exists

`loss_function` in `coda/backends/megatron/loss.py` computes a per-token entropy on every training micro-batch. It is reported as `train/entropy` and, only when `algorithm.entropy_coef != 0`, used as a loss term. The default `entropy_coef` is 0.

Before the change it always took the autograd path:

- `compute_entropy(..., output_tensor.clone(), ...)` → `_VocabParallelEntropy` (`coda/backends/megatron/logits_utils.py`).
- That autograd function writes into its input in place, hence the clone.
- Its forward then holds a softmax tensor, a `softmax * logits` product and an `isneginf` mask, each as large as the logits, next to the original logits.

For a 32,768-token micro-batch with a 124,160-entry vocabulary shard in fp32 (the Qwen3.6-35B-A3B long-context recipe in `conf/qwen3.6_35b_a3b/`), that was an estimated 49 GiB of temporaries per GPU, enough to overflow an 80 GB H100.

## What changed

1. **`coda/utils/vocab_parallel_entropy.py` (new).** `vocab_parallel_entropy_no_grad(logits, process_group=None, temperature=1.0, chunk_tokens=1024)`, decorated `@torch.no_grad()`.
   - It walks the `[num_tokens, vocab_shard]` logits in row chunks and upcasts each chunk to float32.
   - It takes the max and MAX all-reduces it over `process_group`, then computes `e = exp(z - m)` and `e * z` with `-inf` entries zeroed.
   - It SUM all-reduces the stacked pair `(Σ e, Σ e·z)` once, and returns `H = m + log(s) - (Σ e·z) / s`.
   - So there are 2 all-reduces per chunk. `process_group=None` skips collectives.
   - It never writes to `logits`, and the result is float32 with no autograd history.
   - The module imports only `torch` and `torch.distributed`, so its tests run on a CPU machine. The `coda.backends.megatron` package `__init__` imports the whole training stack, so nothing inside that package imports without Megatron.
2. **`coda/backends/megatron/logits_utils.py`.** New `compute_entropy_no_grad(total_lengths, response_lengths, output_tensor, temperature, cp_partition_mode, chunk_tokens)`. It squeezes a 3-D output, calls the kernel with `mpu.get_tensor_model_parallel_group()`, then `gather_and_slice_response` (the same CP gather and response slice as `compute_entropy`). `compute_entropy` and `_VocabParallelEntropy` are unchanged.
3. **`coda/backends/megatron/loss.py`.** New `_compute_entropy_for_loss(batch, output_tensor, temperature, cp_partition_mode, entropy_coef)`:
   - With `entropy_coef == 0.0` it calls `compute_entropy_no_grad` on `output_tensor` itself, with no clone.
   - Otherwise it calls `compute_entropy` on `output_tensor.clone()`, exactly as before.

   `loss_function` now reads `entropy_coef` before the entropy call instead of after, and uses this helper. Nothing else in the loss changed.
4. **Tests.**
   - `tests/ut/utils/test_vocab_parallel_entropy.py` (new, CPU, 19 tests). It compares against a float64 full-vocabulary reference across chunk sizes that do and don't divide the token count, temperature, `-inf` padding, uniform and one-hot limits, large logits and bf16 input. It also checks that the input is not modified (`_version == 0`) and no graph is built, covers empty input and bad arguments, and splits the vocabulary unevenly across 2 spawned gloo ranks (with and without `-inf` padding on one rank).
   - `tests/ut/backends/megatron/test_loss.py`, new class `TestEntropyForLoss`, which needs Megatron-Core. It checks the dispatch (no clone for `entropy_coef == 0`, a clone for non-zero) and parity of `compute_entropy_no_grad` with `compute_entropy` on one rank, with and without `-inf` padding.

## Evidence so far (collected on a Windows CPU machine, torch 2.16.0+cpu)

- `pytest tests/ut/utils/test_vocab_parallel_entropy.py`: 19 passed.
- `TestEntropyForLoss` did not run. The file skips without Megatron-Core, like every test in that folder. **Please run it in the LoongSage image** (`docker/Dockerfile`, which has Megatron-Core), along with the rest of `tests/ut/backends/megatron/test_loss.py`.
- **Parity with the existing autograd forward.** `_VocabParallelEntropy` was extracted from `logits_utils.py` and run on one rank with all-reduce as the identity. Over 40 fp32 cases (300 × 997 logits, scales 1–20, with and without `-inf` columns, temperature 1.0 and 0.7), the largest absolute difference was 2.3e-5 nats.
- **bf16 input.** Against a float64 truth, the old path's error was 0.0999 nats, because it computes in bf16. The new path's was 4.9e-6. So `train/entropy` will shift slightly in runs whose logits are bf16, that is with `trainer.use_fp32_lm_head: false`.
- **Extra peak process memory on CPU** (8,192 × 15,520 fp32 logits, 0.47 GiB): old path +1.54 GiB (3.3× the logits), new path +0.14 GiB.

## What to check

1. **Ordering and aliasing.** The no-grad path reads `output_tensor` without a clone. Confirm that nothing writes into `output_tensor` before `_compute_entropy_for_loss` returns: not the Megatron forward step, the temperature handling, nor any hook. Confirm that `compute_log_probs`, which writes into its input in place through `fused_vocab_parallel_cross_entropy`, still runs strictly after it. Check that `output_tensor` cannot alias a buffer that another thread or CUDA stream writes while the chunks are read.
2. **Autograd safety.** The kernel only reads a tensor that requires grad, under `torch.no_grad()`, and saves nothing. Confirm this cannot trip autograd's version-counter checks when `compute_log_probs` later modifies the same tensor in place, and cannot change the gradients of the policy loss.
3. **Collectives across tensor-parallel ranks.** Each chunk issues 2 all-reduces, so every TP rank must run the same number of chunks, which requires the same `logits.shape[0]` on every TP rank.
   - Confirm this holds with sequence parallelism on (`sequence_parallel` is forced on when TP > 1 in `megatron_train_worker.py`): does the output layer hand every TP rank logits for all tokens of the micro-batch?
   - Confirm it holds with context parallelism and with pipeline parallelism, where only the last stage runs the loss.
   - The old path needed the same thing (one all-reduce over tensors of the same shape), but a mismatch now hangs rather than erroring. Say whether a guard is worth adding.
4. **The math across shards.** Check that `m + log Σe − Σ(e·z)/Σe`, with the global max and summed pair, equals the old `logits_max + log(sum_exp) − Σ softmax·logits` for any vocabulary split. Check the case where one rank's shard is all `-inf` for a row. A row that is `-inf` across the whole vocabulary gives NaN in both paths; say whether that matters.
5. **Dtype and consumers.** The new path returns float32; the old one returned the logits' dtype. Check every consumer of the entropy list in `loss_function`: the `train/entropy` sum and `collected["entropy"]`, which is only read when `entropy_coef != 0`. Check the metric reduction in `megatron_actor_worker.py` for anything that assumes the old dtype or a grad-carrying tensor.
6. **Behaviour that must be unchanged.**
   - With `entropy_coef != 0`, the computation must be identical to before.
   - With OPD pure GKD (`opd.gkd_ratio == 1`) and a non-zero `entropy_coef`, the autograd path still runs although the entropy is not used in the loss. That matches old behaviour; say whether it should instead key on "entropy enters the loss".
7. **Memory and speed on GPU.** The peak temporaries are about 3.25 chunk-sized fp32 tensors, about 1.5 GiB at 1,024 tokens for a 124k vocabulary shard. Judge the fixed `ENTROPY_CHUNK_TOKENS = 1024`: should it be configurable? Consider the cost of a Python loop with 2 small NCCL all-reduces per chunk (64 for a 32k-token micro-batch) against the old path's 3, and whether a larger default is better.
8. **Scope.** `TeacherCtx.entropy()` in `coda/backends/megatron/kl_ctx.py` still clones the logits and uses the autograd path for a metric. Say whether it should use the new function too (out of scope here).
9. **Tests.**
   - Judge whether the tests would catch a regression in each point above.
   - Watch for flakiness: the 2-rank test uses spawned processes, a `file://` gloo store in `tmp_path` and queue timeouts.
   - List any test you would add, for example a real TP 2 GPU test against `_VocabParallelEntropy`.
10. **Placement and upstream.** The kernel lives in `coda/utils/` rather than `coda/backends/megatron/` so it is testable without Megatron. Say whether that fits the codebase. This folder is a `git subtree` of Baidu's LoongSage, so note anything that would make the change hard to upstream.

## Report format

- Findings ranked by severity: blocking, should fix, nit. Each gives `file:line`, what is wrong, a concrete input or state that triggers it, and the fix you suggest.
- For points 1, 3 and 5, say explicitly whether you verified them in the code or are inferring.
- The output of the Megatron-gated tests if you ran them in the image, and the exact command you used.
