"""Per-token entropy over a vocabulary-parallel logits tensor, without autograd, in token chunks.

The training loss always reports an entropy metric. The autograd path for it
(``_VocabParallelEntropy`` in :mod:`coda.backends.megatron.logits_utils`) writes into its input
in place, so the loss passes it ``output_tensor.clone()``, and its forward then holds a softmax
tensor, a ``softmax * logits`` product and an ``isneginf`` mask, each as large as the logits.
With a long micro-batch and a large vocabulary that is tens of GiB on top of the logits.

When the entropy is only a metric (``algorithm.entropy_coef == 0``) none of that is needed:
:func:`vocab_parallel_entropy_no_grad` reads the logits without modifying them and keeps only
one chunk's temporaries at a time.

Kept free of Megatron imports (only ``torch`` and ``torch.distributed``), so it can be tested on
a CPU machine. :func:`coda.backends.megatron.logits_utils.compute_entropy_no_grad` wraps it with
Megatron's tensor-parallel group and the context-parallel gather.
"""

from __future__ import annotations

import torch
import torch.distributed as dist

# Tokens per chunk. The temporaries of one chunk are about 3.25 chunk-sized fp32 tensors
# (the fp32 chunk, exp, exp * logits, and a bool mask): with a 124,160-entry vocabulary shard
# that is about 1.5 GiB at 1024 tokens.
ENTROPY_CHUNK_TOKENS = 1024


def _all_reduce(tensor: torch.Tensor, op: dist.ReduceOp, group: dist.ProcessGroup | None) -> None:
    if group is not None:
        dist.all_reduce(tensor, op=op, group=group)


@torch.no_grad()
def vocab_parallel_entropy_no_grad(
    logits: torch.Tensor,
    process_group: dist.ProcessGroup | None = None,
    temperature: float = 1.0,
    chunk_tokens: int = ENTROPY_CHUNK_TOKENS,
) -> torch.Tensor:
    """Entropy of ``softmax(logits / temperature)`` for each row (token), in float32.

    ``logits`` is ``[num_tokens, vocab_shard]``: this rank's slice of the vocabulary. The full
    vocabulary's entropy ``H = log sum_v exp(z_v) - sum_v p_v z_v`` is assembled with two
    all-reduces per chunk over ``process_group``: a MAX for the stabilizing max ``m``, then one
    SUM of the stacked pair ``(sum_v exp(z_v - m), sum_v exp(z_v - m) * z_v)``, so
    ``H = m + log(s) - (sum e*z) / s``. ``process_group=None`` means the vocabulary is not split
    and no collective runs.

    Entries of ``-inf`` (padded vocabulary rows, as in Inkling2) have probability 0 and contribute
    0, not ``0 * -inf``.

    ``logits`` is never written to, so a caller that uses it afterwards need not clone it. The
    result has no autograd history, whether or not ``logits`` requires grad. Values match the
    autograd path up to rounding; for bf16 input they are more exact, since each chunk is upcast
    to float32 before the reductions.

    Args:
        logits: ``[num_tokens, vocab_shard]`` logits, any floating dtype.
        process_group: The tensor-parallel group the vocabulary is split over, or None.
        temperature: Sampling temperature the logits are divided by.
        chunk_tokens: Rows per chunk (at least 1).

    Returns:
        ``[num_tokens]`` float32 entropy, on ``logits.device``.
    """
    if logits.dim() != 2:
        raise ValueError(f"logits must be [num_tokens, vocab_shard], got shape {tuple(logits.shape)}")
    if chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be >= 1, got {chunk_tokens}")

    num_tokens = logits.shape[0]
    entropy = torch.empty(num_tokens, dtype=torch.float32, device=logits.device)
    for start in range(0, num_tokens, chunk_tokens):
        stop = min(start + chunk_tokens, num_tokens)
        # For float32 input without temperature, z is a view of logits: nothing below may write to it.
        z = logits[start:stop].float()
        if temperature != 1.0:
            z = z / temperature

        m = z.amax(dim=-1, keepdim=True)
        _all_reduce(m, dist.ReduceOp.MAX, process_group)

        e = (z - m).exp_()
        ez = e * z
        ez.masked_fill_(torch.isneginf(z), 0.0)
        sums = torch.cat((e.sum(dim=-1, keepdim=True), ez.sum(dim=-1, keepdim=True)), dim=-1)
        del e, ez
        _all_reduce(sums, dist.ReduceOp.SUM, process_group)

        s = sums[:, 0]
        entropy[start:stop] = m.squeeze(-1) + s.log() - sums[:, 1] / s
    return entropy
