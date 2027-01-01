"""Unit tests for coda/utils/vocab_parallel_entropy.py (CPU only, no Megatron).

The kernel is checked against a float64 full-vocabulary reference, across chunk sizes that do
and do not divide the token count, with temperature, -inf vocabulary padding, bf16 input and a
vocabulary split across two gloo ranks. It must never write to its input or build a graph.
"""

import math
import multiprocessing as mp
import traceback

import pytest
import torch
import torch.distributed as dist

from coda.utils.vocab_parallel_entropy import ENTROPY_CHUNK_TOKENS, vocab_parallel_entropy_no_grad


def _reference_entropy(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """-sum_v p_v log p_v over the full vocabulary, in float64; -inf entries contribute 0."""
    z = logits.double() / temperature
    logp = torch.log_softmax(z, dim=-1)
    p = logp.exp()
    return -torch.where(p > 0, p * logp, torch.zeros_like(p)).sum(dim=-1)


def _logits(num_tokens: int = 37, vocab: int = 53, scale: float = 4.0, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(num_tokens, vocab, generator=g) * scale


@pytest.mark.parametrize("chunk_tokens", [1, 7, 37, 64, ENTROPY_CHUNK_TOKENS])
def test_matches_full_vocab_reference(chunk_tokens):
    logits = _logits()
    out = vocab_parallel_entropy_no_grad(logits, chunk_tokens=chunk_tokens)
    assert out.shape == (37,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.double(), _reference_entropy(logits), rtol=1e-5, atol=1e-5)


def test_chunk_size_does_not_change_the_result():
    logits = _logits(num_tokens=100)
    whole = vocab_parallel_entropy_no_grad(logits, chunk_tokens=100)
    for chunk_tokens in (1, 3, 33, 99):
        torch.testing.assert_close(vocab_parallel_entropy_no_grad(logits, chunk_tokens=chunk_tokens), whole)


@pytest.mark.parametrize("temperature", [0.6, 1.0, 1.7])
def test_temperature(temperature):
    logits = _logits()
    out = vocab_parallel_entropy_no_grad(logits, temperature=temperature, chunk_tokens=8)
    torch.testing.assert_close(out.double(), _reference_entropy(logits, temperature), rtol=1e-5, atol=1e-5)


def test_neg_inf_vocab_padding_contributes_zero():
    logits = _logits()
    logits[:, -5:] = float("-inf")
    out = vocab_parallel_entropy_no_grad(logits, chunk_tokens=8)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double(), _reference_entropy(logits[:, :-5]), rtol=1e-5, atol=1e-5)


def test_uniform_and_one_hot_limits():
    vocab = 50
    uniform = torch.zeros(3, vocab)
    one_hot = torch.full((3, vocab), float("-inf"))
    one_hot[:, 7] = 0.0
    torch.testing.assert_close(
        vocab_parallel_entropy_no_grad(uniform), torch.full((3,), math.log(vocab)),
    )
    torch.testing.assert_close(vocab_parallel_entropy_no_grad(one_hot), torch.zeros(3))


def test_large_logits_stay_finite():
    logits = _logits(scale=1e4)
    out = vocab_parallel_entropy_no_grad(logits, chunk_tokens=5)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out.double(), _reference_entropy(logits), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("temperature", [1.0, 0.8])
def test_input_is_not_modified_and_no_graph_is_built(temperature):
    # float32 with temperature 1.0 is the case where each chunk is a view of the input.
    logits = _logits().requires_grad_(True)
    before = logits.detach().clone()
    out = vocab_parallel_entropy_no_grad(logits, temperature=temperature, chunk_tokens=4)
    assert torch.equal(logits.detach(), before)
    assert logits._version == 0
    assert not out.requires_grad
    assert out.grad_fn is None


def test_bf16_input_returns_float32_close_to_reference():
    logits = _logits().to(torch.bfloat16)
    out = vocab_parallel_entropy_no_grad(logits, chunk_tokens=8)
    assert out.dtype == torch.float32
    # The reference sees the same bf16 values, upcast: only fp32 rounding separates them.
    torch.testing.assert_close(out.double(), _reference_entropy(logits.float()), rtol=1e-5, atol=1e-5)


def test_empty_input():
    out = vocab_parallel_entropy_no_grad(torch.empty(0, 11))
    assert out.shape == (0,)


def test_rejects_bad_arguments():
    with pytest.raises(ValueError, match="num_tokens, vocab_shard"):
        vocab_parallel_entropy_no_grad(torch.zeros(1, 2, 3))
    with pytest.raises(ValueError, match="chunk_tokens"):
        vocab_parallel_entropy_no_grad(torch.zeros(2, 3), chunk_tokens=0)


# ---------------------------------------------------------------------------
# Vocabulary split across two ranks (gloo, spawned processes)
# ---------------------------------------------------------------------------

_SPLIT = 31  # rank 0 holds vocab[:31], rank 1 the rest: an uneven split, as a padded vocab can be


def _split_worker(rank: int, world_size: int, init_method: str, logits: torch.Tensor,
                  temperature: float, queue) -> None:
    try:
        dist.init_process_group("gloo", init_method=init_method, rank=rank, world_size=world_size)
        shard = logits[:, :_SPLIT] if rank == 0 else logits[:, _SPLIT:]
        out = vocab_parallel_entropy_no_grad(
            shard.contiguous(), process_group=dist.group.WORLD, temperature=temperature, chunk_tokens=6,
        )
        queue.put((rank, out, None))
    except Exception:  # surfaced in the parent, which owns the assertion
        queue.put((rank, None, traceback.format_exc()))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("pad_second_shard", [False, True])
def test_vocab_split_across_two_ranks_matches_full_vocab(tmp_path, pad_second_shard):
    logits = _logits(num_tokens=23, vocab=60, seed=3)
    if pad_second_shard:
        logits[:, -10:] = float("-inf")  # padding lives on rank 1 only
    temperature = 0.9
    init_method = (tmp_path / "gloo_store").as_uri()

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [
        ctx.Process(target=_split_worker, args=(r, 2, init_method, logits, temperature, queue))
        for r in range(2)
    ]
    for p in procs:
        p.start()
    # Drain before join: a child blocks on exit until its queued tensor is read.
    results = [queue.get(timeout=90) for _ in procs]
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"worker exited with {p.exitcode}"

    expected = _reference_entropy(logits, temperature)
    for rank, out, err in results:
        assert err is None, f"rank {rank} failed:\n{err}"
        torch.testing.assert_close(out.double(), expected, rtol=1e-5, atol=1e-5)
