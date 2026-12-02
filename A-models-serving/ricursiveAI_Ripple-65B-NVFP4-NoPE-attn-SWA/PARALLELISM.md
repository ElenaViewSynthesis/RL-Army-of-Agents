# Parallelism strategy

This repo uses two things, and they solve different problems:

- **Tensor parallelism** to make one server fit and run across several GPUs.
- **Replication** to serve more requests with several copies of that server.

Nothing else is combined with them. The sections below explain each option and
why the others are not used.

## Summary

| Strategy | What is split | Solves | Used here |
|---|---|---|---|
| Tensor parallelism (TP) | Each layer's weights, across GPUs | Model or context too large for one GPU; speed | Yes, always (`gpu_count`) |
| Replication | Requests, across identical servers | More concurrent requests | Yes, optional (`max_containers`) |
| Pipeline parallelism (PP) | The layers, in sequence across GPUs | Model too large for one GPU | No |
| Sequence parallelism | Activations along the sequence, in training | Training memory | No, not an inference technique |

## Tensor parallelism

Tensor parallelism is a form of model sharding. Each layer's weight matrices are
split across the GPUs, every GPU works on every token, and they exchange results
inside each layer. It also splits the KV cache between the cards.

- **What it buys:** the weights are a fixed cost, so each added GPU contributes
  nearly all its memory to KV cache, which means longer context or more
  concurrent requests. Each GPU also reads a smaller share of the weights per
  token, which raises the speed ceiling.
- **What it costs:** communication between GPUs in every layer, so the speedup
  is less than the GPU count. A model that already fits on one GPU gains little.
- **Limit:** all GPUs must be in one container on one machine (up to 8 on Modal).

In this repo `serve.py` always passes `--tensor-parallel-size <gpu_count>`, so
the model is split across every GPU the recipe requests. `GPU_COUNT=<n>`
overrides the count for one deploy.

## How tensor parallelism communicates: interview Q&A

**Q: What type of communication does tensor parallelism rely on?**

Tensor parallelism relies on all-reduce operations between the GPUs, inside
every layer, carried over direct GPU-to-GPU links within one machine.

**Q: What exactly gets exchanged?**

Each GPU holds a slice of every weight matrix and computes a partial result. At
two points in each layer, after the attention output projection and after the
MLP's down-projection, the partial results must be summed across GPUs so every
card has the full activation. That sum is an all-reduce: every GPU sends its
piece and every GPU ends up with the total.

**Q: How much communication is that for Ripple-65B?**

2 all-reduces × 80 layers = 160 per generated token. The payload each time is
small (one hidden-state vector of 5,120 values per token in the batch), so the
cost is mostly latency per exchange, not data volume. This is the overhead that
keeps TP2 from being a clean 2× speedup.

**Q: How is it carried, in software?**

vLLM runs one worker process per GPU and uses NVIDIA's NCCL library for the
all-reduce, the same library PyTorch uses for multi-GPU training. The scheduler
hands work to the workers over local inter-process channels, not the network.

**Q: And in hardware?**

NCCL uses NVLink when the GPUs have it and falls back to PCIe when they don't.
NVLink is much faster, which matters with 160 exchanges per token.

**Q: What is NVLink, and why does it matter here?**

NVLink is NVIDIA's dedicated GPU-to-GPU interconnect. Data moves directly from
one GPU's memory to another's without passing through the CPU or the host's PCIe
bus.

- **Topology:** on multi-GPU server boards the GPUs are wired to NVSwitch chips,
  so every GPU can reach every other GPU at full speed, not only its neighbour.
  An all-reduce needs exactly that: every card talks to every other card.
- **Speed:** an H100 has about 900 GB/s of total NVLink bandwidth. A PCIe Gen5
  x16 slot carries roughly 64 GB/s in each direction, more than ten times less.
- **Latency:** the links are point-to-point with no CPU in the path. Because the
  all-reduce payload is small and happens 160 times per token, low latency per
  exchange matters more here than raw bandwidth.
- **Scope:** NVLink connects GPUs inside one machine (or one rack on GB200
  systems). It is not a network between ordinary servers; that would be
  InfiniBand or Ethernet, which this repo does not use.

**Q: Do the two H100s on Modal actually use NVLink?**

Modal's docs say all their H100s are the SXM variant and that GPUs in one
container are always on the same physical machine. SXM cards sit on boards where
the GPUs are joined by NVLink, so the two H100s should communicate over NVLink.
This has not been confirmed on a running container; `nvidia-smi nvlink --status`
inside it would settle it.

## Replication

Replication runs several identical copies of the server. Each replica is its own
container with its own GPUs, its own tensor-parallel group and its own KV cache,
and Modal spreads requests across them.

- **What it buys:** throughput that scales with the replica count, with no
  communication between replicas.
- **What it costs:** every replica loads the full model, so memory and cost
  scale with the count too. Replicas do not share a prefix cache.
- **When to prefer it over more TP:** when one replica already has enough memory
  for the context you need and the goal is more requests per second.

In this repo the recipe's `max_containers` caps the replica count. `REPLICAS=<n>`
overrides it for one deploy.

## Pipeline parallelism

Pipeline parallelism, or layer-wise sharding, is the other way to shard a model:
GPU 1 holds the first half of the layers and GPU 2 the second half. It fits the
model in memory too, but only one GPU is busy at a time for a given token, so
you get the memory without the speed.

vLLM exposes it as `--pipeline-parallel-size`, and the Ripple model class
declares support for it in vLLM 0.34.0. It is not used here because tensor
parallelism gives the same memory benefit and uses all GPUs for every token.
With two GPUs you would pick one or the other, not both.

## Sequence parallelism

Sequence parallelism is a training technique. It splits activations along the
sequence dimension to save memory during training, alongside tensor parallelism.
vLLM does not use it for inference, so it does not apply here.

## Choosing for a recipe

1. If the model and the context you need fit on one GPU, use `gpu_count: 1`.
2. If they do not fit, raise `gpu_count` until they do. That is tensor
   parallelism.
3. If one replica handles the context but not the request volume, raise
   `max_containers`. That is replication.

For Ripple-65B: one B300 holds the weights plus about 2 million tokens of KV
cache, so `ripple-65b-preview` uses step 1. Two H100s are needed to hold the
weights and a 262,144-token context, so `ripple-65b-preview-h100x2` uses step 2.
Both leave `max_containers` at 1.

Only the single-B300 configuration has been deployed and tested.
