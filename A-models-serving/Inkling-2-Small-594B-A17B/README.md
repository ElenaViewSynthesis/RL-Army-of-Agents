# Inkling 2 Small

Inkling 2 Small is the next generation of Thinking Machines' Inkling and Inkling-Small: a multimodal Mixture-of-Experts model (text and image in, text out) with 594B total and 17B active parameters and up to 1M tokens of context. It ships with a DSpark speculator in the same checkpoint.

## What changed from Inkling

- 48 layers (40 sliding-window + 8 full attention, the same 5:1 pattern) with relative-bias attention instead of RoPE and four short convolutions per layer, as in Inkling.
- Block attention residuals replace the residual stream: before each sublayer, a learned query mixes the token embedding and the outputs of earlier 6-layer blocks.
- Gated attention output with a per-token sink.
- 384 routed experts, top-8, no shared experts. Experts are NVFP4 in layers 0-39 and MXFP8 in layers 40-47.
- Image encoder: a 23-layer ViT. No audio input.
- DSpark speculative decoding (7 tokens per step) instead of 8 chained MTP heads. Its recurrent Markov head is the RNN variant from the DSpark paper.
- Inkling 2 Small runs its MoE expert-parallel across the tensor-parallel group, so TP4 means TP4 attention with EP4 experts, and TP8 means TP8 attention with EP8 experts.

## LoRA adapters

LoRA adapters are supported on the attention projections and the routed experts. Expert adapters need BF16 expert weights; with the NVFP4/MXFP8 experts of this checkpoint, use attention-only adapters.

## Configurations

Verified on GB200 with DSpark and the reasoning parser enabled:

- One tray, TP4: contexts up to 262,144 tokens.
- Two trays, TP8: the full 1,048,576-token context.
