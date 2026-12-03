# Inkling 2 Small

Inkling 2 Small is the next generation of Thinking Machines' Inkling and Inkling-Small: a multimodal Mixture-of-Experts model (text and image in, text out) with 594B total and 17B active parameters and up to 1M tokens of context. It ships with a DSpark speculator in the same checkpoint.

**Highlights:** 594B total and 17B active parameters, up to 1M context, attention residuals, relative-bias attention, short convolutions, and a bundled DSpark speculator.

**Throughput:** ~1,100 output tok/s/GPU at 100 tok/s/user (1K in / 1K out) with DSpark on 2× 4 GB200 (TP8). Not measured with the recipes in this folder.

Model: [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (Apache-2.0, not gated). Upstream vLLM recipe: [recipes.vllm.ai/thinkingmachines/Inkling-2-Small](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Small).

## Checkpoint

**NVFP4 (473 GB):**

- Routed experts are NVFP4 in layers 0-39 and MXFP8 in layers 40-47.
- Attention, routers, attention-residual queries and the LM head are BF16/FP32.
- About 393 GB on disk, including the 3.2 GB DSpark draft.
- Blackwell quantizes expert activations to the same format as the weights.
  Hopper keeps them in BF16 (W4A16/W8A16).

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

One tray (4 GPUs, TP4), with the reasoning parser:

```bash
vllm serve thinkingmachines/Inkling-2-Small \
  --tensor-parallel-size 4 \
  --max-model-len 262144 \
  --max-num-seqs 256 \
  --enable-batch-sharded-sampling \
  --reasoning-parser inkling
```

This command does not turn on DSpark. To use it, as the throughput figure above
does, add:

```bash
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

The `inkling-2-small-b200-tp4` recipe below runs this command with DSpark
included. To run it without DSpark, set `features.spec_decoding: false`.

### Tensor parallel and context length

A 1M-token request does not fit at TP4. vLLM refuses to start with:

```
To serve at least one request with the model's max seq len (1048576), (64.47 GiB KV cache is needed, which is larger than the available KV cache memory
```

Keep `--max-model-len 262144` on a GB200 tray (131072 on 4x H200), or use the
multi-node TP strategy with 2 GB200 nodes (TP8) for the full 1M context.

On Modal, which has no GB200 nodes, the recipes follow the same rule:
`inkling-2-small-b200-tp4` uses 262144, `inkling-2-small-h200-tp4` uses
131072, and `inkling-2-small-b200-tp8` gets the full 1M context with TP8 on
one 8 x B200 machine.

## Serving on Modal

`serve.py` is a Modal app driven by one recipe file per hardware case in
`recipes/`. Choose the case with `RECIPE=<name>`; `recipes/_schema.md` documents
every field.

| Recipe | GPUs | Parallelism | Context | Stands in for | Status |
|---|---|---|---|---|---|
| `inkling-2-small-b200-tp4` | 4 × B200 | TP4 / EP4 | 262,144 | one GB200 tray (upstream-verified shape) | untested here |
| `inkling-2-small-b200-tp8` | 8 × B200 | TP8 / EP8 | 1,048,576 | two GB200 trays, on one machine | untested, not an upstream config |
| `inkling-2-small-h200-tp4` | 4 × H200 | TP4 / EP4 | 131,072 | upstream's default H200 config | untested here |

All three serve the NVFP4 checkpoint pinned to revision `885d78bf`, with
reasoning (`inkling` parser) and DSpark on:

```
--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
```

DSpark lives in the main checkpoint (`mtp.safetensors`), so there is no separate
draft model to download. Upstream recommends probabilistic drafting: greedy
drafting accepts 15-25% fewer tokens at temperature 1.0. Tool calling
(`inkling` parser) is configured but off, because upstream marks it opt-in and
only unit-tested; set `features.tool_calling: true` to enable it.

### Why no GB200 recipe

GB200 is not a Modal GPU type, and Modal clusters must use full 8-GPU nodes, so
upstream's two-tray setup (2 nodes × 4 GPUs, `--nnodes 2`) cannot be built
there. `serve.py` rejects `gpu: GB200` and the multi-node flags with a message
saying which recipe to use instead. B200 is the same Blackwell GPU as GB200 (180
GB instead of 186 GB): `b200-tp4` matches one tray, and `b200-tp8` runs the
two-tray TP8 shape on one machine, where all GPU traffic stays on NVLink.

### vLLM version: nightly

Inkling 2 Small needs vLLM 0.35.0, which is not released yet, so the recipes use
the nightly image `vllm/vllm-openai:nightly` (`vllm_version: nightly`,
`min_vllm_version: "0.35.0"`). Nightly wheels are built for CUDA 13.2 and need a
driver that supports it; the startup log prints the driver version. See
`INSTALL-VLLM-CUDA.md` for the install commands and which CUDA build goes with
which vLLM version.

- When the container starts, `serve.py` logs the installed vLLM version. It
  fails on a release older than 0.35.0. A nightly development build numbered
  below that (for example `0.34.1.dev42`) only gets a warning, because nightly
  builds are numbered from the last release.
- Modal caches the image. `:nightly` stays on the build it first pulled until
  you rebuild with `MODAL_FORCE_BUILD=1`. Once a build works, pin its digest
  (`base_image: vllm/vllm-openai@sha256:...`).
- Once 0.35.0 ships, set `vllm_version: "0.35.0"` and
  `base_image: vllm/vllm-openai:v0.35.0`.

### Memory and context

The weights are 393.5 GB. The model card asks for at least 500 GB of total VRAM,
and `serve.py` refuses smaller setups for the GPU types it knows. Upstream
reports that one 1,048,576-token request needs 64.47 GiB of KV cache per GPU at
TP4. That is more than a 4-GPU Blackwell node has left after the weights, which
is why 1M context needs TP8. Each recipe's comments give estimated KV headroom
and other context options. Trust vLLM's "GPU KV cache size" line at startup
over those estimates.

### Deploy

Open a bash terminal in this folder.

```bash
pip install -e .                       # modal, pyyaml, httpx
python -m modal setup                  # once
RECIPE=inkling-2-small-b200-tp4 python serve.py        # check the recipe, print the command
RECIPE=inkling-2-small-b200-tp4 python -m modal run serve.py::download   # 394 GB, CPU, once
RECIPE=inkling-2-small-b200-tp4 python -m modal deploy serve.py
```

On PowerShell: `$env:RECIPE = "inkling-2-small-b200-tp4"; python -m modal deploy serve.py`.

All recipes share the same weights in the `huggingface-cache` Volume, so one
download serves all three. `GPU_COUNT=<n>` and `REPLICAS=<n>` override
`gpu_count` and `max_containers` for one deploy. The optional `huggingface` and
`vllm-api-key` Modal Secrets work as in the Ripple folder. **Without
`vllm-api-key`, anyone with the URL can start 4 or 8 GPUs you pay for.**

A cold start loads 394 GB from the Volume, so `startup_timeout` is 3600 seconds
and `scaledown_window` is 600. Every GPU is billed while the container is up.
Stop the app when you are done:

```bash
python -m modal app stop vllm-inkling-2-small-b200-tp4
```

### Test

```bash
python scripts/smoke_test.py --url https://<workspace>--vllm-inkling-2-small-b200-tp4-serve.<region>.modal.run --model inkling-2-small-b200-tp4
python scripts/chat.py --url <same URL> --model inkling-2-small-b200-tp4
```

The smoke test checks health, `/v1/models`, chat, an image question, reasoning
and streaming speed. Add `--tools` once tool calling is on. Images go through
the OpenAI API as `image_url` content parts:

```python
from openai import OpenAI

client = OpenAI(base_url="https://<url>/v1", api_key="<VLLM_API_KEY or EMPTY>")
reply = client.chat.completions.create(
    model="inkling-2-small-b200-tp4",
    messages=[{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"}},
        {"type": "text", "text": "What animal is on the candy?"},
    ]}],
)
print(reply.choices[0].message.content)
```

For benchmarks, upstream warns that random-token prompts accept almost no DSpark
drafts, so use realistic text (`vllm bench serve --dataset-name speed_bench`).

### On your own machine (no Modal)

Each recipe has a shell script next to it that runs the same `vllm serve`
command directly. Install vLLM 0.35.0+ first (see `INSTALL-VLLM-CUDA.md`), then:

```bash
bash recipes/inkling-2-small-b200-tp4.sh                # 4 x B200, 262,144 tokens
bash recipes/inkling-2-small-b200-tp8.sh                # 8 x B200, 1,048,576 tokens
bash recipes/inkling-2-small-h200-tp4.sh                # 4 x H200, 131,072 tokens
DRY_RUN=1 bash recipes/inkling-2-small-b200-tp4.sh      # print the command only
```

Each script checks that the machine has enough GPUs and warns when
`VLLM_API_KEY` is unset; vLLM reads that variable itself. `PORT`, `HOST`,
`MAX_MODEL_LEN`, `SPEC_DECODING=0` (DSpark off) and `TOOL_CALLING=1` override
the defaults. The weights download into the Hugging Face cache on first start
(about 394 GB). If you change a recipe's YAML file, update its script to match:
`DRY_RUN=1` should print the same command as `RECIPE=<name> python serve.py`.

### Without vLLM (Transformers)

```python
from transformers import AutoProcessor, AutoModelForMultimodalLM

processor = AutoProcessor.from_pretrained("thinkingmachines/Inkling-2-Small")
model = AutoModelForMultimodalLM.from_pretrained("thinkingmachines/Inkling-2-Small", device_map="auto")
messages = [
    {
        "role": "user",
        "content": [
            {"type": "image", "url": "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/p-blog/candy.JPG"},
            {"type": "text", "text": "What animal is on the candy?"}
        ]
    },
]
inputs = processor.apply_chat_template(
    messages,
    add_generation_prompt=True,
    tokenize=True,
    return_dict=True,
    return_tensors="pt",
).to(model.device)

outputs = model.generate(**inputs, max_new_tokens=256)
print(processor.decode(outputs[0][inputs["input_ids"].shape[-1]:]))
```

## Layout

```
serve.py                              Modal app, parameterised by $RECIPE
INSTALL-VLLM-CUDA.md                  vLLM 0.35.0+ install and CUDA versions
recipes/_schema.md                    recipe field reference
recipes/inkling-2-small-b200-tp4.yaml   Modal recipe (+ .sh: same command, no Modal)
recipes/inkling-2-small-b200-tp8.yaml   Modal recipe (+ .sh)
recipes/inkling-2-small-h200-tp4.yaml   Modal recipe (+ .sh)
scripts/smoke_test.py                 checks against a deployed URL
scripts/chat.py                       terminal chat client
pyproject.toml
```
