# vllm-recipes

Serve any model on [Modal](https://modal.com) with [vLLM](https://docs.vllm.ai)
from a recipe file. `serve.py` is one generic Modal app; each model is one YAML
file in `recipes/`. Adding a model needs no Python.

## Recipes

| Recipe | Model | GPU | vLLM | Context | Reasoning | Tool calling | Spec decoding |
|---|---|---|---|---|---|---|---|
| `ripple-65b-preview` | [ricursiveAI/Ripple-65B-Preview-NVFP4](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-NVFP4) | 1 × B300 | 0.34.0 | 262,144 | on (`ripple`) | on (`ripple`) | off (DFlash2 configured) |
| `ripple-65b-preview-h100x2` | same model, TP2 | 2 × H100 | 0.34.0 | 262,144 | on (`ripple`) | on (`ripple`) | off (DFlash2 configured) |

`ripple-65b-preview-h100x2` has not been deployed or tested yet; see the notes at
the top of its recipe file.

### ripple-65b-preview

[ricursiveAI/Ripple-65B-Preview-NVFP4](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-NVFP4):
ModelOpt NVFP4 MLPs; attention, embeddings and LM head in BF16. Minimum 69 GB of
VRAM to load; add KV cache on top for serving. Scale out via multi-node if needed.

**Hardware:** one B300 is needed (`gpu: B300`, `gpu_count: 1`). There is no
fallback to another GPU type. More B300s can be added at deploy time; see
"Tensor parallel across GPUs".

**Default context and KV cache:** both recipes default to a 262,144-token
context (`max_model_len`). KV cache is the GPU memory left after the weights; it
costs about 97 KiB per token, so one full 262,144-token request needs about
24.3 GiB.

| Recipe | Default context | KV cache | Tokens it holds | Full-length requests at once |
|---|---|---|---|---|
| `ripple-65b-preview` (1 × B300) | 262,144 | 193.1 GiB (measured) | 2,086,011 | 7.96 |
| `ripple-65b-preview-h100x2` (2 × H100) | 262,144 | about 83.7 GiB (estimate) | about 900,000 | about 3.4 |

The model itself supports 2,097,152 tokens. The B300 falls about 11,000 tokens
short of holding that in one request. Other context lengths for the two-H100
recipe are listed as commented-out options in its recipe file. vLLM prints the
real figure at startup as "GPU KV cache size".

**GPU idle time:** a B300 is billed for every second a container is up, including
idle time. Keep these in mind:

- After the last request the container stays up for `scaledown_window` seconds
  (300 in this recipe) before Modal stops it. Raising it trades cost for fewer
  cold starts.
- A deployed app with no containers costs nothing, but any request to its URL
  starts a B300 and a cold start of about 3 minutes. Without the `vllm-api-key`
  secret, that includes requests from anyone who has the URL.
- Check for running containers with `python -m modal container list`, and run
  `python -m modal app stop vllm-ripple-65b-preview` when you are done.
- `max_containers: 1` keeps load from scaling out to several B300s.

**Deploy on a B300, start to finish.** Open a bash terminal in this folder and
paste the commands one at a time.

Install dependencies:

```bash
pip install -e .
```

Log in to Modal:

```bash
python -m modal setup
```

Download the weights (57 GB, CPU only, needed once):

```bash
RECIPE=ripple-65b-preview python -m modal run serve.py::download
```

Deploy the app (prints the URL, does not start a GPU yet):

```bash
RECIPE=ripple-65b-preview python -m modal deploy serve.py
```

Run the smoke test (the first request starts the B300, about 3 minutes):

```bash
python scripts/smoke_test.py --url https://<workspace>--vllm-ripple-65b-preview-serve.us-east.modal.run --model ripple-65b-preview
```

Read the startup logs:

```bash
python -m modal app logs vllm-ripple-65b-preview
```

Check whether a B300 is still running:

```bash
python -m modal container list
```

Stop the app when you are done:

```bash
python -m modal app stop vllm-ripple-65b-preview
```

## One-time setup

```bash
pip install -e .         # modal, pyyaml, httpx
python -m modal setup    # authenticate the Modal CLI
```

Commands here use `python -m modal` rather than a bare `modal`, so Modal runs in
the same Python environment that has this project's dependencies. A separately
installed `modal` command may lack PyYAML and fail to load recipes.

Two Modal Secrets are optional. `serve.py` uses each one if the workspace has
it and says so at deploy time if it does not. The key names matter.

```bash
python -m modal secret create huggingface HF_TOKEN=hf_xxx
python -m modal secret create vllm-api-key VLLM_API_KEY=<a long random string>
```

- `huggingface` is used by `download` only. Without it downloads are anonymous,
  which works for public models and fails for gated or private ones.
- `vllm-api-key` becomes vLLM's `--api-key`, the bearer token clients send.
  **Without it the URL is open to anyone who has it**, and every request can
  start a GPU you pay for. Keep a copy of the key; Modal does not show secret
  values again. Redeploy after creating or deleting either secret.

## Download weights

```bash
RECIPE=ripple-65b-preview python -m modal run serve.py::download
```

This runs on CPU and stores the weights in the `huggingface-cache` Volume. The
server starts offline (`HF_HUB_OFFLINE=1`), so a cold start never downloads, and
it stops with a message pointing here if the weights are missing. Re-run it
after changing `model`, `revision`, or turning `spec_decoding` on.

## Deploy

```bash
RECIPE=ripple-65b-preview python -m modal deploy serve.py
```

The app is named `vllm-<recipe>`, so several recipes can be deployed side by
side. The URL printed at the end has the form
`https://<workspace>--vllm-<recipe>-serve.<region>.modal.run` and exposes vLLM's
OpenAI-compatible API unchanged (`/v1/chat/completions`, `/v1/models`,
`/health`, ...).

On PowerShell, set the variable first:

```powershell
$env:RECIPE = "ripple-65b-preview"; python -m modal deploy serve.py
```

Deploying does not start a GPU. The first request does, and the container stops
after `scaledown_window` seconds without traffic.

Each start logs the exact command, the time to healthy, and GPU memory:

```bash
python -m modal app logs vllm-ripple-65b-preview
```

```
[serve] command: vllm serve ricursiveAI/Ripple-65B-Preview-NVFP4 --tensor-parallel-size 1 ...
[serve] READY: vLLM healthy 167s after container start
[serve] GPU memory after load: ...
```

To see the command without deploying: `RECIPE=ripple-65b-preview python serve.py`.

## Tensor parallel across GPUs

`serve.py` splits the model across all local GPUs with tensor parallelism. The
TP size is set to the GPU count at deploy time: it always passes
`--tensor-parallel-size <gpu_count>`, so the two cannot disagree. This is the
simplest multi-GPU strategy and works on recent GPU architectures.

The count comes from the recipe's `gpu_count`. To change it for one deploy
without editing the recipe, set `GPU_COUNT`:

```bash
GPU_COUNT=2 RECIPE=ripple-65b-preview python -m modal deploy serve.py
```

That requests `B300:2` and runs `vllm serve ... --tensor-parallel-size 2`. Check
the result first with `GPU_COUNT=2 RECIPE=ripple-65b-preview python serve.py`.

- All GPUs are in one container on one machine. Modal allows up to 8 per
  container for most GPU types, and more than 2 usually means a longer wait for
  capacity.
- Cost scales with the count: every GPU is billed for the whole time the
  container is up.
- Weights are shared, so more GPUs mostly adds KV cache, which means longer
  context or more concurrent requests. Raise `max_model_len` to use it.
- This is not multi-node: the model is never split across machines.

Only `gpu_count: 1` has been deployed and tested for `ripple-65b-preview`.

For a smaller GPU type, `recipes/ripple-65b-preview-h100x2.yaml` runs the same
model on two H100s (80 GB each) with TP2. It resolves to:

```
vllm serve ricursiveAI/Ripple-65B-Preview-NVFP4 --tensor-parallel-size 2 --reasoning-parser ripple --enable-auto-tool-choice --tool-call-parser ripple --max-model-len 262144 ...
```

Deploy it with:

```bash
RECIPE=ripple-65b-preview-h100x2 python -m modal deploy serve.py
```

The weights are already in the Volume, so no new download is needed. This recipe
is untested: vLLM's own recipe verifies B300 only, and Hopper GPUs run the NVFP4
layers through a slower weight-only fallback.

Tensor parallelism is fastest when the GPUs are joined by NVLink. Modal's H100s
should be, but that is unconfirmed: `nvidia-smi nvlink --status` in the startup
log would settle it. `serve.py` prints it after the GPU memory report whenever
`gpu_count` is above 1. See `PARALLELISM.md` for how the GPUs communicate.

## Replicas for more throughput

Tensor parallelism makes one server fit and run across several GPUs. To serve
more requests, combine it with replication: several identical copies of that
server, each in its own container with its own GPUs, with Modal spreading
requests across them.

The recipe's `max_containers` is the most replicas Modal may run (1 in both
Ripple recipes). To change it for one deploy, set `REPLICAS`:

```bash
REPLICAS=2 RECIPE=ripple-65b-preview-h100x2 python -m modal deploy serve.py
```

That allows two replicas of two H100s each (TP2), four H100s at peak. It
combines with `GPU_COUNT`. `RECIPE=<name> python serve.py` prints the resolved
plan under the command, for example:

```
replicas: 0-2, each 2 x H100 (TP2); up to 4 x H100 at peak; a new replica starts above 32 concurrent requests per replica (hard limit 32)
```

How it scales:

- Modal starts with no replicas, starts the first on the first request, and adds
  another only when the running ones are busy. Set `target_concurrent_inputs`
  below `max_concurrent_inputs` to scale out earlier.
- Each new replica has its own cold start (about 3 minutes on a B300), so
  replication helps sustained load, not a short burst.
- Idle replicas stop after `scaledown_window`. `min_containers` keeps some
  running permanently, which removes cold starts and is billed around the clock.
- Replicas share nothing at runtime: each has its own KV cache, so a follow-up
  request that lands on a different replica does not reuse the cached prefix.
- Cost is `gpu_count` x replicas while they are up. Raising `max_containers`
  raises the most you can be billed for.

Replication has not been deployed or tested yet.

## Smoke test

```bash
export VLLM_API_KEY=<the key from the secret>   # only if vllm-api-key exists
python scripts/smoke_test.py \
  --url https://<workspace>--vllm-ripple-65b-preview-serve.us-east.modal.run \
  --model ripple-65b-preview
```

It checks `/health`, `/v1/models`, a chat completion, reasoning output on a hard
prompt, a tool call with `tool_choice: "auto"`, and prints TTFT and tokens/sec
for one streamed request. It exits non-zero if any check fails. The first check
waits for a cold start (up to `--startup-wait` seconds, default 1800).

## Chat from the terminal

```bash
python scripts/chat.py --url https://<workspace>--vllm-ripple-65b-preview-serve.us-east.modal.run --model ripple-65b-preview
```

Replace `<workspace>` with your Modal workspace name, or copy the exact URL that
the deploy prints.

Type a message and press Enter; replies stream back and the conversation is
kept for follow-ups. Reasoning is shown dimmed (`--hide-reasoning` turns it
off). `/reset` clears the conversation, `/system <text>` sets a system prompt,
`/exit` quits. The first message may wait for a cold start.

## Stop

```bash
python -m modal app stop vllm-ripple-65b-preview
```

This removes the deployment and stops any running container. Weights stay in the
Volume.

## Add a recipe

1. Copy `recipes/ripple-65b-preview.yaml` to `recipes/<name>.yaml` and set
   `name` to the same `<name>`.
2. Fill in the fields. `recipes/_schema.md` documents each one.
3. `RECIPE=<name> python serve.py` to check the file and read the resolved command.
4. `RECIPE=<name> python -m modal run serve.py::download`, then `RECIPE=<name> python -m modal deploy serve.py`.
5. Add a row to the table above.

## Base image vs pip

A recipe gets vLLM one of two ways:

- **pip (default):** `debian_slim` plus
  `uv pip install vllm==<vllm_version> --torch-backend <torch_backend>`.
- **`base_image`:** the official `vllm/vllm-openai:<tag>` image.

`ripple-65b-preview` uses `base_image: vllm/vllm-openai:v0.34.0`, for three
reasons:

- Modal builds images on machines without a GPU, so `--torch-backend auto` has no
  driver to detect and cannot be relied on to choose a CUDA 13 build of PyTorch.
- Modal documents that B300 needs CUDA 13. The official image is built against
  CUDA 13.0 (`torch 2.14.0+cu130`), with vLLM's compiled extensions matched to it.
- The image already contains FlashInfer's precompiled kernels for Blackwell Ultra
  (`sm103a`). Without them vLLM compiles kernels at startup, which adds minutes
  to every cold start.

The official image has `python3` but no `python`, which Modal requires, so
`serve.py` adds a symlink when it builds from a `base_image`.

## Layout

```
serve.py                       generic Modal app, parameterised by $RECIPE
recipes/_schema.md             recipe field reference
recipes/ripple-65b-preview.yaml
scripts/smoke_test.py          checks against a deployed URL
pyproject.toml
```
