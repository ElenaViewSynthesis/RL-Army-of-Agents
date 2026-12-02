# vllm-recipes

Serve any model on [Modal](https://modal.com) with [vLLM](https://docs.vllm.ai)
from a recipe file. `serve.py` is one generic Modal app; each model is one YAML
file in `recipes/`. Adding a model needs no Python.

## Recipes

| Recipe | Model | GPU | vLLM | Context | Reasoning | Tool calling | Spec decoding |
|---|---|---|---|---|---|---|---|
| `ripple-65b-preview` | [ricursiveAI/Ripple-65B-Preview-NVFP4](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-NVFP4) | 1 × B300 | 0.34.0 | 262,144 | on (`ripple`) | on (`ripple`) | off (DFlash2 configured) |

### ripple-65b-preview

[ricursiveAI/Ripple-65B-Preview-NVFP4](https://huggingface.co/ricursiveAI/Ripple-65B-Preview-NVFP4):
ModelOpt NVFP4 MLPs; attention, embeddings and LM head in BF16. Minimum 69 GB of
VRAM to load; add KV cache on top for serving. Scale out via multi-node if needed.

**Hardware:** one B300 is needed (`gpu: B300`, `gpu_count: 1`). There is no
fallback to another GPU type.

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
