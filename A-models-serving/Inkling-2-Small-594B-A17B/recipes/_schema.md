# Recipe schema

One YAML file per hardware case, named `<name>.yaml`. `serve.py` validates the
file when it is imported and refuses to deploy if a field is unknown, missing or
the wrong type. Files whose name starts with `_` are not recipes.

## Identity and weights

| Field | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | Lowercase letters, digits and hyphens. Must equal the file name. The Modal app is `vllm-<name>` and the model is served under this alias (the HF repo id also works). |
| `model` | string | yes | Hugging Face repo id passed to `vllm serve`. |
| `revision` | string | no | Commit SHA to pin. Used for the download and passed as `--revision`. Without it, `main` is used. Required with `weights_uri`. |

## Weights from your own bucket

| Field | Type | Default | Meaning |
|---|---|---|---|
| `weights_uri` | string | unset | `s3://`, `gs://` or `r2://<bucket>/<path>` holding an immutable copy of the pinned revision plus a `SHA256SUMS` manifest. The path must contain the first 8 characters of `revision`, so a new revision gets a new path. When set, `download` fills the Volume from the bucket instead of Hugging Face, `mirror` creates the bucket copy, and vLLM loads the Volume copy (no `--revision`). Unset: weights come from Hugging Face. |
| `weights_secret` | string | `weights-bucket` | Modal Secret holding the bucket's keys: `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` for S3 and R2, `GOOGLE_ACCESS_KEY_ID` and `GOOGLE_ACCESS_KEY_SECRET` (an HMAC key) for GCS. |
| `weights_endpoint_url` | string | unset | S3-compatible endpoint. Required for `r2://` (`https://<account id>.r2.cloudflarestorage.com`); `gs://` defaults to `https://storage.googleapis.com`. |

Either way, every file is hash-checked before the server may use it: against
Hugging Face's own hashes (sha256 for weight files, git blob id for small
files), or against the bucket's `SHA256SUMS`. The server refuses to start
until `download` (or `mirror`) has recorded a passing check.

## Image

| Field | Type | Required | Meaning |
|---|---|---|---|
| `vllm_version` | string | yes | An exact release such as `"0.35.0"` (quote it so YAML keeps it a string), or `nightly`. |
| `min_vllm_version` | string | no | Lowest release that supports the model, e.g. `"0.35.0"`. A pinned `vllm_version` below it fails at deploy time. For `nightly` it is checked when the container starts: an older release fails, while an older-numbered development build only logs a warning, because nightly builds are numbered from the last release. |
| `base_image` | string | no | Registry image to start from, e.g. `vllm/vllm-openai:nightly`. vLLM is taken from the image and only `hf_transfer` is pip-installed. Modal caches the pulled image, so a floating tag stays on the build it first pulled until you rebuild with `MODAL_FORCE_BUILD=1`; pin a digest (`vllm/vllm-openai@sha256:...`) for reproducible deploys. |
| `torch_backend` | string | no | uv's `--torch-backend` in pip mode. Default `auto`. Modal builds images without a GPU, so `auto` cannot see the driver; set an explicit backend (nightly wheels are built for `cu132`). Ignored when `base_image` is set. |

Without `base_image`, the image is `debian_slim` plus either
`uv pip install vllm==<vllm_version>` or, for `nightly`, a pre-release install
from `https://wheels.vllm.ai/nightly`.

## Hardware

| Field | Type | Required | Meaning |
|---|---|---|---|
| `gpu` | string | yes | Modal GPU type: `B200`, `B300`, `H200`, ... Type only, no `:n`. `GB200` is rejected because Modal does not offer it. |
| `gpu_count` | integer | yes | GPUs per container, all on one machine. Also the tensor-parallel size, and for this model the expert-parallel size. Must divide the model's 8 KV heads (1, 2, 4 or 8), and `gpu_count` x per-GPU memory must reach the model card's 500 GB minimum for known GPU types. `GPU_COUNT=<n>` overrides it for one deploy. |

## vLLM arguments

| Field | Type | Required | Meaning |
|---|---|---|---|
| `vllm_args` | list | no | Passed to `vllm serve` verbatim, in order, right after `--tensor-parallel-size`. |
| `env` | mapping | no | Environment variables set in the container. |
| `max_model_len` | integer | no | Appended as `--max-model-len`. At most 1,048,576. |
| `features.reasoning` | boolean | no | `true` adds `--reasoning-parser <reasoning_parser>`. |
| `features.tool_calling` | boolean | no | `true` adds `--enable-auto-tool-choice --tool-call-parser <tool_call_parser>`. |
| `features.spec_decoding` | boolean | no | `true` adds `--speculative-config '<spec_decoding_config as JSON>'`. If the config names a `model`, `download` fetches it too; DSpark needs none. |
| `reasoning_parser` | string | if reasoning is on | `inkling` for this model. |
| `tool_call_parser` | string | if tool calling is on | `inkling` for this model. |
| `spec_decoding_config` | mapping | if spec decoding is on | Speculative decoding config. May be present while the feature is off. |

Features default to `false`.

These flags are owned by the fields above or by `serve.py`, and are rejected in
`vllm_args`: `--tensor-parallel-size` / `-tp`, `--reasoning-parser`, `--tool-call-parser`,
`--enable-auto-tool-choice`, `--speculative-config`, `--max-model-len`,
`--revision`, `--served-model-name`, `--api-key`, `--host`, `--port`.

The multi-node flags `--nnodes`, `--node-rank`, `--master-addr`, `--master-port`
and `--headless` are rejected too: each replica runs on one machine.

## Scaling

| Field | Type | Default | Meaning |
|---|---|---|---|
| `scaledown_window` | integer | 600 | Seconds an idle container stays up before Modal stops it. |
| `startup_timeout` | integer | 3600 | Seconds allowed from container start until vLLM listens on port 8000. Loading 394 GB of weights takes a while. |
| `max_concurrent_inputs` | integer | 64 | Most requests one replica handles at once. |
| `target_concurrent_inputs` | integer | unset | Concurrency per replica the autoscaler aims for before starting another, up to `max_containers`. |
| `min_containers` | integer | 0 | Replicas kept running even with no traffic. Billed around the clock. |
| `max_containers` | integer | 1 | Most replicas Modal may run, each with its own `gpu_count` GPUs. `REPLICAS=<n>` overrides it for one deploy. |

## Resolved command

```
vllm serve <model> --tensor-parallel-size <gpu_count> <vllm_args...>
  [--reasoning-parser <reasoning_parser>]
  [--enable-auto-tool-choice --tool-call-parser <tool_call_parser>]
  [--speculative-config <json>]
  [--max-model-len <n>]
  [--revision <sha>]
  --served-model-name <name> <model>
  --host 0.0.0.0 --port 8000
  [--api-key <from the vllm-api-key secret, if it exists>]
```

`RECIPE=<name> python serve.py` prints it without touching Modal.
