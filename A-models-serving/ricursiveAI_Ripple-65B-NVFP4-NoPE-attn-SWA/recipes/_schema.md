# Recipe schema

One YAML file per model, named `<name>.yaml`. `serve.py` validates the file when
it is imported and refuses to deploy if a field is unknown, missing or the wrong
type. Files whose name starts with `_` are not recipes.

## Identity and weights

| Field | Type | Required | Meaning |
|---|---|---|---|
| `name` | string | yes | Lowercase letters, digits and hyphens. Must equal the file name. The Modal app is `vllm-<name>` and the model is served under this alias (the HF repo id also works). |
| `model` | string | yes | Hugging Face repo id passed to `vllm serve`. |
| `revision` | string | no | Commit SHA to pin. Used for the download and passed as `--revision`. Without it, `main` is used. |

## Image

| Field | Type | Required | Meaning |
|---|---|---|---|
| `vllm_version` | string | yes | Exact vLLM release, e.g. `"0.34.0"`. Quote it so YAML keeps it a string. |
| `min_vllm_version` | string | no | Lowest release that supports the model. Deploy fails if `vllm_version` is below it. |
| `base_image` | string | no | Registry image to start from, e.g. `vllm/vllm-openai:v0.34.0`. When set, vLLM is taken from the image and nothing is pip-installed except `hf_transfer`; keep its tag equal to `vllm_version`. When unset, the image is `debian_slim` plus `uv pip install vllm==<vllm_version> --torch-backend <torch_backend>`. |
| `torch_backend` | string | no | Value for uv's `--torch-backend` in pip mode. Default `auto`. Modal builds images without a GPU, so `auto` cannot see the driver; set an explicit backend such as `cu130` for GPUs that need a specific CUDA build. Ignored when `base_image` is set. |

## Hardware

| Field | Type | Required | Meaning |
|---|---|---|---|
| `gpu` | string | yes | Modal GPU type, e.g. `B300`, `H200`, `L40S`. Type only, no `:n`. |
| `gpu_count` | integer | yes | GPUs per container, all on one machine. Also the tensor-parallel size: `serve.py` always passes `--tensor-parallel-size <gpu_count>`, so the model is split across every GPU. `GPU_COUNT=<n>` in the environment overrides it for one deploy. Modal allows up to 8 for most GPU types. |

## vLLM arguments

| Field | Type | Required | Meaning |
|---|---|---|---|
| `vllm_args` | list | no | Passed to `vllm serve` verbatim, in order, right after `--tensor-parallel-size`. |
| `env` | mapping | no | Environment variables set in the container. |
| `max_model_len` | integer | no | Appended as `--max-model-len` when set. |
| `features.reasoning` | boolean | no | `true` adds `--reasoning-parser <reasoning_parser>`. |
| `features.tool_calling` | boolean | no | `true` adds `--enable-auto-tool-choice --tool-call-parser <tool_call_parser>`. |
| `features.spec_decoding` | boolean | no | `true` adds `--speculative-config '<spec_decoding_config as JSON>'` and makes `download` fetch the draft model too. |
| `reasoning_parser` | string | if reasoning is on | Parser name registered in vLLM. |
| `tool_call_parser` | string | if tool calling is on | Parser name registered in vLLM. |
| `spec_decoding_config` | mapping | if spec decoding is on | Speculative decoding config. May be present while the feature is off. |

Features default to `false`.

These flags are owned by the fields above or by `serve.py`, and are rejected in
`vllm_args`: `--tensor-parallel-size` / `-tp`, `--reasoning-parser`, `--tool-call-parser`,
`--enable-auto-tool-choice`, `--speculative-config`, `--max-model-len`,
`--revision`, `--served-model-name`, `--api-key`, `--host`, `--port`.

## Scaling

| Field | Type | Default | Meaning |
|---|---|---|---|
| `scaledown_window` | integer | 300 | Seconds an idle container stays up before Modal stops it. |
| `startup_timeout` | integer | 1800 | Seconds allowed from container start until vLLM listens on port 8000. |
| `max_concurrent_inputs` | integer | 32 | Most requests one replica handles at once. Beyond this, requests queue or go to another replica. |
| `target_concurrent_inputs` | integer | unset | Concurrency per replica the autoscaler aims for. When replicas are above it, Modal starts another, up to `max_containers`; a replica can still burst to `max_concurrent_inputs`. Unset means scale only at `max_concurrent_inputs`. |
| `min_containers` | integer | 0 | Replicas kept running even with no traffic. Removes cold starts and is billed around the clock. |
| `max_containers` | integer | 1 | Most replicas Modal may run. Each replica is a full copy: its own `gpu_count` GPUs and its own vLLM server. `REPLICAS=<n>` in the environment overrides it for one deploy. |

## Resolved command

Arguments are assembled in this order:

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
