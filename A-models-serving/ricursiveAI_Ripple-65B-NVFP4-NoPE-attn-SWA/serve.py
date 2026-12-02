"""Generic vLLM-on-Modal server, parameterised by a recipe file.

    RECIPE=<name> modal run serve.py::download   # pre-fetch weights into the Volume
    RECIPE=<name> modal deploy serve.py          # deploy the OpenAI-compatible server
    RECIPE=<name> python serve.py                # print the resolved command, no Modal

The model is split across every GPU in the container with tensor parallelism:
--tensor-parallel-size is always the GPU count. Set GPU_COUNT=<n> next to RECIPE
to override the recipe's gpu_count for one deploy.

For more throughput, run several identical replicas: each is its own container
with its own GPUs and vLLM server, and Modal spreads requests across them. The
recipe's max_containers caps the replica count; REPLICAS=<n> overrides it for
one deploy.

<name> is the stem of a file in recipes/. Adding a model means adding one YAML
file there; nothing in this module is model-specific. Field reference:
recipes/_schema.md.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

RECIPES_DIR = Path(__file__).parent / "recipes"
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"
PORT = 8000
BAKED_RECIPE_ENV = "VLLM_RECIPE_JSON"
IMPORTED_AT = time.monotonic()

# ---------------------------------------------------------------------------
# Recipe schema and validation
# ---------------------------------------------------------------------------

_REQUIRED = object()

# field -> (accepted types, default)
FIELDS: dict[str, tuple[tuple[type, ...], object]] = {
    "name": ((str,), _REQUIRED),
    "model": ((str,), _REQUIRED),
    "revision": ((str,), None),
    "vllm_version": ((str,), _REQUIRED),
    "min_vllm_version": ((str,), None),
    "base_image": ((str,), None),
    "torch_backend": ((str,), "auto"),
    "gpu": ((str,), _REQUIRED),
    "gpu_count": ((int,), _REQUIRED),
    "vllm_args": ((list,), []),
    "env": ((dict,), {}),
    "max_model_len": ((int,), None),
    "features": ((dict,), {}),
    "reasoning_parser": ((str,), None),
    "tool_call_parser": ((str,), None),
    "spec_decoding_config": ((dict,), None),
    "scaledown_window": ((int,), 300),
    "startup_timeout": ((int,), 1800),
    "max_concurrent_inputs": ((int,), 32),
    "target_concurrent_inputs": ((int,), None),
    "min_containers": ((int,), 0),
    "max_containers": ((int,), 1),
}

FEATURES = ("reasoning", "tool_calling", "spec_decoding")

# Flags serve.py sets itself. A recipe must use the dedicated field instead of
# repeating them in vllm_args, so the resolved command has one source for each.
MANAGED_FLAGS = {
    "--tensor-parallel-size": "gpu_count",
    "-tp": "gpu_count",
    "--reasoning-parser": "features.reasoning + reasoning_parser",
    "--tool-call-parser": "features.tool_calling + tool_call_parser",
    "--enable-auto-tool-choice": "features.tool_calling",
    "--speculative-config": "features.spec_decoding + spec_decoding_config",
    "--max-model-len": "max_model_len",
    "--revision": "revision",
    "--served-model-name": "name",
    "--api-key": "the optional vllm-api-key Modal Secret",
    "--host": "serve.py",
    "--port": "serve.py",
}


class RecipeError(ValueError):
    pass


def _version_tuple(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version))


def validate_recipe(raw: object, source: str) -> dict:
    """Return the recipe with defaults filled in, or raise RecipeError listing
    every problem found."""
    if not isinstance(raw, dict):
        raise RecipeError(f"{source}: recipe must be a YAML mapping")

    errors: list[str] = []
    unknown = sorted(set(raw) - set(FIELDS))
    if unknown:
        errors.append(
            f"unknown field(s): {', '.join(unknown)} (allowed: {', '.join(FIELDS)})"
        )

    recipe: dict = {}
    for field, (types, default) in FIELDS.items():
        value = raw.get(field)
        if value is None:
            if default is _REQUIRED:
                errors.append(f"missing required field: {field}")
            recipe[field] = json.loads(json.dumps(default)) if default is not _REQUIRED else None
            continue
        if isinstance(value, bool) or not isinstance(value, types):
            wanted = "/".join(t.__name__ for t in types)
            errors.append(f"{field}: expected {wanted}, got {type(value).__name__}")
            value = None
        recipe[field] = value

    if errors:
        raise RecipeError(f"{source}: invalid recipe\n  - " + "\n  - ".join(errors))

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", recipe["name"]):
        errors.append("name: use lowercase letters, digits and hyphens only")

    if not re.fullmatch(r"\d+\.\d+\.\d+", recipe["vllm_version"]):
        errors.append("vllm_version: pin an exact release such as 0.34.0")
    elif recipe["min_vllm_version"] and _version_tuple(recipe["vllm_version"]) < _version_tuple(
        recipe["min_vllm_version"]
    ):
        errors.append(
            f"vllm_version {recipe['vllm_version']} is below min_vllm_version "
            f"{recipe['min_vllm_version']}"
        )

    if recipe["gpu_count"] < 1:
        errors.append("gpu_count: must be at least 1")
    if ":" in recipe["gpu"]:
        errors.append("gpu: give the GPU type only; the count goes in gpu_count")

    args = []
    for item in recipe["vllm_args"]:
        if isinstance(item, bool) or not isinstance(item, (str, int, float)):
            errors.append(f"vllm_args: every item must be a string or number, got {item!r}")
            continue
        args.append(str(item))
    recipe["vllm_args"] = args
    for arg in args:
        flag = arg.split("=", 1)[0]
        if flag in MANAGED_FLAGS:
            errors.append(f"vllm_args: {flag} is set from {MANAGED_FLAGS[flag]}; remove it")

    for key, value in recipe["env"].items():
        if not isinstance(key, str) or isinstance(value, (dict, list)) or value is None:
            errors.append(f"env: {key!r} must map a string to a scalar")
    recipe["env"] = {str(k): str(v) for k, v in recipe["env"].items()}

    features = recipe["features"]
    unknown_features = sorted(set(features) - set(FEATURES))
    if unknown_features:
        errors.append(
            f"features: unknown key(s): {', '.join(map(str, unknown_features))} "
            f"(allowed: {', '.join(FEATURES)})"
        )
    for feature in FEATURES:
        if not isinstance(features.get(feature, False), bool):
            errors.append(f"features.{feature}: expected true or false")
    recipe["features"] = {f: features.get(f, False) is True for f in FEATURES}

    if recipe["features"]["reasoning"] and not recipe["reasoning_parser"]:
        errors.append("features.reasoning is on but reasoning_parser is not set")
    if recipe["features"]["tool_calling"] and not recipe["tool_call_parser"]:
        errors.append("features.tool_calling is on but tool_call_parser is not set")
    if recipe["features"]["spec_decoding"] and not recipe["spec_decoding_config"]:
        errors.append("features.spec_decoding is on but spec_decoding_config is not set")

    for field in ("scaledown_window", "startup_timeout", "max_concurrent_inputs", "max_containers"):
        if recipe[field] < 1:
            errors.append(f"{field}: must be at least 1")
    if recipe["max_model_len"] is not None and recipe["max_model_len"] < 1:
        errors.append("max_model_len: must be at least 1")
    if not 0 <= recipe["min_containers"] <= recipe["max_containers"]:
        errors.append(
            f"min_containers: must be between 0 and max_containers ({recipe['max_containers']})"
        )
    target = recipe["target_concurrent_inputs"]
    if target is not None and not 1 <= target <= recipe["max_concurrent_inputs"]:
        errors.append(
            "target_concurrent_inputs: must be between 1 and max_concurrent_inputs "
            f"({recipe['max_concurrent_inputs']})"
        )

    if errors:
        raise RecipeError(f"{source}: invalid recipe\n  - " + "\n  - ".join(errors))
    return recipe


def load_recipe() -> dict:
    """Read and validate the recipe named by $RECIPE.

    Inside a Modal container the recipe files are not present; the validated
    recipe was baked into the image as JSON at deploy time, so the container
    always runs exactly what was deployed.
    """
    if not modal.is_local() and os.environ.get(BAKED_RECIPE_ENV):
        return json.loads(os.environ[BAKED_RECIPE_ENV])

    import yaml

    available = sorted(p.stem for p in RECIPES_DIR.glob("*.yaml") if not p.stem.startswith("_"))
    name = os.environ.get("RECIPE")
    if not name:
        raise SystemExit(
            "RECIPE is not set. Use: RECIPE=<name> modal deploy serve.py\n"
            f"Available recipes: {', '.join(available) or '(none)'}"
        )
    path = RECIPES_DIR / f"{name}.yaml"
    if not path.is_file():
        raise SystemExit(
            f"No recipe at {path}.\nAvailable recipes: {', '.join(available) or '(none)'}"
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    # One-deploy overrides: GPU_COUNT -> gpu_count, REPLICAS -> max_containers.
    for variable, field in (("GPU_COUNT", "gpu_count"), ("REPLICAS", "max_containers")):
        value = os.environ.get(variable)
        if value and isinstance(raw, dict):
            if not value.isdigit():
                raise SystemExit(f"{variable} must be a whole number, got {value!r}")
            raw[field] = int(value)
    try:
        recipe = validate_recipe(raw, str(path))
        if recipe["name"] != name:
            raise RecipeError(
                f"{path}: name is {recipe['name']!r} but the file is {name}.yaml; they must match"
            )
    except RecipeError as exc:
        raise SystemExit(str(exc)) from None
    return recipe


# ---------------------------------------------------------------------------
# Recipe -> vllm serve command
# ---------------------------------------------------------------------------


def build_command(recipe: dict, api_key: str | None) -> list[str]:
    # Single-node tensor parallelism: one shard of the model per local GPU.
    cmd = ["vllm", "serve", recipe["model"], "--tensor-parallel-size", str(recipe["gpu_count"])]
    cmd += recipe["vllm_args"]
    if recipe["features"]["reasoning"]:
        cmd += ["--reasoning-parser", recipe["reasoning_parser"]]
    if recipe["features"]["tool_calling"]:
        cmd += ["--enable-auto-tool-choice", "--tool-call-parser", recipe["tool_call_parser"]]
    if recipe["features"]["spec_decoding"]:
        cmd += [
            "--speculative-config",
            json.dumps(recipe["spec_decoding_config"], separators=(",", ":")),
        ]
    if recipe["max_model_len"] is not None:
        cmd += ["--max-model-len", str(recipe["max_model_len"])]
    if recipe["revision"]:
        cmd += ["--revision", recipe["revision"]]
    # The recipe name is the primary alias; the HF repo id keeps working too.
    cmd += ["--served-model-name", recipe["name"], recipe["model"]]
    cmd += ["--host", "0.0.0.0", "--port", str(PORT)]
    if api_key:
        cmd += ["--api-key", api_key]
    return cmd


def printable_command(cmd: list[str]) -> str:
    redacted = list(cmd)
    if "--api-key" in redacted:
        redacted[redacted.index("--api-key") + 1] = "<redacted>"
    return shlex.join(redacted)


def describe_scaling(recipe: dict) -> str:
    replicas = (
        f"{recipe['min_containers']}-{recipe['max_containers']}"
        if recipe["min_containers"] != recipe["max_containers"]
        else str(recipe["max_containers"])
    )
    per_replica = f"{recipe['gpu_count']} x {recipe['gpu']} (TP{recipe['gpu_count']})"
    peak = recipe["gpu_count"] * recipe["max_containers"]
    target = recipe["target_concurrent_inputs"] or recipe["max_concurrent_inputs"]
    return (
        f"replicas: {replicas}, each {per_replica}; up to {peak} x {recipe['gpu']} at peak; "
        f"a new replica starts above {target} concurrent requests per replica "
        f"(hard limit {recipe['max_concurrent_inputs']})"
    )


def repos_to_download(recipe: dict) -> list[tuple[str, str | None]]:
    repos = [(recipe["model"], recipe["revision"])]
    if recipe["features"]["spec_decoding"] and recipe["spec_decoding_config"].get("model"):
        repos.append((recipe["spec_decoding_config"]["model"], None))
    return repos


# ---------------------------------------------------------------------------
# Modal app
# ---------------------------------------------------------------------------

RECIPE = load_recipe()


def build_image(recipe: dict) -> modal.Image:
    if recipe["base_image"]:
        # Official vLLM image: vLLM, torch, CUDA libraries and FlashInfer
        # kernels are already installed and matched to each other. It ships
        # `python3` only, and Modal needs `python` on PATH, hence the symlink.
        image = (
            modal.Image.from_registry(
                recipe["base_image"],
                setup_dockerfile_commands=[
                    "RUN command -v python || ln -sf $(command -v python3) /usr/local/bin/python"
                ],
            )
            .entrypoint([])
            .uv_pip_install("hf_transfer")
        )
    else:
        image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
            f"vllm=={recipe['vllm_version']}",
            "hf_transfer",
            extra_options=f"--torch-backend {recipe['torch_backend']}",
        )
    return image.env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            **recipe["env"],
            BAKED_RECIPE_ENV: json.dumps(recipe),
        }
    )


app = modal.App(f"vllm-{RECIPE['name']}")
image = build_image(RECIPE)

hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("vllm-cache", create_if_missing=True)


def optional_secret(name: str, key: str, without: str) -> list[modal.Secret]:
    """Attach the Modal Secret `name` if the workspace has it, else go without."""
    if not modal.is_local() or __name__ == "__main__":
        return []  # only the deploying machine decides what gets attached
    secret = modal.Secret.from_name(name, required_keys=[key])
    try:
        secret.hydrate()
    except modal.exception.NotFoundError:
        print(f"[serve] Modal Secret '{name}' not found: {without}")
        return []
    return [secret]


hf_secrets = optional_secret(
    "huggingface", "HF_TOKEN", "downloading anonymously (public models only)."
)
api_key_secrets = optional_secret(
    "vllm-api-key", "VLLM_API_KEY", "the endpoint will accept requests WITHOUT an API key."
)


@app.function(
    image=image,
    volumes={HF_CACHE_DIR: hf_cache},
    secrets=hf_secrets,
    timeout=6 * 60 * 60,
)
def download():
    """Fetch the recipe's weights into the Volume. Runs on CPU."""
    from huggingface_hub import snapshot_download

    for repo, revision in repos_to_download(RECIPE):
        print(f"Downloading {repo} @ {revision or 'main'} ...", flush=True)
        path = snapshot_download(repo, revision=revision)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        print(f"  {path} ({size / 1e9:.1f} GB)", flush=True)
    hf_cache.commit()
    print("Weights committed to the huggingface-cache Volume.")


def _require_cached_weights() -> None:
    from huggingface_hub import snapshot_download

    for repo, revision in repos_to_download(RECIPE):
        try:
            snapshot_download(repo, revision=revision, local_files_only=True)
        except Exception as exc:
            raise RuntimeError(
                f"{repo} @ {revision or 'main'} is not in the huggingface-cache Volume. "
                f"Run: RECIPE={RECIPE['name']} modal run serve.py::download"
            ) from exc


def _report_when_ready(proc: subprocess.Popen) -> None:
    """Log cold-start time and GPU memory once vLLM answers /health."""
    while proc.poll() is None:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as resp:
                if resp.status == 200:
                    break
        except Exception:
            time.sleep(2)
    else:
        print(f"[serve] vllm exited with code {proc.returncode} before becoming healthy", flush=True)
        return
    print(
        f"[serve] READY: vLLM healthy {time.monotonic() - IMPORTED_AT:.0f}s after container start",
        flush=True,
    )
    smi = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.free,memory.total",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
    )
    # vLLM pre-allocates the KV cache, so memory.used includes it. The weights
    # alone are in vLLM's own "Model loading took ... GiB" log line.
    print(f"[serve] GPU memory after load:\n{smi.stdout or smi.stderr}", flush=True)
    if RECIPE["gpu_count"] > 1:
        # Tensor parallelism exchanges activations between GPUs in every layer;
        # this shows whether they are joined by NVLink or only by PCIe.
        nvlink = subprocess.run(
            ["nvidia-smi", "nvlink", "--status"], capture_output=True, text=True
        )
        print(f"[serve] NVLink status:\n{nvlink.stdout or nvlink.stderr}", flush=True)


@app.function(
    image=image,
    gpu=f"{RECIPE['gpu']}:{RECIPE['gpu_count']}",
    volumes={HF_CACHE_DIR: hf_cache, VLLM_CACHE_DIR: vllm_cache},
    secrets=api_key_secrets,
    scaledown_window=RECIPE["scaledown_window"],
    # Replication: Modal runs between min and max identical containers and
    # spreads requests across them, adding one when the others are busy.
    min_containers=RECIPE["min_containers"],
    max_containers=RECIPE["max_containers"],
    timeout=60 * 60,
)
@modal.concurrent(
    max_inputs=RECIPE["max_concurrent_inputs"],
    target_inputs=RECIPE["target_concurrent_inputs"],
)
@modal.web_server(port=PORT, startup_timeout=RECIPE["startup_timeout"])
def serve():
    _require_cached_weights()
    api_key = os.environ.get("VLLM_API_KEY")
    cmd = build_command(RECIPE, api_key)
    print(f"[serve] recipe: {RECIPE['name']}", flush=True)
    if not api_key:
        print("[serve] WARNING: no VLLM_API_KEY; the endpoint is unauthenticated", flush=True)
    print(f"[serve] command: {printable_command(cmd)}", flush=True)
    # Offline: a cold start must never download; missing weights fail loudly.
    proc = subprocess.Popen(cmd, env={**os.environ, "HF_HUB_OFFLINE": "1"})
    threading.Thread(target=_report_when_ready, args=(proc,), daemon=True).start()


if __name__ == "__main__":
    print(printable_command(build_command(RECIPE, None)))
    print(describe_scaling(RECIPE))
