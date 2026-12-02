"""Inkling 2 Small on Modal with vLLM, one recipe file per hardware case.

    RECIPE=<name> modal run serve.py::download   # pre-fetch weights into the Volume
    RECIPE=<name> modal deploy serve.py          # deploy the OpenAI-compatible server
    RECIPE=<name> python serve.py                # print the resolved command, no Modal

<name> is the stem of a file in recipes/, one per case (GPU type, TP size,
context length). Field reference: recipes/_schema.md.

The model is split across every GPU in the container with tensor parallelism:
--tensor-parallel-size is always the GPU count. Inkling 2 Small runs its MoE
expert-parallel across the same group, so TP4 is also EP4 and TP8 is EP8; no
extra flag is needed. GPU_COUNT=<n> overrides the recipe's gpu_count for one
deploy, REPLICAS=<n> its max_containers.

vLLM support for Inkling 2 Small first ships in 0.35.0. Until that is released,
recipes use the nightly image (vllm_version: nightly); the installed vLLM
version is checked against min_vllm_version when the container starts.

Single node only: every GPU of a replica is on one machine. The upstream
two-tray GB200 setup (2 x 4 GPUs, TP8 across nodes) cannot run on Modal, which
has no GB200 type and only builds clusters from full 8-GPU nodes; the
inkling-2-small-b200-tp8 recipe runs the same TP8 shape on one 8 x B200 machine.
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

NIGHTLY = "nightly"
NIGHTLY_INDEX = "https://wheels.vllm.ai/nightly"

# ---------------------------------------------------------------------------
# Model facts used by the checks below (thinkingmachines/Inkling-2-Small,
# config.json and model card).
# ---------------------------------------------------------------------------

NUM_KV_HEADS = 8  # attention heads (48) and routed experts (384) divide by every valid TP size
WEIGHTS_GB = 393.5  # NVFP4 checkpoint on disk, DSpark speculator included
MIN_TOTAL_VRAM_GB = 500  # model card: "at least 500GB of aggregated VRAM"
MAX_CONTEXT = 1_048_576

# Usable memory per GPU, in GB, for the GPU types a recipe is likely to use.
# An unknown type skips the memory check rather than failing it.
GPU_MEMORY_GB = {"H100": 80, "H200": 141, "B200": 180, "B300": 288}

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
    "scaledown_window": ((int,), 600),
    "startup_timeout": ((int,), 3600),
    "max_concurrent_inputs": ((int,), 64),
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

# Multi-node flags: serve.py runs one node per replica, so these cannot work.
MULTI_NODE_FLAGS = ("--nnodes", "--node-rank", "--master-addr", "--master-port", "--headless")


class RecipeError(ValueError):
    pass


def _release(version: str) -> tuple[int, int, int] | None:
    """(major, minor, patch) of a version string such as 0.35.0 or 0.35.1.dev7+gabc."""
    match = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    return tuple(int(part) for part in match.groups()) if match else None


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

    version = recipe["vllm_version"]
    minimum = recipe["min_vllm_version"]
    if minimum and not re.fullmatch(r"\d+\.\d+\.\d+", minimum):
        errors.append("min_vllm_version: give a release such as 0.35.0")
    if version == NIGHTLY:
        # The nightly build has no fixed version; it is checked against
        # min_vllm_version inside the container instead.
        pass
    elif not re.fullmatch(r"\d+\.\d+\.\d+", version):
        errors.append(f"vllm_version: pin an exact release such as 0.35.0, or use {NIGHTLY}")
    elif minimum and _release(version) < _release(minimum):
        errors.append(f"vllm_version {version} is below min_vllm_version {minimum}")

    gpu, tp = recipe["gpu"], recipe["gpu_count"]
    if tp < 1:
        errors.append("gpu_count: must be at least 1")
    elif NUM_KV_HEADS % tp:
        errors.append(
            f"gpu_count: {tp} does not divide the model's {NUM_KV_HEADS} KV heads; use 1, 2, 4 or 8"
        )
    if ":" in gpu:
        errors.append("gpu: give the GPU type only; the count goes in gpu_count")
    elif gpu.upper() == "GB200":
        errors.append(
            "gpu: Modal has no GB200 type. For one GB200 tray (TP4) use B200 with "
            "gpu_count 4; for two trays (TP8) use B200 with gpu_count 8"
        )
    elif gpu in GPU_MEMORY_GB and tp >= 1 and GPU_MEMORY_GB[gpu] * tp < MIN_TOTAL_VRAM_GB:
        errors.append(
            f"gpu_count: {tp} x {gpu} is {GPU_MEMORY_GB[gpu] * tp} GB; the model needs at "
            f"least {MIN_TOTAL_VRAM_GB} GB in total"
        )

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
        if flag in MULTI_NODE_FLAGS:
            errors.append(f"vllm_args: {flag} is multi-node; serve.py runs one node per replica")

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
    length = recipe["max_model_len"]
    if length is not None and not 1 <= length <= MAX_CONTEXT:
        errors.append(f"max_model_len: must be between 1 and {MAX_CONTEXT:,}")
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
    # Single-node tensor parallelism (and, for this model, expert parallelism
    # over the same GPUs): one shard per local GPU.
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


def describe_plan(recipe: dict) -> str:
    gpu, tp = recipe["gpu"], recipe["gpu_count"]
    replicas = (
        f"{recipe['min_containers']}-{recipe['max_containers']}"
        if recipe["min_containers"] != recipe["max_containers"]
        else str(recipe["max_containers"])
    )
    target = recipe["target_concurrent_inputs"] or recipe["max_concurrent_inputs"]
    lines = [
        f"replicas: {replicas}, each {tp} x {gpu} (TP{tp}, EP{tp}); "
        f"up to {tp * recipe['max_containers']} x {gpu} at peak; a new replica starts above "
        f"{target} concurrent requests per replica (hard limit {recipe['max_concurrent_inputs']})",
    ]
    if gpu in GPU_MEMORY_GB:
        total = GPU_MEMORY_GB[gpu] * tp
        lines.append(
            f"memory: {total} GB of VRAM for {WEIGHTS_GB} GB of weights "
            f"(about {WEIGHTS_GB / tp:.0f} GB per GPU); the rest is activations and KV cache"
        )
    lines.append(f"vllm: {recipe['base_image'] or 'pip ' + recipe['vllm_version']}")
    return "\n".join(lines)


def repos_to_download(recipe: dict) -> list[tuple[str, str | None]]:
    repos = [(recipe["model"], recipe["revision"])]
    # DSpark ships in the main checkpoint (mtp.safetensors), so its config has
    # no separate model; other methods may name one.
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
        # Modal caches the pulled image: a floating tag such as :nightly stays
        # at the build it first pulled until the image is rebuilt
        # (MODAL_FORCE_BUILD=1) or the tag is replaced by a digest.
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
    elif recipe["vllm_version"] == NIGHTLY:
        # Nightly wheels are built for CUDA 13.2 and need a driver that supports it.
        image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
            "vllm",
            "hf_transfer",
            extra_index_url=NIGHTLY_INDEX,
            pre=True,
            extra_options=f"--torch-backend {recipe['torch_backend']}",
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
    timeout=12 * 60 * 60,
)
def download():
    """Fetch the recipe's weights (about 394 GB) into the Volume. Runs on CPU."""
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


def _check_vllm_version() -> None:
    """Fail on a vLLM release older than min_vllm_version.

    A nightly build is a development version numbered from the last release
    (for example 0.34.1.dev42 before 0.35.0 ships) and may already contain the
    model, so for those only a warning is printed.
    """
    from importlib.metadata import version

    installed = version("vllm")
    print(f"[serve] vLLM {installed}", flush=True)
    minimum = RECIPE["min_vllm_version"]
    if not minimum or _release(installed) is None or _release(installed) >= _release(minimum):
        return
    if "dev" in installed:
        print(
            f"[serve] WARNING: development build {installed} is numbered below "
            f"min_vllm_version {minimum}; continuing. If the model fails to load, "
            "rebuild the image for a newer nightly (MODAL_FORCE_BUILD=1).",
            flush=True,
        )
        return
    raise RuntimeError(f"vLLM {installed} is older than min_vllm_version {minimum}")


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
            "--query-gpu=index,name,driver_version,memory.used,memory.free,memory.total",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
    )
    # vLLM pre-allocates the KV cache, so memory.used includes it. The weights
    # alone are in vLLM's own "Model loading took ... GiB" log line.
    print(f"[serve] GPU memory after load:\n{smi.stdout or smi.stderr}", flush=True)
    if RECIPE["gpu_count"] > 1:
        # Tensor and expert parallelism exchange activations between GPUs in
        # every layer; this shows whether they are joined by NVLink.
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
    _check_vllm_version()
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
    print(describe_plan(RECIPE))
