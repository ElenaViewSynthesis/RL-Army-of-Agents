"""Inkling 2 Small on Modal with vLLM, one recipe file per hardware case.

    RECIPE=<name> modal run serve.py::download   # fetch and hash-check weights into the Volume
    RECIPE=<name> modal run serve.py::mirror     # copy weights to your bucket (needs weights_uri)
    RECIPE=<name> modal deploy serve.py          # deploy the OpenAI-compatible server
    RECIPE=<name> python serve.py                # print the resolved command, no Modal

<name> is the stem of a file in recipes/, one per case (GPU type, TP size,
context length). Field reference: recipes/_schema.md.

Weights come from Hugging Face, or, when the recipe sets weights_uri, from a
bucket you own (S3, GCS or R2) holding an immutable copy of one revision plus a
SHA256SUMS manifest. Either way every file is hash-checked before the server
may use it: against Hugging Face's own hashes, or against the manifest.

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

import hashlib
import json
import os
import re
import shlex
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

RECIPES_DIR = Path(__file__).parent / "recipes"
HF_CACHE_DIR = "/root/.cache/huggingface"
VLLM_CACHE_DIR = "/root/.cache/vllm"
# Weights copied from a bucket live in the same Volume, one directory per revision.
BUCKET_WEIGHTS_DIR = f"{HF_CACHE_DIR}/weights"
# A marker per (repo, revision, source) records that every file passed its hash check.
VERIFIED_DIR = f"{HF_CACHE_DIR}/verified"
BUCKET_MOUNT = "/bucket"
MANIFEST = "SHA256SUMS"
HASH_WORKERS = 8
CHUNK = 64 * 1024 * 1024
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
    "weights_uri": ((str,), None),
    "weights_endpoint_url": ((str,), None),
    "weights_secret": ((str,), "weights-bucket"),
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


def parse_weights_uri(uri: str) -> tuple[str, str, str] | None:
    """(scheme, bucket, key prefix without slashes) of s3://, gs:// or r2:// URIs."""
    match = re.fullmatch(r"(s3|gs|r2)://([^/]+)/(.*[^/])/*", uri)
    return match.groups() if match else None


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

    uri, revision = recipe["weights_uri"], recipe["revision"]
    if uri:
        parsed = parse_weights_uri(uri)
        if not parsed:
            errors.append("weights_uri: use s3://, gs:// or r2://<bucket>/<path>")
        elif parsed[0] == "r2" and not recipe["weights_endpoint_url"]:
            errors.append(
                "weights_endpoint_url: required for r2://, "
                "e.g. https://<account id>.r2.cloudflarestorage.com"
            )
        # The bucket copy is immutable, one path per revision, so pin both.
        if not revision:
            errors.append("weights_uri: pin revision too; a bucket copy holds exactly one revision")
        elif revision[:8] not in uri:
            errors.append(
                f"weights_uri: include the revision ({revision[:8]}) in the path, "
                "so a new revision gets a new path"
            )
    elif recipe["weights_endpoint_url"]:
        errors.append("weights_endpoint_url: only used together with weights_uri")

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


def bucket_weights_dir(recipe: dict) -> str:
    """Where download puts the bucket copy of the pinned revision in the Volume."""
    return f"{BUCKET_WEIGHTS_DIR}/{recipe['model']}/{recipe['revision']}"


def build_command(recipe: dict, api_key: str | None) -> list[str]:
    # With weights_uri, vLLM loads the bucket copy from its directory in the
    # Volume; the revision is fixed by that path. Otherwise it resolves the
    # Hugging Face repo id from the cache at the pinned revision.
    source = bucket_weights_dir(recipe) if recipe["weights_uri"] else recipe["model"]
    # Single-node tensor parallelism (and, for this model, expert parallelism
    # over the same GPUs): one shard per local GPU.
    cmd = ["vllm", "serve", source, "--tensor-parallel-size", str(recipe["gpu_count"])]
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
    if recipe["revision"] and not recipe["weights_uri"]:
        cmd += ["--revision", recipe["revision"]]
    # The recipe name is the primary alias; the HF repo id keeps working too.
    cmd += ["--served-model-name", recipe["name"], recipe["model"]]
    cmd += ["--host", "0.0.0.0", "--port", str(PORT)]
    if api_key:
        cmd += ["--api-key", api_key]
    return cmd


# Benchmarks for `vllm bench serve`, selected by name. All go through the chat
# endpoint, so the server applies the chat template and the reasoning parser.
# DSpark acceptance depends on the prompts and the sampling temperature, so the
# realistic-text ones are the ones to trust for speculative decoding.
#   args         dataset flags; {file} is the downloaded dataset file
#   num_prompts  default number of requests
#   download     (url, file name) of a dataset file the benchmark needs first
def _speed_bench(subset: str) -> list[str]:
    return ["--dataset-name", "speed_bench", "--speed-bench-dataset-subset", subset,
            "--speed-bench-output-len", "1024"]  # fmt: skip


BENCHMARKS: dict[str, dict] = {
    "speed-1k": {
        "about": "SPEED-Bench throughput split, ~1K-token inputs, 1K out. Upstream's benchmark.",
        "args": _speed_bench("throughput_1k"),
        "num_prompts": 64,
    },
    "speed-2k": {
        "about": "SPEED-Bench throughput split, ~2K-token inputs.",
        "args": _speed_bench("throughput_2k"),
        "num_prompts": 64,
    },
    "speed-8k": {
        "about": "SPEED-Bench throughput split, ~8K-token inputs.",
        "args": _speed_bench("throughput_8k"),
        "num_prompts": 64,
    },
    "speed-16k": {
        "about": "SPEED-Bench throughput split, ~16K-token inputs.",
        "args": _speed_bench("throughput_16k"),
        "num_prompts": 32,
    },
    "speed-32k": {
        "about": "SPEED-Bench throughput split, ~32K-token inputs: long-context speed.",
        "args": _speed_bench("throughput_32k"),
        "num_prompts": 32,
    },
    "speed-qualitative": {
        "about": "SPEED-Bench qualitative split: 880 prompts over 11 domains, for "
        "DSpark acceptance by kind of text.",
        "args": _speed_bench("qualitative"),
        "num_prompts": 128,
    },
    "spec-bench": {
        "about": "Spec-Bench: 480 questions (translation, summarization, QA, math, RAG, "
        "MT-Bench), the classic speculative-decoding benchmark.",
        "args": ["--dataset-name", "spec_bench", "--dataset-path", "{file}",
                 "--spec-bench-output-len", "1024"],  # fmt: skip
        "num_prompts": 128,
        "download": (
            "https://raw.githubusercontent.com/hemingkx/Spec-Bench/refs/heads/main/data/spec_bench/question.jsonl",
            "spec_bench_question.jsonl",
        ),
    },
    "sharegpt": {
        "about": "ShareGPT: real user conversations with their own output lengths (673 MB file).",
        "args": ["--dataset-name", "sharegpt", "--dataset-path", "{file}"],
        "num_prompts": 256,
        "download": (
            "https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json",
            "ShareGPT_V3_unfiltered_cleaned_split.json",
        ),
    },
    "random": {
        "about": "Random tokens, 1K in / 1K out: raw decode speed. DSpark accepts almost "
        "nothing here, so this is its worst case, not its typical speed.",
        "args": ["--dataset-name", "random", "--random-input-len", "1024",
                 "--random-output-len", "1024"],  # fmt: skip
        "num_prompts": 64,
    },
    "prefix-cache": {
        "about": "8 shared 4K-token prefixes with different 512-token endings: prefix caching.",
        "args": ["--dataset-name", "prefix_repetition",
                 "--prefix-repetition-prefix-len", "4096",
                 "--prefix-repetition-suffix-len", "512",
                 "--prefix-repetition-num-prefixes", "8",
                 "--prefix-repetition-output-len", "256"],  # fmt: skip
        "num_prompts": 64,
    },
    "images": {
        "about": "One synthetic image (256x256 or 720x1280) plus 512 random tokens per "
        "request: image-encoder throughput.",
        "args": ["--dataset-name", "random-mm", "--random-input-len", "512",
                 "--random-output-len", "256",
                 "--random-mm-base-items-per-request", "1",
                 "--random-mm-limit-mm-per-prompt", '{"image": 1, "video": 0}'],  # fmt: skip
        "num_prompts": 64,
    },
    "vision-arena": {
        "about": "VisionArena-Chat: real user questions about real images.",
        "args": ["--dataset-name", "hf", "--dataset-path", "lmarena-ai/VisionArena-Chat",
                 "--hf-split", "train", "--hf-output-len", "512"],  # fmt: skip
        "num_prompts": 128,
    },
}
DEFAULT_BENCHMARK = "speed-1k"


def build_bench_command(
    recipe: dict,
    base_url: str,
    bench: str = DEFAULT_BENCHMARK,
    max_concurrency: int = 16,
    num_prompts: int | None = None,
    temperature: float | None = None,
    dataset_file: str | None = None,
    result_dir: str | None = None,
) -> list[str]:
    """`vllm bench serve` for one named benchmark, against a running server.

    num_prompts defaults to the benchmark's own count. temperature is sent with
    every request when given; DSpark acceptance changes with it. dataset_file
    is where the benchmark's download, if it has one, was saved.
    """
    if bench not in BENCHMARKS:
        raise ValueError(f"unknown benchmark {bench!r}; choose from: {', '.join(BENCHMARKS)}")
    spec = BENCHMARKS[bench]
    if "download" in spec and not dataset_file:
        raise ValueError(f"benchmark {bench} needs its dataset file: {spec['download'][0]}")
    cmd = [
        "vllm", "bench", "serve",
        "--backend", "openai-chat", "--endpoint", "/v1/chat/completions",
        "--base-url", base_url.rstrip("/"),
        # The repo id is served as an alias, and the benchmark loads its tokenizer by it.
        "--model", recipe["model"],
        *(arg.replace("{file}", dataset_file or "") for arg in spec["args"]),
        "--max-concurrency", str(max_concurrency),
        "--num-prompts", str(num_prompts or spec["num_prompts"]),
    ]  # fmt: skip
    if temperature is not None:
        cmd += ["--temperature", str(temperature)]
    if result_dir:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        cmd += [
            "--save-result", "--result-dir", result_dir,
            "--result-filename", f"{recipe['name']}-{bench}-{stamp}.json",
        ]  # fmt: skip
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
    if recipe["weights_uri"]:
        lines.append(
            f"weights: {recipe['weights_uri']} -> {bucket_weights_dir(recipe)} in the "
            f"Volume, checked against its {MANIFEST} (bucket secret: {recipe['weights_secret']})"
        )
    else:
        lines.append(
            f"weights: Hugging Face {recipe['model']} @ {recipe['revision'] or 'main'}, "
            "checked against Hugging Face's file hashes"
        )
    return "\n".join(lines)


def weight_sources(recipe: dict) -> list[tuple[str, str | None, str]]:
    """(repo, revision, source) for every set of weights; source is hf or bucket."""
    sources = [(recipe["model"], recipe["revision"], "bucket" if recipe["weights_uri"] else "hf")]
    # DSpark ships in the main checkpoint (mtp.safetensors), so its config has
    # no separate model; other methods may name one, always from Hugging Face.
    if recipe["features"]["spec_decoding"] and recipe["spec_decoding_config"].get("model"):
        sources.append((recipe["spec_decoding_config"]["model"], None, "hf"))
    return sources


# ---------------------------------------------------------------------------
# Hash checks. Plain functions on paths, so they can be tested without Modal.
# ---------------------------------------------------------------------------

# expected file hashes: relative path -> (algorithm, hex digest, size or None)
Expected = dict[str, tuple[str, str, "int | None"]]


def hash_file(path: Path, algorithm: str) -> str:
    """sha256 of the content, or git-sha1: the git blob id Hugging Face reports
    for small files stored without LFS."""
    if algorithm == "sha256":
        digest = hashlib.sha256()
    elif algorithm == "git-sha1":
        digest = hashlib.sha1()
        digest.update(b"blob %d\0" % path.stat().st_size)
    else:
        raise ValueError(f"unknown hash algorithm {algorithm!r}")
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def copy_with_sha256(src: Path, dst: Path) -> str:
    """Copy src to dst in one sequential pass and return the sha256 of what was read."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(src, "rb") as fin, open(dst, "wb") as fout:
        while chunk := fin.read(CHUNK):
            digest.update(chunk)
            fout.write(chunk)
    return digest.hexdigest()


def _parallel(fn, items) -> list:
    with ThreadPoolExecutor(HASH_WORKERS) as pool:  # hashlib releases the GIL
        return list(pool.map(fn, items))


def verify_files(root: Path, expected: Expected) -> list[tuple[str, str]]:
    """Check every expected file under root; return (relative path, problem) pairs."""

    def check(item: tuple[str, tuple[str, str, int | None]]) -> tuple[str, str] | None:
        rel, (algorithm, want, size) = item
        path = root / rel
        if not path.is_file():
            return rel, f"missing: {rel}"
        if size is not None and path.stat().st_size != size:
            return rel, f"size mismatch: {rel} ({path.stat().st_size} bytes, expected {size})"
        got = hash_file(path, algorithm)
        if got != want:
            return rel, f"{algorithm} mismatch: {rel} (expected {want[:12]}..., got {got[:12]}...)"
        print(f"  ok  {rel}", flush=True)
        return None

    return [p for p in _parallel(check, sorted(expected.items())) if p]


def format_manifest(hashes: dict[str, str]) -> str:
    """sha256sum format, so `sha256sum -c SHA256SUMS` also works on a local copy."""
    return "".join(f"{digest}  {rel}\n" for rel, digest in sorted(hashes.items()))


def parse_manifest(text: str) -> dict[str, str]:
    hashes = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        match = re.fullmatch(r"([0-9a-f]{64}) [ *](.+)", line)
        if not match or match[2].startswith("/") or ".." in Path(match[2]).parts:
            raise ValueError(f"{MANIFEST} line {number} is malformed: {line!r}")
        hashes[match[2]] = match[1]
    if not hashes:
        raise ValueError(f"{MANIFEST} lists no files")
    return hashes


def upload_with_manifest(src: Path, dst: Path, expected: Expected) -> dict[str, str]:
    """Copy the verified files to an empty bucket prefix and write MANIFEST last.

    The bucket copy is immutable: refuse if the prefix already holds anything.
    MANIFEST is written only after every file is in place, so its presence
    marks a complete copy.
    """
    if (dst / MANIFEST).exists():
        raise RuntimeError(
            f"{MANIFEST} already exists at the bucket path: this revision is already mirrored "
            "and its files are never changed. Run download to fill the Volume from it."
        )
    leftovers = [p for p in dst.rglob("*") if p.is_file()]
    if leftovers:
        raise RuntimeError(
            f"the bucket path already holds {len(leftovers)} file(s) but no {MANIFEST}, so an "
            "earlier mirror stopped partway. Files there are never overwritten: delete the "
            "path in the bucket and run mirror again."
        )

    def upload(rel: str) -> tuple[str, str, str | None]:
        got = copy_with_sha256(src / rel, dst / rel)
        algorithm, want, _ = expected[rel]
        if algorithm == "sha256" and got != want:
            return rel, got, f"changed while uploading: {rel}"
        print(f"  uploaded  {rel}", flush=True)
        return rel, got, None

    results = _parallel(upload, sorted(expected))
    problems = [problem for _, _, problem in results if problem]
    if problems:
        raise RuntimeError("upload failed, no manifest written:\n  " + "\n  ".join(problems))
    hashes = {rel: got for rel, got, _ in results}
    # LF endings on every platform: sha256sum -c cannot read CRLF.
    (dst / MANIFEST).write_text(format_manifest(hashes), encoding="utf-8", newline="\n")
    return hashes


def sync_from_manifest(src: Path, dst: Path) -> tuple[int, list[str]]:
    """Copy every file the bucket's MANIFEST lists into dst, checking each hash.

    Files already in dst with the right hash are kept, so a rerun only copies
    what is missing or damaged. A copy is written under a .partial name and
    renamed only once its hash matches. Returns (bytes in the copy, problems).
    """
    manifest = src / MANIFEST
    if not manifest.is_file():
        raise RuntimeError(
            f"no {MANIFEST} at the bucket path, so it holds no complete copy. "
            "Run mirror first, or upload the files and their manifest yourself."
        )
    hashes = parse_manifest(manifest.read_text(encoding="utf-8"))

    def fetch(item: tuple[str, str]) -> tuple[int, str | None]:
        rel, want = item
        target = dst / rel
        if target.is_file() and hash_file(target, "sha256") == want:
            print(f"  kept  {rel}", flush=True)
            return target.stat().st_size, None
        if not (src / rel).is_file():
            return 0, f"listed in {MANIFEST} but missing from the bucket: {rel}"
        partial = target.with_name(target.name + ".partial")
        got = copy_with_sha256(src / rel, partial)
        if got != want:
            partial.unlink()
            return 0, f"sha256 mismatch: {rel} (expected {want[:12]}..., got {got[:12]}...)"
        os.replace(partial, target)
        print(f"  copied  {rel}", flush=True)
        return target.stat().st_size, None

    results = _parallel(fetch, sorted(hashes.items()))
    return sum(size for size, _ in results), [p for _, p in results if p]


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


def bucket_volume(recipe: dict, read_only: bool) -> dict[str, modal.CloudBucketMount]:
    """Mount the weights_uri prefix at BUCKET_MOUNT, or nothing without weights_uri.

    Only download and mirror mount the bucket; the server reads the Volume, so
    a cold start never touches the bucket.
    """
    if not recipe["weights_uri"]:
        return {}
    scheme, bucket, prefix = parse_weights_uri(recipe["weights_uri"])
    if scheme == "gs":
        keys = ["GOOGLE_ACCESS_KEY_ID", "GOOGLE_ACCESS_KEY_SECRET"]  # GCS HMAC key
        endpoint = recipe["weights_endpoint_url"] or "https://storage.googleapis.com"
    else:
        keys = ["AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"]
        endpoint = recipe["weights_endpoint_url"]
    return {
        BUCKET_MOUNT: modal.CloudBucketMount(
            bucket,
            bucket_endpoint_url=endpoint,
            key_prefix=prefix + "/",
            secret=modal.Secret.from_name(recipe["weights_secret"], required_keys=keys),
            read_only=read_only,
        )
    }


def marker_path(repo: str, revision: str | None, source: str) -> Path:
    return Path(VERIFIED_DIR) / repo / f"{revision or 'main'}.{source}.json"


def write_marker(repo: str, revision: str | None, source: str, path: Path, files: int, size: int):
    marker = marker_path(repo, revision, source)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(
        json.dumps(
            {
                "repo": repo,
                "revision": revision,
                "source": RECIPE["weights_uri"] if source == "bucket" else "huggingface",
                "path": str(path),
                "files": files,
                "bytes": size,
                "verified_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
            indent=2,
        )
    )


def hf_expected_hashes(repo: str, revision: str | None) -> Expected:
    """Hugging Face's own hash for every file of a revision: sha256 for LFS
    files (the weights), the git blob id for small files."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(repo, revision=revision, files_metadata=True)
    expected: Expected = {}
    for sibling in info.siblings:
        if sibling.lfs:
            expected[sibling.rfilename] = ("sha256", sibling.lfs.sha256, sibling.lfs.size)
        elif sibling.blob_id:
            expected[sibling.rfilename] = ("git-sha1", sibling.blob_id, sibling.size)
    return expected


def fetch_from_hf(repo: str, revision: str | None, local_dir: str | None = None) -> tuple[Path, Expected]:
    """Download a revision (into the HF cache, or local_dir) and hash-check every file.

    A file that fails its check is deleted, so the next run downloads it again.
    """
    from huggingface_hub import snapshot_download

    print(f"Downloading {repo} @ {revision or 'main'} ...", flush=True)
    path = Path(snapshot_download(repo, revision=revision, local_dir=local_dir))
    expected = hf_expected_hashes(repo, revision)
    print(f"Checking {len(expected)} files against Hugging Face's hashes ...", flush=True)
    problems = verify_files(path, expected)
    if problems:
        for rel, _ in problems:
            bad = path / rel
            if bad.exists():
                # In the HF cache the file is a link to a blob; delete both.
                target = bad.resolve()
                bad.unlink()
                target.unlink(missing_ok=True)
        hf_cache.commit()
        raise RuntimeError(
            f"{len(problems)} file(s) failed the hash check and were deleted; run the same "
            "command again to download them again:\n  " + "\n  ".join(p for _, p in problems)
        )
    size = sum(expected[rel][2] or (path / rel).stat().st_size for rel in expected)
    print(f"  {path}: {len(expected)} files, {size / 1e9:.1f} GB, all hashes match", flush=True)
    return path, expected


@app.function(
    image=image,
    volumes={HF_CACHE_DIR: hf_cache, **bucket_volume(RECIPE, read_only=True)},
    secrets=hf_secrets,
    cpu=8.0,
    timeout=12 * 60 * 60,
)
def download():
    """Fill the Volume with the recipe's weights (about 394 GB) and hash-check them.

    With weights_uri: copy from the bucket, checking every file against the
    bucket's SHA256SUMS. Without: download from Hugging Face, checking every
    file against Hugging Face's hashes. Runs on CPU; safe to rerun, since only
    missing or damaged files are fetched again.
    """
    for repo, revision, source in weight_sources(RECIPE):
        if source == "bucket":
            dst = Path(bucket_weights_dir(RECIPE))
            print(f"Copying {RECIPE['weights_uri']} -> {dst}, checking {MANIFEST} ...", flush=True)
            size, problems = sync_from_manifest(Path(BUCKET_MOUNT), dst)
            if problems:
                hf_cache.commit()  # keep the files that did pass
                raise RuntimeError(
                    f"{len(problems)} file(s) failed; the rest are kept:\n  " + "\n  ".join(problems)
                )
            files = len(parse_manifest((Path(BUCKET_MOUNT) / MANIFEST).read_text(encoding="utf-8")))
            print(f"  {dst}: {files} files, {size / 1e9:.1f} GB, all hashes match", flush=True)
            write_marker(repo, revision, source, dst, files, size)
        else:
            path, expected = fetch_from_hf(repo, revision)
            size = sum(e[2] or 0 for e in expected.values())
            write_marker(repo, revision, source, path, len(expected), size)
    hf_cache.commit()
    print("Weights verified and committed to the huggingface-cache Volume.")


@app.function(
    image=image,
    volumes={HF_CACHE_DIR: hf_cache, **bucket_volume(RECIPE, read_only=False)},
    secrets=hf_secrets,
    cpu=8.0,
    timeout=24 * 60 * 60,
)
def mirror():
    """Copy the pinned revision from Hugging Face to weights_uri, with SHA256SUMS.

    Downloads into the Volume directory the server uses, checks every file
    against Hugging Face's hashes, uploads them to the empty bucket path and
    writes SHA256SUMS last. The Volume is left verified too, so download is
    only needed later, to rebuild the Volume from the bucket.
    """
    if not RECIPE["weights_uri"]:
        raise SystemExit("mirror needs weights_uri in the recipe; see recipes/_schema.md")
    repo, revision = RECIPE["model"], RECIPE["revision"]
    local = Path(bucket_weights_dir(RECIPE))
    _, expected = fetch_from_hf(repo, revision, local_dir=str(local))
    print(f"Uploading {len(expected)} files to {RECIPE['weights_uri']} ...", flush=True)
    hashes = upload_with_manifest(local, Path(BUCKET_MOUNT), expected)
    size = sum((local / rel).stat().st_size for rel in hashes)
    write_marker(repo, revision, "bucket", local, len(hashes), size)
    hf_cache.commit()
    print(f"Mirrored {len(hashes)} files ({size / 1e9:.1f} GB) and {MANIFEST} to {RECIPE['weights_uri']}.")


def _require_cached_weights() -> None:
    """Start only from weights that passed their hash check in download or mirror."""
    for repo, revision, source in weight_sources(RECIPE):
        if not marker_path(repo, revision, source).is_file():
            where = RECIPE["weights_uri"] if source == "bucket" else "Hugging Face"
            raise RuntimeError(
                f"{repo} @ {revision or 'main'} from {where} is not in the huggingface-cache "
                "Volume, or has not passed its hash check. "
                f"Run: RECIPE={RECIPE['name']} modal run serve.py::download"
            )


def _wait_until_healthy(url: str, timeout: int) -> None:
    """Wait for a deployed server's /health, which starts it if it is cold."""
    started = time.monotonic()
    last = "no response"
    while time.monotonic() - started < timeout:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/health", timeout=150) as resp:
                if resp.status == 200:
                    print(f"Server healthy after {time.monotonic() - started:.0f}s", flush=True)
                    return
                last = f"HTTP {resp.status}"
        except Exception as exc:
            last = type(exc).__name__
        time.sleep(10)
    raise RuntimeError(f"{url} not healthy within {timeout}s (last: {last})")


@app.function(
    image=image,
    volumes={HF_CACHE_DIR: hf_cache, VLLM_CACHE_DIR: vllm_cache},
    secrets=hf_secrets + api_key_secrets,
    timeout=4 * 60 * 60,
)
def benchmark(
    url: str,
    bench: str = DEFAULT_BENCHMARK,
    max_concurrency: int = 16,
    num_prompts: int = 0,
    temperature: float = -1.0,
):
    """Run one named benchmark from a CPU container against a deployed URL.

    bench is a key of BENCHMARKS (`RECIPE=<name> python serve.py` lists them).
    num_prompts 0 means the benchmark's own default; a negative temperature
    means the server's default sampling. The container is cheap, but the
    requests start the server's GPUs, which are billed. It waits for a cold
    start first, then saves the result JSON to the vllm-cache Volume under bench/.
    """
    if bench not in BENCHMARKS:
        raise SystemExit(f"unknown benchmark {bench!r}; choose from: {', '.join(BENCHMARKS)}")
    dataset_file = None
    if "download" in BENCHMARKS[bench]:
        source, name = BENCHMARKS[bench]["download"]
        dataset_file = f"/tmp/{name}"
        print(f"[benchmark] downloading {source}", flush=True)
        urllib.request.urlretrieve(source, dataset_file)
    _wait_until_healthy(url, RECIPE["startup_timeout"])
    env = dict(os.environ)
    if os.environ.get("VLLM_API_KEY"):
        # vllm bench sends $OPENAI_API_KEY as the bearer token.
        env["OPENAI_API_KEY"] = os.environ["VLLM_API_KEY"]
    cmd = build_bench_command(
        RECIPE,
        url,
        bench,
        max_concurrency,
        num_prompts or None,
        temperature if temperature >= 0 else None,
        dataset_file,
        result_dir=f"{VLLM_CACHE_DIR}/bench",
    )
    print(f"[benchmark] {bench}: {BENCHMARKS[bench]['about']}", flush=True)
    print(f"[benchmark] {printable_command(cmd)}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    vllm_cache.commit()
    print("[benchmark] result saved to the vllm-cache Volume under bench/", flush=True)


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
    # BENCH=<name> prints another benchmark's command; BENCH=list describes them all.
    chosen = os.environ.get("BENCH", DEFAULT_BENCHMARK)
    if chosen == "list":
        for name, spec in BENCHMARKS.items():
            print(f"benchmark {name}: {spec['about']}")
    elif chosen not in BENCHMARKS:
        raise SystemExit(f"unknown BENCH {chosen!r}; choose from: {', '.join(BENCHMARKS)}")
    else:
        data = "<data>/" + BENCHMARKS[chosen]["download"][1] if "download" in BENCHMARKS[chosen] else None
        bench_cmd = build_bench_command(RECIPE, "<url>", chosen, dataset_file=data)
        print(f"benchmark ({chosen}): " + printable_command(bench_cmd))
        print(f"other benchmarks: {', '.join(n for n in BENCHMARKS if n != chosen)}")
