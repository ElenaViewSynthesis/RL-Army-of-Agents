"""Run LoongSage on Modal: one container with up to 8 GPUs, Ray started inside it.

The trainer calls ``ray.init()`` itself, so a single Modal container is a complete
one-node cluster; there is no ``ray start`` and no cross-container networking. Your
local ``coda/`` and ``conf/`` are mounted over the published image's copy, so local
edits (custom agents, rewards, the Modal sandbox) run without rebuilding the image.

Everything persistent lives on the ``loongsage-data`` volume, mounted at ``/vol``::

    /vol/models/<name>       Hugging Face models        (download)
    /vol/datasets/<name>     Hugging Face datasets      (download)
    /vol/runs/<run-name>/    trainer cwd: checkpoints/, log/, trainer.log

Usage (from the repo root)::

    # 1. Fetch the model and dataset of a preset onto the volume (CPU only).
    modal run examples/modal/loongsage_modal.py::download --preset countdown

    # 2. Train. --detach keeps the run going after your terminal disconnects.
    modal run --detach examples/modal/loongsage_modal.py::main --preset countdown

    # Any config, GPU count and Hydra overrides:
    modal run --detach examples/modal/loongsage_modal.py::main \\
        --config qwen3_4b/dapo_h800_1node --gpus 8 \\
        --overrides "hf_model_path=/vol/models/Qwen3-4B data_source.dataset.prompt_data_path=/vol/datasets/DAPO-Math-17k-unique"

Environment knobs (read on your machine when the app is built):
    LOONGSAGE_IMAGE          base image (default loongsage/loongsage:latest)
    LOONGSAGE_MODAL_SECRETS  comma-separated Modal secret names to attach,
                             e.g. "huggingface,wandb" (HF_TOKEN, WANDB_API_KEY)
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2]
REMOTE_REPO = "/root/LoongSage"
VOL_PATH = "/vol"
MAX_GPUS_PER_CONTAINER = 8
COMMIT_INTERVAL_SECONDS = 15 * 60

BASE_IMAGE = os.environ.get("LOONGSAGE_IMAGE", "loongsage/loongsage:latest")
SECRETS = [
    modal.Secret.from_name(name.strip())
    for name in os.environ.get("LOONGSAGE_MODAL_SECRETS", "").split(",")
    if name.strip()
]

# Each preset: the config to run, its GPU count, what `download` fetches and the
# Hydra overrides that point the config at the volume.
PRESETS: dict[str, dict] = {
    # Smoke test: Qwen3-0.6B on Countdown, one GPU, colocated rollout + training.
    "countdown": {
        "config": "qwen3_0_6b/countdown_1gpu",
        "gpus": 1,
        "model": "Qwen/Qwen3-0.6B",
        "dataset": "Jiayi-Pan/Countdown-Tasks-3to4",
        "overrides": [
            f"hf_model_path={VOL_PATH}/models/Qwen3-0.6B",
            f"data_source.dataset.prompt_data_path={VOL_PATH}/datasets/Countdown-Tasks-3to4",
            "total_steps=20",
        ],
    },
    # mini-swe-agent on R2E-Gym, tool calls running in Modal Sandboxes.
    "mini-swe": {
        "config": "modal/mini_swe_qwen3_4b_2gpu",
        "gpus": 2,
        "model": "Qwen/Qwen3-4B-Instruct-2507",
        "dataset": "R2E-Gym/R2E-Gym-Subset",
        "overrides": [
            f"hf_model_path={VOL_PATH}/models/Qwen3-4B-Instruct-2507",
            f"data_source.dataset.prompt_data_path={VOL_PATH}/datasets/R2E-Gym-Subset",
        ],
    },
}

app = modal.App("loongsage")
volume = modal.Volume.from_name("loongsage-data", create_if_missing=True)

train_image = (
    modal.Image.from_registry(BASE_IMAGE)
    # The sandbox backend talks to Modal from inside the trainer's Ray actors.
    .pip_install(f"modal=={modal.__version__}")
    .env({
        "PYTHONPATH": REMOTE_REPO,
        "PYTHONUNBUFFERED": "1",
        "HYDRA_FULL_ERROR": "1",
        "RAY_DEDUP_LOGS": "0",
        "HF_HOME": f"{VOL_PATH}/hf-cache",
    })
    .add_local_dir(REPO / "coda", f"{REMOTE_REPO}/coda", ignore=["**/__pycache__/**"])
    .add_local_dir(REPO / "conf", f"{REMOTE_REPO}/conf")
)

download_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_xet]>=0.34")


@app.function(image=download_image, volumes={VOL_PATH: volume}, secrets=SECRETS, cpu=4, timeout=4 * 3600)
def fetch(model: str = "", dataset: str = "") -> None:
    """Download a model and/or dataset from Hugging Face onto the volume."""
    from huggingface_hub import snapshot_download

    if model:
        target = f"{VOL_PATH}/models/{model.split('/')[-1]}"
        print(f"model {model} -> {target}")
        snapshot_download(model, local_dir=target)
    if dataset:
        target = f"{VOL_PATH}/datasets/{dataset.split('/')[-1]}"
        print(f"dataset {dataset} -> {target}")
        snapshot_download(dataset, repo_type="dataset", local_dir=target)
    volume.commit()


@app.local_entrypoint()
def download(preset: str = "", model: str = "", dataset: str = "") -> None:
    """`modal run ...::download --preset countdown`, or name --model/--dataset."""
    if preset:
        spec = _preset(preset)
        model, dataset = model or spec["model"], dataset or spec["dataset"]
    if not (model or dataset):
        raise SystemExit("give --preset, or --model and/or --dataset")
    fetch.remote(model=model, dataset=dataset)


@app.function(
    image=train_image,
    gpu=f"H100:{MAX_GPUS_PER_CONTAINER}",  # replaced per run by with_options()
    volumes={VOL_PATH: volume},
    secrets=SECRETS,
    timeout=24 * 3600,
)
def train(config: str, overrides: list[str], run_name: str) -> None:
    """Run `python -m coda.controller.trainer` in /vol/runs/<run_name>."""
    import importlib

    # The mounted checkout must shadow the image's editable install. `coda` itself is
    # a namespace package (no __file__), so check regular subpackages: the framework,
    # and the Modal sandbox, which only exists in the mounted copy.
    for module_name in ("coda.agentflow", "coda.custom.modal_sandbox"):
        module_file = importlib.import_module(module_name).__file__ or ""
        if not module_file.startswith(REMOTE_REPO):
            raise RuntimeError(f"{module_name} imported from {module_file}, not the mounted {REMOTE_REPO}")

    run_dir = Path(VOL_PATH) / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["nvidia-smi", "-L"], check=False)
    subprocess.run(["df", "-h", "/dev/shm"], check=False)

    cmd = [sys.executable, "-m", "coda.controller.trainer", "--config-name", config, *overrides]
    print("+", shlex.join(cmd), f"(cwd {run_dir})", flush=True)

    # Checkpoints must survive a preempted container, so commit while training too.
    stop = threading.Event()

    def commit_periodically() -> None:
        while not stop.wait(COMMIT_INTERVAL_SECONDS):
            try:
                volume.commit()
            except Exception as exc:  # a failed commit is retried on the next tick
                print(f"[launcher] volume commit failed: {exc}", flush=True)

    threading.Thread(target=commit_periodically, daemon=True).start()
    with open(run_dir / "trainer.log", "a", encoding="utf-8") as log:
        proc = subprocess.Popen(
            cmd, cwd=run_dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
        returncode = proc.wait()
    stop.set()
    volume.commit()
    if returncode != 0:
        raise RuntimeError(f"trainer exited with {returncode}; see /vol/runs/{run_name}/trainer.log")


@app.local_entrypoint()
def main(
    preset: str = "",
    config: str = "",
    gpus: int = 0,
    gpu_type: str = "H100",
    overrides: str = "",
    run_name: str = "",
    cpu_per_gpu: float = 8.0,
    memory_gb_per_gpu: int = 64,
) -> None:
    """Launch one training run. --overrides is a space-separated Hydra override list."""
    spec = _preset(preset) if preset else {"config": "", "gpus": 1, "overrides": []}
    config = config or spec["config"]
    if not config:
        raise SystemExit("give --preset or --config (a name under conf/, e.g. qwen3_0_6b/countdown_1gpu)")
    if not (REPO / "conf" / f"{config}.yaml").is_file():
        raise SystemExit(f"conf/{config}.yaml does not exist")
    gpus = gpus or spec["gpus"]
    if not 1 <= gpus <= MAX_GPUS_PER_CONTAINER:
        raise SystemExit(f"--gpus must be 1..{MAX_GPUS_PER_CONTAINER}: Modal caps a container at 8 GPUs")
    all_overrides = [*spec["overrides"], *shlex.split(overrides)]
    run_name = run_name or f"{config.replace('/', '-')}-{time.strftime('%Y%m%d-%H%M%S')}"

    print(f"run {run_name}: conf/{config}.yaml on {gpu_type}:{gpus}")
    for item in all_overrides:
        print(f"  {item}")
    train.with_options(
        gpu=f"{gpu_type}:{gpus}",
        cpu=cpu_per_gpu * gpus,
        memory=memory_gb_per_gpu * 1024 * gpus,
    ).remote(config=config, overrides=all_overrides, run_name=run_name)
    print(f"done; outputs in the loongsage-data volume under runs/{run_name}")


def _preset(name: str) -> dict:
    if name not in PRESETS:
        raise SystemExit(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    return PRESETS[name]
