"""Check the Kubernetes manifests against the recipes. Runs locally; no cluster needed.

    python k8s/check_manifests.py

For every 06-<recipe>.yaml it checks that the command the ServingRuntime runs
is the command `RECIPE=<recipe> python serve.py` prints (apart from where the
weights come from), and that the manifests agree with each other: runtime and
model format names, the claim name, the pinned revision, GPU count against the
tensor-parallel size, and the instance type against the recipe's GPU type.
Exits non-zero on any mismatch.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

import yaml

K8S = Path(__file__).parent
ROOT = K8S.parent
INSTANCE_GPU = {"p5en.48xlarge": "H200", "p5e.48xlarge": "H200", "p6-b200.48xlarge": "B200"}


def load(name: str) -> list[dict]:
    return [d for d in yaml.safe_load_all((K8S / name).read_text(encoding="utf-8")) if d]


def one(name: str, kind: str) -> dict:
    found = [d for d in load(name) if d["kind"] == kind]
    assert len(found) == 1, f"{name}: expected one {kind}, found {len(found)}"
    return found[0]


def runtime_command(script: str, env: dict[str, str], name: str) -> list[str]:
    """The `vllm serve` command the runtime's shell script builds with `set --`."""
    start = script.index("set -- ") + len("set -- ")
    end = script.index("\necho ", start)
    text = script[start:end].replace("\\\n", " ").replace("{{.Name}}", name)
    for key, value in env.items():
        text = text.replace(f'"${key}"', value)
    assert "$" not in text, f"unresolved variable in runtime command: {text}"
    return shlex.split(text)


def recipe_command(recipe: str) -> list[str]:
    out = subprocess.run(
        [sys.executable, "serve.py"],
        cwd=ROOT,
        env={**os.environ, "RECIPE": recipe},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    cmd = shlex.split(out.splitlines()[0])
    # Kubernetes loads the mounted folder, so it has no repo id or --revision.
    cmd[2] = "/mnt/models"
    at = cmd.index("--revision")
    del cmd[at : at + 2]
    return cmd


def main() -> int:
    problems: list[str] = []

    def expect(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    runtime = one("05-servingruntime.yaml", "ServingRuntime")
    container = runtime["spec"]["containers"][0]
    script = container["args"][0]
    defaults = {e["name"]: e.get("value", "") for e in container["env"]}
    formats = {f["name"] for f in runtime["spec"]["supportedModelFormats"]}
    claim = one("03-weights-pvc.yaml", "PersistentVolumeClaim")
    storage_class = one("02-fsx-storageclass.yaml", "StorageClass")
    expect(
        claim["spec"]["storageClassName"] == storage_class["metadata"]["name"],
        "03-weights-pvc.yaml: storageClassName does not match 02-fsx-storageclass.yaml",
    )
    expect(container["name"] == "kserve-container", "runtime container must be kserve-container")

    # The shell scripts embedded in the manifests must at least parse.
    jobs = {n: one(n, "Job") for n in ("04-load-weights-from-s3.yaml", "04-load-weights-from-hf.yaml")}
    scripts = {"05-servingruntime.yaml": script.replace("{{.Name}}", "x")}
    for name, job in jobs.items():
        pod = job["spec"]["template"]["spec"]
        scripts[name] = pod["containers"][0]["args"][0]
        expect(
            pod["volumes"][0]["persistentVolumeClaim"]["claimName"] == claim["metadata"]["name"],
            f"{name}: claimName does not match 03-weights-pvc.yaml",
        )
    for name, text in scripts.items():
        result = subprocess.run(["sh", "-n"], input=text, capture_output=True, text=True)
        expect(result.returncode == 0, f"{name}: shell syntax error: {result.stderr.strip()}")

    services = sorted(K8S.glob("06-*.yaml"))
    expect(bool(services), "no 06-*.yaml InferenceService manifests found")
    for path in services:
        isvc = one(path.name, "InferenceService")
        name = isvc["metadata"]["name"]
        expect(path.name == f"06-{name}.yaml", f"{path.name}: metadata.name is {name}")
        recipe = yaml.safe_load((ROOT / "recipes" / f"{name}.yaml").read_text(encoding="utf-8"))
        predictor = isvc["spec"]["predictor"]
        model = predictor["model"]
        env = {**defaults, **{e["name"]: e["value"] for e in model.get("env", [])}}

        expect(model["runtime"] == runtime["metadata"]["name"], f"{name}: unknown runtime")
        expect(model["modelFormat"]["name"] in formats, f"{name}: model format not in the runtime")
        expect(
            isvc["metadata"]["namespace"] == runtime["metadata"]["namespace"] == claim["metadata"]["namespace"],
            f"{name}: InferenceService, runtime and claim must share a namespace",
        )
        uri = f"pvc://{claim['metadata']['name']}/{recipe['model']}/{recipe['revision']}"
        expect(model["storageUri"] == uri, f"{name}: storageUri should be {uri}")
        for job_name, job in jobs.items():
            job_env = {e["name"]: e.get("value") for e in job["spec"]["template"]["spec"]["containers"][0]["env"]}
            expect(
                (job_env["MODEL"], job_env["REVISION"]) == (recipe["model"], recipe["revision"]),
                f"{job_name}: MODEL/REVISION differ from recipe {name}",
            )

        gpus = model["resources"]["limits"]["nvidia.com/gpu"]
        expect(gpus == model["resources"]["requests"]["nvidia.com/gpu"], f"{name}: GPU request != limit")
        expect(gpus == env["TENSOR_PARALLEL_SIZE"], f"{name}: TENSOR_PARALLEL_SIZE != GPU count")
        expect(int(gpus) == recipe["gpu_count"], f"{name}: GPU count differs from the recipe")
        instance = predictor["nodeSelector"]["node.kubernetes.io/instance-type"]
        expect(INSTANCE_GPU.get(instance) == recipe["gpu"], f"{name}: {instance} is not {recipe['gpu']}")

        got, want = runtime_command(script, env, name), recipe_command(name)
        if got == want:
            print(f"MATCH   {name}: {len(got)} arguments, {gpus} x {recipe['gpu']} on {instance}")
        else:
            problems.append(f"{name}: command differs from the recipe\n  k8s:    {got}\n  recipe: {want}")

    for problem in problems:
        print(f"PROBLEM {problem}")
    print("all manifests consistent" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
