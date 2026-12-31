"""Live check of the Modal sandbox backend against your Modal account (CPU only).

Run from the repo root in an environment that can import coda (``pip install -e
".[ci]" modal``) and has Modal credentials (``modal setup``)::

    python examples/modal/sandbox_smoke.py [--image python:3.12-slim]

It creates two small sandboxes, exercises every path the agents rely on (output,
exit codes, workdir, both timeouts, cancellation, delete, the run-label sweep) and
deletes everything it made. Expect about a minute and well under a cent of CPU time.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from coda.agentflow.sandbox import create_sandbox_client  # noqa: E402
from coda.agentflow.sandbox.base import RUN_LABEL_KEY, ExecutionCancelled  # noqa: E402
import coda.custom.modal_sandbox  # noqa: E402,F401  registers "modal"


def check(name: str, condition: bool, detail: object = "") -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f": {detail}" if not condition else ""))
    return condition


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default="python:3.12-slim")
    parser.add_argument("--app-name", default="loongsage-sandboxes-smoke")
    args = parser.parse_args()

    run_id = f"smoke-{uuid.uuid4().hex[:8]}"
    client = create_sandbox_client({
        "type": "modal",
        "app_name": args.app_name,
        "working_dir": "/tmp",
        "command_exec_timeout_seconds": 4,
        "cpu": 0.5,
        "memory_mb": 512,
        "sandbox_lifetime_seconds": 600,
        "post_create_commands": ["mkdir -p /work && echo ready > /work/marker"],
        "run_id": run_id,
    })
    results: list[bool] = []
    started = time.monotonic()
    sandbox_id = client.create(image=args.image)
    print(f"created {sandbox_id} in {time.monotonic() - started:.1f}s (run tag {RUN_LABEL_KEY}={run_id})")
    try:
        r = client.execute(sandbox_id, "echo out; echo err >&2; python -V")
        results.append(check("stdout/stderr", r["success"] and "out" in r["stdout"] and "err" in r["stderr"], r))

        r = client.execute(sandbox_id, "exit 7")
        results.append(check("exit code", r["exit_code"] == 7 and not r["success"], r))

        r = client.execute(sandbox_id, "pwd; cat marker", workdir="/work")
        results.append(check("workdir + post_create_commands", r["stdout"].split() == ["/work", "ready"], r))

        r = client.execute(sandbox_id, "printf 'it'\"'\"'s $HOME | quoted'")
        results.append(check("quoting", r["stdout"] == "it's $HOME | quoted", r))

        t0 = time.monotonic()
        r = client.execute(sandbox_id, "echo partial; sleep 30")
        took = time.monotonic() - t0
        results.append(check(
            "in-sandbox timeout (4s)",
            r["timed_out"] and r["exit_code"] == 124 and "partial" in r["stdout"] and took < 15,
            (r, f"{took:.1f}s"),
        ))

        cancel = threading.Event()
        threading.Timer(2.0, cancel.set).start()
        t0 = time.monotonic()
        try:
            client.execute(sandbox_id, "sleep 3; echo still-here > /tmp/after-cancel", cancel_event=cancel)
            results.append(check("cancel raises ExecutionCancelled", False, "returned normally"))
        except ExecutionCancelled:
            took = time.monotonic() - t0
            results.append(check("cancel raises ExecutionCancelled", took < 4.5, f"{took:.1f}s"))
        time.sleep(2)
        r = client.execute(sandbox_id, "test -e /tmp/after-cancel && echo leaked || echo killed")
        results.append(check("cancel killed the command", r["stdout"].strip() == "killed", r))

        second = client.create(image=args.image)
        client.delete_all()
        r = client.execute(second, "true")
        results.append(check("delete_all terminated the run's sandboxes", not r["success"], r))
    finally:
        client.delete(sandbox_id)
        client.delete(sandbox_id)  # idempotent
    r = client.execute(sandbox_id, "true")
    results.append(check("delete terminated the sandbox", not r["success"], r))

    print(f"{sum(results)}/{len(results)} checks passed in {time.monotonic() - started:.1f}s")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
