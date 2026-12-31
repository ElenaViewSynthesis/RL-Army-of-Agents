"""Unit tests for the Modal Sandboxes backend, against an in-memory fake of `modal`."""

from __future__ import annotations

import threading
import types
from typing import Any, Callable

import pytest

from coda.agentflow.sandbox import create_sandbox_client
from coda.agentflow.sandbox.base import RUN_ID, RUN_LABEL_KEY, ExecutionCancelled, SandboxError
from coda.custom import modal_sandbox
from coda.custom.modal_sandbox import ModalSandboxClient

# ----------------------------------------------------------------------
# Fake modal
# ----------------------------------------------------------------------


class NotFoundError(Exception):
    pass


class ResourceExhaustedError(Exception):
    pass


class FakeConnectionError(Exception):
    pass


class ExecTimeoutError(Exception):
    pass


class _Stream:
    def __init__(self, data: bytes, gate: threading.Event | None = None) -> None:
        self._data = data
        self._gate = gate

    def read(self) -> bytes:
        if self._gate is not None:
            assert self._gate.wait(5), "fake process was never released"
        return self._data


class FakeProcess:
    def __init__(self, stdout: bytes = b"", stderr: bytes = b"", returncode: int = 0,
                 gate: threading.Event | None = None) -> None:
        self.stdout = _Stream(stdout, gate)
        self.stderr = _Stream(stderr, gate)
        self._returncode = returncode
        self._gate = gate
        self.returncode: int | None = None

    def wait(self) -> int:
        if self._gate is not None:
            assert self._gate.wait(5)
        self.returncode = self._returncode
        return self._returncode


ExecHandler = Callable[[tuple[str, ...], dict[str, Any]], FakeProcess]


class FakeSandbox:
    def __init__(self, object_id: str, handler: ExecHandler, tags: dict[str, str]) -> None:
        self.object_id = object_id
        self.handler = handler
        self.tags = tags
        self.execs: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        self.terminated = 0

    def exec(self, *args: str, **kwargs: Any) -> FakeProcess:
        self.execs.append((args, kwargs))
        return self.handler(args, kwargs)

    def terminate(self, **kwargs: Any) -> None:
        self.terminated += 1


def _ok_handler(args, kwargs) -> FakeProcess:
    return FakeProcess(stdout=b"ok\n")


class FakeModal:
    """Just enough of the `modal` module surface the client uses."""

    def __init__(self) -> None:
        self.exception = types.SimpleNamespace(
            NotFoundError=NotFoundError,
            ResourceExhaustedError=ResourceExhaustedError,
            ConnectionError=FakeConnectionError,
            ExecTimeoutError=ExecTimeoutError,
            TimeoutError=ExecTimeoutError,
        )
        self.sandboxes: dict[str, FakeSandbox] = {}
        self.create_calls: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        self.create_errors: list[Exception] = []
        self.handler: ExecHandler = _ok_handler
        self.lookups: list[tuple[str, dict[str, Any]]] = []
        fake = self

        class Sandbox:
            @staticmethod
            def create(*args: str, **kwargs: Any) -> FakeSandbox:
                fake.create_calls.append((args, kwargs))
                if fake.create_errors:
                    raise fake.create_errors.pop(0)
                sandbox = FakeSandbox(f"sb-{len(fake.sandboxes)}", fake.handler, kwargs.get("tags") or {})
                fake.sandboxes[sandbox.object_id] = sandbox
                return sandbox

            @staticmethod
            def from_id(sandbox_id: str) -> FakeSandbox:
                if sandbox_id not in fake.sandboxes:
                    raise NotFoundError(sandbox_id)
                return fake.sandboxes[sandbox_id]

            @staticmethod
            def list(*, app_id: str, tags: dict[str, str]):
                assert app_id == "ap-1"
                return [
                    s for s in fake.sandboxes.values()
                    if all(s.tags.get(k) == v for k, v in tags.items())
                ]

        class App:
            @staticmethod
            def lookup(name: str, **kwargs: Any):
                fake.lookups.append((name, kwargs))
                return types.SimpleNamespace(app_id="ap-1", name=name)

        class Image:
            @staticmethod
            def from_registry(name: str, secret=None):
                return types.SimpleNamespace(tag=name, secret=secret)

        class Secret:
            @staticmethod
            def from_name(name: str, **kwargs: Any):
                return types.SimpleNamespace(secret_name=name)

        self.Sandbox = Sandbox
        self.App = App
        self.Image = Image
        self.Secret = Secret


@pytest.fixture
def fake_modal(monkeypatch) -> FakeModal:
    fake = FakeModal()
    monkeypatch.setattr(modal_sandbox, "_import_modal", lambda: fake)
    monkeypatch.setattr(modal_sandbox.time, "sleep", lambda _s: None)
    return fake


def _script(sandbox: FakeSandbox, index: int = -1) -> str:
    args, _ = sandbox.execs[index]
    assert args[:2] == ("bash", "-c")
    return args[2]


# ----------------------------------------------------------------------
# create
# ----------------------------------------------------------------------


def test_create_tags_and_sizes_the_sandbox(fake_modal):
    client = ModalSandboxClient(
        app_name="my-app", cpu=4, memory_mb=8192, sandbox_lifetime_seconds=900,
        secrets=["hf"], env={"A": 1}, run_id="run42",
    )
    sandbox_id = client.create(image="python:3.12-slim")

    assert sandbox_id == "sb-0"
    args, kwargs = fake_modal.create_calls[0]
    assert args == ("sleep", "infinity")
    assert kwargs["tags"] == {RUN_LABEL_KEY: "run42"}
    assert kwargs["image"].tag == "python:3.12-slim"
    assert kwargs["timeout"] == 900
    assert kwargs["cpu"] == 4.0 and kwargs["memory"] == 8192
    assert kwargs["env"] == {"A": "1"}
    assert [s.secret_name for s in kwargs["secrets"]] == ["hf"]
    assert fake_modal.lookups == [("my-app", {"create_if_missing": True, "environment_name": None})]
    # The readiness probe ran before create() returned.
    assert fake_modal.sandboxes["sb-0"].execs[0][0] == ("true",)


def test_create_reuses_the_app_and_image_handles(fake_modal):
    client = ModalSandboxClient()
    client.create(image="img:1")
    client.create(image="img:1")
    assert len(fake_modal.lookups) == 1
    first, second = (call[1]["image"] for call in fake_modal.create_calls)
    assert first is second


def test_create_requires_an_image(fake_modal):
    with pytest.raises(ValueError):
        ModalSandboxClient().create()


def test_create_falls_back_to_the_configured_image(fake_modal):
    ModalSandboxClient(image="img:default").create()
    assert fake_modal.create_calls[0][1]["image"].tag == "img:default"


def test_create_retries_transient_errors(fake_modal):
    fake_modal.create_errors = [ResourceExhaustedError("rate"), FakeConnectionError("reset")]
    assert ModalSandboxClient().create(image="img:1") == "sb-0"
    assert len(fake_modal.create_calls) == 3


def test_create_gives_up_after_the_retry_budget(fake_modal):
    fake_modal.create_errors = [ResourceExhaustedError("rate")] * 3
    with pytest.raises(SandboxError):
        ModalSandboxClient().create(image="img:1")
    assert fake_modal.sandboxes == {}


def test_create_does_not_retry_other_errors(fake_modal):
    fake_modal.create_errors = [ValueError("bad image")]
    with pytest.raises(SandboxError, match="bad image"):
        ModalSandboxClient().create(image="img:1")
    assert len(fake_modal.create_calls) == 1


def test_failed_readiness_probe_terminates_the_sandbox(fake_modal):
    fake_modal.handler = lambda args, kwargs: FakeProcess(returncode=1)
    with pytest.raises(SandboxError, match="readiness"):
        ModalSandboxClient().create(image="img:1")
    assert fake_modal.sandboxes["sb-0"].terminated == 1


def test_post_create_commands_run_after_the_probe(fake_modal):
    client = ModalSandboxClient(post_create_commands=["ln -sf /testbed/.venv /root/.venv"])
    client.create(image="img:1")
    sandbox = fake_modal.sandboxes["sb-0"]
    assert sandbox.execs[1][0] == ("bash", "-c", "ln -sf /testbed/.venv /root/.venv")


def test_closed_client_refuses_to_create(fake_modal):
    client = ModalSandboxClient()
    client.close()
    with pytest.raises(RuntimeError):
        client.create(image="img:1")
    assert fake_modal.create_calls == []


# ----------------------------------------------------------------------
# execute
# ----------------------------------------------------------------------


def _created(fake_modal, **kwargs) -> tuple[ModalSandboxClient, FakeSandbox]:
    client = ModalSandboxClient(**kwargs)
    sandbox_id = client.create(image="img:1")
    return client, fake_modal.sandboxes[sandbox_id]


def test_execute_wraps_the_command_in_workdir_and_timeout(fake_modal):
    client, sandbox = _created(fake_modal, working_dir="/testbed", command_exec_timeout_seconds=30)
    sandbox.handler = lambda args, kwargs: FakeProcess(stdout=b"hi\n", stderr=b"warn\n", returncode=0)

    result = client.execute(sandbox.object_id, "echo 'hi'")

    assert result == {
        "stdout": "hi\n", "stderr": "warn\n", "exit_code": 0, "success": True,
        "timed_out": False, "error": "",
    }
    script = _script(sandbox)
    assert "cd /testbed" in script
    assert "timeout 30 bash -c 'echo '\"'\"'hi'\"'\"''" in script
    assert sandbox.execs[-1][1]["timeout"] == 30 + modal_sandbox._EXEC_GRACE_SECONDS


def test_execute_workdir_override(fake_modal):
    client, sandbox = _created(fake_modal)
    client.execute(sandbox.object_id, "ls", workdir="/tmp/x y")
    assert "cd '/tmp/x y'" in _script(sandbox)


def test_execute_reports_nonzero_exit(fake_modal):
    client, sandbox = _created(fake_modal)
    sandbox.handler = lambda args, kwargs: FakeProcess(stderr=b"nope", returncode=2)
    result = client.execute(sandbox.object_id, "false")
    assert result["exit_code"] == 2 and result["success"] is False and result["timed_out"] is False


def test_execute_reports_the_in_sandbox_timeout(fake_modal):
    client, sandbox = _created(fake_modal, command_exec_timeout_seconds=5)
    sandbox.handler = lambda args, kwargs: FakeProcess(stdout=b"partial", returncode=124)
    result = client.execute(sandbox.object_id, "sleep 60")
    assert result["timed_out"] is True and result["stdout"] == "partial"
    assert result["error"] == "Command timed out after 5s"


def test_execute_reports_the_modal_exec_deadline(fake_modal):
    # Modal ends an exec at its own deadline with return code -1.
    client, sandbox = _created(fake_modal)
    sandbox.handler = lambda args, kwargs: FakeProcess(returncode=-1)
    result = client.execute(sandbox.object_id, "sleep 600")
    assert result["timed_out"] is True and result["exit_code"] == -1


def test_execute_on_a_dead_sandbox_returns_an_error(fake_modal):
    client, sandbox = _created(fake_modal)

    def dead(args, kwargs):
        raise NotFoundError("Task has already finished")

    sandbox.handler = dead
    result = client.execute(sandbox.object_id, "ls")
    assert result["success"] is False and "already finished" in result["error"]


def test_execute_resolves_ids_created_by_another_process(fake_modal):
    _, sandbox = _created(fake_modal)
    other = ModalSandboxClient()  # e.g. an agent worker that did not create it
    assert other.execute(sandbox.object_id, "ls")["success"] is True


def test_cancel_kills_the_command_and_raises(fake_modal):
    client, sandbox = _created(fake_modal)
    released = threading.Event()
    kill_scripts: list[str] = []

    def handler(args, kwargs):
        script = args[2]
        if "kill -TERM" in script:
            kill_scripts.append(script)
            released.set()
            return FakeProcess()
        return FakeProcess(returncode=143, gate=released)

    sandbox.handler = handler
    cancel = threading.Event()
    threading.Timer(0.1, cancel.set).start()

    with pytest.raises(ExecutionCancelled):
        client.execute(sandbox.object_id, "sleep 600", cancel_event=cancel)

    # The kill targets the pid file the wrapped command wrote.
    main_script = next(args[2] for args, _ in sandbox.execs if "echo $child" in args[-1])
    pid_file = main_script.split("echo $child > ")[1].split(";")[0]
    assert pid_file in kill_scripts[0]


def test_uncancelled_command_starts_no_kill(fake_modal):
    client, sandbox = _created(fake_modal)
    client.execute(sandbox.object_id, "ls", cancel_event=threading.Event())
    assert not any("kill -TERM" in args[2] for args, _ in sandbox.execs if len(args) > 2)


# ----------------------------------------------------------------------
# delete / delete_all
# ----------------------------------------------------------------------


def test_delete_terminates_and_is_idempotent(fake_modal):
    client, sandbox = _created(fake_modal)
    client.delete(sandbox.object_id)
    assert sandbox.terminated == 1
    # Unknown to this client and to Modal: still a success.
    client.delete("sb-missing")


def test_delete_resolves_ids_created_elsewhere(fake_modal):
    _, sandbox = _created(fake_modal)
    ModalSandboxClient().delete(sandbox.object_id)
    assert sandbox.terminated == 1


def test_delete_all_terminates_only_this_runs_sandboxes(fake_modal):
    ours = ModalSandboxClient(run_id="mine")
    theirs = ModalSandboxClient(run_id="other")
    a, b = ours.create(image="img:1"), ours.create(image="img:1")
    c = theirs.create(image="img:1")

    ours.delete_all()

    assert fake_modal.sandboxes[a].terminated == 1
    assert fake_modal.sandboxes[b].terminated == 1
    assert fake_modal.sandboxes[c].terminated == 0


def test_sweep_key_groups_clients_of_one_run():
    assert ModalSandboxClient(run_id="r").sweep_key == ModalSandboxClient(run_id="r").sweep_key
    assert ModalSandboxClient(run_id="r").sweep_key != ModalSandboxClient(run_id="s").sweep_key
    assert ModalSandboxClient(app_name="a").sweep_key != ModalSandboxClient(app_name="b").sweep_key


# ----------------------------------------------------------------------
# config
# ----------------------------------------------------------------------


def test_registered_and_built_from_config():
    client = create_sandbox_client({
        "type": "modal",
        "working_dir": "/rl-sandbox",
        "command_exec_timeout_seconds": 600,
        "post_create_commands": ["true"],
    })
    assert isinstance(client, ModalSandboxClient)
    assert client.working_dir == "/rl-sandbox"
    assert client.command_exec_timeout_seconds == 600
    assert client.post_create_commands == ("true",)
    assert client.run_id == RUN_ID


def test_unknown_config_keys_are_rejected():
    with pytest.raises(TypeError):
        create_sandbox_client({"type": "modal", "comand_exec_timeout_seconds": 1})
