"""Modal Sandboxes backend: run agent tool calls in Modal containers.

Select it per data source::

    data_source:
      sandbox:
        type: modal
        app_name: loongsage-sandboxes      # Modal app the sandboxes are grouped under
        working_dir: /testbed
        command_exec_timeout_seconds: 600
        cpu: 2
        memory_mb: 4096
        post_create_commands: ["ln -sf /testbed/.venv /root/.venv"]

Each trajectory's image comes from ``metadata["docker_image"]`` as for the other
backends; it is pulled with ``modal.Image.from_registry`` and cached by Modal, so
only the first sandbox of an image pays for the pull.

Credentials: outside Modal, the client uses ``~/.modal.toml`` or
``MODAL_TOKEN_ID``/``MODAL_TOKEN_SECRET``. Inside a Modal container (the launcher in
``examples/modal``) it authenticates as that container, and the Ray actors the
trainer starts inherit the same environment.

Like the docker and k8s clients this one is stateless towards the framework: the
sandbox id is Modal's object id and every call takes it explicitly. The handle
cache below only saves a ``Sandbox.from_id`` round trip per command.
"""

from __future__ import annotations

import logging
import shlex
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from typing import Any

from coda.agentflow.sandbox import register_sandbox
from coda.agentflow.sandbox.base import (
    RUN_ID,
    RUN_LABEL_KEY,
    ExecutionCancelled,
    SandboxClient,
    SandboxError,
)

logger = logging.getLogger(__name__)

# Exit code GNU `timeout` returns when it kills the command.
_TIMEOUT_EXIT_CODE = 124
# The Modal-side exec deadline sits this far past the in-sandbox `timeout`, so the
# in-sandbox one fires first and the agent gets the command's partial output.
_EXEC_GRACE_SECONDS = 10
# Bound on the short helper execs (readiness probe, kill-on-cancel, setup commands).
_HELPER_TIMEOUT_SECONDS = 60
_PID_DIR = "/tmp/.loongsage-exec"
_CREATE_RETRIES = 3
_CREATE_BACKOFF_SECONDS = 2.0
_KILL_RETRIES = 5


def _import_modal() -> Any:
    try:
        import modal  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - exercised only without the package
        raise SandboxError("sandbox.type=modal needs the `modal` package: pip install modal") from exc
    return modal


def _decode(data: Any) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return str(data)


def _is_not_found(exc: BaseException, modal: Any) -> bool:
    return isinstance(exc, getattr(modal.exception, "NotFoundError", ()))


@register_sandbox("modal")
class ModalSandboxClient(SandboxClient):
    """SandboxClient backed by Modal Sandboxes (one sandbox per trajectory).

    Usage::

        client = ModalSandboxClient(working_dir="/")
        sandbox_id = client.create(image="python:3.12-slim")
        try:
            print(client.execute(sandbox_id, "python -V")["stdout"])
        finally:
            client.delete(sandbox_id)
    """

    def __init__(
        self,
        app_name: str = "loongsage-sandboxes",
        environment_name: str | None = None,
        image: str | None = None,
        working_dir: str = "/testbed",
        command_exec_timeout_seconds: int = 120,
        sandbox_creation_timeout_seconds: int = 600,
        sandbox_lifetime_seconds: int = 6 * 3600,
        idle_timeout_seconds: int | None = None,
        cpu: float | None = 2.0,
        memory_mb: int | None = 4096,
        region: str | None = None,
        cloud: str | None = None,
        block_network: bool = False,
        secrets: Iterable[str] = (),
        registry_secret: str | None = None,
        env: Mapping[str, str] | None = None,
        post_create_commands: Iterable[str] = (),
        run_id: str = RUN_ID,
    ) -> None:
        """Store the backend config; nothing talks to Modal until the first create().

        Args:
            app_name: Modal app the sandboxes are created under (created if missing).
            environment_name: Modal environment; None uses the profile's default.
            image: Fallback image when create() is called without one.
            working_dir: Default working directory for execute().
            command_exec_timeout_seconds: Budget for one tool call.
            sandbox_creation_timeout_seconds: Budget for the readiness probe after
                Modal schedules the sandbox. The image pull before it is Modal's.
            sandbox_lifetime_seconds: Hard cap on a sandbox's life (Modal max is 24h),
                so a crashed trainer cannot leave sandboxes billing forever.
            idle_timeout_seconds: Terminate a sandbox after this long with no exec.
            cpu, memory_mb, region, cloud, block_network: Passed to Sandbox.create.
            secrets: Names of Modal secrets injected into every sandbox.
            registry_secret: Modal secret with REGISTRY_USERNAME/REGISTRY_PASSWORD for
                private images.
            env: Extra environment variables for every sandbox.
            post_create_commands: Shell commands run once after the sandbox is up,
                e.g. the /root/.venv symlink the other backends create.
            run_id: Tag value marking this run's sandboxes for delete_all(). Agent
                workers inherit the driver's id.
        """
        self.app_name = app_name
        self.environment_name = environment_name
        self.image = image or None
        self.working_dir = working_dir
        self.command_exec_timeout_seconds = int(command_exec_timeout_seconds)
        self.sandbox_creation_timeout_seconds = int(sandbox_creation_timeout_seconds)
        self.sandbox_lifetime_seconds = int(sandbox_lifetime_seconds)
        self.idle_timeout_seconds = int(idle_timeout_seconds) if idle_timeout_seconds else None
        self.cpu = float(cpu) if cpu else None
        self.memory_mb = int(memory_mb) if memory_mb else None
        self.region = region
        self.cloud = cloud
        self.block_network = bool(block_network)
        self.secret_names = tuple(str(name) for name in (secrets or ()))
        self.registry_secret = registry_secret
        self.env = {str(k): str(v) for k, v in dict(env or {}).items()}
        self.post_create_commands = tuple(str(cmd) for cmd in (post_create_commands or ()))
        self.run_id = run_id
        self.run_label = f"{RUN_LABEL_KEY}={run_id}"

        self._lock = threading.Lock()
        self._app_handle: Any = None
        self._images: dict[str, Any] = {}
        self._secret_handles: list[Any] | None = None
        self._handles: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # SandboxClient interface
    # ------------------------------------------------------------------

    def create(self, image: str | None = None, **kwargs: Any) -> str:
        """Start a sandbox from `image`, wait until it runs commands, return its id."""
        image = image or self.image
        if not image:
            raise ValueError("ModalSandboxClient.create() requires an image")
        if self.closed:
            raise RuntimeError("ModalSandboxClient is closed; not creating a sandbox")

        modal = _import_modal()
        sandbox = self._create_with_retry(modal, image)
        sandbox_id = sandbox.object_id
        with self._lock:
            self._handles[sandbox_id] = sandbox
        self._check_open(sandbox_id)
        logger.info("Modal sandbox %s started from %s", sandbox_id, image)

        try:
            self._wait_ready(modal, sandbox, sandbox_id)
            for command in self.post_create_commands:
                result = self._exec_once(sandbox, command, workdir="/", timeout=_HELPER_TIMEOUT_SECONDS)
                if result["exit_code"] != 0:
                    logger.warning(
                        "post_create_command %r failed in %s (rc=%s): %s",
                        command, sandbox_id, result["exit_code"], result["stderr"].strip(),
                    )
        except BaseException:
            self.delete(sandbox_id)
            raise
        return sandbox_id

    def execute(
        self,
        sandbox_id: str,
        command: str,
        workdir: str | None = None,
        *,
        cancel_event: threading.Event | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run a bash command in the sandbox.

        The command runs under GNU ``timeout`` inside the sandbox, as with the docker
        and k8s backends, so a timed-out command still returns its partial output and
        exit code 124. A Modal exec cannot be killed from the client, so the wrapper
        writes the command's pid to a file and ``cancel_event`` triggers a second exec
        that kills it; ``ExecutionCancelled`` is raised once the command has stopped.
        """
        modal = _import_modal()
        cwd = workdir or self.working_dir
        timeout_message = f"Command timed out after {self.command_exec_timeout_seconds}s"
        pid_file = f"{_PID_DIR}/{uuid.uuid4().hex}"
        script = (
            f"mkdir -p {_PID_DIR} && cd {shlex.quote(cwd)} || exit $?; "
            f"timeout {self.command_exec_timeout_seconds} bash -c {shlex.quote(command)} & "
            f"child=$!; echo $child > {pid_file}; wait $child; rc=$?; rm -f {pid_file}; exit $rc"
        )
        logger.debug("[%s] %s", sandbox_id, command)

        try:
            sandbox = self._sandbox(modal, sandbox_id)
            process = sandbox.exec(
                "bash", "-c", script,
                timeout=self.command_exec_timeout_seconds + _EXEC_GRACE_SECONDS,
                text=False,
            )
        except Exception as exc:
            if cancel_event is not None and cancel_event.is_set():
                raise ExecutionCancelled(f"command cancelled: {command}") from exc
            return self._error_result(f"Modal exec failed in {sandbox_id}: {type(exc).__name__}: {exc}")

        done = threading.Event()
        if cancel_event is not None:
            threading.Thread(
                target=self._kill_on_cancel,
                args=(sandbox, pid_file, cancel_event, done),
                daemon=True,
            ).start()
        try:
            stdout, stderr, returncode, hard_timeout = self._collect(modal, process)
        finally:
            done.set()

        if cancel_event is not None and cancel_event.is_set():
            raise ExecutionCancelled(f"command cancelled: {command}")
        if hard_timeout:
            logger.error(
                "Modal exec deadline (%ds) hit in %s: %s",
                self.command_exec_timeout_seconds + _EXEC_GRACE_SECONDS, sandbox_id, command,
            )
            return {
                "stdout": stdout, "stderr": stderr, "exit_code": -1, "success": False,
                "timed_out": True, "error": timeout_message,
            }
        timed_out = returncode == _TIMEOUT_EXIT_CODE
        return {
            "stdout": stdout,
            "stderr": stderr,
            "exit_code": returncode,
            "success": returncode == 0,
            "timed_out": timed_out,
            "error": timeout_message if timed_out else "",
        }

    def delete(self, sandbox_id: str, **kwargs: Any) -> None:
        """Terminate the sandbox; one that is already gone counts as deleted."""
        modal = _import_modal()
        with self._lock:
            sandbox = self._handles.pop(sandbox_id, None)
        try:
            if sandbox is None:
                sandbox = modal.Sandbox.from_id(sandbox_id)
            sandbox.terminate()
            logger.info("Terminated Modal sandbox %s", sandbox_id)
        except Exception as exc:
            if _is_not_found(exc, modal):
                logger.info("Modal sandbox %s already gone", sandbox_id)
                return
            logger.error("Could not terminate Modal sandbox %s; it ends at its lifetime cap: %s", sandbox_id, exc)

    @property
    def sweep_key(self) -> tuple[Any, ...]:
        """Clients tagging the same run in the same app sweep the same sandboxes."""
        return (type(self), self.app_name, self.environment_name, self.run_label)

    def delete_all(self) -> None:
        """Terminate every running sandbox in the app tagged with this run's id."""
        modal = _import_modal()
        app = self._app(modal)
        count = 0
        for sandbox in modal.Sandbox.list(app_id=app.app_id, tags={RUN_LABEL_KEY: self.run_id}):
            try:
                sandbox.terminate()
                count += 1
            except Exception as exc:
                if not _is_not_found(exc, modal):
                    logger.warning("Could not terminate Modal sandbox %s: %s", sandbox.object_id, exc)
        with self._lock:
            self._handles.clear()
        logger.info("Terminated %d Modal sandboxes tagged %s=%s", count, RUN_LABEL_KEY, self.run_id)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _app(self, modal: Any) -> Any:
        with self._lock:
            if self._app_handle is None:
                self._app_handle = modal.App.lookup(
                    self.app_name, create_if_missing=True, environment_name=self.environment_name
                )
            return self._app_handle

    def _image(self, modal: Any, name: str) -> Any:
        with self._lock:
            if name not in self._images:
                secret = (
                    modal.Secret.from_name(self.registry_secret, environment_name=self.environment_name)
                    if self.registry_secret else None
                )
                self._images[name] = modal.Image.from_registry(name, secret=secret)
            return self._images[name]

    def _secrets(self, modal: Any) -> list[Any]:
        with self._lock:
            if self._secret_handles is None:
                self._secret_handles = [
                    modal.Secret.from_name(name, environment_name=self.environment_name)
                    for name in self.secret_names
                ]
            return list(self._secret_handles)

    def _create_with_retry(self, modal: Any, image: str) -> Any:
        """Sandbox.create, retried on rate limits and dropped connections."""
        transient = tuple(
            cls for cls in (
                getattr(modal.exception, "ResourceExhaustedError", None),
                getattr(modal.exception, "ConnectionError", None),
            ) if cls is not None
        )
        create_kwargs: dict[str, Any] = {
            "app": self._app(modal),
            "image": self._image(modal, image),
            "tags": {RUN_LABEL_KEY: self.run_id},
            "timeout": self.sandbox_lifetime_seconds,
            "secrets": self._secrets(modal),
            "block_network": self.block_network,
        }
        for key, value in (
            ("idle_timeout", self.idle_timeout_seconds),
            ("cpu", self.cpu),
            ("memory", self.memory_mb),
            ("region", self.region),
            ("cloud", self.cloud),
            ("env", self.env or None),
        ):
            if value is not None:
                create_kwargs[key] = value

        last_exc: BaseException | None = None
        for attempt in range(1, _CREATE_RETRIES + 1):
            try:
                return modal.Sandbox.create("sleep", "infinity", **create_kwargs)
            except transient as exc:
                last_exc = exc
                logger.warning(
                    "Modal Sandbox.create for %s failed (attempt %d/%d): %s",
                    image, attempt, _CREATE_RETRIES, exc,
                )
                if attempt < _CREATE_RETRIES:
                    time.sleep(_CREATE_BACKOFF_SECONDS * attempt)
            except Exception as exc:
                raise SandboxError(f"Modal sandbox for {image} could not be created: {exc}") from exc
        raise SandboxError(f"Modal sandbox for {image} could not be created: {last_exc}") from last_exc

    def _wait_ready(self, modal: Any, sandbox: Any, sandbox_id: str) -> None:
        """Block until the sandbox runs a command, bounded by the creation timeout."""
        try:
            process = sandbox.exec("true", timeout=self.sandbox_creation_timeout_seconds)
            returncode = process.wait()
        except Exception as exc:
            raise SandboxError(f"Modal sandbox {sandbox_id} did not become ready: {exc}") from exc
        if returncode != 0:
            raise SandboxError(f"Modal sandbox {sandbox_id} readiness probe exited {returncode}")

    def _sandbox(self, modal: Any, sandbox_id: str) -> Any:
        with self._lock:
            sandbox = self._handles.get(sandbox_id)
        if sandbox is None:
            # Another process (driver vs. agent worker) created it.
            sandbox = modal.Sandbox.from_id(sandbox_id)
            with self._lock:
                self._handles[sandbox_id] = sandbox
        return sandbox

    def _exec_once(self, sandbox: Any, command: str, *, workdir: str, timeout: int) -> dict[str, Any]:
        """Run a short helper command without the cancel/timeout wrapper."""
        modal = _import_modal()
        process = sandbox.exec("bash", "-c", command, workdir=workdir, timeout=timeout, text=False)
        stdout, stderr, returncode, _ = self._collect(modal, process)
        return {"stdout": stdout, "stderr": stderr, "exit_code": returncode}

    @staticmethod
    def _collect(modal: Any, process: Any) -> tuple[str, str, int, bool]:
        """Read both streams concurrently and wait; flag Modal's own exec deadline."""
        exec_timeout = tuple(
            cls for cls in (
                getattr(modal.exception, "ExecTimeoutError", None),
                getattr(modal.exception, "TimeoutError", None),
            ) if cls is not None
        )
        stderr_box: dict[str, Any] = {}

        def read_stderr() -> None:
            try:
                stderr_box["data"] = process.stderr.read()
            except Exception as exc:  # the main thread reports the failure
                stderr_box["error"] = exc

        reader = threading.Thread(target=read_stderr, daemon=True)
        reader.start()
        hard_timeout = False
        stdout: Any = b""
        returncode = -1
        try:
            stdout = process.stdout.read()
            returncode = process.wait()
        except exec_timeout:
            hard_timeout = True
        reader.join(timeout=_HELPER_TIMEOUT_SECONDS)
        if isinstance(stderr_box.get("error"), exec_timeout):
            hard_timeout = True
        if returncode is None:
            returncode = -1
        # Modal ends an exec that reaches its own deadline with return code -1 instead
        # of raising; the wrapped command itself can never exit -1.
        if returncode == -1:
            hard_timeout = True
        return _decode(stdout), _decode(stderr_box.get("data")), int(returncode), hard_timeout

    def _kill_on_cancel(
        self, sandbox: Any, pid_file: str, cancel_event: threading.Event, done: threading.Event
    ) -> None:
        """Kill the command once `cancel_event` fires; return when it finishes first."""
        while not done.wait(0.2):
            if not cancel_event.is_set():
                continue
            # The pid file may not exist yet if the cancel raced the command's start,
            # so retry until the command exits or the attempts run out.
            for _ in range(_KILL_RETRIES):
                try:
                    self._exec_once(
                        sandbox,
                        f"test -f {pid_file} && kill -TERM $(cat {pid_file}) 2>/dev/null; true",
                        workdir="/",
                        timeout=_HELPER_TIMEOUT_SECONDS,
                    )
                except Exception as exc:
                    logger.warning("kill-on-cancel exec failed: %s", exc)
                if done.wait(1.0):
                    return
            return

    @staticmethod
    def _error_result(message: str) -> dict[str, Any]:
        logger.error(message)
        return {
            "stdout": "", "stderr": message, "exit_code": -1, "success": False,
            "timed_out": False, "error": message,
        }
