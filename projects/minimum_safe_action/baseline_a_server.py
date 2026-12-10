"""Pinned-revision vLLM wrapper for the prepared private Baseline A server job."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
READY_PREFIX = "MSA_SERVER_READY "
READINESS_TIMEOUT_SECONDS = 9 * 60
SHUTDOWN_GRACE_SECONDS = 10
KILL_WAIT_SECONDS = 10
CHILD_WAIT_POLL_SECONDS = 0.25


class _SignalRequested(BaseException):
    def __init__(self, signum: int):
        self.signum = signum


def _signal_exit_status(signum: int) -> int:
    return 128 + signum


def _child_exit_status(returncode: int) -> int:
    # Match the shell convention for a child terminated by a signal.
    return 128 + (-returncode) if returncode < 0 else returncode


class _ChildLifecycle:
    """Own exactly one graceful termination and one bounded kill escalation."""

    def __init__(self, child: Any):
        self.child = child
        self.termination_sent = False
        self.kill_sent = False

    def stop(self, signum: int | None = None) -> int:
        status = self.child.poll()
        if status is not None:
            return _child_exit_status(status)
        if not self.termination_sent:
            self.termination_sent = True
            if signum is None:
                self.child.terminate()
            else:
                self.child.send_signal(signum)
        try:
            status = self.child.wait(timeout=SHUTDOWN_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            if not self.kill_sent:
                self.kill_sent = True
                self.child.kill()
            try:
                status = self.child.wait(timeout=KILL_WAIT_SECONDS)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("vLLM child did not exit after bounded kill escalation") from error
        return _child_exit_status(status)

    def wait(self, get_signal: Callable[[], int | None]) -> int:
        while True:
            signum = get_signal()
            if signum is not None:
                return self.stop(signum)
            try:
                return _child_exit_status(self.child.wait(timeout=CHILD_WAIT_POLL_SECONDS))
            except subprocess.TimeoutExpired:
                continue


def verify_snapshot_revision(snapshot_path: str | Path, expected_revision: str = MODEL_REVISION) -> Path:
    path = Path(snapshot_path).resolve()
    if path.name != expected_revision:
        raise RuntimeError("resolved model snapshot does not match the pinned immutable revision")
    return path


def _is_endpoint_ready(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return MODEL_ID in {item.get("id") for item in payload.get("data", []) if isinstance(item, dict)}
    except (OSError, ValueError, urllib.error.URLError):
        return False


def serve(
    *,
    snapshot_download: Callable[..., str] | None = None,
    popen: Callable[..., Any] = subprocess.Popen,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    endpoint_ready: Callable[[str], bool] = _is_endpoint_ready,
    timeout: float = READINESS_TIMEOUT_SECONDS,
) -> int:
    if snapshot_download is None:
        from huggingface_hub import snapshot_download as download
        snapshot_download = download

    pending_signal: int | None = None
    phase = "downloading"
    child: Any | None = None
    lifecycle: _ChildLifecycle | None = None
    previous_handlers: dict[int, Any] = {}

    def request_shutdown(signum: int, _frame: Any) -> None:
        nonlocal pending_signal
        if pending_signal is None:
            pending_signal = signum
        # There is no child yet. Interrupt a potentially long model-cache startup;
        # after Popen, the main loop forwards the signal exactly once.
        if phase == "downloading":
            raise _SignalRequested(pending_signal)

    for signum in (signal.SIGTERM, signal.SIGINT):
        previous_handlers[signum] = signal.signal(signum, request_shutdown)

    try:
        try:
            snapshot = verify_snapshot_revision(
                snapshot_download(repo_id=MODEL_ID, revision=MODEL_REVISION), MODEL_REVISION
            )
        except _SignalRequested as requested:
            return _signal_exit_status(requested.signum)

        if pending_signal is not None:
            return _signal_exit_status(pending_signal)

        command = [
            "vllm", "serve", str(snapshot),
            "--served-model-name", MODEL_ID,
            "--host", "0.0.0.0", "--port", "8000",
            "--max-model-len", "8192", "--dtype", "bfloat16",
            "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
        ]
        phase = "spawning"
        child = popen(command)
        lifecycle = _ChildLifecycle(child)
        phase = "starting"
        if pending_signal is not None:
            return lifecycle.stop(pending_signal)

        deadline = clock() + timeout
        ready = False
        while clock() < deadline:
            if pending_signal is not None:
                return lifecycle.stop(pending_signal)
            early_status = child.poll()
            if early_status is not None:
                return _child_exit_status(child.wait())
            if endpoint_ready("http://127.0.0.1:8000/v1/models"):
                if pending_signal is not None:
                    return lifecycle.stop(pending_signal)
                ready = True
                break
            sleep(min(3.0, max(0.0, deadline - clock())))
        if not ready:
            raise TimeoutError("vLLM readiness deadline expired")
        metadata = {
            "job_id": os.environ.get("HF_JOB_ID"),
            "model_id": MODEL_ID,
            "pinned_revision": MODEL_REVISION,
            "resolved_revision": snapshot.name,
            "served_model_alias": MODEL_ID,
            "readiness_check": "GET /v1/models",
        }
        print(READY_PREFIX + json.dumps(metadata, sort_keys=True), flush=True)
        phase = "running"
        return lifecycle.wait(lambda: pending_signal)
    except _SignalRequested as requested:
        return _signal_exit_status(requested.signum)
    except BaseException:
        if child is not None and lifecycle is not None and child.poll() is None:
            lifecycle.stop(pending_signal)
        raise
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def main() -> int:
    try:
        return serve()
    except Exception as error:
        # Avoid dumping environment, tokens, or arbitrary provider diagnostics.
        print(f"MSA_SERVER_STARTUP_FAILED {type(error).__name__}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
