"""Pinned-revision vLLM wrapper for the prepared private Baseline A server job."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    from bucket_io import download_verified_files
except ModuleNotFoundError:
    from .bucket_io import download_verified_files

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
ADAPTER_ALIAS = "msa-baseline-a-lora"
TRAIN_EXPORT_SHA256 = "87d5f54fef93480fae149bc805dc5b2f6c59ef45ca85b0e1426553272ad2e3b8"
TRAIN_MANIFEST_FILE_SHA256 = "55c9a746e849228e6bf730de60a2de3a6ba3695d9b5e51eb5b33eeb8e4699c39"
TRAIN_MANIFEST_DIGEST = "d105ef8423d88d670c2a0ddd76ec7aa804b054bd7397991b93cefbe36d10c4cf"
READY_PREFIX = "MSA_SERVER_READY "
ADAPTER_READY_PREFIX = "MSA_ADAPTER_READY "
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


def _is_endpoint_ready(url: str, required_models: set[str] | None = None) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
        model_ids = {item.get("id") for item in payload.get("data", []) if isinstance(item, dict)}
        return (required_models or {MODEL_ID}) <= model_ids
    except (OSError, ValueError, urllib.error.URLError):
        return False


def load_verified_lora_adapter(
    *, bucket_id: str, training_run_id: str, expected_metadata_sha256: str,
    token: str, output_dir: str | Path,
) -> dict[str, Any]:
    """Retrieve only the pinned adapter from the output bucket and verify every byte before serving it."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", bucket_id):
        raise RuntimeError("adapter output bucket identity is malformed")
    if not re.fullmatch(r"msa-baseline-a-sft-[0-9a-f]{32}", training_run_id):
        raise RuntimeError("adapter training run identity is malformed")
    if not re.fullmatch(r"[0-9a-f]{64}", expected_metadata_sha256):
        raise RuntimeError("adapter metadata digest is malformed")
    if not isinstance(token, str) or not token:
        raise RuntimeError("adapter-only read credential is required")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=False)
    remote = f"baseline-a/training/{training_run_id}"
    metadata_local = root / "msa_training_metadata.json"
    download_verified_files(
        bucket_id, {f"{remote}/msa_training_metadata.json": metadata_local},
        {f"{remote}/msa_training_metadata.json": expected_metadata_sha256}, token=token,
    )
    metadata = json.loads(metadata_local.read_text(encoding="utf-8"))
    if (
        metadata.get("schema_version") != "msa.baseline-a-training-run/1.0"
        or metadata.get("run_id") != training_run_id
        or metadata.get("checkpoint_kind") != "lora"
        or metadata.get("model_id") != MODEL_ID
        or metadata.get("model_revision") != MODEL_REVISION
        or metadata.get("dataset_sha256") != TRAIN_EXPORT_SHA256
        or metadata.get("training_row_count") != 126
        or metadata.get("split_eligibility_manifest_file_sha256") != TRAIN_MANIFEST_FILE_SHA256
        or metadata.get("split_eligibility_manifest_digest") != TRAIN_MANIFEST_DIGEST
        or metadata.get("adapter_rank") != 64
    ):
        raise RuntimeError("adapter training provenance does not match the approved MSA run")
    adapter_files = metadata.get("adapter_files")
    if not isinstance(adapter_files, dict) or "adapter_config.json" not in adapter_files:
        raise RuntimeError("adapter metadata lacks its adapter configuration and weights")
    weight_names = [name for name in adapter_files if name in {"adapter_model.safetensors", "adapter_model.bin"}]
    if len(weight_names) != 1 or set(adapter_files) != {"adapter_config.json", weight_names[0]}:
        raise RuntimeError("adapter metadata contains unsupported or ambiguous files")
    for name, digest in adapter_files.items():
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise RuntimeError("adapter file hash is malformed")
    destinations = {f"{remote}/{name}": root / name for name in adapter_files}
    download_verified_files(
        bucket_id, destinations,
        {f"{remote}/{name}": digest for name, digest in adapter_files.items()}, token=token,
    )
    adapter_config = json.loads((root / "adapter_config.json").read_text(encoding="utf-8"))
    if (
        adapter_config.get("base_model_name_or_path") != MODEL_ID
        or adapter_config.get("r") != 64
        or adapter_config.get("lora_alpha") != 128
    ):
        raise RuntimeError("adapter configuration differs from the approved Qwen3 LoRA recipe")
    metadata["adapter_sha256"] = adapter_files[weight_names[0]]
    metadata["adapter_path"] = str(root)
    return metadata


def serve(
    *,
    snapshot_download: Callable[..., str] | None = None,
    popen: Callable[..., Any] = subprocess.Popen,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    endpoint_ready: Callable[[str], bool] = _is_endpoint_ready,
    timeout: float = READINESS_TIMEOUT_SECONDS,
    adapter: dict[str, Any] | None = None,
) -> int:
    if snapshot_download is None:
        from huggingface_hub import snapshot_download as download
        snapshot_download = download

    pending_signal: int | None = None
    phase = "downloading"
    child: Any | None = None
    lifecycle: _ChildLifecycle | None = None
    previous_handlers: dict[int, Any] = {}
    adapter_root = Path(adapter["cleanup_root"]) if adapter is not None else None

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
        if adapter is not None:
            command.extend([
                "--enable-lora", "--max-lora-rank", "64", "--lora-modules",
                f"{ADAPTER_ALIAS}={adapter['adapter_path']}",
            ])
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
            model_endpoint = "http://127.0.0.1:8000/v1/models"
            ready = (
                _is_endpoint_ready(model_endpoint, {MODEL_ID, ADAPTER_ALIAS})
                if adapter is not None and endpoint_ready is _is_endpoint_ready
                else endpoint_ready(model_endpoint)
            )
            if ready:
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
        if adapter is not None:
            print(ADAPTER_READY_PREFIX + json.dumps({
                "training_run_id": adapter["run_id"],
                "model_id": MODEL_ID,
                "model_revision": MODEL_REVISION,
                "adapter_alias": ADAPTER_ALIAS,
                "adapter_sha256": adapter["adapter_sha256"],
            }, sort_keys=True), flush=True)
        phase = "running"
        return lifecycle.wait(lambda: pending_signal)
    except _SignalRequested as requested:
        return _signal_exit_status(requested.signum)
    except BaseException:
        if child is not None and lifecycle is not None and child.poll() is None:
            lifecycle.stop(pending_signal)
        raise
    finally:
        if adapter_root is not None:
            shutil.rmtree(adapter_root, ignore_errors=True)
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)


def main() -> int:
    try:
        adapter = None
        adapter_bucket = os.environ.get("MSA_ADAPTER_BUCKET_ID")
        adapter_run_id = os.environ.get("MSA_ADAPTER_TRAINING_RUN_ID")
        adapter_metadata_sha = os.environ.get("MSA_ADAPTER_METADATA_SHA256")
        adapter_read_token = os.environ.get("MSA_ADAPTER_READ_TOKEN")
        configured = (adapter_bucket, adapter_run_id, adapter_metadata_sha, adapter_read_token)
        if any(configured):
            if not all(configured):
                raise RuntimeError("adapter mode configuration is incomplete")
            if os.environ.get("HF_TOKEN"):
                raise RuntimeError("serving adapter credentials must use the output-only secret name")
            adapter_temp = Path(tempfile.mkdtemp(prefix="msa-lora-adapter-"))
            try:
                adapter = load_verified_lora_adapter(
                    bucket_id=adapter_bucket, training_run_id=adapter_run_id,
                    expected_metadata_sha256=adapter_metadata_sha, token=adapter_read_token,
                    output_dir=adapter_temp / "adapter",
                )
            except BaseException:
                shutil.rmtree(adapter_temp, ignore_errors=True)
                raise
            adapter["cleanup_root"] = str(adapter_temp)
        return serve(adapter=adapter)
    except Exception as error:
        # Avoid dumping environment, tokens, or arbitrary provider diagnostics.
        print(f"MSA_SERVER_STARTUP_FAILED {type(error).__name__}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
