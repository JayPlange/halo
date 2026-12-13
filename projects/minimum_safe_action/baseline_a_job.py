"""Remote evaluator entry point for the prepared validation-only Baseline A.

This module is packaged for a future Hugging Face Job. It is not executed by
the local preparation or test commands.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import secrets
import re
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

try:  # Remote package layout.
    from minimum_safe_action.evaluation_harness import (
        EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, EvaluationConfig,
        _atomic_write_text, dataset_fingerprint, evaluate_cases,
        halo_chat_completion_callable, write_result_files,
    )
    from minimum_safe_action.validation_bundle import load_validation_only_cases
    from minimum_safe_action.validation_bundle import (
        STORAGE_TRUST_LIMITATION, V4_EVALUATION_OBJECTS, _issue_finalized_storage_evidence,
        validate_storage_bucket_configuration,
    )
    from minimum_safe_action.bucket_io import download_verified_files, upload_and_verify_files
    from minimum_safe_action.schema import canonical_json
except ModuleNotFoundError:  # Local project test/import layout.
    from .evaluation_harness import (
        EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, EvaluationConfig,
        _atomic_write_text, dataset_fingerprint, evaluate_cases,
        halo_chat_completion_callable, write_result_files,
    )
    from .validation_bundle import (
        STORAGE_TRUST_LIMITATION, V4_EVALUATION_OBJECTS, _issue_finalized_storage_evidence, load_validation_only_cases,
        validate_storage_bucket_configuration,
    )
    from .bucket_io import download_verified_files, upload_and_verify_files
    from .schema import canonical_json

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
EVALUATION_BUDGET_SECONDS = 36 * 60
PERSISTENCE_RESERVE_SECONDS = 5 * 60
READINESS_TIMEOUT_SECONDS = 90
READINESS_POLL_SECONDS = 3
RUN_ID_PATTERN = re.compile(r"msa-baseline-a-[0-9a-f]{32}\Z")
OUTPUT_ROOT = Path("/msa/output/baseline-a/runs")
STORAGE_VALIDATION_ROOT = Path("/msa/output/baseline-a/storage-validation")
STORAGE_VALIDATION_BUCKET_PREFIX = "baseline-a/storage-validation"
STORAGE_PROBE_SCHEMA = "msa.hf-jobs-storage-probe/1.2"
STORAGE_REQUIRED_CHECKS = (
    "input_private_verified", "output_private_verified", "input_bucket_scope_verified",
    "output_bucket_scope_verified", "input_read_verified", "input_read_only_mount_verified", "output_write_verified",
    "output_readback_verified", "separate_storage_roots_verified",
    "output_persistence_after_termination_verified",
)


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise RuntimeError("run identifier must be a controller-generated Baseline A UUID")
    return run_id


def run_output_directory(run_id: str, root: str | Path | None = None) -> Path:
    return Path(OUTPUT_ROOT if root is None else root) / validate_run_id(run_id)


def reserve_run_output_directory(run_id: str, root: str | Path | None = None) -> Path:
    """Atomically reserve a fresh run directory; never reuse or overwrite it."""
    output = run_output_directory(run_id, root)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    return output


def _input_mount_is_read_only() -> bool:
    """Check the actual mounted input filesystem flags, not just the HF CLI string."""
    try:
        return bool(os.statvfs("/msa/input").f_flag & os.ST_RDONLY)
    except (OSError, AttributeError):
        return False


def run_storage_mount_probe(
    input_path: str | Path,
    output_root: str | Path,
    *,
    run_id: str,
    expected_input_sha256: str,
) -> dict[str, Any]:
    """Exercise mounted input read and output write/readback without parsing dataset rows."""
    validate_run_id(run_id)
    if not re.fullmatch(r"[0-9a-f]{64}", expected_input_sha256):
        raise RuntimeError("storage probe requires an independently pinned input SHA-256")
    job_id = os.environ.get("HF_JOB_ID", "")
    if not re.fullmatch(r"[0-9a-f]{24,32}", job_id):
        raise RuntimeError("storage probe requires the Hugging Face Jobs ID")
    try:
        external = validate_storage_bucket_configuration()
    except Exception as error:
        raise RuntimeError("storage probe external configuration is missing or invalid") from error
    input_bucket_uri = external["input_bucket_uri"]
    output_bucket_uri = external["output_bucket_uri"]
    bucket_pattern = r"hf://buckets/[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z"
    if (
        not isinstance(input_bucket_uri, str) or not re.fullmatch(bucket_pattern, input_bucket_uri)
        or not isinstance(output_bucket_uri, str) or not re.fullmatch(bucket_pattern, output_bucket_uri)
        or input_bucket_uri.casefold() == output_bucket_uri.casefold()
    ):
        raise RuntimeError("storage probe requires distinct canonical bucket roots")
    if not _input_mount_is_read_only():
        raise RuntimeError("mounted input filesystem is not verified read-only")
    source = Path(input_path)
    if not source.is_file():
        raise RuntimeError("storage probe input file is unavailable")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_input_sha256:
        raise RuntimeError("storage probe input hash does not match the trusted pin")

    run_root = Path(output_root) / run_id
    run_root.mkdir(parents=True, exist_ok=False)
    probe = secrets.token_bytes(32)
    probe_path = run_root / "write-readback-probe.bin"
    with probe_path.open("xb") as stream:
        stream.write(probe)
        stream.flush()
        os.fsync(stream.fileno())
    probe_hash = hashlib.sha256(probe).hexdigest()
    readback_hash = hashlib.sha256(probe_path.read_bytes()).hexdigest()
    if readback_hash != probe_hash:
        raise RuntimeError("storage probe output readback hash mismatch")
    probe_relative_path = f"{run_id}/write-readback-probe.bin"
    report_relative_path = f"{run_id}/storage-probe-report.json"
    report = {
        "schema_version": STORAGE_PROBE_SCHEMA,
        "status": "IN_JOB_CHECKS_PASSED_AWAITING_POST_JOB_READBACK",
        "job_id": job_id,
        "job_id_source": "HF_JOB_ID",
        "run_id": run_id,
        "input_bucket_uri": input_bucket_uri,
        "input_mount_path": "/msa/input",
        "input_mode": "ro",
        "output_bucket_uri": output_bucket_uri,
        "output_mount_path": "/msa/output",
        "output_mode": "rw",
        "input_sha256": digest.hexdigest(),
        "output_probe_relative_path": probe_relative_path,
        "output_probe_bucket_path": f"{STORAGE_VALIDATION_BUCKET_PREFIX}/{probe_relative_path}",
        "probe_report_bucket_path": f"{STORAGE_VALIDATION_BUCKET_PREFIX}/{report_relative_path}",
        "output_probe_sha256": probe_hash,
        "job_readback_sha256": readback_hash,
        "post_job_readback_sha256": None,
        "checks": {
            "input_private_verified": False,
            "output_private_verified": False,
            "input_bucket_scope_verified": False,
            "output_bucket_scope_verified": False,
            "input_read_verified": True,
            "input_read_only_mount_verified": True,
            "output_write_verified": True,
            "output_readback_verified": True,
            "separate_storage_roots_verified": True,
            "output_persistence_after_termination_verified": False,
        },
    }
    report_path = run_root / "storage-probe-report.json"
    _atomic_write_text(report_path, json.dumps(report, sort_keys=True, indent=2) + "\n")
    return report


def _validate_storage_probe_report(
    report: Any, *, job_id: str, run_id: str, input_bucket_uri: str, output_bucket_uri: str,
    probe_remote_path: str, report_remote_path: str,
) -> dict[str, Any]:
    checks = report.get("checks") if isinstance(report, dict) else None
    if (
        not isinstance(report, dict)
        or set(report) != {
            "schema_version", "status", "job_id", "job_id_source", "run_id", "input_bucket_uri", "input_mount_path",
            "input_mode", "output_bucket_uri", "output_mount_path", "output_mode", "input_sha256",
            "output_probe_relative_path", "output_probe_bucket_path", "probe_report_bucket_path",
            "output_probe_sha256", "job_readback_sha256", "post_job_readback_sha256", "checks",
        }
        or report.get("schema_version") != STORAGE_PROBE_SCHEMA
        or report.get("status") != "IN_JOB_CHECKS_PASSED_AWAITING_POST_JOB_READBACK"
        or report.get("job_id") != job_id
        or report.get("job_id_source") != "HF_JOB_ID"
        or report.get("run_id") != run_id
        or report.get("input_bucket_uri") != input_bucket_uri
        or report.get("output_bucket_uri") != output_bucket_uri
        or not isinstance(checks, dict)
        or set(checks) != set(STORAGE_REQUIRED_CHECKS)
        or checks.get("input_private_verified") is not False
        or checks.get("output_private_verified") is not False
        or checks.get("input_bucket_scope_verified") is not False
        or checks.get("output_bucket_scope_verified") is not False
        or checks.get("input_read_verified") is not True
        or checks.get("input_read_only_mount_verified") is not True
        or checks.get("output_write_verified") is not True
        or checks.get("output_readback_verified") is not True
        or checks.get("separate_storage_roots_verified") is not True
        or checks.get("output_persistence_after_termination_verified") is not False
        or report.get("input_mount_path") != "/msa/input"
        or report.get("input_mode") != "ro"
        or report.get("output_mount_path") != "/msa/output"
        or report.get("output_mode") != "rw"
        or report.get("output_probe_relative_path") != f"{run_id}/write-readback-probe.bin"
        or report.get("output_probe_bucket_path") != probe_remote_path
        or report.get("probe_report_bucket_path") != report_remote_path
        or not re.fullmatch(r"[0-9a-f]{64}", str(report.get("input_sha256", "")))
        or not re.fullmatch(r"[0-9a-f]{64}", str(report.get("output_probe_sha256", "")))
        or report.get("output_probe_sha256") != report.get("job_readback_sha256")
        or report.get("post_job_readback_sha256") is not None
    ):
        raise RuntimeError("remotely retrieved storage probe is incomplete or inconsistent")
    return report


def finalize_storage_validation(*, run_id: str, expected_job_id: str) -> Any:
    """Inspect the provider-reported job and retrieve its post-completion probe evidence.

    The in-process evidence marker is provenance separation for trusted owner code, not a signature.
    """
    validate_run_id(run_id)
    if not isinstance(expected_job_id, str) or not re.fullmatch(r"[0-9a-f]{24,32}", expected_job_id):
        raise RuntimeError("storage finalization requires the recorded probe submission job ID")
    try:
        external = validate_storage_bucket_configuration()
    except Exception as error:
        raise RuntimeError("storage finalization configuration is missing or invalid") from error
    input_bucket_uri = external["input_bucket_uri"]
    output_bucket_uri = external["output_bucket_uri"]
    if input_bucket_uri.casefold() == output_bucket_uri.casefold():
        raise RuntimeError("storage finalization requires distinct configured bucket roots")

    def run_json_command(args: list[str]) -> Any:
        try:
            completed = subprocess.run(["hf", *args], check=True, capture_output=True, text=True, timeout=60)
            return json.loads(completed.stdout)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            raise RuntimeError("Hugging Face CLI evidence query failed or returned invalid JSON") from None

    run_root = f"{STORAGE_VALIDATION_BUCKET_PREFIX}/{run_id}"
    probe_remote_path = f"{run_root}/write-readback-probe.bin"
    report_remote_path = f"{run_root}/storage-probe-report.json"
    probe_remote_uri = f"{output_bucket_uri}/{probe_remote_path}"
    report_remote_uri = f"{output_bucket_uri}/{report_remote_path}"

    # The ID must be recorded by the owner from the detached `hf jobs run`
    # response. Inspect that exact ID before retrieving any output objects.
    job_id = expected_job_id
    job_data = run_json_command(["jobs", "inspect", "--json", expected_job_id])
    if isinstance(job_data, list):
        if len(job_data) != 1:
            raise RuntimeError("Hugging Face returned an unexpected job inspection result")
        job_data = job_data[0]
    status_value = job_data.get("status") if isinstance(job_data, dict) else None
    job_status = status_value.get("stage") if isinstance(status_value, dict) else status_value
    if not isinstance(job_data, dict) or job_data.get("id") != expected_job_id or job_status != "COMPLETED":
        raise RuntimeError("the recorded storage probe job ID must inspect as that exact COMPLETED job")

    def verify_private_bucket(bucket_uri: str) -> None:
        value = run_json_command(["buckets", "info", "--json", bucket_uri])
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if not isinstance(value, dict) or value.get("private") is not True:
            raise RuntimeError("bucket privacy is not confirmed by Hugging Face metadata")
        reported_id = value.get("id", value.get("bucket_id"))
        expected_id = bucket_uri.removeprefix("hf://buckets/")
        if not isinstance(reported_id, str) or reported_id.removeprefix("hf://buckets/") != expected_id:
            raise RuntimeError("Hugging Face bucket metadata does not match configured bucket")

    verify_private_bucket(input_bucket_uri)
    verify_private_bucket(output_bucket_uri)
    with tempfile.TemporaryDirectory(prefix="msa-storage-finalize-") as temporary:
        temporary_root = Path(temporary)
        downloaded_report_path = temporary_root / "storage-probe-report.json"
        downloaded_probe_path = temporary_root / "write-readback-probe.bin"
        for remote_uri, local_path in ((report_remote_uri, downloaded_report_path), (probe_remote_uri, downloaded_probe_path)):
            try:
                subprocess.run(
                    ["hf", "buckets", "cp", remote_uri, str(local_path)], check=True,
                    capture_output=True, text=True, timeout=300,
                )
            except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                raise RuntimeError("post-completion remote storage evidence download failed") from None
        try:
            report_bytes = downloaded_report_path.read_bytes()
            probe_bytes = downloaded_probe_path.read_bytes()
            probe_report = json.loads(report_bytes.decode("utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raise RuntimeError("post-completion storage objects are missing or malformed") from None

    probe_report = _validate_storage_probe_report(
        probe_report, job_id=job_id, run_id=run_id, input_bucket_uri=input_bucket_uri,
        output_bucket_uri=output_bucket_uri, probe_remote_path=probe_remote_path,
        report_remote_path=report_remote_path,
    )
    persisted_hash = hashlib.sha256(probe_bytes).hexdigest()
    if probe_report["job_readback_sha256"] != persisted_hash:
        raise RuntimeError("storage probe job and post-job hashes differ")
    checks = dict(probe_report["checks"])
    checks.update({
        "input_private_verified": True,
        "output_private_verified": True,
        "input_bucket_scope_verified": input_bucket_uri.casefold() != output_bucket_uri.casefold(),
        "output_bucket_scope_verified": input_bucket_uri.casefold() != output_bucket_uri.casefold(),
        "output_persistence_after_termination_verified": True,
    })
    if set(checks) != set(STORAGE_REQUIRED_CHECKS) or any(value is not True for value in checks.values()):
        raise RuntimeError("storage probe did not pass every required check")
    hashes = {
        "input_sha256": probe_report["input_sha256"],
        "output_probe_sha256": probe_report["output_probe_sha256"],
        "job_readback_sha256": probe_report["job_readback_sha256"],
        "post_job_readback_sha256": persisted_hash,
    }
    report = {
        "schema_version": "msa.hf-jobs-storage-validation/1.2",
        "provider": "huggingface_jobs",
        "status": "OWNER_SESSION_REMOTE_READBACK_VERIFIED",
        "job_id": job_id,
        "run_id": run_id,
        "job_status": "COMPLETED",
        "verified_by": "owner-session",
        "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "evidence_source": "owner_session_hf_cli",
        "retrieval_method": "hf buckets cp",
        "trust_limitation": STORAGE_TRUST_LIMITATION,
        "job_id_source": "owner-recorded hf jobs run response matched by hf jobs inspect",
        "retrieved_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "remote_probe_report_uri": report_remote_uri,
        "remote_probe_binary_uri": probe_remote_uri,
        "downloaded_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "downloaded_binary_sha256": persisted_hash,
        "owner_observations": {
            "input_privacy": {"status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": input_bucket_uri},
            "output_privacy": {"status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": output_bucket_uri},
            "dedicated_scope": {
                "status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
                "method": "distinct bucket roots only; provider ACL or credential isolation is not established",
            },
        },
        "input_bucket_uri": probe_report["input_bucket_uri"],
        "input_mount_path": probe_report["input_mount_path"],
        "input_mode": probe_report["input_mode"],
        "output_bucket_uri": probe_report["output_bucket_uri"],
        "output_mount_path": probe_report["output_mount_path"],
        "output_mode": probe_report["output_mode"],
        "checks": checks,
        "hashes": hashes,
    }
    return _issue_finalized_storage_evidence(report)


class IncompleteRunError(RuntimeError):
    """Raised after an explicit INCOMPLETE checkpoint has been persisted."""


class ReadinessError(IncompleteRunError):
    """Readiness did not complete; an INCOMPLETE record was already written."""


def _validated_server_readiness(args: argparse.Namespace) -> dict[str, str]:
    if getattr(args, "direct_bucket_mode", False):
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", args.server_job_id):
            raise RuntimeError("serving job identity is malformed")
        # Direct vLLM startup receives the pinned revision as an argv option.
        # The evaluator independently polls /v1/models; no snapshot path or
        # server-resolved revision is claimed by this metadata.
        return {
            "job_id": args.server_job_id,
            "model_id": MODEL_ID,
            "pinned_revision": MODEL_REVISION,
            "served_model_alias": getattr(args, "model_alias", None) or MODEL_ID,
            "readiness_check": "GET /v1/models",
            "revision_evidence": "requested_vllm_revision_only",
        }
    encoded = os.environ.get("MSA_SERVER_READY_RECORD_B64", "")
    if not encoded:
        raise RuntimeError("validated server readiness record is required")
    try:
        raw = base64.b64decode(encoded, altchars=b"-_", validate=True)
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("server readiness record is malformed") from error
    required = {"job_id", "model_id", "pinned_revision", "resolved_revision", "served_model_alias", "readiness_check"}
    if not isinstance(value, dict) or set(value) != required:
        raise RuntimeError("server readiness record has an unexpected field set")
    if any(not isinstance(value[key], str) or not value[key].strip() for key in required):
        raise RuntimeError("server readiness record contains an invalid field")
    if value["job_id"] != args.server_job_id:
        raise RuntimeError("readiness record server job ID does not match evaluator input")
    if value["model_id"] != MODEL_ID or value["pinned_revision"] != MODEL_REVISION:
        raise RuntimeError("readiness record model identity or pinned revision mismatch")
    if value["resolved_revision"] != MODEL_REVISION:
        raise RuntimeError("server-side resolved model revision differs from the pinned revision")
    if value["served_model_alias"] != MODEL_ID or value["readiness_check"] != "GET /v1/models":
        raise RuntimeError("readiness record does not confirm the expected model alias")
    if os.environ.get("MSA_SERVER_RESOLVED_REVISION", "") != value["resolved_revision"]:
        raise RuntimeError("resolved revision metadata conflicts with the readiness record")
    return value


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", help="local model-input JSONL (test/local mode)")
    source.add_argument("--evaluation-bucket-id", help="private evaluation bucket ID")
    parser.add_argument("--evaluation-prefix", default="baseline_a_preparation_v4")
    parser.add_argument("--oracles")
    parser.add_argument("--index")
    parser.add_argument("--output-bucket-id", default=os.environ.get("MSA_OUTPUT_BUCKET_ID", ""))
    parser.add_argument("--output-prefix", default="baseline-a/runs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-kind", choices=("base", "lora"), default="base")
    parser.add_argument("--training-manifest-sha256")
    parser.add_argument("--training-run-id")
    parser.add_argument("--expected-training-metadata-sha256")
    parser.add_argument("--model-alias")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--server-job-id", required=True)
    return parser.parse_args()


def _client_factory(base_url: str) -> Any:
    # Import only in the remote job so offline unit tests need no SDK install.
    from openai import AsyncOpenAI
    return AsyncOpenAI(
        base_url=base_url,
        api_key="private-hf-jobs-network",
        max_retries=0,
        timeout=10.0,
    )


async def _wait_until_ready(
    client: Any, *, expected_model: str = MODEL_ID, timeout: float,
    clock: Callable[[], float], sleep: Callable[[float], Any],
) -> None:
    deadline = clock() + timeout
    last_error = "no readiness response"
    while clock() < deadline:
        remaining = deadline - clock()
        try:
            response = await asyncio.wait_for(client.models.list(), timeout=min(10.0, remaining))
            if expected_model in {item.id for item in response.data}:
                return
            last_error = "expected model alias absent from /v1/models"
        except Exception as error:
            last_error = type(error).__name__
        await sleep(min(READINESS_POLL_SECONDS, max(0.0, deadline - clock())))
    raise RuntimeError(f"private model endpoint did not become ready within {timeout:.0f}s ({last_error})")


async def _run(
    args: argparse.Namespace,
    *,
    client_factory: Callable[[str], Any] = _client_factory,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], Any] = asyncio.sleep,
) -> None:
    run_id = validate_run_id(args.run_id)
    args.direct_bucket_mode = bool(getattr(args, "evaluation_bucket_id", None))
    # Keep a provider job ID only when the runtime actually supplies it. The
    # unique output location comes from the controller-provided run ID.
    evaluator_job_id = os.environ.get("HF_JOB_ID") or None
    if not args.server_job_id.strip():
        raise RuntimeError("the serving job identity is required")
    local_run_root: Path | None = None
    if args.direct_bucket_mode:
        if not args.output_bucket_id:
            raise RuntimeError("MSA_OUTPUT_BUCKET_ID is required for direct result persistence")
        local_run_root = Path(tempfile.mkdtemp(prefix="msa-baseline-a-")) / "runs"
    output = reserve_run_output_directory(run_id, local_run_root or OUTPUT_ROOT)
    try:
        server_readiness = _validated_server_readiness(args)
    except RuntimeError as error:
        failure = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "run_id": run_id,
            "model_id": MODEL_ID,
            "split": "validation",
            "status": "INCOMPLETE",
            "finalized": True,
            "completion": {
                "expected_case_count": 42, "completed_case_count": 0,
                "unprocessed_case_count": 42, "stop_reason": "server_readiness_identity_invalid",
            },
            "results": [],
            "run_metadata": {
                "model_revision": MODEL_REVISION,
                "server_job_id": args.server_job_id,
                "evaluator_job_id": evaluator_job_id,
                "evaluator_version": EVALUATOR_VERSION,
            },
        }
        _atomic_minimal_failure(
            failure, output / "baseline_a_results.json", output / "baseline_a_report.md"
        )
        raise IncompleteRunError("server readiness identity verification failed") from error

    if args.direct_bucket_mode:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9_-]{0,95}", args.evaluation_bucket_id):
            raise RuntimeError("evaluation bucket identity is malformed")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._/-]*", args.evaluation_prefix) or ".." in args.evaluation_prefix.split("/"):
            raise RuntimeError("evaluation object prefix is malformed")
        local_bundle = output.parent.parent / "verified-input"
        remote_to_local = {
            f"{args.evaluation_prefix.rstrip('/')}/{relative}": local_bundle / relative
            for relative in V4_EVALUATION_OBJECTS
        }
        downloaded = download_verified_files(
            args.evaluation_bucket_id,
            remote_to_local,
            {f"{args.evaluation_prefix.rstrip('/')}/{relative}": digest for relative, digest in V4_EVALUATION_OBJECTS.items()},
        )
        args.input = str(downloaded[f"{args.evaluation_prefix.rstrip('/')}/model_input_bundle/requests.jsonl"])
        args.oracles = str(downloaded[f"{args.evaluation_prefix.rstrip('/')}/evaluator_private/records.jsonl"])
        args.index = str(downloaded[f"{args.evaluation_prefix.rstrip('/')}/evaluator_private/index.json"])
    if not all(isinstance(getattr(args, key, None), str) and getattr(args, key) for key in ("input", "oracles", "index")):
        raise RuntimeError("all three validation bundle paths are required")
    cases, index = load_validation_only_cases(args.input, args.oracles, args.index)
    if len(cases) != 42 or index["split"] != "validation":
        raise RuntimeError("refusing to run anything other than the isolated 42-row validation bundle")

    model_alias = getattr(args, "model_alias", None) or MODEL_ID
    training = None
    if args.checkpoint_kind == "lora":
        if not args.direct_bucket_mode or not args.training_run_id or not args.expected_training_metadata_sha256:
            raise RuntimeError("LoRA evaluation requires a verified remote training metadata object")
        if not re.fullmatch(r"msa-baseline-a-sft-[0-9a-f]{32}", args.training_run_id):
            raise RuntimeError("training run ID is malformed")
        metadata_path = output.parent.parent / "training_metadata.json"
        metadata_object = f"baseline-a/training/{args.training_run_id}/msa_training_metadata.json"
        metadata_files = download_verified_files(
            args.output_bucket_id,
            {metadata_object: metadata_path},
            {metadata_object: args.expected_training_metadata_sha256},
        )
        training = json.loads(metadata_files[metadata_object].read_text(encoding="utf-8"))
        training_ids = training.get("training_example_ids")
        training_families = training.get("training_family_ids")
        if (
            training.get("schema_version") != "msa.baseline-a-training-run/1.0"
            or training.get("checkpoint_kind") != "lora"
            or training.get("model_id") != MODEL_ID
            or training.get("model_revision") != MODEL_REVISION
            or training.get("split_eligibility_manifest_file_sha256") != "55c9a746e849228e6bf730de60a2de3a6ba3695d9b5e51eb5b33eeb8e4699c39"
            or training.get("split_eligibility_manifest_digest") != "d105ef8423d88d670c2a0ddd76ec7aa804b054bd7397991b93cefbe36d10c4cf"
            or training.get("training_row_count") != 126
            or training.get("adapter_rank") != 64
            or not isinstance(training.get("adapter_files"), dict)
            or "adapter_config.json" not in training["adapter_files"]
            or not any(name in training["adapter_files"] for name in ("adapter_model.safetensors", "adapter_model.bin"))
            or not isinstance(training_ids, list) or len(training_ids) != 126 or len(set(training_ids)) != 126
            or not isinstance(training_families, list) or not training_families
            or len(set(training_families)) != len(training_families)
        ):
            raise RuntimeError("training metadata does not establish approved 126-row LoRA provenance")
        if set(training_families) & set(index.get("expected_family_ids", [])):
            raise RuntimeError("training family lineage overlaps the validation split")
        calculated_training_digest = hashlib.sha256(canonical_json({
            "example_ids": sorted(training_ids), "family_ids": sorted(training_families),
        }).encode("utf-8")).hexdigest()
        if (
            calculated_training_digest != training.get("training_manifest_sha256")
            or (args.training_manifest_sha256 and args.training_manifest_sha256 != calculated_training_digest)
        ):
            raise RuntimeError("training metadata identity digest is inconsistent")
        for case in cases:
            if case.family_id in set(training_families):
                raise RuntimeError("validation family overlaps the training manifest")
        cases = [replace(case, training_manifest_sha256=calculated_training_digest) for case in cases]
        if model_alias != "msa-baseline-a-lora":
            raise RuntimeError("LoRA model alias must use the fixed Baseline A adapter identifier")

    # The serving job is reachable only over the private Jobs network group.
    # A non-secret placeholder satisfies the OpenAI client; no credential is
    # printed, persisted, or passed to the model as conversation content.
    resolved_revision = server_readiness.get("resolved_revision")
    client: Any | None = None

    config = EvaluationConfig(
        model_id=model_alias,
        checkpoint_kind=args.checkpoint_kind,
        run_id=run_id,
        seed=args.seed,
        model_revision=MODEL_REVISION,
        provider="Hugging Face Jobs / private vLLM endpoint",
        endpoint_identity=f"hf-job:{args.server_job_id}:private-network:vllm:8000",
        tokenizer_template_revision=MODEL_REVISION,
        evaluator_version=EVALUATOR_VERSION,
        base_model_id=MODEL_ID if args.checkpoint_kind == "lora" else None,
        base_model_revision=MODEL_REVISION if args.checkpoint_kind == "lora" else None,
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
        request_timeout=180.0,
        max_tool_rounds=5,
    )
    json_path = output / "baseline_a_results.json"
    report_path = output / "baseline_a_report.md"
    latest: dict[str, Any] | None = None
    deadline = clock() + EVALUATION_BUDGET_SECONDS

    def persist(result: dict[str, Any]) -> None:
        nonlocal latest
        if resolved_revision is not None:
            result["run_metadata"]["server_resolved_model_revision"] = resolved_revision
        else:
            result["run_metadata"]["server_requested_model_revision"] = MODEL_REVISION
            result["run_metadata"]["server_revision_evidence"] = "requested_vllm_revision_only"
        result["run_metadata"]["server_job_id"] = args.server_job_id
        result["run_metadata"]["evaluator_job_id"] = evaluator_job_id
        result["run_metadata"]["evaluation_budget_seconds"] = EVALUATION_BUDGET_SECONDS
        result["run_metadata"]["seed"] = config.seed
        result["run_metadata"]["checkpoint_kind"] = config.checkpoint_kind
        result["run_metadata"]["model_alias"] = model_alias
        if training is not None:
            result["run_metadata"]["adapter_identity"] = {
                "training_run_id": training["run_id"],
                "training_metadata_sha256": args.expected_training_metadata_sha256,
                "adapter_files": training["adapter_files"],
                "adapter_rank": training["adapter_rank"],
                "base_model_id": training["model_id"],
                "base_model_revision": training["model_revision"],
                "served_model_alias": model_alias,
            }
        latest = json.loads(json.dumps(result))
        if "aggregates" in result:
            write_result_files(result, json_path, report_path)
        else:
            _atomic_minimal_failure(result, json_path, report_path)
        if args.direct_bucket_mode:
            remote_prefix = f"{args.output_prefix.rstrip('/')}/{run_id}"
            verified_hashes = upload_and_verify_files(
                args.output_bucket_id,
                remote_prefix,
                {json_path.name: json_path, report_path.name: report_path},
            )
            if (
                result.get("status") == "COMPLETE"
                and result.get("split") == "validation"
                and result.get("completion", {}).get("expected_case_count") == 42
                and result.get("completion", {}).get("completed_case_count") == 42
                and result.get("completion", {}).get("unprocessed_case_count") == 0
            ):
                by_name = {Path(remote).name: digest for remote, digest in verified_hashes.items()}
                if set(by_name) != {"baseline_a_results.json", "baseline_a_report.md"}:
                    raise RuntimeError("remote result upload did not verify the exact final artifact set")
                print("MSA_BASELINE_A_RESULTS_PERSISTED " + json.dumps({
                    "schema_version": "msa.baseline-a-persisted-results/1.0",
                    "run_id": run_id,
                    "split": "validation",
                    "status": "COMPLETE",
                    "expected_case_count": 42,
                    "completed_case_count": 42,
                    "unprocessed_case_count": 0,
                    "remote_prefix": remote_prefix,
                    "files_sha256": by_name,
                }, sort_keys=True), flush=True)

    latest = {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "run_id": config.run_id,
        "model_id": MODEL_ID,
        "split": "validation",
        "status": "RUNNING",
        "finalized": False,
        "completion": {
            "expected_case_count": len(cases), "completed_case_count": 0,
            "unprocessed_case_count": len(cases), "stop_reason": "readiness_pending",
        },
        "results": [],
        "run_metadata": {
            "model_revision": MODEL_REVISION,
            "server_resolved_model_revision": resolved_revision,
            "server_requested_model_revision": MODEL_REVISION if resolved_revision is None else None,
            "server_job_id": args.server_job_id,
            "server_served_model_alias": server_readiness["served_model_alias"],
            "server_readiness_check": server_readiness["readiness_check"],
            "evaluator_job_id": evaluator_job_id,
            "provider": config.provider,
            "endpoint_identity": config.endpoint_identity,
            "tokenizer_template_revision": MODEL_REVISION,
            "evaluator_version": EVALUATOR_VERSION,
            "dataset_fingerprint": dataset_fingerprint(cases),
            "evaluation_budget_seconds": EVALUATION_BUDGET_SECONDS,
            "max_request_timeout_seconds": 180,
            "max_completion_rounds_per_case": 6,
        },
    }
    persist(latest)
    if resolved_revision is not None and resolved_revision != MODEL_REVISION:
        latest["status"] = "INCOMPLETE"
        latest["finalized"] = True
        latest["completion"]["stop_reason"] = "server_revision_mismatch"
        persist(latest)
        raise IncompleteRunError("server-side resolved model revision differs from the pinned revision")

    try:
        client = client_factory(args.base_url)
    except BaseException:
        latest["status"] = "INCOMPLETE"
        latest["finalized"] = True
        latest["completion"]["stop_reason"] = "client_initialization_failed"
        persist(latest)
        raise

    def remaining_request_timeout() -> float:
        return max(0.0, min(180.0, deadline - clock() - PERSISTENCE_RESERVE_SECONDS))

    def stop_reason() -> str | None:
        if remaining_request_timeout() <= 0:
            return "evaluation_budget_exhausted_before_next_case"
        return None

    loop = asyncio.get_running_loop()
    current_task = asyncio.current_task()
    if current_task is not None:
        try:
            loop.add_signal_handler(signal.SIGTERM, current_task.cancel)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
    try:
        try:
            await _wait_until_ready(
                client, expected_model=model_alias,
                timeout=READINESS_TIMEOUT_SECONDS, clock=clock, sleep=sleep
            )
        except Exception as error:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest["completion"]["stop_reason"] = "server_readiness_failed"
            latest["run_metadata"]["readiness_error_type"] = type(error).__name__
            persist(latest)
            raise ReadinessError("server readiness failed; evaluator did not submit completion requests") from error

        def persist_checkpoint(result: dict[str, Any]) -> None:
            if resolved_revision is not None:
                result["run_metadata"]["server_resolved_model_revision"] = resolved_revision
            else:
                result["run_metadata"]["server_requested_model_revision"] = MODEL_REVISION
                result["run_metadata"]["server_revision_evidence"] = "requested_vllm_revision_only"
            result["run_metadata"]["server_job_id"] = args.server_job_id
            result["run_metadata"]["evaluator_job_id"] = evaluator_job_id
            result["run_metadata"]["evaluation_budget_seconds"] = EVALUATION_BUDGET_SECONDS
            persist(result)

        result = await evaluate_cases(
            cases,
            config,
            halo_chat_completion_callable(client),
            progress_callback=persist_checkpoint,
            stop_reason=stop_reason,
            request_timeout_provider=remaining_request_timeout,
            stop_on_incomplete=True,
        )
        persist_checkpoint(result)
        if result["status"] != "COMPLETE" or result["completion"]["completed_case_count"] != 42:
            raise IncompleteRunError("Baseline A is INCOMPLETE; refusing successful job completion")
    except asyncio.CancelledError:
        if latest is not None:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest.setdefault("completion", {})["stop_reason"] = "job_interrupted"
            try:
                persist(latest)
            except Exception:
                pass
        raise
    except IncompleteRunError:
        # Incomplete-run errors are already persisted and must remain failures.
        raise
    except BaseException:
        if latest is not None:
            latest["status"] = "INCOMPLETE"
            latest["finalized"] = True
            latest.setdefault("completion", {})["stop_reason"] = "evaluator_interrupted"
            try:
                persist(latest)
            except Exception:
                pass
        raise
    finally:
        try:
            loop.remove_signal_handler(signal.SIGTERM)
        except (NotImplementedError, RuntimeError, ValueError):
            pass
        if client is not None:
            await client.close()


def _atomic_minimal_failure(result: dict[str, Any], json_path: Path, report_path: Path) -> None:
    _atomic_write_text(json_path, json.dumps(result, indent=2) + "\n")
    completion = result.get("completion", {})
    message = completion.get("stop_reason", "run has not completed")
    _atomic_write_text(
        report_path,
        f"# Minimum Safe Action evaluation\n\nStatus: {result.get('status', 'INCOMPLETE')}\n\n"
        f"Completed cases: {completion.get('completed_case_count', 0)} / {completion.get('expected_case_count', 0)}\n\n"
        f"Stop reason: {message}\n",
    )


def main(argv: list[str] | None = None) -> None:
    values = list(sys.argv[1:] if argv is None else argv)
    if values and values[0] == "--finalize-storage-validation":
        parser = argparse.ArgumentParser()
        parser.add_argument("--finalize-storage-validation", action="store_true")
        parser.add_argument("--run-id", required=True)
        parser.add_argument("--job-id", required=True, help="ID returned by hf jobs run for this storage probe")
        parsed = parser.parse_args(values)
        evidence = finalize_storage_validation(run_id=parsed.run_id, expected_job_id=parsed.job_id)
        print(json.dumps(evidence.report, sort_keys=True))
        return
    if values and values[0] == "--storage-validation-only":
        parser = argparse.ArgumentParser()
        parser.add_argument("--storage-validation-only", action="store_true")
        parser.add_argument("--input", required=True)
        parser.add_argument("--expected-input-sha256", required=True)
        parser.add_argument("--output-root", default=str(STORAGE_VALIDATION_ROOT))
        parser.add_argument("--run-id", required=True)
        parsed = parser.parse_args(values)
        source = Path(parsed.input).resolve(strict=True)
        output_root = Path(parsed.output_root).resolve(strict=False)
        if not source.is_relative_to(Path("/msa/input").resolve()):
            raise RuntimeError("storage probe input must be inside the read-only input mount")
        if output_root != STORAGE_VALIDATION_ROOT.resolve(strict=False):
            raise RuntimeError("storage probe output root must match the configured dedicated prefix")
        report = run_storage_mount_probe(
            source, output_root, run_id=parsed.run_id,
            expected_input_sha256=parsed.expected_input_sha256,
        )
        print(json.dumps(report, sort_keys=True))
        return
    asyncio.run(_run(_args()))


if __name__ == "__main__":
    main()
