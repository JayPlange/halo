"""Failure-safe local controller for the prepared two-job HF Baseline A plan.

This module is only executed after a separate launch approval. It never retries,
changes flavor, or submits the evaluator until the exact server-ready marker is
observed in the server job logs.
"""

from __future__ import annotations

import json
import base64
import hashlib
from copy import deepcopy
import os
import re
import shutil
import subprocess
import time
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from .baseline_a_server import MODEL_ID, MODEL_REVISION, READY_PREFIX
from .baseline_a_job import finalize_storage_validation
from .image_build.image_evidence import (
    ImageEvidenceError, VerifiedImageBuildEvidence,
    retrieve_verified_image_evidence, validate_spec_evidence_binding,
)
from .evaluation_harness import EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, SCORING_VERSION, SIMULATOR_VERSION
from .validation_bundle import (
    EXPECTED_VALIDATION_COUNT, INPUT_BUNDLE_PREFIX,
    INPUT_MOUNT_PATH, OUTPUT_MOUNT_PATH, OUTPUT_PREFIX, PILOT_DATASET_IDENTIFIER,
    PREPARATION_MOUNT_ROOT, STORAGE_VALIDATION_CHECKS,
    STORAGE_VALIDATION_SCHEMA, STORAGE_VERIFIED_STATUS, STORAGE_TRUST_LIMITATION,
    DIRECT_BUCKET_MODE, DIRECT_BUCKET_STATUS, V4_EVALUATION_OBJECTS,
    FinalizedStorageEvidence, _is_finalized_storage_evidence, validate_external_configuration,
)

READINESS_TIMEOUT_SECONDS = 9 * 60
POLL_SECONDS = 5
EVALUATOR_MONITOR_TIMEOUT_SECONDS = 70 * 60  # 10m scheduling + 60m job timeout.
CANCEL_CONFIRM_TIMEOUT_SECONDS = 30
MAX_CANCEL_REQUESTS_PER_JOB = 2
TERMINAL_FAILURES = {"FAILED", "ERROR", "CANCELLED", "CANCELED", "TIMED_OUT", "TIMEOUT", "STOPPED"}
TERMINAL_SUCCESS = {"COMPLETED", "SUCCEEDED", "SUCCESS"}
CANCELLED_STATUSES = {"CANCELLED", "CANCELED"}
RUN_ID_PATTERN = re.compile(r"msa-baseline-a-[0-9a-f]{32}\Z")
IMAGE_DIGEST_PATTERN = re.compile(r"sha256:[0-9a-f]{64}\Z")
BUCKET_URI_PATTERN = re.compile(r"hf://buckets/([A-Za-z0-9][A-Za-z0-9_-]{0,95})/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
DIRECT_RESULT_MARKER = "MSA_BASELINE_A_RESULTS_PERSISTED "
PREFIX_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*\Z")


def verify_direct_bucket_privacy(
    input_bucket_uri: str, output_bucket_uri: str, *, hf_executable: str = "hf",
    run: Callable[..., Any] = subprocess.run,
) -> None:
    """Require owner-session metadata to confirm the exact input/output buckets are private."""
    if input_bucket_uri == output_bucket_uri:
        raise JobControlError("direct-bucket input and output roots must be distinct")
    for uri in (input_bucket_uri, output_bucket_uri):
        validate_bucket_uri(uri)
        try:
            completed = run(
                [hf_executable, "buckets", "info", "--json", uri],
                capture_output=True, text=True, check=True, timeout=60,
            )
            value = json.loads(completed.stdout)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            raise JobControlError("owner-session bucket privacy query failed") from None
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        expected_id = uri.removeprefix("hf://buckets/")
        reported_id = value.get("id", value.get("bucket_id")) if isinstance(value, dict) else None
        if (
            not isinstance(value, dict) or value.get("private") is not True
            or not isinstance(reported_id, str)
            or reported_id.removeprefix("hf://buckets/") != expected_id
        ):
            raise JobControlError("configured direct-bucket identity or private status was not confirmed")


def _direct_result_marker(log_text: str) -> dict[str, Any]:
    rows = [line[len(DIRECT_RESULT_MARKER):] for line in log_text.splitlines() if line.startswith(DIRECT_RESULT_MARKER)]
    if len(rows) != 1:
        raise JobControlError("completed evaluator did not emit exactly one result-persistence marker")
    try:
        value = json.loads(rows[0], object_pairs_hook=_reject_duplicate_json_keys)
    except (TypeError, ValueError, json.JSONDecodeError):
        raise JobControlError("evaluator result-persistence marker is malformed") from None
    required = {
        "schema_version", "run_id", "split", "status", "expected_case_count",
        "completed_case_count", "unprocessed_case_count", "remote_prefix", "files_sha256",
    }
    if not isinstance(value, dict) or set(value) != required:
        raise JobControlError("evaluator result-persistence marker has an unexpected schema")
    return value


def _sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_direct_bucket_results(
    *, job_id: str, inspected_job_id: str, expected_server_job_id: str,
    run_id: str, job_status: str, log_text: str,
    private_io: dict[str, Any],
    hf_executable: str = "hf", run: Callable[..., Any] = subprocess.run,
) -> dict[str, Any]:
    """Independently retrieve the exact completed run artifacts and verify their hashes."""
    validate_run_id(run_id)
    _input_storage, output_storage = validate_direct_bucket_configuration(private_io)
    direct = private_io["direct_bucket_configuration"]
    output_bucket_uri = output_storage["bucket_uri"]
    output_prefix = direct["output_prefix"]
    expected_dataset_fingerprint = direct["dataset_fingerprint"]
    validate_bucket_uri(output_bucket_uri)
    _validate_prefix(output_prefix, OUTPUT_PREFIX, "Baseline A output")
    if not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{24,32}", job_id):
        raise JobControlError("completed evaluator job identity is malformed")
    if inspected_job_id != job_id:
        raise JobControlError("result readback inspection does not match the exact submitted evaluator job")
    if job_status != "COMPLETED":
        raise JobControlError("direct-bucket results require the evaluator job to be COMPLETED")
    marker = _direct_result_marker(log_text)
    expected_prefix = f"{output_prefix.rstrip('/')}/{run_id}"
    expected_files = {"baseline_a_results.json", "baseline_a_report.md"}
    file_hashes = marker.get("files_sha256")
    if (
        marker.get("schema_version") != "msa.baseline-a-persisted-results/1.0"
        or marker.get("run_id") != run_id or marker.get("split") != "validation"
        or marker.get("status") != "COMPLETE"
        or marker.get("expected_case_count") != EXPECTED_VALIDATION_COUNT
        or marker.get("completed_case_count") != EXPECTED_VALIDATION_COUNT
        or marker.get("unprocessed_case_count") != 0
        or marker.get("remote_prefix") != expected_prefix
        or not isinstance(file_hashes, dict) or set(file_hashes) != expected_files
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in file_hashes.values())
    ):
        raise JobControlError("evaluator persistence marker does not certify the exact complete 42-case run")
    with tempfile.TemporaryDirectory(prefix="msa-baseline-a-readback-") as temporary:
        root = Path(temporary)
        for name in sorted(expected_files):
            remote_uri = f"{output_bucket_uri}/{expected_prefix}/{name}"
            local_path = root / name
            try:
                run(
                    [hf_executable, "buckets", "cp", remote_uri, str(local_path)],
                    capture_output=True, text=True, check=True, timeout=300,
                )
            except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
                raise JobControlError("post-completion result readback failed") from None
            if not local_path.is_file() or _sha256_path(local_path) != file_hashes[name]:
                raise JobControlError("independently retrieved result hash does not match the completed job marker")
        result_path = root / "baseline_a_results.json"
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"), object_pairs_hook=_reject_duplicate_json_keys)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
            raise JobControlError("independently retrieved result file is malformed") from None
        run_metadata = result.get("run_metadata") if isinstance(result, dict) else None
        completion = result.get("completion") if isinstance(result, dict) else None
        if (
            not isinstance(result, dict) or result.get("schema_version") != EVALUATION_SCHEMA_VERSION
            or result.get("run_id") != run_id or result.get("split") != "validation"
            or result.get("status") != "COMPLETE" or result.get("finalized") is not True
            or not isinstance(completion, dict)
            or completion.get("expected_case_count") != EXPECTED_VALIDATION_COUNT
            or completion.get("completed_case_count") != EXPECTED_VALIDATION_COUNT
            or completion.get("unprocessed_case_count") != 0
            or not isinstance(result.get("results"), list)
            or len(result["results"]) != EXPECTED_VALIDATION_COUNT
            or not isinstance(run_metadata, dict)
            or run_metadata.get("checkpoint_kind") != "base" or run_metadata.get("seed") != 42
            or run_metadata.get("evaluator_job_id") != job_id
            or run_metadata.get("server_job_id") != expected_server_job_id
            or run_metadata.get("dataset_fingerprint") != expected_dataset_fingerprint
        ):
            raise JobControlError("independently retrieved result is not the complete base validation evaluation")
        return {
            "job_id": job_id, "job_status": job_status, "run_id": run_id,
            "output_bucket_uri": output_bucket_uri, "remote_prefix": expected_prefix,
            "files_sha256": dict(file_hashes), "verified_case_count": EXPECTED_VALIDATION_COUNT,
        }
def _verify_storage_validation(
    private_io: dict[str, Any], storage_evidence: FinalizedStorageEvidence | None,
) -> dict[str, Any]:
    """Require the in-process result of successful owner-session remote finalization."""
    if not _is_finalized_storage_evidence(storage_evidence):
        raise JobControlError("storage evidence must come from successful owner-session finalization")
    wrapper = private_io.get("storage_verification")
    if (
        not isinstance(wrapper, dict)
        or set(wrapper) != {"status", "report"}
        or wrapper.get("status") != STORAGE_VERIFIED_STATUS
    ):
        raise JobControlError("completed HF Jobs storage validation is required")
    report = wrapper.get("report")
    input_storage = private_io.get("input_storage")
    output_storage = private_io.get("output_storage")
    if not isinstance(report, dict) or not isinstance(input_storage, dict) or not isinstance(output_storage, dict):
        raise JobControlError("HF Jobs storage validation report or storage configuration is missing")
    if report != storage_evidence.report:
        raise JobControlError("serialized storage report differs from owner-session finalization result")
    input_uri = validate_bucket_uri(input_storage.get("bucket_uri"))
    output_uri = validate_bucket_uri(output_storage.get("bucket_uri"))
    checks = report.get("checks")
    hashes = report.get("hashes")
    run_id = report.get("run_id")
    observations = report.get("owner_observations")
    probe_root = f"{output_uri}/baseline-a/storage-validation/{run_id}"
    if (
        set(report) != {
            "schema_version", "provider", "status", "job_id", "run_id", "job_status", "verified_by", "verified_at_utc",
            "evidence_source", "retrieval_method", "retrieved_at_utc", "remote_probe_report_uri",
            "remote_probe_binary_uri", "downloaded_report_sha256", "downloaded_binary_sha256", "owner_observations",
            "trust_limitation", "job_id_source",
            "input_bucket_uri", "input_mount_path", "input_mode", "output_bucket_uri",
            "output_mount_path", "output_mode", "checks", "hashes",
        }
        or report.get("schema_version") != STORAGE_VALIDATION_SCHEMA
        or report.get("provider") != "huggingface_jobs"
        or report.get("status") != STORAGE_VERIFIED_STATUS
        or not isinstance(report.get("job_id"), str)
        or not re.fullmatch(r"[0-9a-f]{24,32}", report["job_id"])
        or report.get("job_status") != "COMPLETED"
        or not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id)
        or report.get("evidence_source") != "owner_session_hf_cli"
        or report.get("retrieval_method") != "hf buckets cp"
        or report.get("trust_limitation") != STORAGE_TRUST_LIMITATION
        or report.get("job_id_source") != "owner-recorded hf jobs run response matched by hf jobs inspect"
        or report.get("remote_probe_report_uri") != f"{probe_root}/storage-probe-report.json"
        or report.get("remote_probe_binary_uri") != f"{probe_root}/write-readback-probe.bin"
        or not isinstance(report.get("retrieved_at_utc"), str)
        or not isinstance(report.get("downloaded_report_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", report["downloaded_report_sha256"])
        or not isinstance(report.get("downloaded_binary_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", report["downloaded_binary_sha256"])
        or not isinstance(report.get("verified_by"), str)
        or not report["verified_by"].strip()
        or not isinstance(report.get("verified_at_utc"), str)
        or report.get("input_bucket_uri") != input_uri
        or report.get("input_mount_path") != INPUT_MOUNT_PATH
        or report.get("input_mode") != "ro"
        or report.get("output_bucket_uri") != output_uri
        or report.get("output_mount_path") != OUTPUT_MOUNT_PATH
        or report.get("output_mode") != "rw"
        or not isinstance(checks, dict)
        or set(checks) != set(STORAGE_VALIDATION_CHECKS)
        or any(checks.get(name) is not True for name in STORAGE_VALIDATION_CHECKS)
        or not isinstance(hashes, dict)
        or set(hashes) != {"input_sha256", "output_probe_sha256", "job_readback_sha256", "post_job_readback_sha256"}
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values())
        or hashes["output_probe_sha256"] != hashes["job_readback_sha256"]
        or hashes["output_probe_sha256"] != hashes["post_job_readback_sha256"]
        or report.get("downloaded_binary_sha256") != hashes.get("post_job_readback_sha256")
        or not isinstance(observations, dict)
        or set(observations) != {"input_privacy", "output_privacy", "dedicated_scope"}
        or observations.get("input_privacy") != {
            "status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": input_uri,
        }
        or observations.get("output_privacy") != {
            "status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": output_uri,
        }
        or observations.get("dedicated_scope") != {
            "status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
            "method": "distinct bucket roots only; provider ACL or credential isolation is not established",
        }
    ):
        raise JobControlError("HF Jobs storage validation report is incomplete or inconsistent")
    return report


def validate_run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise JobControlError("run identifier must be a unique controller-generated Baseline A UUID")
    return run_id


def validate_bucket_uri(source: Any) -> str:
    if not isinstance(source, str) or not BUCKET_URI_PATTERN.fullmatch(source):
        raise JobControlError("storage bucket URI is missing, malformed, or contains unresolved placeholders")
    return source


def validate_direct_bucket_configuration(private_io: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate the explicit direct-transfer contract without claiming runtime access."""
    direct = private_io.get("direct_bucket_configuration")
    input_storage, output_storage = private_io.get("input_storage"), private_io.get("output_storage")
    if not isinstance(direct, dict) or not isinstance(input_storage, dict) or not isinstance(output_storage, dict):
        raise JobControlError("direct bucket mode configuration is missing")
    expected_keys = {
        "schema_version", "evaluation_bucket_uri", "evaluation_prefix", "evaluation_split",
        "expected_count", "file_sha256", "output_bucket_uri", "output_prefix", "dataset_fingerprint",
        "secret_name", "secret_scope", "result_files",
    }
    if set(direct) != expected_keys or direct.get("schema_version") != "msa.baseline-a-direct-bucket/1.0":
        raise JobControlError("direct bucket configuration schema is invalid")
    try:
        input_uri = validate_bucket_uri(input_storage.get("bucket_uri"))
        output_uri = validate_bucket_uri(output_storage.get("bucket_uri"))
        configured = validate_external_configuration()
    except Exception as error:
        raise JobControlError("direct bucket identities are missing or malformed") from error
    if (
        input_uri != configured["input_bucket_uri"] or output_uri != configured["output_bucket_uri"]
        or input_uri.casefold() == output_uri.casefold()
        or direct.get("evaluation_bucket_uri") != input_uri
        or direct.get("output_bucket_uri") != output_uri
        or direct.get("evaluation_prefix") != INPUT_BUNDLE_PREFIX
        or direct.get("evaluation_split") != "validation"
        or direct.get("expected_count") != EXPECTED_VALIDATION_COUNT
        or direct.get("file_sha256") != V4_EVALUATION_OBJECTS
        or direct.get("output_prefix") != OUTPUT_PREFIX
        or direct.get("secret_name") != "HF_TOKEN"
        or direct.get("secret_scope") != "evaluator_job_only"
        or direct.get("result_files") != ["baseline_a_results.json", "baseline_a_report.md"]
        or not isinstance(direct.get("dataset_fingerprint"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", direct["dataset_fingerprint"])
    ):
        raise JobControlError("direct bucket configuration differs from the approved validation and output contract")
    if (
        input_storage.get("prefix") != INPUT_BUNDLE_PREFIX
        or input_storage.get("mount_path") is not None
        or input_storage.get("mode") != "direct_api"
        or input_storage.get("privacy_status") != "UNVERIFIED"
        or input_storage.get("bucket_scope_status") != "UNVERIFIED"
        or input_storage.get("dataset_identifier") != PILOT_DATASET_IDENTIFIER
        or input_storage.get("bundle_identifier") != "baseline_a_preparation_v4"
        or output_storage.get("prefix") != OUTPUT_PREFIX
        or output_storage.get("mount_path") is not None
        or output_storage.get("mode") != "direct_api"
        or output_storage.get("privacy_status") != "UNVERIFIED"
        or output_storage.get("bucket_scope_status") != "UNVERIFIED"
        or private_io.get("execution_mode") != DIRECT_BUCKET_MODE
        or private_io.get("storage_status") != DIRECT_BUCKET_STATUS
        or private_io.get("storage_verification") != {"status": DIRECT_BUCKET_STATUS, "report": None}
        or private_io.get("evaluator_job_mounts") != []
        or private_io.get("server_job_mounts") != []
    ):
        raise JobControlError("direct bucket mode must remain explicit, unmounted, and unverified until runtime checks pass")
    return input_storage, output_storage


def _validate_prefix(value: Any, expected: str, label: str) -> str:
    if (
        not isinstance(value, str)
        or value != expected
        or not PREFIX_PATTERN.fullmatch(value)
        or any(part in {"", ".", ".."} for part in value.split("/"))
    ):
        raise JobControlError(f"{label} prefix does not match the fixed Baseline A scope")
    return value


def validate_storage_configuration(
    private_io: dict[str, Any], storage_evidence: FinalizedStorageEvidence | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate one explicit storage mode; never fall back between mount and direct API modes."""
    mode = private_io.get("execution_mode", "mount")
    if mode == DIRECT_BUCKET_MODE:
        if storage_evidence is not None:
            raise JobControlError("mount evidence cannot be substituted for direct bucket API checks")
        return validate_direct_bucket_configuration(private_io)
    if mode != "mount":
        raise JobControlError("storage execution mode is missing or unsupported")
    input_storage = private_io.get("input_storage")
    output_storage = private_io.get("output_storage")
    if not all(isinstance(item, dict) for item in (input_storage, output_storage)):
        raise JobControlError("separate input and output storage records are required")

    input_uri = validate_bucket_uri(input_storage.get("bucket_uri"))
    output_uri = validate_bucket_uri(output_storage.get("bucket_uri"))
    configured = validate_external_configuration()
    if input_uri != configured["input_bucket_uri"] or output_uri != configured["output_bucket_uri"]:
        raise JobControlError("prepared storage URIs differ from the validated external configuration")
    if input_uri.casefold() == output_uri.casefold():
        raise JobControlError("input and output must use separate bucket namespaces")
    if (
        input_storage.get("mount_path") != INPUT_MOUNT_PATH
        or input_storage.get("mode") != "ro"
        or input_storage.get("privacy_status") != "OWNER_OBSERVED_PRIVATE"
        or input_storage.get("bucket_scope_status") != "OWNER_OBSERVED_SEPARATE_BUCKETS"
        or input_storage.get("dataset_identifier") != PILOT_DATASET_IDENTIFIER
        or input_storage.get("bundle_identifier") != "baseline_a_preparation_v4"
    ):
        raise JobControlError("v4 input must be verified private, in the approved scope, and mounted read-only")
    _validate_prefix(input_storage.get("prefix"), INPUT_BUNDLE_PREFIX, "v4 input")
    if (
        output_storage.get("mount_path") != OUTPUT_MOUNT_PATH
        or output_storage.get("mode") != "rw"
        or output_storage.get("privacy_status") != "OWNER_OBSERVED_PRIVATE"
        or output_storage.get("bucket_scope_status") != "OWNER_OBSERVED_SEPARATE_BUCKETS"
    ):
        raise JobControlError("output must be verified private, in the approved scope, and use the fixed read-write mount")
    _validate_prefix(output_storage.get("prefix"), OUTPUT_PREFIX, "Baseline A output")
    if (
        private_io.get("storage_status") != STORAGE_VERIFIED_STATUS
    ):
        raise JobControlError("storage status must reflect completed remote Hugging Face Jobs validation")
    _verify_storage_validation(private_io, storage_evidence)
    return input_storage, output_storage


def _validated_preparation_root(source: Any) -> str:
    if source != PREPARATION_MOUNT_ROOT:
        raise JobControlError("preparation root does not match the isolated v4 bundle location")
    return PREPARATION_MOUNT_ROOT


def validate_image_reference(image: str, *, serving: bool, repository: str | None = None) -> str:
    configured = validate_external_configuration()
    expected_repository = repository or (configured["server_repository"] if serving else configured["evaluator_repository"])
    if expected_repository != (configured["server_repository"] if serving else configured["evaluator_repository"]):
        raise JobControlError("image repository differs from the validated external configuration")
    repository = expected_repository
    prefix = repository + "@"
    if (
        not isinstance(image, str)
        or not image.startswith(prefix)
        or not IMAGE_DIGEST_PATTERN.fullmatch(image[len(prefix):])
    ):
        role = "serving" if serving else "evaluator"
        raise JobControlError(
            f"{role} image must use the approved private repository and an immutable SHA-256 digest"
        )
    return image


def validate_job_mount_arguments(
    server_command: Sequence[str], evaluator_command: Sequence[str],
    *, storage_configuration: dict[str, Any], preparation_root: str = PREPARATION_MOUNT_ROOT,
    storage_evidence: FinalizedStorageEvidence | None = None,
) -> None:
    _validated_preparation_root(preparation_root)
    input_storage, output_storage = validate_storage_configuration(storage_configuration, storage_evidence)
    server_mounts = _extract_mount_arguments(server_command)
    evaluator_mounts = _extract_mount_arguments(evaluator_command)

    expected_server: list[str] = []  # Source code is baked into the serving image; no local volume sync.
    expected_evaluator = ([] if storage_configuration.get("execution_mode") == DIRECT_BUCKET_MODE else [
        f"{input_storage['bucket_uri']}:{INPUT_MOUNT_PATH}:ro",
        f"{output_storage['bucket_uri']}:{OUTPUT_MOUNT_PATH}:rw",
    ])
    if server_mounts != expected_server:
        raise JobControlError("server must receive only its read-only server package mount")
    if evaluator_mounts != expected_evaluator:
        raise JobControlError("evaluator mounts must match the exact input/oracle/code/output allow-list")


def _extract_mount_arguments(command: Sequence[str]) -> list[str]:
    result: list[str] = []
    values = list(command)
    index = 0
    while index < len(values):
        value = values[index]
        if value in {"-v", "--volume"}:
            if index + 1 >= len(values):
                raise JobControlError("volume flag is missing its separate mount-string argument")
            mount = values[index + 1]
            if not mount or mount.startswith("-"):
                raise JobControlError("volume flag has an invalid mount-string argument")
            result.append(mount)
            index += 2
            continue
        if value.startswith("--volume="):
            mount = value[len("--volume="):]
            if not mount:
                raise JobControlError("volume flag has an empty mount-string argument")
            result.append(mount)
        elif value.startswith("--volume") or value.startswith("--mount") or (value.startswith("-v") and value != "-v"):
            raise JobControlError("unsupported or malformed volume option syntax")
        index += 1
    return result


def validate_submission_command(
    command: Sequence[str], *, allow_evaluator_template: bool = False,
    storage_configuration: dict[str, Any], preparation_root: str = PREPARATION_MOUNT_ROOT,
    storage_evidence: FinalizedStorageEvidence | None = None,
) -> None:
    """Validate the entire HF Jobs argv immediately before a submit call."""
    values = list(command)
    _validated_preparation_root(preparation_root)
    input_storage, output_storage = validate_storage_configuration(storage_configuration, storage_evidence)
    direct_mode = storage_configuration.get("execution_mode") == DIRECT_BUCKET_MODE
    if values and values[0].lower() in {"hf", "hf.exe"}:
        values = values[1:]
    if len(values) < 4 or values[:2] != ["jobs", "run"]:
        raise JobControlError("only the approved complete HF Jobs run command may be submitted")

    configured = validate_external_configuration()
    serving_image = next((value for value in values if value.startswith(configured["server_repository"] + "@")), None)
    evaluator_image = next((value for value in values if value.startswith(configured["evaluator_repository"] + "@")), None)
    if (serving_image is None) == (evaluator_image is None):
        raise JobControlError("submission must contain exactly one approved serving or evaluator image")
    serving = serving_image is not None
    image = serving_image if serving else evaluator_image
    assert image is not None
    normalized_values = list(values)
    secret_positions = [index for index, value in enumerate(values) if value == "--secrets-file"]
    if serving or not direct_mode:
        if secret_positions:
            raise JobControlError("secret files are permitted only for the direct-bucket evaluator job")
    elif not serving:
        if len(secret_positions) != 1 or secret_positions[0] + 1 >= len(values):
            raise JobControlError("direct-bucket evaluator requires exactly one evaluator-only encrypted secret file")
        secret_index = secret_positions[0]
        secret_path = values[secret_index + 1]
        if not secret_path or secret_path.startswith("-"):
            raise JobControlError("direct-bucket evaluator secret-file reference is malformed")
        if secret_path == "<evaluator-secrets-file>":
            if not allow_evaluator_template:
                raise JobControlError("an unresolved evaluator secret-file placeholder cannot be submitted")
        elif not Path(secret_path).is_file() or Path(secret_path).is_symlink():
            raise JobControlError("direct-bucket evaluator secret file is unavailable or unsafe")
        del normalized_values[secret_index:secret_index + 2]
    validate_image_reference(image, serving=serving, repository=configured["server_repository"] if serving else configured["evaluator_repository"])
    marker = values.index(image)
    if marker + 1 >= len(values) or values[marker + 1] != "--":
        raise JobControlError("approved image must be followed by the exact IMAGE -- COMMAND separator")

    role = "server" if serving else "evaluator"
    flavor = "l4x1" if serving else "cpu-basic"
    expected_prefix = [
        "jobs", "run", "--detach", "--quiet", "--name", f"msa-baseline-a-{role}",
        "--flavor", flavor, "--timeout", "60m", "--scheduling-timeout", "10m",
        "--attempts", "1", "--network-group", "msa-baseline-a",
    ]
    if serving:
        expected_prefix += ["--network-alias", "vllm"]
    expected_mounts = [] if serving or direct_mode else [
        "-v", f"{input_storage['bucket_uri']}:{INPUT_MOUNT_PATH}:ro",
        "-v", f"{output_storage['bucket_uri']}:{OUTPUT_MOUNT_PATH}:rw",
    ]
    expected_prefix += expected_mounts
    if not serving:
        env_prefixes = (
            "MSA_SERVER_JOB_ID=", "MSA_RUN_ID=", "MSA_SERVER_RESOLVED_REVISION=",
            "MSA_SERVER_READY_RECORD_B64=", "MSA_OUTPUT_BUCKET_ID=",
        ) if direct_mode else (
            "MSA_SERVER_JOB_ID=", "MSA_RUN_ID=", "MSA_SERVER_RESOLVED_REVISION=",
            "MSA_SERVER_READY_RECORD_B64=",
        )
        env_values = [v for v in values if v.startswith(env_prefixes)]
        template_values = ["MSA_SERVER_JOB_ID=<server-job-id>", "MSA_RUN_ID=<controller-generated-run-id>"]
        if direct_mode:
            output_bucket_id = output_storage["bucket_uri"].removeprefix("hf://buckets/")
            template_values.append(f"MSA_OUTPUT_BUCKET_ID={output_bucket_id}")
        if allow_evaluator_template and env_values == template_values:
            selected_env_values = template_values
        else:
            selected_env_values = env_values
        if allow_evaluator_template and env_values == template_values:
            expected_env_names = ["MSA_SERVER_JOB_ID", "MSA_RUN_ID"] + (["MSA_OUTPUT_BUCKET_ID"] if direct_mode else [])
        else:
            expected_env_names = ["MSA_SERVER_JOB_ID", "MSA_RUN_ID"] + (["MSA_OUTPUT_BUCKET_ID"] if direct_mode else []) + ["MSA_SERVER_RESOLVED_REVISION", "MSA_SERVER_READY_RECORD_B64"]
        actual_env_values = selected_env_values
        for env_value in selected_env_values:
            expected_prefix += ["--env", env_value]
        if [v.split("=", 1)[0] if "=" in v else "" for v in actual_env_values] != expected_env_names:
            raise JobControlError("evaluator environment must contain only the four approved metadata values")
        if allow_evaluator_template and env_values == template_values:
            pass
        elif not re.fullmatch(r"MSA_SERVER_JOB_ID=[A-Za-z0-9_.-]+", actual_env_values[0]):
            raise JobControlError("evaluator server job identity is malformed")
        else:
            validate_run_id(actual_env_values[1].split("=", 1)[1])
            readiness_offset = 2
            if direct_mode:
                expected_output_id = output_storage["bucket_uri"].removeprefix("hf://buckets/")
                if actual_env_values[2] != f"MSA_OUTPUT_BUCKET_ID={expected_output_id}":
                    raise JobControlError("evaluator output bucket differs from the validated destination")
                readiness_offset = 3
            if actual_env_values[readiness_offset] != f"MSA_SERVER_RESOLVED_REVISION={MODEL_REVISION}":
                raise JobControlError("evaluator resolved revision differs from the approved model revision")
            encoded = actual_env_values[readiness_offset + 1].split("=", 1)[1]
            try:
                readiness_raw = base64.b64decode(encoded.encode("ascii"), altchars=b"-_", validate=True)
                readiness = json.loads(readiness_raw.decode("utf-8"))
            except (ValueError, UnicodeEncodeError, UnicodeDecodeError, json.JSONDecodeError) as error:
                raise JobControlError("evaluator readiness record is malformed") from error
            if (not isinstance(readiness, dict) or set(readiness) != {
                "job_id", "model_id", "pinned_revision", "resolved_revision", "served_model_alias", "readiness_check"
            } or readiness["job_id"] != actual_env_values[0].split("=", 1)[1]
                or readiness["model_id"] != MODEL_ID or readiness["pinned_revision"] != MODEL_REVISION
                or readiness["resolved_revision"] != MODEL_REVISION or readiness["served_model_alias"] != MODEL_ID
                or readiness["readiness_check"] != "GET /v1/models"):
                raise JobControlError("evaluator readiness record does not match the approved server identity")

    if serving:
        expected_tail = [image, "--", "python3", "/opt/msa/baseline_a_server.py"]
    elif direct_mode:
        input_bucket_id = input_storage["bucket_uri"].removeprefix("hf://buckets/")
        output_bucket_id = output_storage["bucket_uri"].removeprefix("hf://buckets/")
        expected_tail = [image, "--", "bash", "-lc", (
            'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            f"--evaluation-bucket-id {input_bucket_id} --evaluation-prefix {INPUT_BUNDLE_PREFIX} "
            f"--output-bucket-id {output_bucket_id} --output-prefix {OUTPUT_PREFIX} "
            '--checkpoint-kind base --seed 42 --run-id "$MSA_RUN_ID" '
            '--server-job-id "$MSA_SERVER_JOB_ID"'
        )]
    else:
        expected_tail = [
            image, "--", "bash", "-lc",
            'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            f'--input {INPUT_MOUNT_PATH}/{input_storage["prefix"]}/model_input_bundle/requests.jsonl '
            f'--oracles {INPUT_MOUNT_PATH}/{input_storage["prefix"]}/evaluator_private/records.jsonl '
            f'--index {INPUT_MOUNT_PATH}/{input_storage["prefix"]}/evaluator_private/index.json '
            '--run-id "$MSA_RUN_ID" '
            '--server-job-id "$MSA_SERVER_JOB_ID"',
        ]
    if normalized_values != expected_prefix + expected_tail:
        # Parse mounts before the general mismatch to produce clear failures and
        # guarantee aliases cannot conceal an unexpected volume.
        _extract_mount_arguments(values)
        raise JobControlError("HF Jobs command contains arguments outside the approved image/mount contract")
    if "--detach" not in values or "--attempts" not in values:
        raise JobControlError("job command must be detached and have exactly one attempt")


def _replace_evaluator_secrets_file(command: Sequence[str], secret_path: str) -> list[str]:
    values = list(command)
    indexes = [index for index, value in enumerate(values) if value == "--secrets-file"]
    if len(indexes) != 1 or indexes[0] + 1 >= len(values) or values[indexes[0] + 1] != "<evaluator-secrets-file>":
        raise JobControlError("prepared evaluator command must contain exactly one secret-file placeholder")
    path = Path(secret_path)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise JobControlError("evaluator encrypted secrets file must be an existing absolute regular file")
    values[indexes[0] + 1] = str(path)
    return values


class JobControlError(RuntimeError):
    pass


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise JobControlError("launch specification contains duplicate JSON keys")
        result[key] = value
    return result


@dataclass(frozen=True)
class ReadyEvidence:
    job_id: str
    model_id: str
    pinned_revision: str
    resolved_revision: str
    served_model_alias: str
    readiness_check: str


@dataclass(frozen=True)
class CancellationOutcome:
    """Provider-observed terminal state, distinguishing cancellation from inactivity."""

    status: str

    @property
    def terminal(self) -> bool:
        return self.status in TERMINAL_FAILURES or self.status in TERMINAL_SUCCESS

    @property
    def cancellation_confirmed(self) -> bool:
        return self.status in CANCELLED_STATUSES


def parse_ready_marker(log_text: str, expected_job_id: str) -> ReadyEvidence | None:
    for line in log_text.splitlines():
        position = line.find(READY_PREFIX)
        if position < 0:
            continue
        try:
            value = json.loads(line[position + len(READY_PREFIX):])
            evidence = ReadyEvidence(**value)
        except (TypeError, ValueError, json.JSONDecodeError):
            raise JobControlError("server emitted a malformed readiness record")
        if not evidence.job_id or evidence.job_id != expected_job_id:
            raise JobControlError("server readiness record identifies a different job")
        if evidence.model_id != MODEL_ID or evidence.pinned_revision != MODEL_REVISION:
            raise JobControlError("server readiness record does not match the approved model identity")
        if evidence.resolved_revision != MODEL_REVISION:
            raise JobControlError("server resolved revision differs from the pinned model revision")
        if evidence.served_model_alias != MODEL_ID or evidence.readiness_check != "GET /v1/models":
            raise JobControlError("server readiness record does not confirm the expected served model alias")
        return evidence
    return None


def _job_status(job: Any) -> str:
    if isinstance(job, str):
        return job.upper()
    if isinstance(job, dict):
        for key in ("status", "state", "job_status"):
            value = job.get(key)
            if isinstance(value, str):
                return value.upper()
        for value in job.values():
            status = _job_status(value)
            if status:
                return status
    if isinstance(job, list):
        for value in job:
            status = _job_status(value)
            if status:
                return status
    return ""


def _inspected_job_id(job: Any) -> str | None:
    if isinstance(job, list):
        if len(job) != 1:
            return None
        job = job[0]
    if not isinstance(job, dict):
        return None
    value = job.get("id", job.get("job_id"))
    return value if isinstance(value, str) else None


def wait_for_server_ready(
    job_id: str,
    *,
    inspect_job: Callable[[str], Any],
    read_logs: Callable[[str], str],
    cancel_job: Callable[[str], bool],
    timeout: float = READINESS_TIMEOUT_SECONDS,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> ReadyEvidence:
    deadline = clock() + timeout
    try:
        while clock() < deadline:
            status = _job_status(inspect_job(job_id))
            if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
                raise JobControlError(f"server job ended before readiness ({status})")
            ready = parse_ready_marker(read_logs(job_id), job_id)
            if ready is not None:
                return ready
            sleep(min(POLL_SECONDS, max(0.0, deadline - clock())))
        raise JobControlError("server readiness timed out; evaluation was not submitted")
    except BaseException as error:
        # Preserve the readiness failure while keeping a cleanup failure visible.
        try:
            cancel_job(job_id)
        except Exception as cleanup_error:
            error.add_note(f"server cancellation was not confirmed: {cleanup_error}")
        raise


def add_evaluator_identity(
    command: Sequence[str], image: str, evidence: ReadyEvidence, run_id: str
) -> list[str]:
    validate_run_id(run_id)
    items = list(command)
    placeholder_index = next((index for index, value in enumerate(items) if "<server-job-id>" in value), None)
    if placeholder_index is None:
        raise JobControlError("evaluator command is missing the server-job identity placeholder")
    items[placeholder_index] = items[placeholder_index].replace("<server-job-id>", evidence.job_id)
    run_placeholder = "MSA_RUN_ID=<controller-generated-run-id>"
    if items.count(run_placeholder) != 1:
        raise JobControlError("evaluator command must contain exactly one run-ID environment placeholder")
    items[items.index(run_placeholder)] = f"MSA_RUN_ID={run_id}"
    shell_command = items[-1] if items else ""
    if "--output-root" in shell_command or '--run-id "$MSA_RUN_ID"' not in shell_command:
        raise JobControlError("evaluator must use its fixed /msa/output/runs root and validated run ID")
    try:
        image_index = items.index(image)
    except ValueError as error:
        raise JobControlError("evaluator image was not found in the prepared command") from error
    if image_index + 1 >= len(items) or items[image_index + 1] != "--":
        raise JobControlError("evaluator command must use the supported IMAGE -- COMMAND form")
    ready_record = json.dumps(evidence.__dict__, sort_keys=True, separators=(",", ":")).encode("utf-8")
    encoded_record = base64.urlsafe_b64encode(ready_record).decode("ascii")
    items[image_index:image_index] = [
        "--env", f"MSA_SERVER_RESOLVED_REVISION={evidence.resolved_revision}",
        "--env", f"MSA_SERVER_READY_RECORD_B64={encoded_record}",
    ]
    return items


def validate_prepared_launch_spec(
    spec: dict[str, Any], *, storage_evidence: FinalizedStorageEvidence | None = None,
    image_evidence: VerifiedImageBuildEvidence | None = None,
) -> None:
    """Fail closed until image identity/runtime and results storage are verified."""
    if not isinstance(spec, dict):
        raise JobControlError("prepared launch specification is malformed")
    if spec.get("status") != "PREPARED_NOT_LAUNCHED":
        raise JobControlError("prepared status is not launchable")
    try:
        configured = validate_external_configuration()
    except Exception as error:
        raise JobControlError("required external MSA configuration is missing or malformed") from error
    if spec.get("runtime_configuration") != configured:
        raise JobControlError("prepared runtime configuration differs from validated external configuration")
    try:
        validate_spec_evidence_binding(spec.get("image_build_evidence"), image_evidence)
    except ImageEvidenceError as error:
        raise JobControlError("published image evidence was not verified from its GitHub workflow artifact") from error

    serving = spec.get("serving")
    evaluator = spec.get("evaluator")
    private_io = spec.get("private_io")
    identity = spec.get("identity")
    commands = spec.get("hf_cli_commands")
    if not all(isinstance(value, dict) for value in (serving, evaluator, private_io, identity, commands)):
        raise JobControlError("prepared launch specification is missing required sections")
    preparation_root = _validated_preparation_root(private_io.get("preparation_root"))
    execution_mode = spec.get("execution_mode")
    if execution_mode not in {"mount", DIRECT_BUCKET_MODE} or private_io.get("execution_mode") != execution_mode:
        raise JobControlError("execution mode must be explicit and consistent across the prepared specification")
    dataset = spec.get("dataset")
    if (
        not isinstance(dataset, dict)
        or dataset.get("dataset_identifier") != PILOT_DATASET_IDENTIFIER
        or dataset.get("split") != "validation"
        or dataset.get("clean_example_count") != EXPECTED_VALIDATION_COUNT
        or evaluator.get("evaluation_schema_version") != EVALUATION_SCHEMA_VERSION
        or evaluator.get("harness_version") != EVALUATOR_VERSION
        or evaluator.get("simulator_version") != SIMULATOR_VERSION
        or evaluator.get("scoring_version") != SCORING_VERSION
    ):
        raise JobControlError("launch specification does not select the verified v4 validation bundle and versions")
    for hash_field in ("eligibility_manifest_sha256", "model_input_bundle_sha256", "evaluator_bundle_sha256"):
        if not isinstance(dataset.get(hash_field), str) or not re.fullmatch(r"[0-9a-f]{64}", dataset[hash_field]):
            raise JobControlError("v4 validation bundle is missing a valid integrity digest")
    input_storage, output_storage = validate_storage_configuration(private_io, storage_evidence)
    if execution_mode == "mount":
        if (
            identity.get("storage_validation_job_id") != private_io["storage_verification"]["report"]["job_id"]
            or identity.get("storage_validation_job_id_source")
            != "Owner-recorded exact ID returned by hf jobs run; supplied again to finalization and controller for exact inspection."
        ):
            raise JobControlError("launch identity and completed storage validation job do not match")
    elif (
        identity.get("storage_validation_job_id") is not None
        or identity.get("storage_validation_job_id_source") != "not_applicable_direct_bucket_api"
        or private_io["direct_bucket_configuration"].get("dataset_fingerprint") != dataset.get("harness_dataset_fingerprint")
    ):
        raise JobControlError("direct bucket identity or fixed validation fingerprint is inconsistent")

    expected_entrypoint = ["/bin/sh", "-c", 'exec "$@"', "--"]
    if (
        serving.get("entrypoint_verified") is not True
        or serving.get("derived_image_entrypoint") != expected_entrypoint
    ):
        raise JobControlError("serving entrypoint has not been verified against the derived image digest")
    if evaluator.get("runtime_verified") is not True:
        raise JobControlError("evaluator runtime verification is incomplete")
    for name, record, command_key, is_serving in (
        ("serving", serving, "server", True),
        ("evaluator", evaluator, "evaluator", False),
    ):
        if record.get("image_digest_status") != "VERIFIED":
            raise JobControlError(f"{name} image digest/runtime verification is incomplete")
        repository = configured["server_repository"] if is_serving else configured["evaluator_repository"]
        image = validate_image_reference(record.get("image"), serving=is_serving, repository=repository)
        digest = record.get("image_digest")
        expected_digest = image.split("@", 1)[1]
        if not isinstance(digest, str) or digest != expected_digest:
            raise JobControlError(f"{name} image digest does not match its immutable image reference")
        command = commands.get(command_key)
        if (
            not isinstance(command, list)
            or any(not isinstance(argument, str) for argument in command)
            or command.count(image) != 1
        ):
            raise JobControlError(f"{name} image identity does not match its submitted command")

    image_documents = image_evidence.document["images"]
    if (
        serving.get("image") != image_documents["serving"]["image_reference"]
        or evaluator.get("image") != image_documents["evaluator"]["image_reference"]
        or serving.get("image_digest") != image_documents["serving"]["image_digest"]
        or evaluator.get("image_digest") != image_documents["evaluator"]["image_digest"]
    ):
        raise JobControlError("prepared image references differ from verified workflow evidence")

    mounts = private_io.get("evaluator_job_mounts")
    expected_evaluator_mounts = ([] if execution_mode == DIRECT_BUCKET_MODE else [
        {"source": input_storage["bucket_uri"], "target": INPUT_MOUNT_PATH, "mode": "ro"},
        {"source": output_storage["bucket_uri"], "target": OUTPUT_MOUNT_PATH, "mode": "rw"},
    ])
    if mounts != expected_evaluator_mounts:
        raise JobControlError("evaluator mounts differ from the explicit input/oracle/code/output allow-list")
    output_mounts = [mount for mount in mounts if mount.get("target") == "/msa/output"]
    source = output_storage["bucket_uri"]
    if execution_mode == DIRECT_BUCKET_MODE:
        if output_mounts or identity.get("output_bucket_id") != source:
            raise JobControlError("direct bucket destination identity is inconsistent or mounted")
    else:
        if len(output_mounts) != 1:
            raise JobControlError("exactly one evaluator output bucket mount is required")
        output_mount = output_mounts[0]
        if output_mount.get("mode") != "rw" or identity.get("output_bucket_id") != source:
            raise JobControlError("output bucket identity or read-write mode differs from the verified storage record")

    server_mounts = private_io.get("server_job_mounts")
    expected_server_mounts: list[dict[str, str]] = []
    if server_mounts != expected_server_mounts:
        raise JobControlError("server mounts differ from the server-package-only read-only allow-list")

    evaluator_command = commands["evaluator"]
    if execution_mode == DIRECT_BUCKET_MODE:
        direct = private_io["direct_bucket_configuration"]
        evaluator_shell = evaluator_command[-1] if evaluator_command else ""
        if (
            "--secrets-file" not in evaluator_command
            or evaluator_command.count("--secrets-file") != 1
            or evaluator_command.index("--secrets-file") + 1 >= len(evaluator_command)
            or not isinstance(evaluator_shell, str)
            or "--evaluation-bucket-id" not in evaluator_shell
            or "--evaluation-prefix" not in evaluator_shell
            or "--output-bucket-id" not in evaluator_shell
            or "--output-prefix" not in evaluator_shell
            or any(item.startswith("HF_TOKEN=") for item in evaluator_command)
            or any(mount_path in item for item in evaluator_command for mount_path in (INPUT_MOUNT_PATH, OUTPUT_MOUNT_PATH, "/msa/oracle"))
            or direct["evaluation_bucket_uri"] != input_storage["bucket_uri"]
            or direct["output_bucket_uri"] != output_storage["bucket_uri"]
        ):
            raise JobControlError("direct evaluator command lacks the pinned API contract or contains a mount/credential leak")
        secret_path = evaluator_command[evaluator_command.index("--secrets-file") + 1]
        if secret_path == "<evaluator-secrets-file>":
            pass
        elif (
            secret_path.startswith("-") or not Path(secret_path).is_absolute()
            or not Path(secret_path).is_file() or Path(secret_path).is_symlink()
        ):
            raise JobControlError("direct evaluator secret-file reference is unavailable or unsafe")
        if any(item == "--secrets-file" for item in commands["server"]):
            raise JobControlError("serving job must never receive evaluator credentials")
    elif (
        f"{input_storage['bucket_uri']}:{INPUT_MOUNT_PATH}:ro" not in evaluator_command
        or f"{source}:{OUTPUT_MOUNT_PATH}:rw" not in evaluator_command
    ):
        raise JobControlError("evaluator command does not use the verified separate input/output bucket mounts")
    if evaluator_command.count("MSA_RUN_ID=<controller-generated-run-id>") != 1:
        raise JobControlError("evaluator command must receive one explicit controller-generated run ID")
    if not any('--run-id "$MSA_RUN_ID"' in value for value in evaluator_command):
        raise JobControlError("evaluator must derive its unique output directory from MSA_RUN_ID")
    if any("--output-root" in value for value in evaluator_command):
        raise JobControlError("evaluator output root is fixed and cannot be supplied as a command argument")
    server_command = commands["server"]
    if any(mount_path in value for mount_path in ("/msa/output", "/msa/oracle", "/msa/input") for value in server_command):
        raise JobControlError("server command must not receive output, oracle, or model-input mounts")


class HfJobsCli:
    """Thin synchronous CLI adapter. All job creation is explicit in execute()."""

    def __init__(
        self,
        executable: str = "hf",
        run: Callable[..., Any] = subprocess.run,
        *,
        launch_spec: dict[str, Any],
        storage_evidence: FinalizedStorageEvidence | None = None,
        image_evidence: VerifiedImageBuildEvidence | None = None,
    ):
        if not isinstance(launch_spec, dict):
            raise JobControlError("a validated launch specification is required")
        self.executable = executable
        self._run = run
        self._launch_spec = deepcopy(launch_spec)
        self._storage_evidence = storage_evidence
        self._image_evidence = image_evidence

    def _call(self, args: Sequence[str]) -> str:
        command = list(args)
        if not command or command[0] != "jobs":
            raise JobControlError("only explicit HF Jobs operations are permitted")
        if len(command) < 2 or command[1] not in {"run", "inspect", "logs", "cancel"}:
            raise JobControlError("unsupported or ambiguous HF Jobs operation")
        if command[1] == "run":
            # Direct _call() use must honor the same spec gate as main().
            validate_prepared_launch_spec(
                self._launch_spec, storage_evidence=self._storage_evidence,
                image_evidence=self._image_evidence,
            )
            validate_submission_command(
                command,
                storage_configuration=self._launch_spec["private_io"],
                preparation_root=self._launch_spec["private_io"]["preparation_root"],
                storage_evidence=self._storage_evidence,
            )
        completed = self._run(
            [self.executable, *command], capture_output=True, text=True, check=False
        )
        if completed.returncode != 0:
            raise JobControlError(f"HF Jobs command failed ({completed.returncode}): {command[1]}")
        return completed.stdout.strip()

    def submit(self, command: Sequence[str]) -> str:
        validate_prepared_launch_spec(
            self._launch_spec, storage_evidence=self._storage_evidence,
            image_evidence=self._image_evidence,
        )
        command_values = list(command)
        if command_values and command_values[0].lower() in {"hf", "hf.exe", self.executable.lower()}:
            command_values = command_values[1:]
        # This is the final boundary immediately before the subprocess call.
        validate_submission_command(
            command_values,
            storage_configuration=self._launch_spec["private_io"],
            preparation_root=self._launch_spec["private_io"]["preparation_root"],
            storage_evidence=self._storage_evidence,
        )
        output = self._call(command_values)
        job_id = output.splitlines()[-1].strip() if output else ""
        if not job_id or " " in job_id:
            raise JobControlError("HF CLI did not return one unambiguous job ID")
        return job_id

    def inspect(self, job_id: str) -> Any:
        return json.loads(self._call(["jobs", "inspect", "--json", job_id]))

    def logs(self, job_id: str) -> str:
        return self._call(["jobs", "logs", "--tail", "2000", job_id])

    def cancel(self, job_id: str) -> CancellationOutcome:
        status = _job_status(self.inspect(job_id))
        if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
            return CancellationOutcome(status)
        self._call(["jobs", "cancel", job_id])
        deadline = time.monotonic() + CANCEL_CONFIRM_TIMEOUT_SECONDS
        while True:
            status = _job_status(self.inspect(job_id))
            if status in TERMINAL_FAILURES or status in TERMINAL_SUCCESS:
                return CancellationOutcome(status)
            if time.monotonic() >= deadline:
                raise JobControlError(
                    f"provider accepted cancellation for {job_id} but did not confirm a terminal status"
                )
            time.sleep(1)


def execute_two_job_plan(
    server_command: Sequence[str],
    evaluator_command: Sequence[str],
    evaluator_image: str,
    *,
    jobs: Any,
    storage_configuration: dict[str, Any],
    storage_evidence: FinalizedStorageEvidence | None = None,
    preparation_root: str = PREPARATION_MOUNT_ROOT,
    readiness_timeout: float = READINESS_TIMEOUT_SECONDS,
    monitor_timeout: float = EVALUATOR_MONITOR_TIMEOUT_SECONDS,
    hf_executable: str = "hf",
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[str, str]:
    direct_mode = storage_configuration.get("execution_mode") == DIRECT_BUCKET_MODE
    def validate_fixed_budget(
        command: Sequence[str], expected_flavor: str, *, serving: bool = False
    ) -> None:
        values = list(command)
        if "--attempts" not in values or values.index("--attempts") + 1 >= len(values) or values[values.index("--attempts") + 1] != "1":
            raise JobControlError("prepared jobs must use one attempt and no automatic retry")
        if "--flavor" not in values or values.index("--flavor") + 1 >= len(values) or values[values.index("--flavor") + 1] != expected_flavor:
            raise JobControlError("prepared job hardware differs from the approved flavor; fallback is prohibited")
        if "--timeout" not in values or values.index("--timeout") + 1 >= len(values) or values[values.index("--timeout") + 1] != "60m":
            raise JobControlError("prepared 60-minute timeout/cost ceiling must remain unchanged")
        if "--expose" in values or "--expose-public" in values:
            raise JobControlError("publicly exposed ports are prohibited")
        configured = validate_external_configuration()
        approved_repository = configured["server_repository"] if serving else configured["evaluator_repository"]
        image_index = next((index for index, value in enumerate(values)
                            if value.startswith(approved_repository + "@")), None)
        if image_index is None or image_index + 1 >= len(values) or values[image_index + 1] != "--" or image_index + 2 >= len(values):
            raise JobControlError("job image must use its approved private repository and IMAGE -- COMMAND")
        validate_image_reference(values[image_index], serving=serving, repository=approved_repository)

    validate_fixed_budget(server_command, "l4x1", serving=True)
    validate_fixed_budget(evaluator_command, "cpu-basic")
    validate_storage_configuration(storage_configuration, storage_evidence)
    validate_job_mount_arguments(
        server_command, evaluator_command,
        storage_configuration=storage_configuration,
        preparation_root=preparation_root,
        storage_evidence=storage_evidence,
    )
    validate_submission_command(
        server_command, storage_configuration=storage_configuration, preparation_root=preparation_root,
        storage_evidence=storage_evidence,
    )
    validate_submission_command(
        evaluator_command, allow_evaluator_template=True,
        storage_configuration=storage_configuration, preparation_root=preparation_root,
        storage_evidence=storage_evidence,
    )
    server_id: str | None = None
    evaluator_id: str | None = None
    terminal_outcomes: dict[str, CancellationOutcome] = {}
    cancellation_requests: dict[str, int] = {}

    def cancel_once(job_id: str) -> None:
        if job_id in terminal_outcomes:
            return
        count = cancellation_requests.get(job_id, 0)
        if count >= MAX_CANCEL_REQUESTS_PER_JOB:
            raise JobControlError(f"cancellation for {job_id} remains unconfirmed after {count} bounded requests")
        cancellation_requests[job_id] = count + 1
        outcome = jobs.cancel(job_id)
        if not isinstance(outcome, CancellationOutcome) or not outcome.terminal:
            raise JobControlError(f"provider did not confirm a terminal status for {job_id}")
        terminal_outcomes[job_id] = outcome

    try:
        server_id = jobs.submit(server_command)
        evidence = wait_for_server_ready(
            server_id, inspect_job=jobs.inspect, read_logs=jobs.logs,
            cancel_job=cancel_once, timeout=readiness_timeout, clock=clock, sleep=sleep,
        )
        run_id = f"msa-baseline-a-{uuid.uuid4().hex}"
        validate_run_id(run_id)
        print(json.dumps({"baseline_run_id": run_id, "server_job_id": server_id}, sort_keys=True))
        prepared_evaluator = add_evaluator_identity(
            evaluator_command, evaluator_image, evidence, run_id
        )
        validate_submission_command(
            prepared_evaluator, storage_configuration=storage_configuration,
            preparation_root=preparation_root,
            storage_evidence=storage_evidence,
        )
        evaluator_id = jobs.submit(prepared_evaluator)
        deadline = clock() + monitor_timeout
        while clock() < deadline:
            server_status = _job_status(jobs.inspect(server_id))
            evaluator_inspection = jobs.inspect(evaluator_id)
            evaluator_status = _job_status(evaluator_inspection)
            if server_status in TERMINAL_FAILURES or server_status in TERMINAL_SUCCESS:
                raise JobControlError(f"serving job stopped while evaluation was active ({server_status})")
            if direct_mode and _inspected_job_id(evaluator_inspection) != evaluator_id:
                raise JobControlError("evaluator inspection did not identify the exact submitted job")
            if direct_mode and evaluator_status == "COMPLETED":
                verified_results = verify_direct_bucket_results(
                    job_id=evaluator_id, inspected_job_id=_inspected_job_id(evaluator_inspection),
                    expected_server_job_id=server_id,
                    run_id=run_id, job_status=evaluator_status,
                    log_text=jobs.logs(evaluator_id),
                    private_io=storage_configuration,
                    hf_executable=hf_executable,
                )
                cancel_once(server_id)
                print(json.dumps({"baseline_result_readback": verified_results}, sort_keys=True))
                return server_id, evaluator_id
            if not direct_mode and evaluator_status in TERMINAL_SUCCESS:
                cancel_once(server_id)
                return server_id, evaluator_id
            if evaluator_status in TERMINAL_FAILURES:
                raise JobControlError(f"evaluator job ended unsuccessfully ({evaluator_status})")
            if direct_mode and evaluator_status in TERMINAL_SUCCESS:
                raise JobControlError("direct-bucket evaluator success must be reported as COMPLETED")
            sleep(POLL_SECONDS)
        raise JobControlError("evaluator monitoring deadline expired")
    except BaseException as error:
        if evaluator_id:
            try:
                cancel_once(evaluator_id)
            except Exception as cleanup_error:
                error.add_note(f"evaluator cancellation remains unconfirmed and may require manual cleanup: {cleanup_error}")
        if server_id:
            try:
                cancel_once(server_id)
            except Exception as cleanup_error:
                error.add_note(f"server cancellation remains unconfirmed and may require manual cleanup: {cleanup_error}")
        raise


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Run the prepared Baseline A two-job plan after launch approval.")
    parser.add_argument(
        "--spec", default="projects/minimum_safe_action/generated/baseline_a_preparation_v4/job_spec.json"
    )
    parser.add_argument(
        "--storage-validation-job-id",
        help="exact job ID returned by hf jobs run for the completed storage probe",
    )
    parser.add_argument(
        "--evaluator-secrets-file",
        help="local encrypted HF Jobs secrets file; used only by the direct-bucket evaluator job",
    )
    default_hf = os.environ.get("HF_CLI") or shutil.which("hf")
    if not default_hf:
        default_hf = str(Path.home() / ".local" / "bin" / ("hf.exe" if os.name == "nt" else "hf"))
    parser.add_argument("--hf-executable", default=default_hf)
    args = parser.parse_args(argv)
    repository_root = Path(__file__).resolve().parents[2]
    if Path.cwd().resolve() != repository_root:
        raise SystemExit("Baseline A controller must be run from the repository root")
    try:
        spec = json.loads(
            Path(args.spec).read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
        evidence_wrapper = spec.get("image_build_evidence")
        evidence_document = evidence_wrapper.get("document") if isinstance(evidence_wrapper, dict) else None
        evidence_source = evidence_document.get("source") if isinstance(evidence_document, dict) else None
        evidence_workflow = evidence_document.get("workflow") if isinstance(evidence_document, dict) else None
        if not isinstance(evidence_source, dict) or not isinstance(evidence_workflow, dict):
            raise JobControlError("launch specification lacks verified image workflow provenance")
        configured_images = validate_external_configuration()
        image_evidence = retrieve_verified_image_evidence(
            evidence_workflow.get("run_id"),
            expected_source_commit=evidence_source.get("commit"),
            server_repository=configured_images["server_repository"],
            evaluator_repository=configured_images["evaluator_repository"],
            output_bucket_uri=configured_images["output_bucket_uri"],
            gh_executable=shutil.which("gh"),
        )
        validate_spec_evidence_binding(evidence_wrapper, image_evidence)
        direct_mode = spec.get("execution_mode") == DIRECT_BUCKET_MODE
        if direct_mode:
            if args.storage_validation_job_id is not None:
                raise JobControlError("direct-bucket execution must not reuse mount-probe evidence")
            if not args.evaluator_secrets_file:
                raise JobControlError("direct-bucket execution requires the evaluator-only encrypted secrets file")
            secret_path = Path(args.evaluator_secrets_file)
            if not secret_path.is_file() or secret_path.is_symlink():
                raise JobControlError("direct-bucket evaluator secrets file is unavailable or unsafe")
            storage_evidence = None
            validate_prepared_launch_spec(spec, image_evidence=image_evidence)
            direct = spec["private_io"]["direct_bucket_configuration"]
            verify_direct_bucket_privacy(
                direct["evaluation_bucket_uri"], direct["output_bucket_uri"],
                hf_executable=args.hf_executable,
            )
            spec["hf_cli_commands"]["evaluator"] = _replace_evaluator_secrets_file(
                spec["hf_cli_commands"]["evaluator"], str(secret_path.resolve())
            )
        else:
            if not isinstance(args.storage_validation_job_id, str):
                raise JobControlError("mount-based execution requires the completed storage validation job ID")
            verification = spec.get("private_io", {}).get("storage_verification")
            wrapper = verification if isinstance(verification, dict) else {}
            claimed_report = wrapper.get("report") if isinstance(wrapper, dict) else None
            if not isinstance(claimed_report, dict) or not isinstance(claimed_report.get("run_id"), str):
                raise JobControlError("launch specification lacks the expected storage probe run identity")
            identity = spec.get("identity")
            recorded_job_id = identity.get("storage_validation_job_id") if isinstance(identity, dict) else None
            expected_job_id = args.storage_validation_job_id
            if not re.fullmatch(r"[0-9a-f]{24,32}", expected_job_id):
                raise JobControlError("owner-recorded storage probe submission job ID is malformed")
            if recorded_job_id != expected_job_id:
                raise JobControlError("CLI storage probe job ID differs from the owner-recorded launch specification")
            storage_evidence = finalize_storage_validation(
                run_id=claimed_report["run_id"], expected_job_id=expected_job_id,
            )
            validate_prepared_launch_spec(
                spec, storage_evidence=storage_evidence, image_evidence=image_evidence,
            )
    except (OSError, UnicodeError, json.JSONDecodeError, RuntimeError, ImageEvidenceError, TypeError):
        raise SystemExit("Baseline A launch BLOCKED: launch specification is unreadable or invalid") from None
    server_command = spec["hf_cli_commands"]["server"]
    evaluator_command = spec["hf_cli_commands"]["evaluator"]
    jobs = HfJobsCli(
        args.hf_executable, launch_spec=spec, storage_evidence=storage_evidence,
        image_evidence=image_evidence,
    )
    server_id, evaluator_id = execute_two_job_plan(
        server_command,
        evaluator_command,
        spec["evaluator"]["image"],
        jobs=jobs,
        storage_configuration=spec["private_io"],
        storage_evidence=storage_evidence,
        preparation_root=spec["private_io"]["preparation_root"],
        hf_executable=args.hf_executable,
    )
    print(json.dumps({"server_job_id": server_id, "evaluator_job_id": evaluator_id}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
