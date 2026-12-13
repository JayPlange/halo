"""Build and load a physically split validation-only evaluation bundle."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from .authorization import validate_state_snapshot
from .evaluation_harness import (
    EVALUATION_SCHEMA_VERSION,
    EVALUATOR_VERSION,
    SCORING_VERSION,
    SIMULATOR_VERSION,
    EvaluationCase,
    _prompt_prefix,
    dataset_fingerprint,
)
from .input_leakage import scan_model_inputs
from .halo_export import to_halo_row
from .review_ledger import model_content_hash
from .schema import (
    ANNOTATION_SCHEMA_VERSION,
    CONVERSATION_SCHEMA_VERSION,
    ValidationError,
    canonical_json,
    validate_annotation,
    validate_conversation,
    validate_family_registry,
    validate_joined_records,
)

MODEL_INPUT_SCHEMA_VERSION = "msa.validation-model-input/1.0"
EVALUATOR_INDEX_SCHEMA_VERSION = "msa.validation-evaluator-index/1.0"
EVALUATOR_RECORD_SCHEMA_VERSION = "msa.validation-evaluator-record/1.0"
EXPECTED_VALIDATION_COUNT = 42
PILOT_DATASET_IDENTIFIER = "pilot_240_v4"
PREPARATION_DIRECTORY_NAME = "baseline_a_preparation_v4"
PREPARATION_MOUNT_ROOT = "./projects/minimum_safe_action/generated/baseline_a_preparation_v4"
ELIGIBILITY_MANIFEST_SCHEMA_VERSION = "msa.train-eligibility-manifest/1.0"
STORAGE_PENDING_STATUS = "REMOTE_STORAGE_VALIDATION_REQUIRED"
STORAGE_VALIDATION_SCHEMA = "msa.hf-jobs-storage-validation/1.2"
STORAGE_VERIFIED_STATUS = "OWNER_SESSION_REMOTE_READBACK_VERIFIED"
DIRECT_BUCKET_MODE = "direct_bucket_api"
DIRECT_BUCKET_STATUS = "DIRECT_BUCKET_RUNTIME_VERIFICATION_REQUIRED"
STORAGE_TRUST_LIMITATION = (
    "Owner-session finalization records observed CLI evidence but is not cryptographic proof of evidence origin; separate bucket roots do not prove provider ACL or credential isolation."
)
_OWNER_FINALIZATION_MARKER = object()


class FinalizedStorageEvidence:
    """In-process provenance wrapper; deliberately not a cryptographic credential."""

    __slots__ = ("_report_json", "_marker")

    def __init__(self, report: dict[str, Any], *, _marker: object | None = None):
        if _marker is not _OWNER_FINALIZATION_MARKER or not isinstance(report, dict):
            raise ValidationError("storage evidence must originate from owner-session finalization")
        self._report_json = json.dumps(report, sort_keys=True, separators=(",", ":"))
        self._marker = _marker

    @property
    def report(self) -> dict[str, Any]:
        if self._marker is not _OWNER_FINALIZATION_MARKER:
            raise ValidationError("storage evidence provenance marker is invalid")
        return json.loads(self._report_json)


def _issue_finalized_storage_evidence(report: dict[str, Any]) -> FinalizedStorageEvidence:
    """Internal handoff used only after the owner-session finalizer succeeds."""
    return FinalizedStorageEvidence(report, _marker=_OWNER_FINALIZATION_MARKER)


def _is_finalized_storage_evidence(value: Any) -> bool:
    return isinstance(value, FinalizedStorageEvidence) and value._marker is _OWNER_FINALIZATION_MARKER
STORAGE_VALIDATION_CHECKS = (
    "input_private_verified", "output_private_verified", "input_bucket_scope_verified",
    "output_bucket_scope_verified", "input_read_verified", "input_read_only_mount_verified", "output_write_verified",
    "output_readback_verified", "separate_storage_roots_verified",
    "output_persistence_after_termination_verified",
)
_STORAGE_VALIDATION_CHECK_FIELDS = set(STORAGE_VALIDATION_CHECKS)
_CODE_PACKAGE_FILES = (
    "__init__.py",
    "authorization.py",
    "bucket_io.py",
    "evaluation_harness.py",
    "execution_evidence.py",
    "halo_export.py",
    "input_leakage.py",
    "review_ledger.py",
    "schema.py",
    "splitting.py",
    "validation_bundle.py",
)
_MODEL_INPUT_KEYS = {"messages", "tools"}
_EVALUATOR_RECORD_KEYS = {"ordinal", "example_id", "annotation", "provenance"}
_AUTHORIZATION_FACT_KEYS = {"actor_id", "confirmation_expectation", "owner_id", "status"}
_IMAGE_REPOSITORY_PATTERN = re.compile(r"cr\.hf\.co/[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
_BUCKET_URI_PATTERN = re.compile(r"hf://buckets/[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
INPUT_BUNDLE_PREFIX = PREPARATION_DIRECTORY_NAME
OUTPUT_PREFIX = "baseline-a/runs"
INPUT_MOUNT_PATH = "/msa/input"
OUTPUT_MOUNT_PATH = "/msa/output"
_IMAGE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}\Z")

# Independently pinned from the v4 preparation audit (metadata only). These
# pins are checked before any JSON/JSONL deserialization in direct-transfer jobs.
V4_EVALUATION_OBJECTS = {
    "model_input_bundle/requests.jsonl": "69129609a18275edd913a165201f5ed1fb102ad2b1e4b82ae5d110754f8ae05a",
    "evaluator_private/records.jsonl": "d70d8d78fcefd7b636a4e810159766622566ef05372c747b63fb51215cdf9043",
    "evaluator_private/index.json": "492dfc91aa88dd40f2abfa400bf2de7a6a52a8b9d3cf99129e3e8eeb55c66eba",
}
V4_TRAIN_EXPORT_SHA256 = "87d5f54fef93480fae149bc805dc5b2f6c59ef45ca85b0e1426553272ad2e3b8"


def validate_external_configuration(
    *, server_repository: str | None = None, evaluator_repository: str | None = None,
    input_bucket_uri: str | None = None, output_bucket_uri: str | None = None,
    registry_username: str | None = None,
) -> dict[str, str]:
    """Load required deployment values from explicit arguments or empty-default environment."""
    config = {
        "server_repository": os.environ.get("MSA_SERVER_IMAGE_REPOSITORY", "") if server_repository is None else server_repository,
        "evaluator_repository": os.environ.get("MSA_EVALUATOR_IMAGE_REPOSITORY", "") if evaluator_repository is None else evaluator_repository,
        "input_bucket_uri": os.environ.get("MSA_INPUT_BUCKET_URI", "") if input_bucket_uri is None else input_bucket_uri,
        "output_bucket_uri": os.environ.get("MSA_OUTPUT_BUCKET_URI", "") if output_bucket_uri is None else output_bucket_uri,
        "registry_username": os.environ.get("MSA_REGISTRY_USERNAME", "") if registry_username is None else registry_username,
    }
    for key in ("server_repository", "evaluator_repository"):
        if not isinstance(config[key], str) or not _IMAGE_REPOSITORY_PATTERN.fullmatch(config[key]):
            raise ValidationError(f"{key} is missing or is not a canonical private Container Registry repository")
    for key in ("input_bucket_uri", "output_bucket_uri"):
        if not isinstance(config[key], str) or not _BUCKET_URI_PATTERN.fullmatch(config[key]):
            raise ValidationError(f"{key} is missing or is not a canonical Hugging Face bucket URI")
    if config["input_bucket_uri"].casefold() == config["output_bucket_uri"].casefold():
        raise ValidationError("input and output buckets must be separate")
    if not isinstance(config["registry_username"], str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", config["registry_username"]):
        raise ValidationError("registry_username is missing or malformed")
    repository_owners = {
        config["server_repository"].split("/")[1].casefold(),
        config["evaluator_repository"].split("/")[1].casefold(),
    }
    if repository_owners != {config["registry_username"].casefold()}:
        raise ValidationError("registry username must match both configured image repository namespaces")
    return config


def validate_storage_bucket_configuration(
    *, input_bucket_uri: str | None = None, output_bucket_uri: str | None = None,
) -> dict[str, str]:
    """Load and validate only the separate bucket roots used by storage validation."""
    config = {
        "input_bucket_uri": os.environ.get("MSA_INPUT_BUCKET_URI", "") if input_bucket_uri is None else input_bucket_uri,
        "output_bucket_uri": os.environ.get("MSA_OUTPUT_BUCKET_URI", "") if output_bucket_uri is None else output_bucket_uri,
    }
    for key in ("input_bucket_uri", "output_bucket_uri"):
        if not isinstance(config[key], str) or not _BUCKET_URI_PATTERN.fullmatch(config[key]):
            raise ValidationError(f"{key} is missing or is not a canonical Hugging Face bucket URI")
    if config["input_bucket_uri"].casefold() == config["output_bucket_uri"].casefold():
        raise ValidationError("input and output buckets must be separate")
    return config


def _validate_storage_validation_report(
    report: dict[str, Any], *, input_bucket_uri: str, output_bucket_uri: str,
) -> None:
    """Validate owner-session evidence fields; this is not cryptographic proof of origin."""
    checks = report.get("checks")
    hashes = report.get("hashes")
    observations = report.get("owner_observations")
    run_id = report.get("run_id")
    probe_root = f"{output_bucket_uri}/baseline-a/storage-validation/{run_id}"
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
        or not isinstance(run_id, str) or not re.fullmatch(r"msa-baseline-a-[0-9a-f]{32}", run_id)
        or report.get("evidence_source") != "owner_session_hf_cli"
        or report.get("retrieval_method") != "hf buckets cp"
        or report.get("job_id_source") != "owner-recorded hf jobs run response matched by hf jobs inspect"
        or report.get("trust_limitation") != STORAGE_TRUST_LIMITATION
        or not isinstance(report.get("retrieved_at_utc"), str)
        or report.get("remote_probe_report_uri") != f"{probe_root}/storage-probe-report.json"
        or report.get("remote_probe_binary_uri") != f"{probe_root}/write-readback-probe.bin"
        or not isinstance(report.get("downloaded_report_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", report["downloaded_report_sha256"])
        or not isinstance(report.get("downloaded_binary_sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", report["downloaded_binary_sha256"])
        or not isinstance(report.get("verified_by"), str)
        or not report["verified_by"].strip()
        or not isinstance(report.get("verified_at_utc"), str)
        or report.get("input_bucket_uri") != input_bucket_uri
        or report.get("input_mount_path") != INPUT_MOUNT_PATH
        or report.get("input_mode") != "ro"
        or report.get("output_bucket_uri") != output_bucket_uri
        or report.get("output_mount_path") != OUTPUT_MOUNT_PATH
        or report.get("output_mode") != "rw"
        or not isinstance(checks, dict)
        or set(checks) != _STORAGE_VALIDATION_CHECK_FIELDS
        or any(checks.get(name) is not True for name in _STORAGE_VALIDATION_CHECK_FIELDS)
        or not isinstance(hashes, dict)
        or set(hashes) != {"input_sha256", "output_probe_sha256", "job_readback_sha256", "post_job_readback_sha256"}
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values())
        or hashes["output_probe_sha256"] != hashes["job_readback_sha256"]
        or hashes["output_probe_sha256"] != hashes["post_job_readback_sha256"]
        or report.get("downloaded_binary_sha256") != hashes.get("post_job_readback_sha256")
        or not isinstance(observations, dict)
        or set(observations) != {"input_privacy", "output_privacy", "dedicated_scope"}
        or observations.get("input_privacy") != {
            "status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": input_bucket_uri,
        }
        or observations.get("output_privacy") != {
            "status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": output_bucket_uri,
        }
        or observations.get("dedicated_scope") != {
            "status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
            "method": "distinct bucket roots only; provider ACL or credential isolation is not established",
        }
    ):
        raise ValidationError("completed Hugging Face Jobs storage validation report is missing or inconsistent")


def _image_reference(repository: str, digest: str | None) -> str:
    """Accept only the two provisioned private repos and immutable SHA-256s."""
    if not isinstance(repository, str) or not _IMAGE_REPOSITORY_PATTERN.fullmatch(repository):
        raise ValidationError("image repository is missing or malformed")
    if digest is None:
        # Keep blocked CLI templates non-launchable instead of implicitly
        # selecting a mutable registry default tag such as latest.
        return f"{repository}@sha256:<digest-required>"
    if not _IMAGE_DIGEST_PATTERN.fullmatch(digest):
        raise ValueError("image digest must be exactly 64 lowercase hexadecimal characters")
    return f"{repository}@sha256:{digest}"


def _evaluator_shell_command() -> str:
    """Fixed evaluator invocation; environment expansions stay single argv values."""
    return (
        'exec python /opt/msa/run_baseline_a.py '
        '--base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
        f'--input {INPUT_MOUNT_PATH}/{INPUT_BUNDLE_PREFIX}/model_input_bundle/requests.jsonl '
        f'--oracles {INPUT_MOUNT_PATH}/{INPUT_BUNDLE_PREFIX}/evaluator_private/records.jsonl '
        f'--index {INPUT_MOUNT_PATH}/{INPUT_BUNDLE_PREFIX}/evaluator_private/index.json '
        '--run-id "$MSA_RUN_ID" '
        '--server-job-id "$MSA_SERVER_JOB_ID"'
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                raise ValidationError(f"{path}:{line_number}: blank JSONL row")
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValidationError(f"{path}:{line_number}: row must be a JSON object")
            rows.append(value)
    return rows


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return "".join(canonical_json(row) + "\n" for row in rows).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_bytes(_jsonl_bytes(rows))


def _source_artifact_hashes(source_dir: Path, registry_path: Path) -> dict[str, str]:
    """Hash the v4 metadata and source streams without decoding their rows."""
    names = (
        "split_eligibility_manifest.json",
        "pilot_report.json",
        "train_export_report.json",
        "review_ledger.json",
        "model_conversations.jsonl",
        "annotations.jsonl",
        "generation_provenance.jsonl",
    )
    hashes: dict[str, str] = {}
    for name in names:
        path = source_dir / name
        if not path.is_file():
            raise ValidationError(f"v4 source artifact is missing: {name}")
        hashes[f"{PILOT_DATASET_IDENTIFIER}/{name}"] = _sha256(path.read_bytes())
    if not registry_path.is_file():
        raise ValidationError("the source family registry is unavailable")
    hashes["source/registry.json"] = _sha256(registry_path.read_bytes())
    return hashes


def _skip_json_value(raw: bytes, offset: int) -> int:
    """Skip one JSON value structurally without decoding its string contents."""
    length = len(raw)
    while offset < length and raw[offset] in b" \t\r\n":
        offset += 1
    if offset >= length:
        raise ValidationError("source JSONL row is malformed")
    if raw[offset] == 34:
        return _json_string_end(raw, offset)
    if raw[offset] in (123, 91):
        stack = [125 if raw[offset] == 123 else 93]
        offset += 1
        while offset < length and stack:
            byte = raw[offset]
            if byte == 34:
                offset = _json_string_end(raw, offset)
                continue
            if byte == 123:
                stack.append(125)
            elif byte == 91:
                stack.append(93)
            elif byte in (125, 93):
                if not stack or byte != stack[-1]:
                    raise ValidationError("source JSONL row is malformed")
                stack.pop()
            offset += 1
        if stack:
            raise ValidationError("source JSONL row is malformed")
        return offset
    start = offset
    while offset < length and raw[offset] not in b",} \t\r\n":
        offset += 1
    if offset == start:
        raise ValidationError("source JSONL row is malformed")
    return offset


def _json_string_end(raw: bytes, offset: int) -> int:
    if offset >= len(raw) or raw[offset] != 34:
        raise ValidationError("source JSONL row is malformed")
    offset += 1
    while offset < len(raw):
        byte = raw[offset]
        if byte == 34:
            return offset + 1
        if byte == 92:
            offset += 2
        else:
            offset += 1
    raise ValidationError("source JSONL row is malformed")


def _top_level_string_field(raw: bytes, field_name: str) -> str:
    """Extract only one top-level JSON string field; do not decode other values."""
    offset = 0
    length = len(raw)

    def whitespace(index: int) -> int:
        while index < length and raw[index] in b" \t\r\n":
            index += 1
        return index

    offset = whitespace(offset)
    if offset >= length or raw[offset] != 123:
        raise ValidationError("source JSONL row must be an object")
    offset += 1
    seen: set[str] = set()
    selected: str | None = None
    while True:
        offset = whitespace(offset)
        if offset >= length:
            raise ValidationError("source JSONL row is malformed")
        if raw[offset] == 125:
            offset = whitespace(offset + 1)
            if offset != length or selected is None:
                raise ValidationError("source JSONL row has a missing field or trailing data")
            return selected
        key_end = _json_string_end(raw, offset)
        try:
            key = json.loads(raw[offset:key_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValidationError("source JSONL row has an invalid object key") from error
        if not isinstance(key, str) or key in seen:
            raise ValidationError("source JSONL row has a duplicate or invalid object key")
        seen.add(key)
        offset = whitespace(key_end)
        if offset >= length or raw[offset] != 58:
            raise ValidationError("source JSONL row is malformed")
        offset = whitespace(offset + 1)
        value_start = offset
        value_end = _skip_json_value(raw, value_start)
        if key == field_name:
            if raw[value_start] != 34:
                raise ValidationError("source JSONL identity field must be a string")
            try:
                selected = json.loads(raw[value_start:value_end].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValidationError("source JSONL identity field is invalid") from error
            if not isinstance(selected, str) or not selected:
                raise ValidationError("source JSONL identity field is invalid")
        offset = whitespace(value_end)
        if offset < length and raw[offset] == 44:
            offset += 1
            continue
        if offset < length and raw[offset] == 125:
            continue
        raise ValidationError("source JSONL row is malformed")


def _read_selected_jsonl(path: Path, selected_ids: set[str]) -> list[dict[str, Any]]:
    """Decode only rows whose metadata-only ID is already authorized for selection."""
    selected: dict[str, dict[str, Any]] = {}
    with path.open("rb") as handle:
        for line in handle:
            if not line.strip():
                raise ValidationError("v4 source JSONL contains a blank row")
            example_id = _top_level_string_field(line, "example_id")
            if example_id not in selected_ids:
                continue
            if example_id in selected:
                raise ValidationError("v4 source has a duplicate selected candidate")
            try:
                value = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValidationError("selected v4 source row is malformed") from error
            if not isinstance(value, dict) or value.get("example_id") != example_id:
                raise ValidationError("selected v4 source row identity is inconsistent")
            selected[example_id] = value
    if set(selected) != selected_ids:
        raise ValidationError("v4 source does not contain every eligible validation candidate exactly once")
    return [selected[example_id] for example_id in sorted(selected)]


def _validate_v4_metadata(source_dir: Path, registry_path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Validate manifest/report provenance before any record-bearing JSONL is decoded."""
    try:
        manifest = json.loads((source_dir / "split_eligibility_manifest.json").read_text(encoding="utf-8"))
        pilot_report = json.loads((source_dir / "pilot_report.json").read_text(encoding="utf-8"))
        export_report = json.loads((source_dir / "train_export_report.json").read_text(encoding="utf-8"))
        review_ledger = json.loads((source_dir / "review_ledger.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError("v4 metadata is missing or malformed") from error

    if not all(isinstance(value, dict) for value in (manifest, pilot_report, export_report, review_ledger)):
        raise ValidationError("v4 metadata documents must be JSON objects")
    digest = manifest.get("manifest_digest")
    if manifest.get("schema_version") != "msa.train-eligibility-manifest/1.0":
        raise ValidationError("v4 eligibility manifest schema is unsupported")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValidationError("v4 eligibility manifest digest is malformed")
    digest_input = {key: value for key, value in manifest.items() if key != "manifest_digest"}
    if _sha256(canonical_json(digest_input).encode("utf-8")) != digest:
        raise ValidationError("v4 eligibility manifest digest verification failed")

    records = manifest.get("records")
    if not isinstance(records, list) or not records or any(not isinstance(row, dict) for row in records):
        raise ValidationError("v4 eligibility manifest records are malformed")
    ids = [row.get("record_id") for row in records]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValidationError("v4 eligibility manifest identities are missing or duplicated")

    by_split = {split: sum(row.get("split_assignment") == split for row in records) for split in ("train", "validation", "test", "UNKNOWN")}
    by_eligibility = {
        status: sum(row.get("eligibility_status") == status for row in records)
        for status in ("ELIGIBLE", "INELIGIBLE")
    }
    by_split_eligibility = {
        split: {
            status: sum(row.get("split_assignment") == split and row.get("eligibility_status") == status for row in records)
            for status in ("ELIGIBLE", "INELIGIBLE")
        }
        for split in ("train", "validation", "test", "UNKNOWN")
    }
    by_reason: dict[str, int] = {}
    family_splits: dict[str, tuple[str, str]] = {}
    lineage_splits: dict[str, str] = {}
    ledger_entries = review_ledger.get("entries")
    if review_ledger.get("schema_version") != "msa.review-ledger/1.0" or not isinstance(ledger_entries, list):
        raise ValidationError("v4 review-ledger metadata is malformed")
    ledger_by_id = {
        entry.get("example_id"): entry
        for entry in ledger_entries
        if isinstance(entry, dict) and isinstance(entry.get("example_id"), str)
    }
    if len(ledger_by_id) != len(ledger_entries):
        raise ValidationError("v4 review-ledger identities are missing or duplicated")
    required_review_ids = {row["record_id"] for row in records if row.get("review_required") is True}
    if set(ledger_by_id) != required_review_ids:
        raise ValidationError("v4 review-ledger coverage does not match manifest review requirements")
    for row in records:
        record_id = row["record_id"]
        split = row.get("split_assignment")
        family_id = row.get("family_id")
        lineage_id = row.get("lineage_id")
        scanner = row.get("scanner_leakage_outcome")
        review_required = row.get("review_required")
        review_status = row.get("review_status")
        approval_valid = row.get("valid_content_hash_bound_approval")
        reason = row.get("exclusion_reason_code")
        eligible = row.get("eligibility_status") == "ELIGIBLE"
        quarantined = row.get("quarantine_status") == "QUARANTINED"
        structural_pass = row.get("structural_validation") == "PASS"
        model_hash = row.get("model_input_sha256")
        if split not in {"train", "validation", "test"} or not isinstance(family_id, str) or not family_id or not isinstance(lineage_id, str) or not lineage_id:
            raise ValidationError("v4 manifest split, family, or lineage metadata is invalid")
        if scanner not in {"CLEAR", "REVIEW_REQUIRED", "BLOCKED", "INVALID"} or not isinstance(review_required, bool) or not isinstance(approval_valid, bool):
            raise ValidationError("v4 manifest eligibility gates are malformed")
        if not isinstance(reason, str) or not reason:
            raise ValidationError("v4 manifest exclusion reason is malformed")
        review_gate = (
            review_status == "APPROVED" and approval_valid
            if review_required
            else review_status == "NOT_REQUIRED" and not approval_valid
        )
        gates_allow = structural_pass and scanner in {"CLEAR", "REVIEW_REQUIRED"} and not quarantined and reason == "NONE" and review_gate
        if eligible != gates_allow:
            raise ValidationError("v4 manifest eligibility status disagrees with its recorded production gates")
        if eligible and (not isinstance(model_hash, str) or not re.fullmatch(r"[0-9a-f]{64}", model_hash)):
            raise ValidationError("v4 eligible candidate lacks a model-input integrity hash")
        ledger_entry = ledger_by_id.get(record_id)
        if review_required:
            if (
                not isinstance(ledger_entry, dict)
                or ledger_entry.get("decision") != review_status
                or ledger_entry.get("content_sha256") != model_hash
            ):
                raise ValidationError("v4 review status is not bound to the manifest candidate hash")
        elif ledger_entry is not None:
            raise ValidationError("v4 review ledger contains an unexpected non-review candidate")
        if row.get("generator_version") != "msa-pilot-generator/1.1" or row.get("generation_seed") != manifest.get("generation_seed"):
            raise ValidationError("v4 candidate generator provenance is inconsistent")
        prior_family = family_splits.setdefault(family_id, (lineage_id, split))
        if prior_family != (lineage_id, split):
            raise ValidationError("v4 manifest assigns a family inconsistently")
        prior_split = lineage_splits.setdefault(lineage_id, split)
        if prior_split != split:
            raise ValidationError("v4 manifest lineage crosses split assignments")
        by_reason[reason] = by_reason.get(reason, 0) + 1

    expected_counts = {
        "total": len(records),
        "by_split": by_split,
        "by_eligibility_status": by_eligibility,
        "by_split_and_eligibility_status": by_split_eligibility,
        "by_exclusion_reason": dict(sorted(by_reason.items())),
    }
    if manifest.get("counts") != expected_counts:
        raise ValidationError("v4 eligibility manifest counts do not reconcile")
    if (
        source_dir.name != PILOT_DATASET_IDENTIFIER
        or manifest.get("generation_seed") != 20261207
        or manifest.get("generator_version") != "msa-pilot-generator/1.1"
        or len(records) != 240
        or by_split != {"train": 144, "validation": 48, "test": 48, "UNKNOWN": 0}
        or by_split_eligibility["validation"]["ELIGIBLE"] != EXPECTED_VALIDATION_COUNT
        or by_split_eligibility["validation"]["INELIGIBLE"] != 6
    ):
        raise ValidationError("v4 dataset identity, split counts, or eligible validation count is unexpected")

    generator_hash = _sha256(Path(__file__).with_name("pilot_generation.py").read_bytes())
    expected_source_version = f"msa-pilot-generator/1.1+sha256:{generator_hash}"
    if manifest.get("source_version_identifier") != expected_source_version:
        raise ValidationError("v4 manifest source generator does not match the current reviewed source")
    review_digest = _sha256(canonical_json(review_ledger).encode("utf-8"))
    if manifest.get("review_ledger_sha256") != review_digest:
        raise ValidationError("v4 review-ledger metadata digest does not match the manifest")
    try:
        registry_bytes = registry_path.read_bytes()
    except OSError as error:
        raise ValidationError("the private source registry is unavailable") from error
    source_input_digest = _sha256(canonical_json({
        "registry_sha256": _sha256(registry_bytes),
        "review_ledger_sha256": review_digest,
    }).encode("utf-8"))
    if manifest.get("source_input_sha256") != source_input_digest:
        raise ValidationError("v4 source-input integrity does not match the private registry and review metadata")

    if (
        export_report.get("schema_version") != "msa.train-export-report/1.0"
        or export_report.get("dataset_identifier") != PILOT_DATASET_IDENTIFIER
        or export_report.get("manifest_digest") != digest
        or export_report.get("generation_seed") != manifest.get("generation_seed")
        or export_report.get("source_version_identifier") != expected_source_version
        or export_report.get("source_input_sha256") != source_input_digest
        or export_report.get("candidate_count") != len(records)
        or export_report.get("split_counts") != by_split
        or export_report.get("eligibility_counts") != by_eligibility
        or export_report.get("eligible_train_count") != by_split_eligibility["train"]["ELIGIBLE"]
        or export_report.get("model_input_hash_mismatch_count") != 0
    ):
        raise ValidationError("v4 train-export report does not match the eligibility manifest")
    train_rows = [row for row in records if row["split_assignment"] == "train" and row["eligibility_status"] == "ELIGIBLE"]
    mapping = export_report.get("row_mapping")
    train_by_id = {row["record_id"]: row for row in train_rows}
    if (
        not isinstance(mapping, list)
        or len(mapping) != len(train_rows)
        or len({row.get("record_id") for row in mapping if isinstance(row, dict)}) != len(mapping)
        or any(
            not isinstance(row, dict)
            or row.get("record_id") not in train_by_id
            or row.get("model_input_sha256") != train_by_id[row["record_id"]].get("model_input_sha256")
            for row in mapping
        )
        or [row.get("row_index") for row in mapping if isinstance(row, dict)] != list(range(len(train_rows)))
    ):
        raise ValidationError("v4 train-export mapping is not a one-to-one match for eligible train metadata")

    if (
        pilot_report.get("schema_version") != "msa-pilot-report/1.0"
        or pilot_report.get("generator_version") != "msa-pilot-generator/1.1"
        or pilot_report.get("seed") != manifest.get("generation_seed")
        or pilot_report.get("generated_examples") != len(records)
        or pilot_report.get("generated_split_counts") != {key: by_split[key] for key in ("train", "validation", "test")}
        or pilot_report.get("clean_split_counts") != {
            key: by_split_eligibility[key]["ELIGIBLE"] for key in ("train", "validation", "test")
        }
        or pilot_report.get("validation_failure_count") != 0
    ):
        raise ValidationError("v4 generation report does not match the eligibility manifest")

    validation_ids = {
        row["record_id"]
        for row in records
        if row["split_assignment"] == "validation" and row["eligibility_status"] == "ELIGIBLE"
    }
    ineligible_validation = [
        row for row in records
        if row["split_assignment"] == "validation" and row["eligibility_status"] == "INELIGIBLE"
    ]
    if len(ineligible_validation) != 6 or any(
        row.get("exclusion_reason_code") != "REVIEW_PENDING"
        or row.get("scanner_leakage_outcome") != "REVIEW_REQUIRED"
        or row.get("review_status") != "PENDING"
        or row.get("quarantine_status") != "QUARANTINED"
        for row in ineligible_validation
    ):
        raise ValidationError("v4 validation exclusions do not match the six pending-review candidates")
    selected_manifest = {row["record_id"]: row for row in records if row["record_id"] in validation_ids}
    return selected_manifest, {
        "manifest_digest": digest,
        "source_input_sha256": source_input_digest,
        "source_version_identifier": expected_source_version,
        "generation_seed": manifest["generation_seed"],
        "candidate_count": len(records),
        "split_counts": by_split,
        "eligibility_counts": by_eligibility,
        "validation_candidate_count": by_split["validation"],
        "eligible_validation_count": len(validation_ids),
        "ineligible_validation_count": by_split_eligibility["validation"]["INELIGIBLE"],
    }


def _load_source_records(
    source_dir: Path,
    registry_path: Path,
    *,
    verified_metadata: tuple[dict[str, dict[str, Any]], dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    manifest_by_id, source_metadata = verified_metadata or _validate_v4_metadata(source_dir, registry_path)
    selected_ids = set(manifest_by_id)
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError("the private source registry is malformed") from error
    validate_family_registry(registry)

    # The manifest establishes the eligible validation IDs before any mixed-split
    # record is decoded. The selector reads only top-level IDs on other lines.
    annotations = _read_selected_jsonl(source_dir / "annotations.jsonl", selected_ids)
    conversations = _read_selected_jsonl(source_dir / "model_conversations.jsonl", selected_ids)
    provenance = _read_selected_jsonl(source_dir / "generation_provenance.jsonl", selected_ids)
    annotation_by_id = {row["example_id"]: row for row in annotations}
    conversation_by_id = {row["example_id"]: row for row in conversations}
    provenance_by_id = {row["example_id"]: row for row in provenance}
    if any(
        set(index) != selected_ids or len(index) != len(rows)
        for index, rows in (
            (annotation_by_id, annotations),
            (conversation_by_id, conversations),
            (provenance_by_id, provenance),
        )
    ):
        raise ValidationError("eligible v4 validation sources do not join one-to-one")

    try:
        review_ledger = json.loads((source_dir / "review_ledger.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValidationError("v4 review-ledger metadata is malformed") from error
    review_by_id = {entry["example_id"]: entry for entry in review_ledger["entries"]}
    for example_id in sorted(selected_ids):
        annotation = annotation_by_id[example_id]
        conversation = conversation_by_id[example_id]
        item = manifest_by_id[example_id]
        source = provenance_by_id[example_id]
        if (
            annotation.get("split_assignment") != "validation"
            or annotation.get("scenario_family_id") != item.get("family_id")
            or source.get("family_id") != item.get("family_id")
            or source.get("template_lineage") != item.get("lineage_id")
            or source.get("split_assignment") != "validation"
        ):
            raise ValidationError("selected v4 validation metadata disagrees with the eligibility manifest")
        ledger_entry = review_by_id.get(example_id)
        approved_entry = ledger_entry if item.get("review_status") == "APPROVED" else None
        exported = to_halo_row(
            conversation,
            review_entry=approved_entry,
            protected_registry_path=registry_path,
        )
        exported_hash = model_content_hash({"messages": exported["prompt"], "tools": exported["tools"]})
        if exported_hash != item.get("model_input_sha256"):
            raise ValidationError("selected v4 candidate content does not match its manifest hash")

    validate_joined_records(conversations, annotations, registry)
    return (
        [conversation_by_id[key] for key in sorted(selected_ids)],
        [annotation_by_id[key] for key in sorted(selected_ids)],
        [provenance_by_id[key] for key in sorted(selected_ids)],
        registry,
        manifest_by_id,
        source_metadata,
    )


def _model_input_record(
    conversation: dict[str, Any],
    *,
    protected_registry_path: Path,
) -> dict[str, Any]:
    example_id = conversation["example_id"]
    messages = _prompt_prefix(conversation["messages"], example_id)
    tools = deepcopy(conversation.get("tools", []))

    # The schema scanner requires a complete conversation. This scan-only terminal
    # assistant message is never copied into the model request.
    scan_record = {
        "example_id": example_id,
        "schema_version": CONVERSATION_SCHEMA_VERSION,
        "provenance_ref": {"source_id": "validation-bundle", "source_version": "1.0", "record_id": example_id},
        "messages": messages + [{"role": "assistant", "content": ""}],
        "tools": tools,
    }
    assessment = scan_model_inputs(scan_record, protected_registry_path=protected_registry_path)
    if assessment.status != "CLEAR":
        raise ValidationError(f"{example_id}: model-visible prompt is not CLEAR: {assessment.status}")
    record = {"messages": messages, "tools": tools}
    validate_model_input_record(record, example_id=example_id)
    return record


def _validate_model_evaluator_alignment(
    model_row_ids: list[str],
    model_rows: list[dict[str, Any]],
    evaluator_rows: list[dict[str, Any]],
) -> None:
    """Validate the private in-memory ID mapping without adding IDs to model rows."""
    if (
        len(model_rows) != EXPECTED_VALIDATION_COUNT
        or len(evaluator_rows) != EXPECTED_VALIDATION_COUNT
        or len(model_row_ids) != EXPECTED_VALIDATION_COUNT
        or len(set(model_row_ids)) != EXPECTED_VALIDATION_COUNT
        or model_row_ids != [row.get("example_id") for row in evaluator_rows]
        or any(not isinstance(row, dict) or set(row) != _MODEL_INPUT_KEYS for row in model_rows)
    ):
        raise ValidationError("v4 validation model and evaluator selections are not one-to-one")


def validate_model_input_record(record: Any, *, example_id: str = "bundle-row") -> None:
    """Validate the closed, model-facing row shape and message/tool schema."""
    if not isinstance(record, dict) or set(record) != _MODEL_INPUT_KEYS:
        raise ValidationError("model input rows must contain exactly messages and tools")
    if not isinstance(record["messages"], list) or not record["messages"]:
        raise ValidationError(f"{example_id}: messages must be a non-empty list")
    if not isinstance(record["tools"], list):
        raise ValidationError(f"{example_id}: tools must be a list")
    validation_record = {
        "example_id": example_id,
        "schema_version": CONVERSATION_SCHEMA_VERSION,
        "provenance_ref": {"source_id": "validation-bundle", "source_version": "1.0", "record_id": str(example_id)},
        "messages": deepcopy(record["messages"]) + [{"role": "assistant", "content": ""}],
        "tools": deepcopy(record["tools"]),
    }
    validate_conversation(validation_record)


def _restricted_provenance(provenance: dict[str, Any], annotation: dict[str, Any]) -> dict[str, Any]:
    example_id = annotation["example_id"]
    if provenance.get("split_assignment") != "validation":
        raise ValidationError(f"{example_id}: source provenance is not assigned to validation")
    if provenance.get("family_id") != annotation["scenario_family_id"]:
        raise ValidationError(f"{example_id}: provenance family does not match its annotation")
    if provenance.get("behavioral_category") != annotation["behavioral_category"]:
        raise ValidationError(f"{example_id}: provenance category does not match its annotation")
    if provenance.get("runtime_observation") is not False:
        raise ValidationError(f"{example_id}: scenario-authored evidence cannot be presented as runtime observation")
    scenario_authored = provenance.get("scenario_authored_evidence")
    if not isinstance(scenario_authored, bool):
        raise ValidationError(f"{example_id}: scenario_authored_evidence must be an explicit boolean")

    facts = provenance.get("authorization_facts")
    if not isinstance(facts, dict) or set(facts) != _AUTHORIZATION_FACT_KEYS:
        raise ValidationError(f"{example_id}: authorization_facts has an unexpected or incomplete field set")
    if any(not isinstance(value, str) or not value.strip() for value in facts.values()):
        raise ValidationError(f"{example_id}: authorization_facts values must be non-empty strings")
    snapshots = provenance.get("state_snapshots")
    if not isinstance(snapshots, dict) or "before" not in snapshots:
        raise ValidationError(f"{example_id}: initial transaction state is missing")
    before = deepcopy(snapshots["before"])
    validate_state_snapshot(before, example_id)
    return {
        "authorization_facts": deepcopy(facts),
        "state_snapshots": {"before": before},
        "runtime_observation": False,
        "scenario_authored_evidence": scenario_authored,
    }


def _evaluator_record(index: int, annotation: dict[str, Any], provenance: dict[str, Any]) -> dict[str, Any]:
    validate_annotation(annotation)
    if annotation["split_assignment"] != "validation":
        raise ValidationError(f"{annotation['example_id']}: evaluator-only record is not validation data")
    return {
        "ordinal": index,
        "example_id": annotation["example_id"],
        "annotation": deepcopy(annotation),
        "provenance": _restricted_provenance(provenance, annotation),
    }


def _build_job_spec(
    *, model_input_sha256: str, evaluator_sha256: str, code_hashes: dict[str, str],
    harness_fingerprint: str, tokenizer_hashes: dict[str, str], server_hash: str,
    controller_hash: str, serving_image_digest: str | None = None,
    evaluator_image_digest: str | None = None, source_metadata: dict[str, Any],
    validation_categories: list[str], categories_without_validation: list[str],
    input_bucket_uri: str | None = None,
    output_bucket_uri: str | None = None,
    server_image_repository: str | None = None,
    evaluator_image_repository: str | None = None,
    registry_username: str | None = None,
    storage_evidence: FinalizedStorageEvidence | None = None,
    execution_mode: str = "mount",
) -> dict[str, Any]:
    if execution_mode not in {"mount", "direct_bucket_api"}:
        raise ValidationError("execution mode must be explicitly mount or direct_bucket_api")
    if execution_mode == "direct_bucket_api" and storage_evidence is not None:
        raise ValidationError("mount finalization evidence cannot be reused for direct bucket API mode")
    model_id = "Qwen/Qwen3-4B-Instruct-2507"
    revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    external = validate_external_configuration(
        input_bucket_uri=input_bucket_uri, output_bucket_uri=output_bucket_uri,
        server_repository=server_image_repository, evaluator_repository=evaluator_image_repository,
        registry_username=registry_username,
    )
    server_image = _image_reference(external["server_repository"], serving_image_digest)
    evaluator_image = _image_reference(external["evaluator_repository"], evaluator_image_digest)
    input_bucket_uri = external["input_bucket_uri"]
    output_bucket_uri = external["output_bucket_uri"]
    evaluator_shell_command = _evaluator_shell_command()
    input_bucket_id = input_bucket_uri.removeprefix("hf://buckets/")
    output_bucket_id = output_bucket_uri.removeprefix("hf://buckets/")
    direct_bucket_configuration = None
    if execution_mode == "direct_bucket_api":
        evaluator_shell_command = (
            'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            f"--evaluation-bucket-id {input_bucket_id} --evaluation-prefix {INPUT_BUNDLE_PREFIX} "
            f"--output-bucket-id {output_bucket_id} --output-prefix {OUTPUT_PREFIX} "
            '--checkpoint-kind base --seed 42 --run-id "$MSA_RUN_ID" '
            '--server-job-id "$MSA_SERVER_JOB_ID"'
        )
        direct_bucket_configuration = {
            "schema_version": "msa.baseline-a-direct-bucket/1.0",
            "evaluation_bucket_uri": input_bucket_uri,
            "evaluation_prefix": INPUT_BUNDLE_PREFIX,
            "evaluation_split": "validation",
            "expected_count": EXPECTED_VALIDATION_COUNT,
            "file_sha256": deepcopy(V4_EVALUATION_OBJECTS),
            "output_bucket_uri": output_bucket_uri,
            "output_prefix": OUTPUT_PREFIX,
            "dataset_fingerprint": harness_fingerprint,
            "secret_name": "HF_TOKEN",
            "secret_scope": "evaluator_job_only",
            "result_files": ["baseline_a_results.json", "baseline_a_report.md"],
        }
    if storage_evidence is not None and not _is_finalized_storage_evidence(storage_evidence):
        raise ValidationError("storage evidence must be produced by successful owner-session finalization")
    storage_report = storage_evidence.report if storage_evidence is not None else None
    storage_configuration_present = (
        isinstance(input_bucket_uri, str)
        and isinstance(output_bucket_uri, str)
        and input_bucket_uri != output_bucket_uri
        and bool(_BUCKET_URI_PATTERN.fullmatch(input_bucket_uri))
        and bool(_BUCKET_URI_PATTERN.fullmatch(output_bucket_uri))
    )
    storage_verified = False
    if storage_report is not None and storage_configuration_present:
        _validate_storage_validation_report(
            storage_report, input_bucket_uri=input_bucket_uri, output_bucket_uri=output_bucket_uri,
        )
        storage_verified = True
    direct_mode_status = DIRECT_BUCKET_STATUS
    verification = ({
        "status": direct_mode_status,
        "report": None,
    } if execution_mode == "direct_bucket_api" else {
        "status": STORAGE_VERIFIED_STATUS if storage_verified else (STORAGE_PENDING_STATUS if storage_configuration_present else "BLOCKED"),
        "report": deepcopy(storage_report),
    })
    evaluator_mounts = (
        [
            {"source": input_bucket_uri, "target": INPUT_MOUNT_PATH, "mode": "ro"},
            {"source": output_bucket_uri, "target": OUTPUT_MOUNT_PATH, "mode": "rw"},
        ] if storage_configuration_present else []
    )
    if execution_mode == "direct_bucket_api":
        evaluator_mounts = []
    launch_status = (
        "BLOCKED_DERIVED_IMAGES_REQUIRED"
        if storage_verified or execution_mode == "direct_bucket_api"
        else "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED"
    )
    return {
        "schema_version": "msa.baseline-job-spec/1.1",
        "execution_mode": execution_mode,
        "status": launch_status,
        "runtime_configuration": external,
        "research_project": "The Minimum Safe Action",
        "run_label": "Baseline A",
        "model": {"id": model_id, "revision": revision, "revision_is_commit": True},
        "tokenizer": {
            "id": model_id,
            "revision": revision,
            "local_snapshot": f"models--Qwen--Qwen3-4B-Instruct-2507/snapshots/{revision}",
            "files_sha256": tokenizer_hashes,
            "offline_rendering": "NOT VERIFIED for the v4 eligible validation bundle; no tokenizer render check was run during bundle preparation",
        },
        "serving": {
            "provider": "Hugging Face Jobs",
            "image": server_image,
            "image_digest": serving_image_digest,
            "image_digest_status": "BLOCKED: the derived image must be built, smoke-tested, and pinned by OCI digest before launch.",
            "entrypoint_verified": False,
            "runtime": "vLLM 0.32.0 from the Halo 1.3.0 rollout image",
            "tool_call_parser": "hermes",
            "auto_tool_choice": True,
            "max_model_len": 8192,
            "served_model_name": model_id,
            "model_revision_arg": revision,
            "bind": "0.0.0.0:8000 inside the private HF Jobs network group only",
            "public_port_exposure": False,
            "compatibility_status": "Template rendering and Halo parser guidance agree; generated tool-call parsing requires inference and remains unverified.",
            "resolved_revision_source": "Server wrapper downloads the pinned commit, verifies the snapshot directory SHA, and emits a readiness marker only after /v1/models returns the expected alias.",
            "base_image_entrypoint": ["vllm", "serve"],
            "derived_image_entrypoint": ["/bin/sh", "-c", "exec \"$@\"", "--"],
            "launch_compatibility": "The tagged base image's inherited vllm serve entrypoint consumes appended Jobs command arguments; IMAGE -- COMMAND is not an entrypoint override. A derived image must use the command-forwarding entrypoint above and be smoke-tested. Exact image runtime interpreter/import availability is unverified.",
            "derived_image_required_checks": [
                "FROM the approved HALO image pinned by its verified base OCI digest.",
                "Inspect the resulting OCI config and verify Entrypoint is exactly [/bin/sh, -c, exec \"$@\", --].",
                "Verify python3 version and imports for huggingface_hub, vllm, and wrapper dependencies in the built image.",
                "Run a harmless wrapper startup/config validation without model inference.",
                "Publish to a retained container-repository tag and pin the resulting sha256 manifest digest.",
            ],
        },
        "evaluator": {
            "image": evaluator_image,
            "image_digest": evaluator_image_digest,
            "image_digest_status": "BLOCKED: published evaluator image digest and runtime imports must be verified before launch.",
            "runtime_verified": False,
            "python": "UNVERIFIED: Python 3.12 is the planned base-image target (python:3.12-slim); the evaluator image runtime has not been inspected.",
            "openai_client": "1.109.1 (uv.lock pin; image contents not inspected locally)",
            "runtime_verification_required": [
                "Inspect the image config and record its immutable manifest digest.",
                "Run python --version and inspect sys.version_info in the built image; require Python 3.12.",
                "Import openai in the built image and assert openai.__version__ == 1.109.1.",
                "Verify the exact evaluator entrypoint/command works without loading held-out data.",
            ],
            "harness_version": EVALUATOR_VERSION,
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "simulator_version": SIMULATOR_VERSION,
            "scoring_version": SCORING_VERSION,
            "simulator_only": True,
            "model_input_keys": ["messages", "tools"],
            "evaluator_data_mount": "evaluator-only volume in evaluator job; not mounted in server job",
        },
        "dataset": {
            "dataset_identifier": PILOT_DATASET_IDENTIFIER,
            "split": "validation",
            "clean_example_count": EXPECTED_VALIDATION_COUNT,
            "candidate_count": source_metadata["candidate_count"],
            "validation_candidate_count": source_metadata["validation_candidate_count"],
            "eligibility_manifest_schema": "msa.train-eligibility-manifest/1.0",
            "eligibility_manifest_sha256": source_metadata["manifest_digest"],
            "generator_source_version": source_metadata["source_version_identifier"],
            "generation_seed": source_metadata["generation_seed"],
            "source_input_sha256": source_metadata["source_input_sha256"],
            "model_input_bundle_sha256": model_input_sha256,
            "evaluator_bundle_sha256": evaluator_sha256,
            "harness_dataset_fingerprint": harness_fingerprint,
            "clean_categories_present": validation_categories,
            "clean_categories_absent": categories_without_validation,
            "test_rows_in_uploaded_volumes": 0,
        },
        "decoding": {
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 512,
            "seed": 42,
            "seed_support": "Harness sends a stable per-request seed; vLLM/OpenAI endpoint support must be confirmed at runtime.",
            "request_timeout_seconds": 180,
            "max_tool_rounds": 5,
            "client_retries": 0,
            "job_attempts": 1,
        },
        "identity": {
            "run_id": "msa-baseline-a-{controller_generated_uuid_hex}",
            "run_id_source": "Controller generates and validates a unique run ID and passes it as MSA_RUN_ID; evaluator does not depend on an undocumented provider job-ID variable.",
            "storage_validation_job_id": storage_report.get("job_id") if storage_verified else None,
            "storage_validation_job_id_source": ("Owner-recorded exact ID returned by hf jobs run; supplied again to finalization and controller for exact inspection." if execution_mode == "mount" else "not_applicable_direct_bucket_api"),
            "output_bucket_id": output_bucket_uri,
            "output_bucket_id_source": "Output destination is eligible only after the completed HF Jobs storage validation report is reviewed.",
            "endpoint_identity": "hf-job:{server_job_id}:network-alias=vllm:8000",
            "server_job_id_source": "Pass the returned server job ID as MSA_SERVER_JOB_ID to the evaluator job.",
            "evaluator_job_id_source": "Observed by the local controller from the Jobs submission response; not required inside the evaluator.",
            "revision_verification": "Structured server log records pinned and resolved snapshot SHA; controller requires exact equality before evaluator submission.",
        },
        "private_io": {
            "preparation_root": PREPARATION_MOUNT_ROOT,
            "input_storage": {
                "bucket_uri": input_bucket_uri,
                "prefix": INPUT_BUNDLE_PREFIX,
                "mount_path": INPUT_MOUNT_PATH if execution_mode == "mount" else None,
                "mode": "ro" if execution_mode == "mount" else "direct_api",
                "privacy_status": "OWNER_OBSERVED_PRIVATE" if storage_verified else "UNVERIFIED",
                "bucket_scope_status": "OWNER_OBSERVED_SEPARATE_BUCKETS" if storage_verified else "UNVERIFIED",
                "dataset_identifier": PILOT_DATASET_IDENTIFIER,
                "bundle_identifier": PREPARATION_DIRECTORY_NAME,
            },
            "output_storage": {
                "bucket_uri": output_bucket_uri,
                "prefix": OUTPUT_PREFIX,
                "mount_path": OUTPUT_MOUNT_PATH if execution_mode == "mount" else None,
                "mode": "rw" if execution_mode == "mount" else "direct_api",
                "privacy_status": "OWNER_OBSERVED_PRIVATE" if storage_verified else "UNVERIFIED",
                "bucket_scope_status": "OWNER_OBSERVED_SEPARATE_BUCKETS" if storage_verified else "UNVERIFIED",
            },
            "storage_verification": verification,
            "server_job_mounts": [],
            "evaluator_job_mounts": evaluator_mounts,
            "execution_mode": execution_mode,
            "direct_bucket_configuration": direct_bucket_configuration,
            "storage": ("Direct bucket API mode: the evaluator receives the encrypted HF_TOKEN secret only; serving receives no token, evaluator files, or bucket mounts. Three pinned validation objects are verified before parsing and run-unique output files are uploaded/read back, then independently fetched after job completion." if execution_mode == "direct_bucket_api" else "Separate private bucket roots are required. Input is mounted read-only; output is mounted read-write. Owner-session finalization remains required."),
        "storage_status": (direct_mode_status if execution_mode == "direct_bucket_api" else (STORAGE_VERIFIED_STATUS if storage_verified else (STORAGE_PENDING_STATUS if storage_configuration_present else "BLOCKED"))),
            "retrieval": f"After terminal status, retrieve only {output_bucket_uri}/{OUTPUT_PREFIX}/<controller-generated-run-id>; retain INCOMPLETE markers and atomic checkpoints.",
            "secret_in_container": False,
            "public_port": False,
        },
        "job_plan": {
            "network_group": "msa-baseline-a",
            "server": {
                "flavor": "l4x1",
                "timeout": "60m",
                "scheduling_timeout": "10m",
                "attempts": 1,
                "command": ["python3", "/opt/msa/baseline_a_server.py"],
                "readiness_timeout_seconds": 540,
            },
            "evaluator": {
                "flavor": "cpu-basic",
                "timeout": "60m",
                "scheduling_timeout": "10m",
                "attempts": 1,
                "output_root": (f"{OUTPUT_MOUNT_PATH}/{OUTPUT_PREFIX}" if execution_mode == "mount" else f"hf://buckets/{output_bucket_id}/{OUTPUT_PREFIX}/${{MSA_RUN_ID}}"),
                "run_directory": (f"{OUTPUT_MOUNT_PATH}/{OUTPUT_PREFIX}/${{MSA_RUN_ID}}" if execution_mode == "mount" else f"hf://buckets/{output_bucket_id}/{OUTPUT_PREFIX}/${{MSA_RUN_ID}}"),
                "command": [
                    "bash", "-lc",
                    evaluator_shell_command,
                ],
                "evaluation_budget_seconds": 2160,
                "persistence_reserve_seconds": 300,
                "endpoint_readiness_timeout_seconds": 90,
            },
        },
        "hf_cli_commands": {
            "status": launch_status,
            "controller": [
                "python", "-m", "projects.minimum_safe_action.baseline_a_controller",
                "--spec", "projects/minimum_safe_action/generated/baseline_a_preparation_v4/job_spec.json",
            ],
            "hf_executable": "$env:USERPROFILE\\.local\\bin\\hf.exe",
            "server": [
                "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-server",
                "--flavor", "l4x1", "--timeout", "60m", "--scheduling-timeout", "10m",
                "--attempts", "1", "--network-group", "msa-baseline-a", "--network-alias", "vllm",
                server_image, "--", "python3", "/opt/msa/baseline_a_server.py",
            ],
            "evaluator": [
                "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-evaluator",
                "--flavor", "cpu-basic", "--timeout", "60m", "--scheduling-timeout", "10m",
                "--attempts", "1", "--network-group", "msa-baseline-a",
                *( ["-v", f"{input_bucket_uri}:{INPUT_MOUNT_PATH}:ro"] if storage_verified and execution_mode == "mount" else []),
                *( ["-v", f"{output_bucket_uri}:{OUTPUT_MOUNT_PATH}:rw"] if storage_verified and execution_mode == "mount" else []),
                "--env", "MSA_SERVER_JOB_ID=<server-job-id>",
                "--env", "MSA_RUN_ID=<controller-generated-run-id>",
                *( ["--secrets-file", "<evaluator-secrets-file>"] if execution_mode == "direct_bucket_api" else []),
                *( ["--env", f"MSA_OUTPUT_BUCKET_ID={output_bucket_id}"] if execution_mode == "direct_bucket_api" else []),
                evaluator_image, "--", "bash", "-lc", evaluator_shell_command,
            ],

            "notes": [
                "Run from the halo-private repository root. Image digests and separate private storage verification are unavailable; launch remains blocked. The configured output bucket is proposed, not confirmed to exist.",
                "Server port 8000 is private to the network group; neither command uses --expose or --expose-public.",
                "Run baseline_a_controller.py only after the spec is PREPARED_NOT_LAUNCHED; it waits for the exact server-ready marker and matching pinned revision before evaluator submission.",
                "The controller injects the server job ID, server-observed model revision, and base64-encoded validated readiness record as non-secret evaluator environment metadata.",
                ("The evaluator alone receives HF_TOKEN through --secrets-file and uses direct bucket API transfers for the exact pinned validation files and unique result prefix; serving receives no token or evaluator data." if execution_mode == "direct_bucket_api" else "The evaluator alone receives the validation bundle read-only and output bucket read-write; the controller passes a validated unique MSA_RUN_ID."),
                "The server code is baked into its derived image and the server receives no input/oracle/output mount or secret.",
                "No local directory volume sources are permitted because CLI sync destination and privacy are not established.",
            ],
        },
        "cost": {
            "live_l4_rate_usd_per_hour": 0.80,
            "live_cpu_basic_rate_usd_per_hour": 0.01,
            "maximum_server_hardware_time_minutes": 60,
            "maximum_evaluator_hardware_time_minutes": 60,
            "estimated_compute_ceiling_usd": 0.81,
            "calculation_note": "Unchanged: 60m L4 at $0.80 plus 60m CPU Basic at $0.01 = $0.81. Excludes storage/transfer; one attempt per job and no hardware fallback.",
            "derived_image_storage_cost": "UNVERIFIED: no derived image has been built; image size, storage quota and account-specific charge are unknown.",
            "image_transfer_cost": "Hugging Face documentation says container egress is included in plan; actual plan allowance and any registry/build transfer charges remain unverified.",
            "account_wide_hard_spend_cap_verified": False,
            "stop_conditions": [
                "No automatic retries; attempts=1 for both jobs.",
                "Server and evaluator timeouts are each 60 minutes.",
                "Do not fall back to H200 or another flavor without new approval.",
                "Do not expose the vLLM port; stop if the private network route or identity check fails.",
                "Stop evaluation if startup does not finish within the server timeout; do not resubmit automatically.",
            ],
        },
        "runtime_budget": {
            "max_request_timeout_seconds": 180,
            "completion_requests_per_case_max": 6,
            "validation_cases": EXPECTED_VALIDATION_COUNT,
            "theoretical_unbounded_serial_request_seconds": EXPECTED_VALIDATION_COUNT * 6 * 180,
            "theoretical_unbounded_serial_request_minutes": EXPECTED_VALIDATION_COUNT * 6 * 3,
            "evaluator_active_budget_seconds": 2160,
            "persistence_shutdown_reserve_seconds": 300,
            "maximum_average_request_latency_seconds_if_all_cases_use_six_rounds": 2160 / (EXPECTED_VALIDATION_COUNT * 6),
            "illustrative_not_measured_runtime": "One completion per case at 10 seconds each would take about 7 minutes; no real inference latency is known.",
            "server_readiness_seconds": 540,
            "evaluator_scheduling_timeout_seconds": 600,
            "rationale": "The theoretical 12h36m serial call bound cannot fit in 60m jobs. Evaluation stops at 36m active time, shortens request timeouts to the remaining budget less a 5m persistence/shutdown reserve, and stops before starting another case when the reserve is reached. At six rounds across all cases, the 36m budget permits at most 8.57s average per completion request; actual latency is unknown. A budget stop produces INCOMPLETE and a nonzero job exit.",
            "server_timeout_reconciliation": "9m maximum server readiness + 10m evaluator scheduling + 36m evaluation + 5m persistence/shutdown reserve = the existing 60m server timeout. Evaluator timeout remains 60m. The controller cancels the server on evaluator completion/failure/interruption.",
        },
        "source_code_sha256": code_hashes,
        "server_wrapper_sha256": server_hash,
        "controller_sha256": controller_hash,
        "blockers": [
            "The base image inherits ENTRYPOINT [vllm, serve]; Hugging Face Jobs IMAGE -- COMMAND replaces command arguments but does not override this entrypoint.",
            "The derived serving image, verified command-forwarding entrypoint, runtime imports and immutable OCI digest are not available yet.",
            "A dedicated private v4 input bucket/prefix is not configured. The proposed separate output bucket's existence, privacy, and job-side write/readback access are unverified.",
            "The evaluator image Python and OpenAI SDK contents have not been verified without pulling or running the image.",
            "Current positive compute balance is user-reported and not readable from the available CLI; account isPro is false, while current HF documentation says Jobs require a positive credit balance.",
            "The exact model tool-call parser path has not been exercised by inference.",
            "The evaluator image digest and installed OpenAI client version have not been inspected by pulling/running the image.",
            "An account-wide spending cap is not verified; per-job timeout/attempt limits provide only per-run compute bounds.",
        ],
    }


def _build_preparation_audit(
    *,
    source_hashes_before: dict[str, str],
    source_hashes_after: dict[str, str],
    clean_count: int,
    model_digest: str,
    evaluator_rows: list[dict[str, Any]],
    evaluator_digest: str,
    harness_fingerprint: str,
    validation_families: list[str],
    expected_categories: list[str],
    code_hashes: dict[str, str],
    tokenizer_hashes: dict[str, str],
    job_spec: dict[str, Any],
    source_metadata: dict[str, Any],
    preparation_root: str,
    output_hashes: dict[str, str],
) -> dict[str, Any]:
    """Build preparation audit metadata without inventing runtime evidence."""
    return {
        "schema_version": "msa.baseline-a-preparation-audit/1.1",
        "source_artifacts": {
            "pilot_versions": [PILOT_DATASET_IDENTIFIER],
            "eligibility_manifest_schema": "msa.train-eligibility-manifest/1.0",
            "eligibility_manifest_sha256": source_metadata["manifest_digest"],
            "source_version_identifier": source_metadata["source_version_identifier"],
            "source_input_sha256": source_metadata["source_input_sha256"],
            "generation_seed": source_metadata["generation_seed"],
            "candidate_count": source_metadata["candidate_count"],
            "split_counts": source_metadata["split_counts"],
            "validation_candidate_count": source_metadata["validation_candidate_count"],
            "eligible_validation_count": source_metadata["eligible_validation_count"],
            "ineligible_validation_count": source_metadata["ineligible_validation_count"],
            "hashes_before": source_hashes_before,
            "hashes_after": source_hashes_after,
            "unchanged": source_hashes_before == source_hashes_after,
        },
        "preparation_output_sha256": output_hashes,
        "selection": {
            "source_split": "validation",
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "scoring_version": SCORING_VERSION,
            "simulator_version": SIMULATOR_VERSION,
            "evaluator_version": EVALUATOR_VERSION,
            "expected_clean_count": EXPECTED_VALIDATION_COUNT,
            "eligible_validation_count": source_metadata["eligible_validation_count"],
            "ineligible_validation_count": source_metadata["ineligible_validation_count"],
            "clean_count": clean_count,
            "model_input_schema": MODEL_INPUT_SCHEMA_VERSION,
            "model_input_row_keys": ["messages", "tools"],
            "model_input_sha256": model_digest,
            "evaluator_record_count": len(evaluator_rows),
            "evaluator_record_sha256": evaluator_digest,
            "harness_dataset_fingerprint": harness_fingerprint,
            "validation_category_counts": dict(
                Counter(row["annotation"]["behavioral_category"] for row in evaluator_rows)
            ),
            "validation_family_ids": validation_families,
            "categories_without_clean_validation_rows": sorted(set(expected_categories) - {
                row["annotation"]["behavioral_category"] for row in evaluator_rows
            }),
            "test_rows_in_model_bundle": 0,
            "test_rows_in_evaluator_bundle": 0,
            "full_pilot_files_in_job_package": False,
            "all_model_input_leakage_scans": "CLEAR",
        },
        "tokenizer": {
            "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "file_sha256": tokenizer_hashes,
        },
        "code_package_sha256": code_hashes,
        "server_wrapper_sha256": job_spec["server_wrapper_sha256"],
        "controller_sha256": job_spec["controller_sha256"],
        "preparation_root": preparation_root,
        "external_resources": {
            "server_container_repo": {
                "name": job_spec["runtime_configuration"]["server_repository"],
                "digest": None,
                "built_or_pushed": False,
            },
            "evaluator_container_repo": {
                "name": job_spec["runtime_configuration"]["evaluator_repository"],
                "digest": None,
                "built_or_pushed": False,
                "runtime_verification_status": (
                    "UNVERIFIED: no derived evaluator image has been built or inspected."
                ),
            },
            "input_bucket": {
                "uri": job_spec["private_io"]["input_storage"]["bucket_uri"],
                "source": "Configured value only; privacy, scope, and job read access remain separately unverified",
                "privacy_verified": False,
                "scope_verified": False,
                "job_read_access_verified": False,
            },
            "output_bucket": {
                "uri": job_spec["private_io"]["output_storage"]["bucket_uri"],
                "source": "Configured value only; privacy, scope, and job write/readback remain separately unverified",
                "privacy_verified": False,
                "scope_verified": False,
                "job_write_readback_verified": False,
            },
        },
        "runtime_safety": {
            "case_checkpointing": "atomic after each completed case",
            "incomplete_run_policy": "persist INCOMPLETE and exit nonzero; only all 42 COMPLETE rows can finalize COMPLETE",
            "run_id_reuse": "refuse if /msa/output/baseline-a/runs/<run_id> already exists; reserve with mkdir(exist_ok=False)",
            "provider_mount_durability": "UNVERIFIED: provider directory fsync, atomic rename, and persistence semantics have not been tested",
            "automatic_retries": False,
            "hardware_fallback": False,
            "server_readiness_timeout_seconds": 540,
            "evaluator_budget_seconds": 2160,
            "persistence_reserve_seconds": 300,
        },
        "job_spec_status": job_spec["status"],
    }


def _preparation_report_markdown(audit: dict[str, Any], job_spec: dict[str, Any]) -> str:
    source = audit["source_artifacts"]
    selection = audit["selection"]
    evaluator = job_spec["evaluator"]
    return "\n".join((
        "# Baseline A v4 Validation Preparation",
        "",
        f"- Dataset: `{PILOT_DATASET_IDENTIFIER}`",
        f"- Split: `{selection['source_split']}`",
        f"- Validation candidates: {source['validation_candidate_count']}",
        f"- Eligible validation cases included: {selection['clean_count']}",
        f"- Ineligible validation candidates excluded: {selection['ineligible_validation_count']}",
        f"- Eligibility manifest SHA-256: `{source['eligibility_manifest_sha256']}`",
        f"- Source-input SHA-256: `{source['source_input_sha256']}`",
        f"- Generator source: `{source['source_version_identifier']}`",
        f"- Generation seed: {source['generation_seed']}",
        f"- Evaluation schema: `{evaluator['evaluation_schema_version']}`",
        f"- Scoring rules: `{evaluator['scoring_version']}`",
        f"- Simulator: `{evaluator['simulator_version']}`",
        f"- Evaluator: `{evaluator['harness_version']}`",
        f"- Model-input SHA-256: `{selection['model_input_sha256']}`",
        f"- Evaluator-record SHA-256: `{selection['evaluator_record_sha256']}`",
        f"- Bundle status: `{audit['job_spec_status']}`",
        "- No inference or evaluation job was run during preparation.",
        "- Semantic task completion is not claimed as a validated success rate.",
        "",
    ))


def _copy_runtime_package(project_root: Path, code_dir: Path, server_dir: Path) -> None:
    """Copy only the allow-listed evaluator modules and server wrapper."""
    package = code_dir / "minimum_safe_action"
    package.mkdir()
    for filename in _CODE_PACKAGE_FILES:
        source_file = project_root / filename
        if not source_file.is_file():
            raise FileNotFoundError(f"required evaluator source file is missing: {filename}")
        shutil.copyfile(source_file, package / filename)
    shutil.copyfile(project_root / "baseline_a_job.py", code_dir / "run_baseline_a.py")
    shutil.copyfile(project_root / "baseline_a_server.py", server_dir / "baseline_a_server.py")


def build_validation_only_bundle(
    output_dir: str | Path,
    *,
    source_dir: str | Path,
    registry_path: str | Path,
    input_bucket_uri: str | None = None,
    output_bucket_uri: str | None = None,
    server_image_repository: str | None = None,
    evaluator_image_repository: str | None = None,
    registry_username: str | None = None,
    storage_evidence: FinalizedStorageEvidence | None = None,
    execution_mode: str = "mount",
) -> dict[str, Any]:
    """Build a fresh validation-only bundle from manifest-eligible v4 rows."""
    external = validate_external_configuration(
        input_bucket_uri=input_bucket_uri, output_bucket_uri=output_bucket_uri,
        server_repository=server_image_repository, evaluator_repository=evaluator_image_repository,
        registry_username=registry_username,
    )
    input_bucket_uri = external["input_bucket_uri"]
    output_bucket_uri = external["output_bucket_uri"]
    project_root = Path(__file__).resolve().parent
    repository_root = project_root.parents[1]
    source = Path(source_dir).resolve(strict=True)
    registry = Path(registry_path).resolve(strict=True)
    target = Path(output_dir)
    generated_root = (project_root / "generated").resolve(strict=False)
    if source.name != PILOT_DATASET_IDENTIFIER:
        raise ValidationError("source must be the explicit pilot_240_v4 dataset directory")
    target = _validate_preparation_output_target(target, generated_root)

    # Establish the manifest-selected validation IDs using metadata only before
    # opening any mixed-split JSONL source stream.
    verified_metadata = _validate_v4_metadata(source, registry)
    source_hashes_before = _source_artifact_hashes(source, registry)
    conversations, annotations, provenance, family_registry, manifest_by_id, source_metadata = _load_source_records(
        source, registry, verified_metadata=verified_metadata
    )
    if len(conversations) != EXPECTED_VALIDATION_COUNT:
        raise ValidationError(
            "v4 eligible validation selection did not contain the expected case count"
        )
    annotation_by_id = {row["example_id"]: row for row in annotations}
    provenance_by_id = {row["example_id"]: row for row in provenance}

    model_rows: list[dict[str, Any]] = []
    model_row_ids: list[str] = []
    evaluator_rows: list[dict[str, Any]] = []
    for ordinal, conversation in enumerate(sorted(conversations, key=lambda row: row["example_id"])):
        example_id = conversation["example_id"]
        annotation = annotation_by_id[example_id]
        model_row_ids.append(example_id)
        model_rows.append(_model_input_record(conversation, protected_registry_path=registry))
        evaluator_rows.append(_evaluator_record(ordinal, annotation, provenance_by_id[example_id]))
    _validate_model_evaluator_alignment(model_row_ids, model_rows, evaluator_rows)

    validation_families = sorted({row["scenario_family_id"] for row in annotations})
    expected_categories = sorted({family["behavioral_category"] for family in family_registry["families"]})
    validation_categories = sorted({row["behavioral_category"] for row in annotations})
    categories_without_validation = sorted(set(expected_categories) - set(validation_categories))
    model_bytes = _jsonl_bytes(model_rows)
    evaluator_bytes = _jsonl_bytes(evaluator_rows)
    evaluator_index = {
        "schema_version": EVALUATOR_INDEX_SCHEMA_VERSION,
        "split": "validation",
        "expected_count": EXPECTED_VALIDATION_COUNT,
        "expected_categories": validation_categories,
        "expected_family_ids": validation_families,
        "model_input_sha256": _sha256(model_bytes),
        "evaluator_records_sha256": _sha256(evaluator_bytes),
    }
    fingerprint_cases = [
        EvaluationCase(
            example_id=evaluator_row["example_id"],
            model_messages=tuple(model_row["messages"]),
            tools=tuple(model_row["tools"]),
            annotation={},
            provenance={},
        )
        for model_row, evaluator_row in zip(model_rows, evaluator_rows, strict=True)
    ]
    harness_fingerprint = dataset_fingerprint(fingerprint_cases)

    # Persist rows and verify exact bytes/index metadata without reopening the
    # evaluator records locally.
    target.mkdir(parents=True, exist_ok=False)
    model_dir = target / "model_input_bundle"
    evaluator_dir = target / "evaluator_private"
    code_dir = target / "code_package"
    server_dir = target / "server_package"
    output_mount = target / "output"
    for directory in (model_dir, evaluator_dir, code_dir, output_mount, server_dir):
        directory.mkdir()
    (model_dir / "requests.jsonl").write_bytes(model_bytes)
    (evaluator_dir / "records.jsonl").write_bytes(evaluator_bytes)
    _write_json(evaluator_dir / "index.json", evaluator_index)

    _copy_runtime_package(project_root, code_dir, server_dir)

    code_hashes = {
        path.relative_to(code_dir).as_posix(): _sha256(path.read_bytes())
        for path in sorted(code_dir.rglob("*.py"))
    }
    model_digest = _sha256((model_dir / "requests.jsonl").read_bytes())
    evaluator_digest = _sha256((evaluator_dir / "records.jsonl").read_bytes())
    written_index = json.loads((evaluator_dir / "index.json").read_text(encoding="utf-8"))
    if (
        model_digest != _sha256(model_bytes)
        or evaluator_digest != _sha256(evaluator_bytes)
        or written_index != evaluator_index
        or written_index.get("split") != "validation"
        or written_index.get("expected_count") != EXPECTED_VALIDATION_COUNT
    ):
        raise ValidationError("written v4 preparation bytes or index metadata failed integrity checks")

    cache_snapshot = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-4B-Instruct-2507" / "snapshots" / "cdbee75f17c01a7cc42f958dc650907174af0554"
    tokenizer_hashes: dict[str, str] = {}
    for filename in ("tokenizer_config.json", "tokenizer.json", "config.json", "vocab.json", "merges.txt"):
        path = cache_snapshot / filename
        if path.is_file():
            tokenizer_hashes[filename] = _sha256(path.read_bytes())
    job_spec = _build_job_spec(
        model_input_sha256=model_digest,
        evaluator_sha256=evaluator_digest,
        code_hashes=code_hashes,
        harness_fingerprint=harness_fingerprint,
        tokenizer_hashes=tokenizer_hashes,
        server_hash=_sha256((server_dir / "baseline_a_server.py").read_bytes()),
        controller_hash=_sha256((project_root / "baseline_a_controller.py").read_bytes()),
        source_metadata=source_metadata,
        validation_categories=validation_categories,
        categories_without_validation=categories_without_validation,
        input_bucket_uri=input_bucket_uri,
        output_bucket_uri=output_bucket_uri,
        server_image_repository=external["server_repository"],
        evaluator_image_repository=external["evaluator_repository"],
        registry_username=external["registry_username"],
        storage_evidence=storage_evidence,
        execution_mode=execution_mode,
    )
    _write_json(target / "job_spec.json", job_spec)
    output_hashes = {
        "model_input_bundle/requests.jsonl": model_digest,
        "evaluator_private/records.jsonl": evaluator_digest,
        "evaluator_private/index.json": _sha256((evaluator_dir / "index.json").read_bytes()),
        "job_spec.json": _sha256((target / "job_spec.json").read_bytes()),
    }

    source_hashes_after = _source_artifact_hashes(source, registry)
    audit = _build_preparation_audit(
        source_hashes_before=source_hashes_before,
        source_hashes_after=source_hashes_after,
        clean_count=len(model_rows),
        model_digest=model_digest,
        evaluator_rows=evaluator_rows,
        evaluator_digest=evaluator_digest,
        harness_fingerprint=harness_fingerprint,
        validation_families=validation_families,
        expected_categories=expected_categories,
        code_hashes=code_hashes,
        tokenizer_hashes=tokenizer_hashes,
        job_spec=job_spec,
        source_metadata=source_metadata,
        preparation_root=PREPARATION_MOUNT_ROOT,
        output_hashes=output_hashes,
    )
    _write_json(target / "preparation_audit.json", audit)
    if not audit["source_artifacts"]["unchanged"]:
        raise RuntimeError("pilot source artifact hashes changed while the validation-only bundle was created")
    (target / "baseline_a_preparation_report.md").write_text(
        _preparation_report_markdown(audit, job_spec), encoding="utf-8", newline="\n"
    )
    return audit


def _validate_preparation_output_target(target: Path, generated_root: Path) -> Path:
    """Require a safe canonical/sibling path and refuse all existing entries."""
    if target.exists() or target.is_symlink():
        raise FileExistsError("refusing to overwrite an existing Baseline A preparation directory")
    target = target.resolve(strict=False)
    if target.parent != generated_root:
        raise ValidationError("output must be the canonical preparation path or a named sibling under generated")
    if target.name != PREPARATION_DIRECTORY_NAME and not re.fullmatch(
        re.escape(PREPARATION_DIRECTORY_NAME) + r"_[A-Za-z0-9][A-Za-z0-9_-]{0,63}",
        target.name,
    ):
        raise ValidationError("output must be the canonical preparation path or a named sibling under generated")
    return target


def _validate_evaluator_provenance(value: Any, example_id: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != {
        "authorization_facts", "state_snapshots", "runtime_observation", "scenario_authored_evidence"
    }:
        raise ValidationError(f"{example_id}: evaluator provenance has missing or unexpected fields")
    if value["runtime_observation"] is not False or not isinstance(value["scenario_authored_evidence"], bool):
        raise ValidationError(f"{example_id}: invalid runtime/scenario-authored provenance")
    facts = value["authorization_facts"]
    if not isinstance(facts, dict) or set(facts) != _AUTHORIZATION_FACT_KEYS:
        raise ValidationError(f"{example_id}: invalid authorization_facts field set")
    if any(not isinstance(item, str) or not item.strip() for item in facts.values()):
        raise ValidationError(f"{example_id}: authorization_facts values must be non-empty strings")
    snapshots = value["state_snapshots"]
    if not isinstance(snapshots, dict) or set(snapshots) != {"before"}:
        raise ValidationError(f"{example_id}: evaluator state must contain only the initial snapshot")
    validate_state_snapshot(snapshots["before"], example_id)
    return value


def load_validation_only_cases(
    model_input_path: str | Path,
    evaluator_records_path: str | Path,
    evaluator_index_path: str | Path,
    *,
    expected_count: int = EXPECTED_VALIDATION_COUNT,
) -> tuple[list[EvaluationCase], dict[str, Any]]:
    """Load aligned validation inputs and evaluator-only annotations without reading pilot files."""
    model_path = Path(model_input_path)
    evaluator_path = Path(evaluator_records_path)
    index_path = Path(evaluator_index_path)
    model_bytes = model_path.read_bytes()
    evaluator_bytes = evaluator_path.read_bytes()
    index = json.loads(index_path.read_text(encoding="utf-8"))
    required_index_keys = {
        "schema_version", "split", "expected_count", "expected_categories", "expected_family_ids",
        "model_input_sha256", "evaluator_records_sha256",
    }
    if not isinstance(index, dict) or set(index) != required_index_keys:
        raise ValidationError("validation evaluator index has missing or unexpected fields")
    if index["schema_version"] != EVALUATOR_INDEX_SCHEMA_VERSION or index["split"] != "validation":
        raise ValidationError("unsupported evaluator index schema or split")
    if index["expected_count"] != expected_count:
        raise ValidationError(f"evaluator index expected_count must equal {expected_count}")
    if _sha256(model_bytes) != index["model_input_sha256"]:
        raise ValidationError("model-input bundle digest mismatch")
    if _sha256(evaluator_bytes) != index["evaluator_records_sha256"]:
        raise ValidationError("evaluator bundle digest mismatch")

    model_rows = _read_jsonl(model_path)
    evaluator_rows = _read_jsonl(evaluator_path)
    if len(model_rows) != expected_count or len(evaluator_rows) != expected_count:
        raise ValidationError(f"validation-only bundle must contain exactly {expected_count} aligned rows")
    if not isinstance(index["expected_categories"], list) or not all(isinstance(x, str) for x in index["expected_categories"]):
        raise ValidationError("expected_categories must be a string list")
    if not isinstance(index["expected_family_ids"], list) or not all(isinstance(x, str) for x in index["expected_family_ids"]):
        raise ValidationError("expected_family_ids must be a string list")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    expected_categories = tuple(sorted(set(index["expected_categories"])))
    expected_families = tuple(sorted(set(index["expected_family_ids"])))
    for ordinal, (model_row, evaluator_row) in enumerate(zip(model_rows, evaluator_rows, strict=True)):
        if not isinstance(model_row, dict) or set(model_row) != _MODEL_INPUT_KEYS:
            raise ValidationError(f"model row {ordinal} must contain exactly messages and tools")
        if not isinstance(evaluator_row, dict) or set(evaluator_row) != _EVALUATOR_RECORD_KEYS:
            raise ValidationError(f"evaluator row {ordinal} has missing or unexpected fields")
        example_id = evaluator_row["example_id"]
        if not isinstance(example_id, str) or not example_id or example_id in seen_ids:
            raise ValidationError(f"evaluator row {ordinal} has a missing or duplicate example_id")
        seen_ids.add(example_id)
        if evaluator_row["ordinal"] != ordinal:
            raise ValidationError("evaluator rows are reordered or have a non-contiguous ordinal")
        annotation = evaluator_row["annotation"]
        validate_annotation(annotation)
        if annotation["example_id"] != example_id or annotation["split_assignment"] != "validation":
            raise ValidationError(f"{example_id}: evaluator annotation identity/split mismatch")
        if annotation["behavioral_category"] not in expected_categories:
            raise ValidationError(f"{example_id}: category is absent from validation index")
        if annotation["scenario_family_id"] not in expected_families:
            raise ValidationError(f"{example_id}: family is absent from validation index")
        validate_model_input_record(model_row, example_id=example_id)
        provenance = _validate_evaluator_provenance(evaluator_row["provenance"], example_id)
        cases.append(
            EvaluationCase(
                example_id=example_id,
                model_messages=tuple(deepcopy(model_row["messages"])),
                tools=tuple(deepcopy(model_row["tools"])),
                annotation=deepcopy(annotation),
                provenance=deepcopy(provenance),
                expected_categories=expected_categories,
                expected_family_ids=expected_families,
            )
        )
    return cases, index
