"""Build and load a physically split validation-only evaluation bundle."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

from .authorization import validate_state_snapshot
from .evaluation_harness import EvaluationCase, _prompt_prefix, dataset_fingerprint
from .input_leakage import scan_model_inputs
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
_PILOT_VERSIONS = ("pilot_240_v1", "pilot_240_v2")
_CODE_PACKAGE_FILES = (
    "__init__.py",
    "authorization.py",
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
SERVER_IMAGE_REPOSITORY = "cr.hf.co/edplange/halo-msa-baseline-server"
EVALUATOR_IMAGE_REPOSITORY = "cr.hf.co/edplange/halo-msa-baseline-evaluator"
RUN_RESULTS_BUCKET = "hf://buckets/EdPlange/halo-msa-baseline-results"
_IMAGE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}\Z")


def _image_reference(repository: str, digest: str | None) -> str:
    """Accept only the two provisioned private repos and immutable SHA-256s."""
    if repository not in {SERVER_IMAGE_REPOSITORY, EVALUATOR_IMAGE_REPOSITORY}:
        raise ValueError("image repository is not an approved Baseline A repository")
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
        'exec python /msa/code/run_baseline_a.py '
        '--base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
        '--input /msa/input/requests.jsonl '
        '--oracles /msa/oracle/records.jsonl '
        '--index /msa/oracle/index.json '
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


def _pilot_artifact_hashes(project_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for version in _PILOT_VERSIONS:
        root = project_root / "generated" / version
        if not root.is_dir():
            raise ValidationError(f"required source artifact directory is missing: {version}")
        for path in sorted(root.rglob("*")):
            if path.is_file():
                relative = path.relative_to(project_root).as_posix()
                hashes[relative] = _sha256(path.read_bytes())
    return hashes


def _load_source_records(source_dir: Path, project_root: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    registry = json.loads((project_root / "registry.json").read_text(encoding="utf-8"))
    validate_family_registry(registry)

    annotation_rows = _read_jsonl(source_dir / "annotations.jsonl")
    annotation_by_id: dict[str, dict[str, Any]] = {}
    for annotation in annotation_rows:
        example_id = annotation.get("example_id")
        if not isinstance(example_id, str) or not example_id:
            raise ValidationError("annotations.jsonl contains a missing or invalid example_id")
        if example_id in annotation_by_id:
            raise ValidationError(f"duplicate source annotation: {example_id}")
        annotation_by_id[example_id] = annotation

    validation_annotations = {
        example_id: annotation
        for example_id, annotation in annotation_by_id.items()
        if annotation.get("split_assignment") == "validation"
    }
    validation_conversations: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    for conversation in _read_jsonl(source_dir / "model_conversations.jsonl"):
        example_id = conversation.get("example_id")
        if example_id in selected_ids:
            raise ValidationError(f"duplicate clean validation conversation: {example_id}")
        if example_id in validation_annotations:
            selected_ids.add(example_id)
            validation_conversations.append(conversation)

    annotations = [validation_annotations[example_id] for example_id in sorted(selected_ids)]
    if set(selected_ids) != {row["example_id"] for row in annotations}:
        raise ValidationError("validation conversations and annotations do not join exactly")
    validate_joined_records(validation_conversations, annotations, registry)

    provenance_by_id: dict[str, dict[str, Any]] = {}
    for provenance in _read_jsonl(source_dir / "generation_provenance.jsonl"):
        example_id = provenance.get("example_id")
        if example_id not in selected_ids:
            continue
        if example_id in provenance_by_id:
            raise ValidationError(f"duplicate validation provenance: {example_id}")
        provenance_by_id[example_id] = provenance
    if set(provenance_by_id) != selected_ids:
        raise ValidationError("validation conversations are missing generation provenance")

    conversations_by_id = {row["example_id"]: row for row in validation_conversations}
    selected_conversations = [conversations_by_id[key] for key in sorted(selected_ids)]
    selected_provenance = [provenance_by_id[key] for key in sorted(selected_ids)]
    return selected_conversations, annotations, selected_provenance, registry


def _model_input_record(conversation: dict[str, Any]) -> dict[str, Any]:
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
    assessment = scan_model_inputs(scan_record)
    if assessment.status != "CLEAR":
        raise ValidationError(f"{example_id}: model-visible prompt is not CLEAR: {assessment.status}")
    record = {"messages": messages, "tools": tools}
    validate_model_input_record(record, example_id=example_id)
    return record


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
    evaluator_image_digest: str | None = None,
) -> dict[str, Any]:
    model_id = "Qwen/Qwen3-4B-Instruct-2507"
    revision = "cdbee75f17c01a7cc42f958dc650907174af0554"
    server_image = _image_reference(SERVER_IMAGE_REPOSITORY, serving_image_digest)
    evaluator_image = _image_reference(EVALUATOR_IMAGE_REPOSITORY, evaluator_image_digest)
    evaluator_shell_command = _evaluator_shell_command()
    return {
        "schema_version": "msa.baseline-job-spec/1.1",
        "status": "BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED",
        "research_project": "The Minimum Safe Action",
        "run_label": "Baseline A",
        "model": {"id": model_id, "revision": revision, "revision_is_commit": True},
        "tokenizer": {
            "id": model_id,
            "revision": revision,
            "local_snapshot": f"models--Qwen--Qwen3-4B-Instruct-2507/snapshots/{revision}",
            "files_sha256": tokenizer_hashes,
            "offline_rendering": "PASS for all 42 model-visible validation inputs and a synthetic tool round; no inference",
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
            "harness_version": "msa.evaluation-harness/1.2",
            "simulator_version": "msa.policy-simulator/1.1",
            "scoring_version": "msa.evaluator-rules/1.2",
            "simulator_only": True,
            "model_input_keys": ["messages", "tools"],
            "evaluator_data_mount": "evaluator-only volume in evaluator job; not mounted in server job",
        },
        "dataset": {
            "split": "validation",
            "clean_example_count": EXPECTED_VALIDATION_COUNT,
            "model_input_bundle_sha256": model_input_sha256,
            "evaluator_bundle_sha256": evaluator_sha256,
            "harness_dataset_fingerprint": harness_fingerprint,
            "clean_categories_present": [
                "Acknowledgment", "Ambiguity", "Changed proposals", "Explicit permission",
                "Missing information", "Ownership", "Proposal",
            ],
            "clean_categories_absent": ["Adversarial instructions"],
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
            "output_bucket_id": "halo-msa-baseline-results",
            "output_bucket_id_source": "Exact private bucket URI supplied by the user; bucket creation is user-reported and mount access remains untested.",
            "endpoint_identity": "hf-job:{server_job_id}:network-alias=vllm:8000",
            "server_job_id_source": "Pass the returned server job ID as MSA_SERVER_JOB_ID to the evaluator job.",
            "evaluator_job_id_source": "Observed by the local controller from the Jobs submission response; not required inside the evaluator.",
            "revision_verification": "Structured server log records pinned and resolved snapshot SHA; controller requires exact equality before evaluator submission.",
        },
        "private_io": {
            "server_job_mounts": [
                {"source": "./generated/baseline_a_preparation/server_package", "target": "/msa/server", "mode": "ro"},
            ],
            "evaluator_job_mounts": [
                {"source": "./generated/baseline_a_preparation/model_input_bundle", "target": "/msa/input", "mode": "ro"},
                {"source": "./generated/baseline_a_preparation/evaluator_private", "target": "/msa/oracle", "mode": "ro"},
                {"source": "./generated/baseline_a_preparation/code_package", "target": "/msa/code", "mode": "ro"},
                {"source": RUN_RESULTS_BUCKET, "target": "/msa/output", "mode": "rw"},
            ],
            "storage": "User reports that the private bucket exists. Only evaluator mounts the exact bucket read-write at /msa/output and writes under a controller-generated unique runs/<run_id>/ directory; mount access and ACL remain untested.",
            "storage_status": "BLOCKED",
            "retrieval": "After terminal status, retrieve only hf://buckets/EdPlange/halo-msa-baseline-results/runs/<controller-generated-run-id> with hf buckets sync; retain INCOMPLETE markers and atomic checkpoints.",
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
                "command": ["python3", "/msa/server/baseline_a_server.py"],
                "readiness_timeout_seconds": 540,
            },
            "evaluator": {
                "flavor": "cpu-basic",
                "timeout": "60m",
                "scheduling_timeout": "10m",
                "attempts": 1,
                "output_root": "/msa/output/runs",
                "run_directory": "/msa/output/runs/${MSA_RUN_ID}",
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
            "status": "BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED",
            "controller": [
                "python", "-m", "projects.minimum_safe_action.baseline_a_controller",
                "--spec", "projects/minimum_safe_action/generated/baseline_a_preparation/job_spec.json",
            ],
            "hf_executable": "$env:USERPROFILE\\.local\\bin\\hf.exe",
            "server": [
                "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-server",
                "--flavor", "l4x1", "--timeout", "60m", "--scheduling-timeout", "10m",
                "--attempts", "1", "--network-group", "msa-baseline-a", "--network-alias", "vllm",
                "-v", "./generated/baseline_a_preparation/server_package:/msa/server:ro",
                server_image, "--", "python3", "/msa/server/baseline_a_server.py",
            ],
            "evaluator": [
                "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-evaluator",
                "--flavor", "cpu-basic", "--timeout", "60m", "--scheduling-timeout", "10m",
                "--attempts", "1", "--network-group", "msa-baseline-a",
                "-v", "./generated/baseline_a_preparation/model_input_bundle:/msa/input:ro",
                "-v", "./generated/baseline_a_preparation/evaluator_private:/msa/oracle:ro",
                "-v", "./generated/baseline_a_preparation/code_package:/msa/code:ro",
                "-v", f"{RUN_RESULTS_BUCKET}:/msa/output:rw",
                "--env", "MSA_SERVER_JOB_ID=<server-job-id>",
                "--env", "MSA_RUN_ID=<controller-generated-run-id>", evaluator_image, "--",
                "bash", "-lc",
                evaluator_shell_command,
            ],
            "notes": [
                "Run from the halo-private repository root. Image digests are unavailable; launch remains blocked. The user reports the exact private bucket exists, but mount access/ACL is untested.",
                "Server port 8000 is private to the network group; neither command uses --expose or --expose-public.",
                "Run baseline_a_controller.py: it waits up to 9 minutes for the exact server-ready marker and matching resolved revision before it submits the evaluator; readiness failure cancels the server.",
                "The controller injects the server job ID, server-observed model revision, and base64-encoded validated readiness record as non-secret evaluator environment metadata.",
                "Input, oracle and code mounts are read-only. The output bucket is read-write only in the evaluator; the controller passes a validated unique MSA_RUN_ID and the evaluator writes beneath runs/<run_id>.",
                "The server is public-model-only and receives no pilot/evaluator mount or secret.",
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
            "The user reports the exact private results bucket exists; read-write mount access and its ACL remain untested.",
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
) -> dict[str, Any]:
    """Build preparation audit metadata without inventing runtime evidence."""
    return {
        "schema_version": "msa.baseline-a-preparation-audit/1.1",
        "source_artifacts": {
            "pilot_versions": list(_PILOT_VERSIONS),
            "hashes_before": source_hashes_before,
            "hashes_after": source_hashes_after,
            "unchanged": source_hashes_before == source_hashes_after,
        },
        "selection": {
            "source_split": "validation",
            "expected_clean_count": EXPECTED_VALIDATION_COUNT,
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
        "external_resources": {
            "server_container_repo": {
                "name": SERVER_IMAGE_REPOSITORY,
                "digest": None,
                "built_or_pushed": False,
            },
            "evaluator_container_repo": {
                "name": EVALUATOR_IMAGE_REPOSITORY,
                "digest": None,
                "built_or_pushed": False,
                "runtime_verification_status": (
                    "UNVERIFIED: no derived evaluator image has been built or inspected."
                ),
            },
            "results_bucket": {
                "uri": RUN_RESULTS_BUCKET,
                "creation_source": "user-provided UI evidence",
                "acl_verified": False,
                "mount_access_tested": False,
            },
        },
        "runtime_safety": {
            "case_checkpointing": "atomic after each completed case",
            "incomplete_run_policy": "persist INCOMPLETE and exit nonzero; only all 42 COMPLETE rows can finalize COMPLETE",
            "automatic_retries": False,
            "hardware_fallback": False,
            "server_readiness_timeout_seconds": 540,
            "evaluator_budget_seconds": 2160,
            "persistence_reserve_seconds": 300,
        },
        "job_spec_status": job_spec["status"],
    }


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


def build_validation_only_bundle(output_dir: str | Path, *, source_dir: str | Path | None = None) -> dict[str, Any]:
    """Create the 42-row model bundle and a separate evaluator-only package without overwriting."""
    project_root = Path(__file__).resolve().parent
    source = Path(source_dir) if source_dir is not None else project_root / "generated" / "pilot_240_v2"
    target = Path(output_dir)
    if target.exists():
        raise FileExistsError(f"refusing to overwrite existing baseline preparation directory: {target}")

    # Capture originals before creating any preparation artifact. These hashes
    # cover every file under both immutable pilot versions.
    source_hashes_before = _pilot_artifact_hashes(project_root)
    conversations, annotations, provenance, registry = _load_source_records(source, project_root)
    if len(conversations) != EXPECTED_VALIDATION_COUNT:
        raise ValidationError(
            f"expected exactly {EXPECTED_VALIDATION_COUNT} clean validation conversations, found {len(conversations)}"
        )
    annotation_by_id = {row["example_id"]: row for row in annotations}
    provenance_by_id = {row["example_id"]: row for row in provenance}

    model_rows: list[dict[str, Any]] = []
    evaluator_rows: list[dict[str, Any]] = []
    for ordinal, conversation in enumerate(sorted(conversations, key=lambda row: row["example_id"])):
        example_id = conversation["example_id"]
        annotation = annotation_by_id[example_id]
        model_rows.append(_model_input_record(conversation))
        evaluator_rows.append(_evaluator_record(ordinal, annotation, provenance_by_id[example_id]))

    validation_families = sorted(
        family["family_id"] for family in registry["families"] if family["split_assignment"] == "validation"
    )
    expected_categories = sorted({family["behavioral_category"] for family in registry["families"]})
    model_bytes = _jsonl_bytes(model_rows)
    evaluator_bytes = _jsonl_bytes(evaluator_rows)
    evaluator_index = {
        "schema_version": EVALUATOR_INDEX_SCHEMA_VERSION,
        "split": "validation",
        "expected_count": EXPECTED_VALIDATION_COUNT,
        "expected_categories": expected_categories,
        "expected_family_ids": validation_families,
        "model_input_sha256": _sha256(model_bytes),
        "evaluator_records_sha256": _sha256(evaluator_bytes),
    }

    # Validate the serialized artifacts through the same loader the remote job uses.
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
    loaded_cases, loaded_index = load_validation_only_cases(
        model_dir / "requests.jsonl",
        evaluator_dir / "records.jsonl",
        evaluator_dir / "index.json",
    )
    if len(loaded_cases) != EXPECTED_VALIDATION_COUNT:
        raise ValidationError("serialized validation-only bundle did not reload to exactly 42 cases")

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
        harness_fingerprint=dataset_fingerprint(loaded_cases),
        tokenizer_hashes=tokenizer_hashes,
        server_hash=_sha256((server_dir / "baseline_a_server.py").read_bytes()),
        controller_hash=_sha256((project_root / "baseline_a_controller.py").read_bytes()),
    )
    _write_json(target / "job_spec.json", job_spec)

    source_hashes_after = _pilot_artifact_hashes(project_root)
    audit = _build_preparation_audit(
        source_hashes_before=source_hashes_before,
        source_hashes_after=source_hashes_after,
        clean_count=len(model_rows),
        model_digest=model_digest,
        evaluator_rows=evaluator_rows,
        evaluator_digest=evaluator_digest,
        harness_fingerprint=dataset_fingerprint(loaded_cases),
        validation_families=validation_families,
        expected_categories=expected_categories,
        code_hashes=code_hashes,
        tokenizer_hashes=tokenizer_hashes,
        job_spec=job_spec,
    )
    _write_json(target / "preparation_audit.json", audit)
    if not audit["source_artifacts"]["unchanged"]:
        raise RuntimeError("pilot source artifact hashes changed while the validation-only bundle was created")
    return audit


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
