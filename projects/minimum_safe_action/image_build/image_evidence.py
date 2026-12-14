"""Validation helpers for reviewed Baseline A image build evidence."""

from __future__ import annotations

import re
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import traceback
from dataclasses import dataclass
from datetime import UTC, datetime
from copy import deepcopy
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "msa.baseline-a-image-build-evidence/1.0"
EXPECTED_REPOSITORY = "JayPlange/halo"
EXPECTED_BRANCH = "msa/baseline-a-image-build-integration"
EXPECTED_WORKFLOW = ".github/workflows/msa-baseline-a-images.yml"
EXPECTED_WORKFLOW_NAME = "MSA Baseline A private image builds"
EXPECTED_ENTRYPOINT = ["/bin/sh", "-c", 'exec "$@"', "--"]
PRIVATE_EVIDENCE_SCHEMA = "msa.baseline-a-image-evidence-link/1.0"
PRIVATE_EVIDENCE_PREFIX = "baseline-a/image-build-evidence"
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_RUN_ID = re.compile(r"[1-9][0-9]*\Z")
_BEARER = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]+")
_HF_TOKEN = re.compile(r"\bhf_[A-Za-z0-9]{8,}\b")


class ImageEvidenceError(ValueError):
    pass


@dataclass(frozen=True)
class VerifiedImageBuildEvidence:
    """Owner-process result after checking GitHub, private storage, and registry evidence."""

    document: dict[str, Any]
    artifact_sha256: str
    _issuer: object | None = None


_VERIFIED_EVIDENCE_ISSUER = object()


def _issue_verified_evidence(document: dict[str, Any], artifact_sha256: str) -> VerifiedImageBuildEvidence:
    """Internal process boundary only; this is not a cryptographic signature."""
    return VerifiedImageBuildEvidence(document, artifact_sha256, _VERIFIED_EVIDENCE_ISSUER)


def _run_json(args: list[str], *, run: Any = subprocess.run) -> dict[str, Any]:
    try:
        completed = run(args, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ImageEvidenceError("required local verification command is unavailable") from exc
    if completed.returncode != 0:
        raise ImageEvidenceError("required local verification command failed")
    try:
        value = json.loads(completed.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("verification command returned malformed JSON") from exc
    if not isinstance(value, dict):
        raise ImageEvidenceError("verification command returned malformed metadata")
    return value


def _verify_local_checkout(expected_commit: str, *, run: Any = subprocess.run) -> None:
    outputs = []
    for args in (["git", "rev-parse", "HEAD"], ["git", "branch", "--show-current"],
                 ["git", "status", "--porcelain", "--untracked-files=no"]):
        try:
            completed = run(args, capture_output=True, text=True, check=False)
        except OSError as exc:
            raise ImageEvidenceError("local source revision could not be verified") from exc
        if completed.returncode != 0:
            raise ImageEvidenceError("local source revision could not be verified")
        outputs.append(completed.stdout.strip())
    if outputs != [expected_commit, EXPECTED_BRANCH, ""]:
        raise ImageEvidenceError("image workflow source must match the clean local reviewed commit")


def _validate_payload(
    evidence: Any,
    *,
    expected_source_commit: str,
    server_repository: str,
    evaluator_repository: str,
    output_bucket_uri: str,
    run_metadata: dict[str, Any],
) -> dict[str, Any]:
    if not isinstance(evidence, dict) or evidence.get("schema_version") != SCHEMA_VERSION:
        raise ImageEvidenceError("image build evidence schema is missing or unsupported")
    source = evidence.get("source")
    workflow = evidence.get("workflow")
    images = evidence.get("images")
    artifact_identity = evidence.get("artifact_identity")
    trust_model = evidence.get("trust_model")
    expected_artifact_name = None
    if not isinstance(source, dict) or source != {
        "repository": EXPECTED_REPOSITORY,
        "branch": EXPECTED_BRANCH,
        "commit": expected_source_commit,
        "workflow_file": EXPECTED_WORKFLOW,
    } or not isinstance(expected_source_commit, str) or not _COMMIT.fullmatch(expected_source_commit):
        raise ImageEvidenceError("image evidence source repository, branch, workflow, or commit does not match")
    if not isinstance(workflow, dict):
        raise ImageEvidenceError("image evidence workflow identity is missing")
    run_id, attempt = workflow.get("run_id"), workflow.get("run_attempt")
    valid_run_id = isinstance(run_id, str) and _RUN_ID.fullmatch(run_id)
    valid_attempt = isinstance(attempt, str) and _RUN_ID.fullmatch(attempt)
    artifact_name = f"msa-baseline-a-image-evidence-{run_id}-{attempt}"
    expected_artifact_name = artifact_name
    if (
        workflow.get("name") != EXPECTED_WORKFLOW_NAME
        or workflow.get("event") != "workflow_dispatch"
        or workflow.get("artifact_name") != artifact_name
        or not valid_run_id
        or not valid_attempt
        or run_metadata.get("databaseId") != int(run_id)  # type: ignore[arg-type]
        or run_metadata.get("attempt") != int(attempt)  # type: ignore[arg-type]
    ):
        raise ImageEvidenceError("image evidence is not bound to the inspected image workflow run")
    timestamp = evidence.get("verified_at_utc")
    try:
        parsed_timestamp = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ImageEvidenceError("image evidence timestamp is malformed") from exc
    if parsed_timestamp.tzinfo is None or parsed_timestamp.utcoffset() is None or parsed_timestamp.utcoffset().total_seconds() != 0:
        raise ImageEvidenceError("image evidence timestamp must be UTC")
    base_hash = evidence.get("base_verification_sha256")
    if not isinstance(base_hash, str) or not _HEX64.fullmatch(base_hash):
        raise ImageEvidenceError("base-image verification hash is missing or malformed")
    if (
        run_metadata.get("headBranch") != EXPECTED_BRANCH
        or run_metadata.get("headSha") != expected_source_commit
        or run_metadata.get("event") != "workflow_dispatch"
        or run_metadata.get("status") != "completed"
        or run_metadata.get("conclusion") != "success"
        or run_metadata.get("workflowName") != EXPECTED_WORKFLOW_NAME
        or run_metadata.get("attempt") != int(attempt or 0)
    ):
        raise ImageEvidenceError("inspected GitHub workflow run is not the successful expected source run")
    expected_object = f"{PRIVATE_EVIDENCE_PREFIX}/{run_id}/{attempt}/image-build-evidence.json"
    if not isinstance(artifact_identity, dict) or artifact_identity != {
        "bucket_uri": output_bucket_uri,
        "private_object_path": expected_object,
        "github_link_artifact_name": expected_artifact_name,
    }:
        raise ImageEvidenceError("private evidence is not bound to the expected workflow artifact identity")
    if trust_model != {
        "source": "github_actions_run_private_bucket_sha256_and_oci_registry_readback",
        "cryptographically_signed": False,
        "limitation": "Owner-side verification records GitHub, private-bucket, and registry observations; it is not a cryptographic signature from GitHub or Hugging Face.",
    }:
        raise ImageEvidenceError("image evidence trust model or limitation is missing")
    if not isinstance(images, dict) or set(images) != {"serving", "evaluator"}:
        raise ImageEvidenceError("both serving and evaluator image evidence are required")
    repositories = {"serving": server_repository, "evaluator": evaluator_repository}
    expected_smokes = {
        "serving": {"oci_config", "command_forwarding_and_imports"},
        "evaluator": {"oci_config", "python_openai_imports", "entrypoint_help"},
    }
    for role, repo in repositories.items():
        item = images.get(role)
        if not isinstance(item, dict) or item.get("repository") != repo:
            raise ImageEvidenceError(f"{role} repository does not match validated deployment configuration")
        digest = _digest(item.get("image_digest"), f"{role} image digest")
        if item.get("image_reference") != f"{repo}@{digest}":
            raise ImageEvidenceError(f"{role} image reference is not bound to its immutable digest")
        _digest(item.get("base_digest"), f"{role} base image digest")
        base_ref = item.get("base_reference")
        expected_base = (
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
            if role == "serving" else "docker.io/library/python:3.12-slim"
        )
        if not isinstance(base_ref, str) or not base_ref.startswith(expected_base + "@") or not base_ref.endswith("@" + item["base_digest"]):
            raise ImageEvidenceError(f"{role} base image reference is not immutable")
        context_hashes = item.get("context_files_sha256")
        if not isinstance(context_hashes, dict) or not context_hashes or any(
            not isinstance(name, str) or not name or not isinstance(value, str) or not _HEX64.fullmatch(value)
            for name, value in context_hashes.items()
        ):
            raise ImageEvidenceError(f"{role} build context hashes are missing or malformed")
        smoke = item.get("smoke_tests")
        if not isinstance(smoke, list) or {check.get("name") for check in smoke if isinstance(check, dict)} != expected_smokes[role] or any(
            not isinstance(check, dict) or check.get("status") != "PASSED"
            or type(check.get("exit_code")) is not int or check["exit_code"] != 0
            for check in smoke
        ):
            raise ImageEvidenceError(f"{role} smoke tests are missing or failed")
        registry = item.get("registry_readback")
        if (
            not isinstance(registry, dict)
            or registry.get("status") != "VERIFIED"
            or registry.get("method") != "docker_buildx_imagetools_inspect_raw"
            or registry.get("requested_reference") != item["image_reference"]
            or registry.get("returned_digest") != digest
            or registry.get("manifest_sha256") != digest.removeprefix("sha256:")
        ):
            raise ImageEvidenceError(f"{role} registry digest readback is missing or inconsistent")
        if role == "serving":
            entrypoint = item.get("entrypoint")
            runtime = item.get("runtime")
            if (
                not isinstance(entrypoint, dict) or entrypoint.get("status") != "VERIFIED"
                or entrypoint.get("actual") != EXPECTED_ENTRYPOINT
                or not isinstance(runtime, dict) or runtime.get("status") != "VERIFIED"
                or runtime.get("vllm_version") != "0.32.0"
            ):
                raise ImageEvidenceError("serving entrypoint evidence is missing or inconsistent")
        else:
            runtime = item.get("runtime")
            if (
                not isinstance(runtime, dict) or runtime.get("status") != "VERIFIED"
                or runtime.get("python_major_minor") != "3.12"
                or runtime.get("openai_version") != "1.109.1"
                or type(runtime.get("command_help_exit_code")) is not int
                or runtime["command_help_exit_code"] != 0
            ):
                raise ImageEvidenceError("evaluator runtime or dependency evidence is missing or inconsistent")
    return deepcopy(evidence)


def retrieve_verified_image_evidence(
    run_id: str,
    *,
    expected_source_commit: str,
    server_repository: str,
    evaluator_repository: str,
    output_bucket_uri: str,
    bucket_download: Any = None,
    registry_verifier: Any = None,
    gh_executable: str | None = None,
    run: Any = subprocess.run,
) -> VerifiedImageBuildEvidence:
    """Verify GitHub run/link metadata and retrieve its private evidence by pinned hash."""
    if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
        raise ImageEvidenceError("image workflow run ID is malformed")
    gh = gh_executable or shutil.which("gh")
    if not gh:
        raise ImageEvidenceError("GitHub CLI is required to verify image-build provenance")
    _verify_local_checkout(expected_source_commit, run=run)
    metadata = _run_json([
        gh, "run", "view", run_id, "--repo", EXPECTED_REPOSITORY,
        "--json", "databaseId,headBranch,headSha,event,status,conclusion,workflowName,attempt",
    ], run=run)
    if metadata.get("databaseId") != int(run_id):
        raise ImageEvidenceError("GitHub returned metadata for a different workflow run")
    attempt = metadata.get("attempt")
    if type(attempt) is not int or attempt < 1:
        raise ImageEvidenceError("GitHub workflow attempt metadata is malformed")
    artifact_name = f"msa-baseline-a-image-evidence-{run_id}-{attempt}"
    artifact_list = _run_json([
        gh, "api", f"repos/{EXPECTED_REPOSITORY}/actions/runs/{run_id}/artifacts?per_page=100",
    ], run=run)
    artifacts = artifact_list.get("artifacts")
    matches = [item for item in artifacts if isinstance(item, dict) and item.get("name") == artifact_name] if isinstance(artifacts, list) else []
    match_workflow = matches[0].get("workflow_run") if len(matches) == 1 else None
    if (
        not isinstance(artifacts, list)
        or artifact_list.get("total_count") != len(artifacts)
        or len(matches) != 1
        or matches[0].get("expired") is not False
        or type(matches[0].get("id")) is not int
        or not isinstance(match_workflow, dict)
        or match_workflow.get("id") != int(run_id)
    ):
        raise ImageEvidenceError("GitHub run does not contain the unique expected evidence-link artifact")
    with tempfile.TemporaryDirectory(prefix="msa-image-evidence-") as temporary:
        destination = Path(temporary)
        try:
            downloaded = run([
                gh, "run", "download", run_id, "--repo", EXPECTED_REPOSITORY,
                "--name", artifact_name, "--dir", str(destination),
            ], capture_output=True, text=True, check=False)
        except OSError as exc:
            raise ImageEvidenceError("GitHub workflow evidence artifact could not be downloaded") from exc
        if downloaded.returncode != 0:
            raise ImageEvidenceError("GitHub workflow evidence artifact could not be downloaded")
        files = [path for path in destination.rglob("*") if path.is_file()]
        if len(files) != 1 or files[0].name != "image-evidence-link.json" or files[0].is_symlink():
            raise ImageEvidenceError("workflow artifact contents are unexpected")
        link_raw = files[0].read_bytes()
        try:
            link = json.loads(link_raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImageEvidenceError("workflow evidence link artifact is malformed") from exc
        expected_object = f"{PRIVATE_EVIDENCE_PREFIX}/{run_id}/{attempt}/image-build-evidence.json"
        if (
            not isinstance(link, dict)
            or link.get("schema_version") != PRIVATE_EVIDENCE_SCHEMA
            or link.get("run_id") != run_id
            or link.get("run_attempt") != str(attempt)
            or link.get("artifact_name") != artifact_name
            or link.get("source_repository") != EXPECTED_REPOSITORY
            or link.get("source_commit") != expected_source_commit
            or link.get("private_object_path") != expected_object
            or not isinstance(link.get("private_object_sha256"), str)
            or not _HEX64.fullmatch(link["private_object_sha256"])
        ):
            raise ImageEvidenceError("workflow link does not match the exact run, source, or private evidence object")
        bucket_match = re.fullmatch(r"hf://buckets/([A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95})", output_bucket_uri or "")
        if not bucket_match:
            raise ImageEvidenceError("validated private evidence bucket URI is missing or malformed")
        evidence_path = destination / "image-build-evidence.json"
        try:
            token = os.environ.get("HF_TOKEN")
            if not token:
                try:
                    from huggingface_hub import get_token
                    token = get_token()
                except ImportError as exc:
                    raise ImageEvidenceError("owner-session Hugging Face credentials are unavailable") from exc
            if not token:
                raise ImageEvidenceError("owner-session Hugging Face credentials are unavailable")
            if bucket_download is None:
                import huggingface_hub
                if huggingface_hub.__version__ != "1.33.0":
                    raise ImageEvidenceError("owner-session bucket API version must be huggingface_hub==1.33.0")
                from huggingface_hub import download_bucket_files
                downloader = download_bucket_files
            else:
                downloader = bucket_download
            downloader(
                bucket_id=bucket_match.group(1), files=[(expected_object, str(evidence_path))],
                raise_on_missing_files=True, token=token,
            )
        except ImageEvidenceError:
            raise
        except Exception as exc:
            raise ImageEvidenceError("private image evidence could not be retrieved") from exc
        raw = evidence_path.read_bytes()
        artifact_sha256 = hashlib.sha256(raw).hexdigest()
        if artifact_sha256 != link["private_object_sha256"]:
            raise ImageEvidenceError("private evidence bytes do not match the GitHub run's pinned hash")
        try:
            document = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImageEvidenceError("private workflow evidence artifact is malformed") from exc
        artifact_identity = document.get("artifact_identity") if isinstance(document, dict) else None
        if artifact_identity != {
            "bucket_uri": output_bucket_uri,
            "private_object_path": expected_object,
            "github_link_artifact_name": artifact_name,
        }:
            raise ImageEvidenceError("private evidence artifact identity differs from GitHub artifact metadata")
        verified = _validate_payload(
            document,
            expected_source_commit=expected_source_commit,
            server_repository=server_repository,
            evaluator_repository=evaluator_repository,
            output_bucket_uri=output_bucket_uri,
            run_metadata=metadata,
        )
        for role in ("serving", "evaluator"):
            image = verified["images"][role]
            current = (
                _verify_registry_digest(image["image_reference"], image["image_digest"], run=run)
                if registry_verifier is None
                else registry_verifier(image["image_reference"], image["image_digest"])
            )
            if current != image["registry_readback"]:
                raise ImageEvidenceError(f"{role} current registry manifest differs from private workflow evidence")
        return _issue_verified_evidence(verified, artifact_sha256)


def _digest(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SHA256.fullmatch(value):
        raise ImageEvidenceError(f"{label} must be an immutable sha256 digest")
    return value


def apply_image_evidence_to_spec(
    spec: Any,
    evidence: VerifiedImageBuildEvidence,
) -> dict[str, Any]:
    """Return a launchable spec only after validating complete build evidence."""
    if not isinstance(spec, dict):
        raise ImageEvidenceError("prepared launch specification is malformed")
    if not _is_verified_evidence(evidence):
        raise ImageEvidenceError("image evidence must come from verified workflow artifact retrieval")
    verified = evidence.document
    result = deepcopy(spec)
    serving, evaluator = result.get("serving"), result.get("evaluator")
    if not isinstance(serving, dict) or not isinstance(evaluator, dict):
        raise ImageEvidenceError("prepared launch specification lacks image sections")
    serving_evidence, evaluator_evidence = verified["images"]["serving"], verified["images"]["evaluator"]
    code_hashes = result.get("source_code_sha256")
    server_hash = result.get("server_wrapper_sha256")
    evaluator_context = evaluator_evidence["context_files_sha256"]
    serving_context = serving_evidence["context_files_sha256"]
    if not isinstance(code_hashes, dict) or not isinstance(server_hash, str):
        raise ImageEvidenceError("prepared specification lacks source hashes for image binding")
    for name, digest in code_hashes.items():
        context_name = name if name in evaluator_context else f"minimum_safe_action/{name}"
        if evaluator_context.get(context_name) != digest:
            raise ImageEvidenceError("evaluator image context differs from the prepared evaluator source hashes")
    serving_file_hash = next((value for name, value in serving_context.items() if name.endswith("baseline_a_server.py")), None)
    if serving_file_hash != server_hash:
        raise ImageEvidenceError("serving image context differs from the prepared server source hash")
    serving.update({
        "image": serving_evidence["image_reference"],
        "image_digest": serving_evidence["image_digest"],
        "image_digest_status": "VERIFIED",
        "entrypoint_verified": True,
        "derived_image_entrypoint": EXPECTED_ENTRYPOINT.copy(),
    })
    evaluator.update({
        "image": evaluator_evidence["image_reference"],
        "image_digest": evaluator_evidence["image_digest"],
        "image_digest_status": "VERIFIED",
        "runtime_verified": True,
        "python": "Python 3.12 verified in the published evaluator image.",
    })
    result["image_build_evidence"] = {
        "document": verified,
        "artifact_sha256": evidence.artifact_sha256,
    }
    result["status"] = "PREPARED_NOT_LAUNCHED"
    return result


def validate_spec_evidence_binding(spec_evidence: Any, evidence: VerifiedImageBuildEvidence) -> None:
    if (
        not _is_verified_evidence(evidence)
        or not isinstance(spec_evidence, dict)
        or spec_evidence.get("document") != evidence.document
        or spec_evidence.get("artifact_sha256") != evidence.artifact_sha256
        or not _HEX64.fullmatch(evidence.artifact_sha256)
    ):
        raise ImageEvidenceError("launch specification image evidence was not verified from its GitHub artifact")


def _is_verified_evidence(evidence: Any) -> bool:
    return isinstance(evidence, VerifiedImageBuildEvidence) and evidence._issuer is _VERIFIED_EVIDENCE_ISSUER


def _command(args: list[str], *, run: Any = subprocess.run) -> subprocess.CompletedProcess:
    try:
        result = run(args, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ImageEvidenceError("derived-image runtime check could not execute") from exc
    if result.returncode != 0:
        raise ImageEvidenceError("derived-image runtime verification failed")
    return result


def _verify_registry_digest(reference: str, digest: str, *, run: Any = subprocess.run) -> dict[str, Any]:
    """Read the exact private OCI manifest by digest using the runner's registry auth."""
    result = _command(["docker", "buildx", "imagetools", "inspect", "--raw", reference], run=run)
    raw = result.stdout.encode("utf-8")
    if not raw or len(raw) > 1024 * 1024:
        raise ImageEvidenceError("private registry manifest readback is empty or exceeds the metadata limit")
    try:
        manifest = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("private registry returned malformed manifest data") from exc
    actual = "sha256:" + hashlib.sha256(raw).hexdigest()
    if not isinstance(manifest, dict) or actual != digest:
        raise ImageEvidenceError("private registry manifest bytes do not match the published immutable digest")
    return {
        "status": "VERIFIED", "method": "docker_buildx_imagetools_inspect_raw",
        "requested_reference": reference, "returned_digest": actual,
        "manifest_sha256": actual.removeprefix("sha256:"),
    }


def write_workflow_evidence(
    *, base_verification_path: Path, contexts_root: Path, output_path: Path,
    output_bucket_uri: str | None = None,
    environment: dict[str, str] | None = None, run: Any = subprocess.run,
) -> dict[str, Any]:
    """Run OCI/runtime checks and write machine-readable evidence after publication."""
    env = os.environ if environment is None else environment
    required = (
        "GITHUB_REPOSITORY", "GITHUB_REF_NAME", "GITHUB_SHA", "GITHUB_EVENT_NAME",
        "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_WORKFLOW",
        "MSA_SERVER_IMAGE_REPOSITORY", "MSA_EVALUATOR_IMAGE_REPOSITORY",
        "SERVER_TAG", "EVALUATOR_TAG", "SERVER_DIGEST", "EVALUATOR_DIGEST",
        "SERVER_PUBLISH_TAG", "EVALUATOR_PUBLISH_TAG",
    )
    if any(not isinstance(env.get(key), str) or not env[key] for key in required):
        raise ImageEvidenceError("workflow metadata or published image references are missing")
    if env["GITHUB_REPOSITORY"] != EXPECTED_REPOSITORY or env["GITHUB_REF_NAME"] != EXPECTED_BRANCH:
        raise ImageEvidenceError("workflow source is not the reviewed MSA repository branch")
    if env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or not _COMMIT.fullmatch(env["GITHUB_SHA"]):
        raise ImageEvidenceError("workflow event or source commit is invalid")
    # GitHub Actions checks out the triggering SHA directly, which leaves HEAD
    # detached. Validate branch identity from trusted workflow metadata above,
    # and bind the worktree itself to the exact triggering commit here.
    checked_out_sha = _command(["git", "rev-parse", "HEAD"], run=run).stdout.strip()
    if checked_out_sha != env["GITHUB_SHA"]:
        raise ImageEvidenceError("workflow checkout differs from the triggering source commit")
    bucket_uri = output_bucket_uri if output_bucket_uri is not None else env.get("MSA_OUTPUT_BUCKET_URI", "")
    bucket_match = re.fullmatch(r"hf://buckets/([A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95})", bucket_uri)
    if not bucket_match:
        raise ImageEvidenceError("private evidence output bucket URI is missing or malformed")
    run_id, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    if not _RUN_ID.fullmatch(run_id) or not _RUN_ID.fullmatch(attempt):
        raise ImageEvidenceError("workflow run identity is malformed")

    try:
        base_document = json.loads(base_verification_path.read_text(encoding="utf-8"))
        base_raw = base_verification_path.read_bytes()
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("verified base-image evidence is missing or malformed") from exc
    if base_document.get("schema_version") != "msa.base-image-verification/1.2" or base_document.get("status") != "VERIFIED":
        raise ImageEvidenceError("base-image verification did not pass")

    server_entrypoint = json.loads(_command([
        "docker", "image", "inspect", "--format", "{{json .Config.Entrypoint}}", env["SERVER_TAG"],
    ], run=run).stdout)
    server_cmd = json.loads(_command([
        "docker", "image", "inspect", "--format", "{{json .Config.Cmd}}", env["SERVER_TAG"],
    ], run=run).stdout)
    if server_entrypoint != EXPECTED_ENTRYPOINT or server_cmd != ["python3", "/opt/msa/baseline_a_server.py"]:
        raise ImageEvidenceError("serving image entrypoint or command does not match the launch contract")
    serving_smoke = _command([
        "docker", "run", "--rm", env["SERVER_TAG"], "python3", "-c",
        "import baseline_a_server, huggingface_hub, importlib.util, shutil, vllm; "
        "assert importlib.util.find_spec('vllm'); assert shutil.which('vllm'); "
        "assert vllm.__version__ == '0.32.0'",
    ], run=run)

    evaluator_entrypoint = json.loads(_command([
        "docker", "image", "inspect", "--format", "{{json .Config.Entrypoint}}", env["EVALUATOR_TAG"],
    ], run=run).stdout)
    evaluator_cmd = json.loads(_command([
        "docker", "image", "inspect", "--format", "{{json .Config.Cmd}}", env["EVALUATOR_TAG"],
    ], run=run).stdout)
    if evaluator_entrypoint != ["python", "/usr/local/bin/msa_exec.py"] or evaluator_cmd != ["python", "/opt/msa/run_baseline_a.py", "--help"]:
        raise ImageEvidenceError("evaluator image entrypoint or command does not match the launch contract")
    evaluator_runtime = _command([
        "docker", "run", "--rm", env["EVALUATOR_TAG"], "python", "-c",
        "import sys, openai, minimum_safe_action; assert sys.version_info[:2] == (3,12); "
        "assert openai.__version__ == '1.109.1'; "
        "print(f'{sys.version_info.major}.{sys.version_info.minor}|{openai.__version__}')",
    ], run=run)
    version_parts = evaluator_runtime.stdout.strip().split("|")
    if version_parts != ["3.12", "1.109.1"]:
        raise ImageEvidenceError("evaluator Python or OpenAI version differs from the pinned runtime")
    evaluator_help = _command([
        "docker", "run", "--rm", env["EVALUATOR_TAG"], "bash", "-lc",
        "exec python /opt/msa/run_baseline_a.py --help",
    ], run=run)

    base_names = {"serving": "HALO serving", "evaluator": "Python evaluator"}
    images: dict[str, Any] = {}
    for role, prefix in (("serving", "SERVER"), ("evaluator", "EVALUATOR")):
        digest = env[f"{prefix}_DIGEST"]
        repository = env[f"MSA_{prefix}_IMAGE_REPOSITORY"]
        if not _SHA256.fullmatch(digest):
            raise ImageEvidenceError(f"{role} published digest is malformed")
        base = base_document.get("images", {}).get(base_names[role])
        if not isinstance(base, dict) or base.get("status") != "VERIFIED":
            raise ImageEvidenceError(f"{role} base image has no verified evidence")
        base_reference = base.get("build_reference")
        base_digest = base.get("platform_manifest", {}).get("digest")
        if not isinstance(base_reference, str) or not _SHA256.fullmatch(base_digest or "") or not base_reference.endswith("@" + base_digest):
            raise ImageEvidenceError(f"{role} base image digest evidence is malformed")
        try:
            context = json.loads((contexts_root / role / "context-manifest.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImageEvidenceError(f"{role} build-context evidence is unavailable") from exc
        file_hashes = context.get("files_sha256")
        if context.get("base_image") != base_reference or not isinstance(file_hashes, dict) or not file_hashes or any(
            not isinstance(name, str) or not isinstance(value, str) or not _HEX64.fullmatch(value)
            for name, value in file_hashes.items()
        ):
            raise ImageEvidenceError(f"{role} build context does not match verified base evidence")
        images[role] = {
            "repository": repository,
            "published_tag": env[f"{prefix}_PUBLISH_TAG"],
            "image_digest": digest,
            "image_reference": f"{repository}@{digest}",
            "base_reference": base_reference,
            "base_digest": base_digest,
            "context_files_sha256": file_hashes,
            "registry_readback": _verify_registry_digest(
                f"{repository}@{digest}", digest, run=run,
            ),
        }
    images["serving"].update({
        "entrypoint": {"status": "VERIFIED", "actual": server_entrypoint, "command": server_cmd},
        "runtime": {"status": "VERIFIED", "vllm_version": "0.32.0"},
        "smoke_tests": [
            {"name": "oci_config", "status": "PASSED", "exit_code": 0},
            {"name": "command_forwarding_and_imports", "status": "PASSED", "exit_code": serving_smoke.returncode},
        ],
    })
    images["evaluator"].update({
        "runtime": {
            "status": "VERIFIED", "python_major_minor": version_parts[0],
            "openai_version": version_parts[1], "command_help_exit_code": evaluator_help.returncode,
        },
        "smoke_tests": [
            {"name": "oci_config", "status": "PASSED", "exit_code": 0},
            {"name": "python_openai_imports", "status": "PASSED", "exit_code": evaluator_runtime.returncode},
            {"name": "entrypoint_help", "status": "PASSED", "exit_code": evaluator_help.returncode},
        ],
    })
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "repository": env["GITHUB_REPOSITORY"], "branch": env["GITHUB_REF_NAME"],
            "commit": env["GITHUB_SHA"], "workflow_file": EXPECTED_WORKFLOW,
        },
        "workflow": {
            "name": env["GITHUB_WORKFLOW"], "event": env["GITHUB_EVENT_NAME"],
            "run_id": run_id, "run_attempt": attempt,
            "artifact_name": f"msa-baseline-a-image-evidence-{run_id}-{attempt}",
        },
        "artifact_identity": {
            "bucket_uri": bucket_uri,
            "private_object_path": f"{PRIVATE_EVIDENCE_PREFIX}/{run_id}/{attempt}/image-build-evidence.json",
            "github_link_artifact_name": f"msa-baseline-a-image-evidence-{run_id}-{attempt}",
        },
        "trust_model": {
            "source": "github_actions_run_private_bucket_sha256_and_oci_registry_readback",
            "cryptographically_signed": False,
            "limitation": "Owner-side verification records GitHub, private-bucket, and registry observations; it is not a cryptographic signature from GitHub or Hugging Face.",
        },
        "verified_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "base_verification_sha256": hashlib.sha256(base_raw).hexdigest(),
        "images": images,
    }
    if output_path.exists():
        raise ImageEvidenceError("refusing to overwrite image evidence output")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
    return document


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Verify published Baseline A images and write workflow evidence.")
    parser.add_argument("--base-verification", required=True, type=Path)
    parser.add_argument("--contexts", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--output-bucket-uri")
    args = parser.parse_args(argv)
    try:
        write_workflow_evidence(
            base_verification_path=args.base_verification,
            contexts_root=args.contexts,
            output_path=args.output,
            output_bucket_uri=args.output_bucket_uri,
        )
    except Exception as exc:
        print("Baseline A image evidence generation failed.", file=sys.stderr)
        print(format_safe_exception(exc), file=sys.stderr)
        return 1
    print("Baseline A image evidence generated after runtime checks.")
    return 0


def format_safe_exception(exc: BaseException, environment: dict[str, str] | None = None) -> str:
    """Render diagnostic traceback without locals and redact credential material."""
    env = os.environ if environment is None else environment
    rendered = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    secrets = sorted(
        {
            value for key, value in env.items()
            if any(part in key.upper() for part in ("TOKEN", "PASSWORD", "SECRET", "CREDENTIAL"))
            and isinstance(value, str) and len(value) >= 4
        },
        key=len,
        reverse=True,
    )
    for secret in secrets:
        rendered = rendered.replace(secret, "[REDACTED]")
    rendered = _BEARER.sub(r"\1[REDACTED]", rendered)
    rendered = _HF_TOKEN.sub("[REDACTED_HF_TOKEN]", rendered)
    return rendered.rstrip()


if __name__ == "__main__":
    raise SystemExit(main())
