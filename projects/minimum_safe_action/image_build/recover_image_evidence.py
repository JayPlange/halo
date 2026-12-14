"""Recover evidence for the already-published images of one failed MSA run.

This path never builds, runs, retags, or publishes images. It verifies the
original run's retained GitHub evidence and re-reads both immutable registry
manifests before producing the normal controller-consumable evidence schema.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .image_evidence import (
    EXPECTED_BRANCH,
    EXPECTED_ENTRYPOINT,
    EXPECTED_REPOSITORY,
    EXPECTED_WORKFLOW,
    EXPECTED_WORKFLOW_NAME,
    PRIVATE_EVIDENCE_PREFIX,
    SCHEMA_VERSION,
    ImageEvidenceError,
    _verify_registry_digest,
    format_safe_exception,
)

ORIGIN_RUN_ID = "49175172656"
ORIGIN_RUN_ATTEMPT = "1"
ORIGIN_COMMIT = "ec67e4511dee8f592b5c828d80165800d6302492"
SERVER_DIGEST = "sha256:0c5656bf60a721be0dd8d97f2910ac8f96b5f86a04d665d4a68302f19d3babfe"
EVALUATOR_DIGEST = "sha256:d5ed52137465b3efff6bdcb2218b4858f3b3f19e0ba8726b00b201ee30381e04"
_RUN_ID = re.compile(r"[1-9][0-9]*\Z")
_SHA256 = re.compile(r"sha256:[0-9a-f]{64}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_RECOVERY_ONLY_FILES = {
    ".github/workflows/msa-baseline-a-images.yml",
    "projects/minimum_safe_action/image_build/image_evidence.py",
    "projects/minimum_safe_action/image_build/recover_image_evidence.py",
    "projects/minimum_safe_action/tests/test_image_evidence_handoff.py",
    "projects/minimum_safe_action/tests/test_image_build_pipeline.py",
    "projects/minimum_safe_action/tests/test_image_evidence_recovery.py",
}


def _command(args: list[str], *, run: Any = subprocess.run) -> subprocess.CompletedProcess:
    try:
        result = run(args, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise ImageEvidenceError("required recovery verification command is unavailable") from exc
    if result.returncode != 0:
        raise ImageEvidenceError("required recovery verification command failed")
    return result


def _json_command(args: list[str], *, run: Any = subprocess.run) -> dict[str, Any]:
    try:
        value = json.loads(_command(args, run=run).stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("GitHub returned malformed recovery metadata") from exc
    if not isinstance(value, dict):
        raise ImageEvidenceError("GitHub returned malformed recovery metadata")
    return value


def _download_artifact(run_id: str, name: str, destination: Path, *, gh: str, run: Any) -> list[Path]:
    if destination.exists():
        raise ImageEvidenceError("recovery artifact destination must be a new directory")
    destination.mkdir(parents=True)
    _command([gh, "run", "download", run_id, "--repo", EXPECTED_REPOSITORY,
              "--name", name, "--dir", str(destination)], run=run)
    files = [path for path in destination.rglob("*") if path.is_file()]
    if any(path.is_symlink() for path in files):
        raise ImageEvidenceError("GitHub recovery artifact contains a symbolic link")
    return files


def _verify_origin_run(*, origin_run_id: str, work_root: Path, gh: str, run: Any) -> dict[str, Any]:
    if origin_run_id != ORIGIN_RUN_ID:
        raise ImageEvidenceError("recovery is pinned to a different original image workflow run")
    metadata = _json_command([
        gh, "run", "view", origin_run_id, "--repo", EXPECTED_REPOSITORY,
        "--json", "databaseId,headBranch,headSha,event,status,conclusion,workflowName,attempt",
    ], run=run)
    if metadata != {
        "databaseId": int(ORIGIN_RUN_ID), "headBranch": EXPECTED_BRANCH,
        "headSha": ORIGIN_COMMIT, "event": "workflow_dispatch", "status": "completed",
        "conclusion": "failure", "workflowName": EXPECTED_WORKFLOW_NAME, "attempt": 1,
    }:
        raise ImageEvidenceError("original image workflow identity or terminal result differs from the pinned run")

    jobs = _json_command([
        gh, "api", f"repos/{EXPECTED_REPOSITORY}/actions/runs/{origin_run_id}/jobs?per_page=100",
    ], run=run)
    job_rows = jobs.get("jobs")
    if not isinstance(job_rows, list) or jobs.get("total_count") != len(job_rows):
        raise ImageEvidenceError("original image workflow job records are incomplete")
    required_success = {
        "Build serving image",
        "Verify serving OCI config and smoke-test imports/forwarding",
        "Build evaluator image",
        "Verify evaluator OCI config and smoke-test runtime/command",
        "Authenticate to private Hugging Face registry",
        "Publish unique tags and capture immutable digests",
        "Retain digest-only workflow artifact",
    }
    matching_steps: dict[str, dict[str, Any]] = {}
    failure_steps: list[str] = []
    for job in job_rows:
        if not isinstance(job, dict) or job.get("head_sha") != ORIGIN_COMMIT:
            raise ImageEvidenceError("original image workflow contains an unexpected job revision")
        steps = job.get("steps")
        if not isinstance(steps, list):
            raise ImageEvidenceError("original image workflow step records are incomplete")
        for step in steps:
            if not isinstance(step, dict) or not isinstance(step.get("name"), str):
                raise ImageEvidenceError("original image workflow step record is malformed")
            if step["name"] in required_success | {
                "Generate image runtime and registry evidence",
                "Upload private evidence and create sanitized run link",
            }:
                if step["name"] in matching_steps:
                    raise ImageEvidenceError("original image workflow has ambiguous required step records")
                matching_steps[step["name"]] = step
            if step.get("conclusion") == "failure":
                failure_steps.append(step["name"])
    if not required_success.issubset(matching_steps) or any(
        matching_steps[name].get("conclusion") != "success" for name in required_success
    ):
        raise ImageEvidenceError("original build, smoke-test, publication, or digest-artifact step did not succeed")
    evidence_step = matching_steps.get("Generate image runtime and registry evidence")
    upload_step = matching_steps.get("Upload private evidence and create sanitized run link")
    if (
        evidence_step is None or evidence_step.get("conclusion") != "failure"
        or failure_steps != ["Generate image runtime and registry evidence"]
        or upload_step is None or upload_step.get("conclusion") != "skipped"
    ):
        raise ImageEvidenceError("original run did not fail solely at the pinned evidence-generation step")

    artifacts = _json_command([
        gh, "api", f"repos/{EXPECTED_REPOSITORY}/actions/runs/{origin_run_id}/artifacts?per_page=100",
    ], run=run)
    rows = artifacts.get("artifacts")
    artifact_name = f"msa-baseline-a-image-digests-{origin_run_id}"
    matches = [item for item in rows if isinstance(item, dict) and item.get("name") == artifact_name] if isinstance(rows, list) else []
    if (
        not isinstance(rows, list) or artifacts.get("total_count") != len(rows) or len(matches) != 1
        or matches[0].get("expired") is not False or matches[0].get("workflow_run", {}).get("id") != int(origin_run_id)
        or type(matches[0].get("id")) is not int
    ):
        raise ImageEvidenceError("original digest artifact is missing, expired, or not bound to the pinned run")
    digest_files = _download_artifact(
        origin_run_id, artifact_name, work_root / "digest-artifact", gh=gh, run=run,
    )
    if len(digest_files) != 1 or digest_files[0].name != "image-digests.txt":
        raise ImageEvidenceError("original digest artifact contents are unexpected")
    expected_lines = {
        f"SERVING_DIGEST={SERVER_DIGEST}", f"EVALUATOR_DIGEST={EVALUATOR_DIGEST}",
    }
    try:
        digest_lines = set(digest_files[0].read_text(encoding="utf-8").splitlines())
    except (OSError, UnicodeDecodeError) as exc:
        raise ImageEvidenceError("original image digest artifact could not be read") from exc
    if digest_lines != expected_lines:
        raise ImageEvidenceError("original digest artifact differs from the two approved immutable image digests")

    base_name = f"msa-base-image-verification-{origin_run_id}-1"
    base_artifacts = [item for item in rows if isinstance(item, dict) and item.get("name") == base_name]
    if (
        len(base_artifacts) != 1 or base_artifacts[0].get("expired") is not False
        or base_artifacts[0].get("workflow_run", {}).get("id") != int(origin_run_id)
        or type(base_artifacts[0].get("id")) is not int
    ):
        raise ImageEvidenceError("original base-image verification artifact is missing or not run-bound")
    base_files = _download_artifact(origin_run_id, base_name, work_root / "base-artifact", gh=gh, run=run)
    base_reports = [path for path in base_files if path.name == "msa-base-image-verification.json"]
    if len(base_reports) != 1:
        raise ImageEvidenceError("original base-image verification report is missing or ambiguous")
    try:
        base_report = json.loads(base_reports[0].read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("original base-image verification report is malformed") from exc
    if (
        not isinstance(base_report, dict)
        or base_report.get("schema_version") != "msa.base-image-verification/1.2"
        or base_report.get("run_id") != ORIGIN_RUN_ID
        or base_report.get("run_attempt") != ORIGIN_RUN_ATTEMPT
        or base_report.get("status") != "VERIFIED"
    ):
        raise ImageEvidenceError("original base-image report is not verified for the pinned build run")
    return {
        "metadata": metadata,
        "steps": {name: {"name": step["name"], "conclusion": step.get("conclusion"), "number": step.get("number")}
                  for name, step in matching_steps.items()},
        "digest_artifact": {
            "id": matches[0]["id"], "name": artifact_name,
            "digest": matches[0].get("digest"), "size_in_bytes": matches[0].get("size_in_bytes"),
            "sha256": hashlib.sha256(digest_files[0].read_bytes()).hexdigest(),
        },
        "base_artifact": {
            "id": base_artifacts[0]["id"], "name": base_name,
            "digest": base_artifacts[0].get("digest"), "size_in_bytes": base_artifacts[0].get("size_in_bytes"),
            "sha256": hashlib.sha256(base_reports[0].read_bytes()).hexdigest(),
        },
        "base_report": base_report,
    }


def _assert_context_source_unchanged(*, current_commit: str, run: Any) -> None:
    checked_out = _command(["git", "rev-parse", "HEAD"], run=run).stdout.strip()
    if checked_out != current_commit:
        raise ImageEvidenceError("recovery checkout differs from the triggering source commit")
    changed = _command([
        "git", "diff", "--name-only", f"{ORIGIN_COMMIT}..{current_commit}",
    ], run=run).stdout.splitlines()
    if not changed:
        raise ImageEvidenceError("recovery commit has no auditable source-change list")
    unexpected = sorted(set(changed) - _RECOVERY_ONLY_FILES)
    if unexpected:
        safe_paths = ", ".join(unexpected)
        raise ImageEvidenceError(f"recovery commit changes non-recovery paths: {safe_paths}")


def write_recovered_evidence(
    *, origin_run_id: str, base_verification_path: Path, contexts_root: Path,
    output_path: Path, output_bucket_uri: str, environment: dict[str, str] | None = None,
    gh_executable: str = "gh", run: Any = subprocess.run,
    registry_verifier: Any = None,
) -> dict[str, Any]:
    env = os.environ if environment is None else environment
    required = ("GITHUB_REPOSITORY", "GITHUB_REF_NAME", "GITHUB_SHA", "GITHUB_EVENT_NAME",
                "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_WORKFLOW",
                "MSA_SERVER_IMAGE_REPOSITORY", "MSA_EVALUATOR_IMAGE_REPOSITORY")
    if any(not isinstance(env.get(key), str) or not env[key] for key in required):
        raise ImageEvidenceError("recovery workflow metadata or image configuration is missing")
    if (env["GITHUB_REPOSITORY"] != EXPECTED_REPOSITORY or env["GITHUB_REF_NAME"] != EXPECTED_BRANCH
            or env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or env["GITHUB_WORKFLOW"] != EXPECTED_WORKFLOW_NAME
            or not re.fullmatch(r"[0-9a-f]{40}", env["GITHUB_SHA"])
            or not _RUN_ID.fullmatch(env["GITHUB_RUN_ID"]) or not _RUN_ID.fullmatch(env["GITHUB_RUN_ATTEMPT"])):
        raise ImageEvidenceError("recovery workflow identity is invalid")
    if not re.fullmatch(r"hf://buckets/[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}", output_bucket_uri):
        raise ImageEvidenceError("private evidence output bucket URI is malformed")
    if output_path.exists():
        raise ImageEvidenceError("refusing to overwrite recovery evidence output")
    _assert_context_source_unchanged(current_commit=env["GITHUB_SHA"], run=run)
    if not gh_executable:
        raise ImageEvidenceError("GitHub CLI is unavailable for recovery provenance checks")
    with __import__("tempfile").TemporaryDirectory(prefix="msa-image-recovery-") as temporary:
        origin = _verify_origin_run(
            origin_run_id=origin_run_id, work_root=Path(temporary), gh=gh_executable, run=run,
        )
        try:
            current_base_raw = base_verification_path.read_bytes()
            current_base = json.loads(current_base_raw)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImageEvidenceError("recovery run base-image verification is unavailable") from exc
        if (current_base.get("schema_version") != "msa.base-image-verification/1.2"
                or current_base.get("status") != "VERIFIED"
                or current_base.get("run_id") != env["GITHUB_RUN_ID"]
                or current_base.get("run_attempt") != env["GITHUB_RUN_ATTEMPT"]):
            raise ImageEvidenceError("recovery run base-image verification is not current and VERIFIED")
        for name in ("HALO serving", "Python evaluator"):
            old = origin["base_report"]["images"].get(name)
            new = current_base["images"].get(name)
            if (not isinstance(old, dict) or not isinstance(new, dict)
                    or old.get("build_reference") != new.get("build_reference")
                    or old.get("platform_manifest", {}).get("digest") != new.get("platform_manifest", {}).get("digest")):
                raise ImageEvidenceError("pinned base-image digests differ from the original image build")

    images: dict[str, Any] = {}
    repositories = {
        "serving": (env["MSA_SERVER_IMAGE_REPOSITORY"], SERVER_DIGEST, "HALO serving"),
        "evaluator": (env["MSA_EVALUATOR_IMAGE_REPOSITORY"], EVALUATOR_DIGEST, "Python evaluator"),
    }
    for role, (repository, digest, base_name) in repositories.items():
        if not _SHA256.fullmatch(digest):
            raise ImageEvidenceError(f"{role} recovery digest is malformed")
        image_reference = f"{repository}@{digest}"
        registry = (_verify_registry_digest(image_reference, digest, run=run)
                    if registry_verifier is None else registry_verifier(image_reference, digest))
        if registry.get("status") != "VERIFIED" or registry.get("returned_digest") != digest:
            raise ImageEvidenceError(f"{role} immutable registry digest did not verify")
        base = current_base["images"].get(base_name)
        if not isinstance(base, dict) or base.get("status") != "VERIFIED":
            raise ImageEvidenceError(f"{role} verified base evidence is missing")
        context_path = contexts_root / role / "context-manifest.json"
        try:
            context = json.loads(context_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ImageEvidenceError(f"{role} recovery context evidence is unavailable") from exc
        hashes = context.get("files_sha256")
        build_ref = base.get("build_reference")
        canonical_base = base.get("canonical_reference")
        base_digest = base.get("platform_manifest", {}).get("digest")
        expected_canonical = (
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
            if role == "serving" else "docker.io/library/python:3.12-slim"
        )
        if (context.get("base_image") != build_ref or canonical_base != expected_canonical
                or not isinstance(hashes, dict) or not hashes
                or not _SHA256.fullmatch(base_digest or "") or not isinstance(build_ref, str)
                or not build_ref.endswith("@" + base_digest)
                or any(not isinstance(key, str) or not isinstance(value, str) or not _HEX64.fullmatch(value)
                       for key, value in hashes.items())):
            raise ImageEvidenceError(f"{role} recovery context or base digest evidence is malformed")
        # The build uses the verifier's configured alias; the controller contract
        # stores the equivalent canonical registry name, bound to the same digest.
        base_ref = f"{canonical_base}@{base_digest}"
        origin_steps = origin["steps"]
        if role == "serving":
            smoke = [
                {"name": "oci_config", "status": "PASSED", "exit_code": 0,
                 "evidence_run_id": origin_run_id,
                 "evidence_step": "Verify serving OCI config and smoke-test imports/forwarding"},
                {"name": "command_forwarding_and_imports", "status": "PASSED", "exit_code": 0,
                 "evidence_run_id": origin_run_id,
                 "evidence_step": "Verify serving OCI config and smoke-test imports/forwarding"},
            ]
            item = {
                "repository": repository,
                "published_tag": f"{repository}:build-{origin_run_id}-{ORIGIN_RUN_ATTEMPT}",
                "image_digest": digest, "image_reference": image_reference,
                "base_reference": base_ref, "base_digest": base_digest,
                "context_files_sha256": hashes, "registry_readback": registry,
                "entrypoint": {"status": "VERIFIED", "actual": EXPECTED_ENTRYPOINT,
                               "command": ["python3", "/opt/msa/baseline_a_server.py"],
                               "evidence_run_id": origin_run_id,
                               "evidence_step": "Verify serving OCI config and smoke-test imports/forwarding"},
                "runtime": {"status": "VERIFIED", "vllm_version": "0.32.0",
                            "evidence_run_id": origin_run_id,
                            "evidence_step": "Verify serving OCI config and smoke-test imports/forwarding"},
                "smoke_tests": smoke,
            }
        else:
            smoke = [
                {"name": name, "status": "PASSED", "exit_code": 0,
                 "evidence_run_id": origin_run_id,
                 "evidence_step": "Verify evaluator OCI config and smoke-test runtime/command"}
                for name in ("oci_config", "python_openai_imports", "entrypoint_help")
            ]
            item = {
                "repository": repository,
                "published_tag": f"{repository}:build-{origin_run_id}-{ORIGIN_RUN_ATTEMPT}",
                "image_digest": digest, "image_reference": image_reference,
                "base_reference": base_ref, "base_digest": base_digest,
                "context_files_sha256": hashes, "registry_readback": registry,
                "runtime": {"status": "VERIFIED", "python_major_minor": "3.12",
                            "openai_version": "1.109.1", "command_help_exit_code": 0,
                            "evidence_run_id": origin_run_id,
                            "evidence_step": "Verify evaluator OCI config and smoke-test runtime/command"},
                "smoke_tests": smoke,
            }
        images[role] = item
    run_id, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    artifact_name = f"msa-baseline-a-image-evidence-{run_id}-{attempt}"
    object_path = f"{PRIVATE_EVIDENCE_PREFIX}/{run_id}/{attempt}/image-build-evidence.json"
    document = {
        "schema_version": SCHEMA_VERSION,
        "source": {"repository": EXPECTED_REPOSITORY, "branch": EXPECTED_BRANCH,
                   "commit": env["GITHUB_SHA"], "workflow_file": EXPECTED_WORKFLOW},
        "workflow": {"name": EXPECTED_WORKFLOW_NAME, "event": "workflow_dispatch",
                     "run_id": run_id, "run_attempt": attempt, "artifact_name": artifact_name},
        "artifact_identity": {"bucket_uri": output_bucket_uri, "private_object_path": object_path,
                              "github_link_artifact_name": artifact_name},
        "trust_model": {
            "source": "github_actions_run_private_bucket_sha256_and_oci_registry_readback",
            "cryptographically_signed": False,
            "limitation": "Owner-side verification records GitHub, private-bucket, and registry observations; it is not a cryptographic signature from GitHub or Hugging Face.",
        },
        "verified_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "base_verification_sha256": hashlib.sha256(current_base_raw).hexdigest(),
        "images": images,
        "recovery_provenance": {
            "method": "evidence_only_recovery_no_build_smoke_or_publish",
            "origin_run_id": ORIGIN_RUN_ID, "origin_run_attempt": ORIGIN_RUN_ATTEMPT,
            "origin_source_commit": ORIGIN_COMMIT,
            "origin_run_metadata": origin["metadata"], "origin_steps": origin["steps"],
            "origin_digest_artifact": origin["digest_artifact"],
            "origin_base_verification_artifact": origin["base_artifact"],
            "registry_reverified_at_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin-run-id", required=True)
    parser.add_argument("--base-verification", type=Path, required=True)
    parser.add_argument("--contexts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-bucket-uri", default=os.environ.get("MSA_OUTPUT_BUCKET_URI", ""))
    args = parser.parse_args(argv)
    try:
        write_recovered_evidence(
            origin_run_id=args.origin_run_id,
            base_verification_path=args.base_verification,
            contexts_root=args.contexts,
            output_path=args.output,
            output_bucket_uri=args.output_bucket_uri,
        )
    except Exception as exc:
        print("Baseline A evidence-only recovery failed.", file=sys.stderr)
        print(format_safe_exception(exc), file=sys.stderr)
        return 1
    print("Existing published image digests verified; recovery evidence generated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
