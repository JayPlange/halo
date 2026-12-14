"""Focused tests for no-build recovery of existing image evidence."""
from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action.image_build import recover_image_evidence as recovery
from projects.minimum_safe_action.image_build.image_evidence import (
    EXPECTED_BRANCH, EXPECTED_REPOSITORY, EXPECTED_WORKFLOW, EXPECTED_WORKFLOW_NAME,
    PRIVATE_EVIDENCE_PREFIX, SCHEMA_VERSION, ImageEvidenceError,
    _validate_payload, format_safe_exception,
)

SERVER_REPO = "cr.hf.co/synthetic-owner/msa-server"
EVALUATOR_REPO = "cr.hf.co/synthetic-owner/msa-evaluator"
OUTPUT_BUCKET = "hf://buckets/synthetic-owner/msa-output"
RUN_ID = "60000000001"
ATTEMPT = "1"
COMMIT = "1" * 40


def _base_report(run_id=RUN_ID):
    return {
        "schema_version": "msa.base-image-verification/1.2", "run_id": run_id,
        "run_attempt": ATTEMPT, "status": "VERIFIED",
        "images": {
            "HALO serving": {"status": "VERIFIED",
                "build_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@sha256:" + "c" * 64,
                "canonical_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
                "platform_manifest": {"digest": "sha256:" + "c" * 64}},
            "Python evaluator": {"status": "VERIFIED",
                "build_reference": "python:3.12-slim@sha256:" + "d" * 64,
                "canonical_reference": "docker.io/library/python:3.12-slim",
                "platform_manifest": {"digest": "sha256:" + "d" * 64}},
        },
    }


def _origin():
    return {
        "metadata": {"databaseId": int(recovery.ORIGIN_RUN_ID), "headBranch": EXPECTED_BRANCH,
            "headSha": recovery.ORIGIN_COMMIT, "event": "workflow_dispatch", "status": "completed",
            "conclusion": "failure", "workflowName": EXPECTED_WORKFLOW_NAME, "attempt": 1},
        "steps": {},
        "digest_artifact": {"id": 1, "name": "digest", "digest": "sha256:" + "a" * 64,
            "size_in_bytes": 176, "sha256": "a" * 64},
        "base_artifact": {"id": 2, "name": "base", "digest": "sha256:" + "b" * 64,
            "size_in_bytes": 4840, "sha256": "b" * 64},
        "base_report": _base_report(recovery.ORIGIN_RUN_ID),
    }


def _registry(reference, digest):
    return {"status": "VERIFIED", "method": "docker_buildx_imagetools_inspect_raw",
        "requested_reference": reference, "returned_digest": digest,
        "manifest_sha256": digest.removeprefix("sha256:")}


class RecoveryEvidenceTests(unittest.TestCase):
    def _prepare(self, root: Path):
        base_path = root / "base.json"
        base = _base_report()
        base_path.write_text(json.dumps(base), encoding="utf-8")
        contexts = root / "contexts"
        for role, base_ref in (
            ("serving", base["images"]["HALO serving"]["build_reference"]),
            ("evaluator", base["images"]["Python evaluator"]["build_reference"]),
        ):
            path = contexts / role / "context-manifest.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"base_image": base_ref,
                "files_sha256": {"entrypoint.py": "e" * 64}}), encoding="utf-8")
        env = {
            "GITHUB_REPOSITORY": EXPECTED_REPOSITORY, "GITHUB_REF_NAME": EXPECTED_BRANCH,
            "GITHUB_SHA": COMMIT, "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_RUN_ID": RUN_ID, "GITHUB_RUN_ATTEMPT": ATTEMPT,
            "GITHUB_WORKFLOW": EXPECTED_WORKFLOW_NAME,
            "MSA_SERVER_IMAGE_REPOSITORY": SERVER_REPO,
            "MSA_EVALUATOR_IMAGE_REPOSITORY": EVALUATOR_REPO,
        }
        return base_path, contexts, env

    def test_recovery_generates_evidence_accepted_by_unchanged_payload_validator(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_path, contexts, env = self._prepare(root)
            with patch.object(recovery, "_assert_context_source_unchanged"), \
                 patch.object(recovery, "_verify_origin_run", return_value=_origin()):
                document = recovery.write_recovered_evidence(
                    origin_run_id=recovery.ORIGIN_RUN_ID, base_verification_path=base_path,
                    contexts_root=contexts, output_path=root / "evidence.json",
                    output_bucket_uri=OUTPUT_BUCKET, environment=env,
                    registry_verifier=_registry,
                )
            metadata = {"databaseId": int(RUN_ID), "headBranch": EXPECTED_BRANCH,
                "headSha": COMMIT, "event": "workflow_dispatch", "status": "completed",
                "conclusion": "success", "workflowName": EXPECTED_WORKFLOW_NAME, "attempt": 1}
            validated = _validate_payload(document, expected_source_commit=COMMIT,
                server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                output_bucket_uri=OUTPUT_BUCKET, run_metadata=metadata)
            self.assertEqual(validated["images"]["serving"]["image_digest"], recovery.SERVER_DIGEST)
            self.assertEqual(validated["images"]["evaluator"]["image_digest"], recovery.EVALUATOR_DIGEST)
            self.assertTrue(validated["images"]["evaluator"]["base_reference"].startswith("docker.io/library/python:3.12-slim@"))
            self.assertEqual(document["recovery_provenance"]["origin_run_id"], recovery.ORIGIN_RUN_ID)

    def test_recovery_rejects_wrong_original_run_before_any_remote_call(self):
        with self.assertRaisesRegex(ImageEvidenceError, "pinned to a different"):
            recovery._verify_origin_run(origin_run_id="1", work_root=Path("."), gh="gh", run=lambda *a, **k: None)

    def test_recovery_rejects_registry_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_path, contexts, env = self._prepare(root)
            def mismatch(reference, digest):
                return _registry(reference, "sha256:" + "0" * 64)
            with patch.object(recovery, "_assert_context_source_unchanged"), \
                 patch.object(recovery, "_verify_origin_run", return_value=_origin()), \
                 self.assertRaisesRegex(ImageEvidenceError, "immutable registry digest"):
                recovery.write_recovered_evidence(
                    origin_run_id=recovery.ORIGIN_RUN_ID, base_verification_path=base_path,
                    contexts_root=contexts, output_path=root / "evidence.json",
                    output_bucket_uri=OUTPUT_BUCKET, environment=env, registry_verifier=mismatch,
                )

    def test_recovery_rejects_changes_outside_evidence_only_paths(self):
        calls = 0
        def changed(args, **kwargs):
            nonlocal calls
            calls += 1
            output = COMMIT if args == ["git", "rev-parse", "HEAD"] else "projects/minimum_safe_action/evaluation_harness.py\n"
            return type("Result", (), {"returncode": 0, "stdout": output})()
        with self.assertRaisesRegex(ImageEvidenceError, "non-recovery paths"):
            recovery._assert_context_source_unchanged(current_commit=COMMIT, run=changed)
        self.assertEqual(calls, 2)

    def test_failure_traceback_is_useful_but_redacts_credentials(self):
        secret = "synthetic-super-secret-token"
        try:
            raise RuntimeError(f"failure with {secret} and hf_abcdefgh12345678")
        except RuntimeError as exc:
            rendered = format_safe_exception(exc, {"HF_TOKEN": secret})
        self.assertIn("RuntimeError", rendered)
        self.assertIn("Traceback", rendered)
        self.assertIn("[REDACTED]", rendered)
        self.assertIn("[REDACTED_HF_TOKEN]", rendered)
        self.assertNotIn(secret, rendered)
        self.assertNotIn("hf_abcdefgh12345678", rendered)

    def test_generator_failure_prints_sanitized_traceback(self):
        from projects.minimum_safe_action.image_build import image_evidence
        secret = "synthetic-generator-secret"
        output = io.StringIO()
        with patch.object(image_evidence, "write_workflow_evidence", side_effect=RuntimeError(secret)), \
             patch.dict("os.environ", {"HF_TOKEN": secret}), \
             redirect_stderr(output):
            result = image_evidence.main([
                "--base-verification", "base.json", "--contexts", "contexts", "--output", "evidence.json",
            ])
        self.assertEqual(result, 1)
        self.assertIn("RuntimeError", output.getvalue())
        self.assertIn("Traceback", output.getvalue())
        self.assertIn("[REDACTED]", output.getvalue())
        self.assertNotIn(secret, output.getvalue())

    def test_workflow_recovery_path_has_no_build_smoke_or_publish_commands(self):
        workflow_path = Path(__file__).parents[3] / ".github/workflows/msa-baseline-a-images.yml"
        workflow = workflow_path.read_text(encoding="utf-8")
        self.assertIn("recover_existing_images:", workflow)
        section = workflow.split("  recover-existing-images:", 1)[1].split("\n  build:", 1)[0]
        self.assertIn("recover_image_evidence", section)
        self.assertIn("publish_image_evidence", section)
        for forbidden in ("docker build", "docker run", "docker push", "docker tag"):
            self.assertNotIn(forbidden, section)
        self.assertIn("--origin-run-id 49175172656", section)


if __name__ == "__main__":
    unittest.main()
