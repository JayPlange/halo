"""Synthetic regression tests for workflow image-evidence handoff."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from projects.minimum_safe_action.image_build.image_evidence import (
    EXPECTED_ENTRYPOINT,
    EXPECTED_BRANCH,
    EXPECTED_REPOSITORY,
    EXPECTED_WORKFLOW,
    EXPECTED_WORKFLOW_NAME,
    PRIVATE_EVIDENCE_PREFIX,
    PRIVATE_EVIDENCE_SCHEMA,
    SCHEMA_VERSION,
    ImageEvidenceError,
    VerifiedImageBuildEvidence,
    _validate_payload,
    apply_image_evidence_to_spec,
    retrieve_verified_image_evidence,
    _issue_verified_evidence,
    write_workflow_evidence,
)
from projects.minimum_safe_action.image_build.publish_image_evidence import (
    LINK_SCHEMA, publish_private_evidence,
)

COMMIT = "1" * 40
RUN_ID = "12345"
ATTEMPT = "1"
SERVER_REPO = "cr.hf.co/synthetic-owner/msa-server"
EVALUATOR_REPO = "cr.hf.co/synthetic-owner/msa-evaluator"
SERVER_DIGEST = "sha256:" + "a" * 64
EVALUATOR_DIGEST = "sha256:" + "b" * 64
OUTPUT_BUCKET_URI = "hf://buckets/synthetic-owner/msa-output"


def _image(role: str) -> dict:
    serving = role == "serving"
    repo = SERVER_REPO if serving else EVALUATOR_REPO
    digest = SERVER_DIGEST if serving else EVALUATOR_DIGEST
    base = (
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
        if serving else "docker.io/library/python:3.12-slim"
    )
    smoke_names = (
        ["oci_config", "command_forwarding_and_imports"] if serving
        else ["oci_config", "python_openai_imports", "entrypoint_help"]
    )
    image = {
        "repository": repo,
        "published_tag": f"{repo}:build-{RUN_ID}-{ATTEMPT}",
        "image_digest": digest,
        "image_reference": f"{repo}@{digest}",
        "base_reference": f"{base}@sha256:{'c' * 64 if serving else 'd' * 64}",
        "base_digest": "sha256:" + ("c" * 64 if serving else "d" * 64),
        "context_files_sha256": {
            "minimum_safe_action/evaluation_harness.py": "e" * 64,
            "baseline_a_server.py" if serving else "run_baseline_a.py": "f" * 64,
        },
        "smoke_tests": [{"name": name, "status": "PASSED", "exit_code": 0} for name in smoke_names],
        "registry_readback": {
            "status": "VERIFIED", "method": "docker_buildx_imagetools_inspect_raw",
            "requested_reference": f"{repo}@{digest}", "returned_digest": digest,
            "manifest_sha256": digest.removeprefix("sha256:"),
        },
    }
    if serving:
        image.update({
            "entrypoint": {"status": "VERIFIED", "actual": ["/bin/sh", "-c", 'exec "$@"', "--"]},
            "runtime": {"status": "VERIFIED", "vllm_version": "0.32.0"},
        })
    else:
        image["runtime"] = {
            "status": "VERIFIED", "python_major_minor": "3.12",
            "openai_version": "1.109.1", "command_help_exit_code": 0,
        }
    return image


def _document() -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "repository": EXPECTED_REPOSITORY, "branch": EXPECTED_BRANCH,
            "commit": COMMIT, "workflow_file": EXPECTED_WORKFLOW,
        },
        "workflow": {
            "name": EXPECTED_WORKFLOW_NAME, "event": "workflow_dispatch",
            "run_id": RUN_ID, "run_attempt": ATTEMPT,
            "artifact_name": f"msa-baseline-a-image-evidence-{RUN_ID}-{ATTEMPT}",
        },
        "verified_at_utc": "2026-12-13T12:00:00Z",
        "base_verification_sha256": "9" * 64,
        "artifact_identity": {
            "bucket_uri": OUTPUT_BUCKET_URI,
            "private_object_path": f"{PRIVATE_EVIDENCE_PREFIX}/{RUN_ID}/{ATTEMPT}/image-build-evidence.json",
            "github_link_artifact_name": f"msa-baseline-a-image-evidence-{RUN_ID}-{ATTEMPT}",
        },
        "trust_model": {
            "source": "github_actions_run_private_bucket_sha256_and_oci_registry_readback",
            "cryptographically_signed": False,
            "limitation": "Owner-side verification records GitHub, private-bucket, and registry observations; it is not a cryptographic signature from GitHub or Hugging Face.",
        },
        "images": {"serving": _image("serving"), "evaluator": _image("evaluator")},
    }


def _run_metadata() -> dict:
    return {
        "databaseId": int(RUN_ID), "headBranch": EXPECTED_BRANCH,
        "headSha": COMMIT, "event": "workflow_dispatch", "status": "completed",
        "conclusion": "success", "workflowName": EXPECTED_WORKFLOW_NAME, "attempt": 1,
    }


def _verified(document: dict | None = None) -> VerifiedImageBuildEvidence:
    return _issue_verified_evidence(document or _document(), "a" * 64)


def _spec() -> dict:
    return {
        "status": "BLOCKED_DERIVED_IMAGES_REQUIRED",
        "runtime_configuration": {
            "server_repository": SERVER_REPO, "evaluator_repository": EVALUATOR_REPO,
        },
        "source_code_sha256": {"minimum_safe_action/evaluation_harness.py": "e" * 64},
        "server_wrapper_sha256": "f" * 64,
        "serving": {"image": None, "image_digest": None, "entrypoint_verified": False},
        "evaluator": {"image": None, "image_digest": None, "runtime_verified": False},
    }


class ImageEvidenceContractTests(unittest.TestCase):
    def test_workflow_evidence_accepts_detached_head_at_triggering_commit(self):
        environment = {
            "GITHUB_REPOSITORY": EXPECTED_REPOSITORY,
            "GITHUB_REF_NAME": EXPECTED_BRANCH,
            "GITHUB_SHA": COMMIT,
            "GITHUB_EVENT_NAME": "workflow_dispatch",
            "GITHUB_RUN_ID": RUN_ID,
            "GITHUB_RUN_ATTEMPT": ATTEMPT,
            "GITHUB_WORKFLOW": EXPECTED_WORKFLOW_NAME,
            "MSA_SERVER_IMAGE_REPOSITORY": SERVER_REPO,
            "MSA_EVALUATOR_IMAGE_REPOSITORY": EVALUATOR_REPO,
            "SERVER_TAG": "msa-serving:build-test",
            "EVALUATOR_TAG": "msa-evaluator:build-test",
            "SERVER_DIGEST": SERVER_DIGEST,
            "EVALUATOR_DIGEST": EVALUATOR_DIGEST,
            "SERVER_PUBLISH_TAG": f"{SERVER_REPO}:build-{RUN_ID}-{ATTEMPT}",
            "EVALUATOR_PUBLISH_TAG": f"{EVALUATOR_REPO}:build-{RUN_ID}-{ATTEMPT}",
            "MSA_OUTPUT_BUCKET_URI": OUTPUT_BUCKET_URI,
        }
        base_references = {
            "serving": "public.ecr.aws/whitecircle/halo@sha256:" + "c" * 64,
            "evaluator": "python:3.12-slim@sha256:" + "d" * 64,
        }
        base_document = {
            "schema_version": "msa.base-image-verification/1.2",
            "status": "VERIFIED",
            "images": {
                "HALO serving": {
                    "status": "VERIFIED", "build_reference": base_references["serving"],
                    "platform_manifest": {"digest": "sha256:" + "c" * 64},
                },
                "Python evaluator": {
                    "status": "VERIFIED", "build_reference": base_references["evaluator"],
                    "platform_manifest": {"digest": "sha256:" + "d" * 64},
                },
            },
        }
        calls = []

        def runner(args, **kwargs):
            calls.append(args)
            if args == ["git", "rev-parse", "HEAD"]:
                return SimpleNamespace(returncode=0, stdout=COMMIT)
            if args[:3] == ["git", "branch", "--show-current"]:
                return SimpleNamespace(returncode=0, stdout="")
            if args[0:3] == ["docker", "image", "inspect"]:
                if args[-1] == environment["SERVER_TAG"]:
                    value = EXPECTED_ENTRYPOINT if any(".Config.Entrypoint" in arg for arg in args) else ["python3", "/opt/msa/baseline_a_server.py"]
                else:
                    value = ["python", "/usr/local/bin/msa_exec.py"] if any(".Config.Entrypoint" in arg for arg in args) else ["python", "/opt/msa/run_baseline_a.py", "--help"]
                return SimpleNamespace(returncode=0, stdout=json.dumps(value))
            if args[0:2] == ["docker", "run"]:
                stdout = "3.12|1.109.1" if "openai" in args[-1] else ""
                return SimpleNamespace(returncode=0, stdout=stdout)
            raise AssertionError(f"unexpected command: {args}")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base_path = root / "base-verification.json"
            base_path.write_text(json.dumps(base_document), encoding="utf-8")
            contexts = root / "contexts"
            for role, base_reference in base_references.items():
                role_dir = contexts / role
                role_dir.mkdir(parents=True)
                (role_dir / "context-manifest.json").write_text(json.dumps({
                    "base_image": base_reference,
                    "files_sha256": {"entrypoint.py": "e" * 64},
                }), encoding="utf-8")
            with patch(
                "projects.minimum_safe_action.image_build.image_evidence._verify_registry_digest",
                return_value={"status": "VERIFIED", "method": "synthetic"},
            ):
                result = write_workflow_evidence(
                    base_verification_path=base_path,
                    contexts_root=contexts,
                    output_path=root / "evidence.json",
                    environment=environment,
                    run=runner,
                )

        self.assertEqual(result["source"]["commit"], COMMIT)
        self.assertEqual(result["source"]["branch"], EXPECTED_BRANCH)
        self.assertIn(["git", "rev-parse", "HEAD"], calls)
        self.assertNotIn(["git", "branch", "--show-current"], calls)

    def test_valid_workflow_artifact_updates_spec_to_prepared(self):
        updated = apply_image_evidence_to_spec(_spec(), _verified())
        self.assertEqual(updated["status"], "PREPARED_NOT_LAUNCHED")
        self.assertEqual(updated["serving"]["image"], f"{SERVER_REPO}@{SERVER_DIGEST}")
        self.assertEqual(updated["evaluator"]["image"], f"{EVALUATOR_REPO}@{EVALUATOR_DIGEST}")
        self.assertTrue(updated["serving"]["entrypoint_verified"])
        self.assertTrue(updated["evaluator"]["runtime_verified"])
        self.assertEqual(updated["image_build_evidence"]["artifact_sha256"], "a" * 64)

    def test_missing_evidence_does_not_update_spec(self):
        with self.assertRaisesRegex(ImageEvidenceError, "verified workflow artifact"):
            apply_image_evidence_to_spec(_spec(), {})

    def test_altered_digest_is_rejected(self):
        document = _document()
        document["images"]["serving"]["image_digest"] = "sha256:" + "0" * 64
        with self.assertRaisesRegex(ImageEvidenceError, "immutable digest"):
            _validate_payload(document, expected_source_commit=COMMIT,
                              server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                              output_bucket_uri=OUTPUT_BUCKET_URI,
                              run_metadata=_run_metadata())

    def test_mismatched_source_commit_is_rejected(self):
        with self.assertRaisesRegex(ImageEvidenceError, "source repository"):
            _validate_payload(_document(), expected_source_commit="2" * 40,
                              server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                              output_bucket_uri=OUTPUT_BUCKET_URI,
                              run_metadata=_run_metadata())

    def test_failed_runtime_check_is_rejected(self):
        document = _document()
        document["images"]["evaluator"]["runtime"]["openai_version"] = "1.109.0"
        with self.assertRaisesRegex(ImageEvidenceError, "runtime or dependency"):
            _validate_payload(document, expected_source_commit=COMMIT,
                              server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                              output_bucket_uri=OUTPUT_BUCKET_URI,
                              run_metadata=_run_metadata())

    def test_registry_readback_is_required_and_digest_bound(self):
        for change in ("missing", "wrong_digest"):
            with self.subTest(change=change):
                document = _document()
                if change == "missing":
                    document["images"]["serving"].pop("registry_readback")
                else:
                    document["images"]["serving"]["registry_readback"]["returned_digest"] = "sha256:" + "0" * 64
                with self.assertRaisesRegex(ImageEvidenceError, "registry digest readback"):
                    _validate_payload(
                        document, expected_source_commit=COMMIT, server_repository=SERVER_REPO,
                        evaluator_repository=EVALUATOR_REPO, output_bucket_uri=OUTPUT_BUCKET_URI,
                        run_metadata=_run_metadata(),
                    )

    def test_incomplete_workflow_run_is_rejected(self):
        metadata = _run_metadata()
        metadata["conclusion"] = "failure"
        with self.assertRaisesRegex(ImageEvidenceError, "successful expected source run"):
            _validate_payload(_document(), expected_source_commit=COMMIT,
                              server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                              output_bucket_uri=OUTPUT_BUCKET_URI,
                              run_metadata=metadata)

    def test_fabricated_dataclass_is_not_accepted_as_verified_evidence(self):
        fabricated = VerifiedImageBuildEvidence(_document(), "a" * 64)
        with self.assertRaisesRegex(ImageEvidenceError, "verified workflow artifact"):
            apply_image_evidence_to_spec(_spec(), fabricated)

    def test_retrieval_binds_exact_completed_run_and_named_artifact(self):
        calls = []
        document_bytes = (json.dumps(_document(), sort_keys=True, separators=(",", ":"))).encode()
        link = {
            "schema_version": LINK_SCHEMA,
            "source_repository": EXPECTED_REPOSITORY,
            "source_commit": COMMIT,
            "run_id": RUN_ID,
            "run_attempt": ATTEMPT,
            "artifact_name": f"msa-baseline-a-image-evidence-{RUN_ID}-{ATTEMPT}",
            "private_object_path": f"{PRIVATE_EVIDENCE_PREFIX}/{RUN_ID}/{ATTEMPT}/image-build-evidence.json",
            "private_object_sha256": __import__("hashlib").sha256(document_bytes).hexdigest(),
        }
        link_bytes = json.dumps(link, sort_keys=True, separators=(",", ":")).encode()

        def runner(args, **kwargs):
            calls.append(args)
            if args[:3] == ["git", "rev-parse", "HEAD"]:
                return SimpleNamespace(returncode=0, stdout=COMMIT)
            if args[:3] == ["git", "branch", "--show-current"]:
                return SimpleNamespace(returncode=0, stdout=EXPECTED_BRANCH)
            if args[:4] == ["git", "status", "--porcelain", "--untracked-files=no"]:
                return SimpleNamespace(returncode=0, stdout="")
            if args[1:3] == ["run", "view"]:
                return SimpleNamespace(returncode=0, stdout=json.dumps(_run_metadata()))
            if args[1] == "api":
                return SimpleNamespace(returncode=0, stdout=json.dumps({
                    "total_count": 1,
                    "artifacts": [{"id": 765, "name": link["artifact_name"], "expired": False,
                                   "workflow_run": {"id": int(RUN_ID)}}],
                }))
            if args[1:3] == ["run", "download"]:
                directory = Path(args[args.index("--dir") + 1])
                (directory / "image-evidence-link.json").write_bytes(link_bytes)
                return SimpleNamespace(returncode=0, stdout="")
            raise AssertionError(args)

        def bucket_download(*, bucket_id, files, raise_on_missing_files, token):
            self.assertEqual(bucket_id, "synthetic-owner/msa-output")
            self.assertTrue(raise_on_missing_files)
            self.assertEqual(token, "synthetic-token")
            for remote, local in files:
                self.assertEqual(remote, link["private_object_path"])
                Path(local).write_bytes(document_bytes)

        import os
        old_token = os.environ.get("HF_TOKEN")
        os.environ["HF_TOKEN"] = "synthetic-token"
        try:
            with tempfile.TemporaryDirectory() as temp:
                verified = retrieve_verified_image_evidence(
                    RUN_ID, expected_source_commit=COMMIT, server_repository=SERVER_REPO,
                    evaluator_repository=EVALUATOR_REPO, output_bucket_uri=OUTPUT_BUCKET_URI,
                    bucket_download=bucket_download,
                    registry_verifier=lambda reference, digest: next(
                        item["registry_readback"] for item in _document()["images"].values()
                        if item["image_reference"] == reference and item["image_digest"] == digest
                    ),
                    gh_executable="gh", run=runner,
                )
        finally:
            if old_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_token
        self.assertEqual(verified.document["workflow"]["run_id"], RUN_ID)
        self.assertEqual(verified.artifact_sha256, link["private_object_sha256"])
        self.assertTrue(any(call[1] == "api" for call in calls))

    def test_private_evidence_writer_keeps_full_identifiers_out_of_public_link(self):
        document = _document()
        raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence_path = root / "evidence.json"
            link_path = root / "image-evidence-link.json"
            evidence_path.write_bytes(raw)

            class FakeApi:
                objects = {}

                def list_bucket_tree(self, bucket_id, **kwargs):
                    return []

                def batch_bucket_files(self, bucket_id, *, add, token):
                    local, remote = add[0]
                    self.objects[remote] = Path(local).read_bytes()

                def download_bucket_files(self, bucket_id, files, **kwargs):
                    for remote, local in files:
                        Path(local).write_bytes(self.objects[remote])

            env = {
                "GITHUB_REPOSITORY": EXPECTED_REPOSITORY, "GITHUB_SHA": COMMIT,
                "GITHUB_RUN_ID": RUN_ID, "GITHUB_RUN_ATTEMPT": ATTEMPT,
                "GITHUB_REF_NAME": EXPECTED_BRANCH, "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_WORKFLOW": EXPECTED_WORKFLOW_NAME,
                "HF_TOKEN": "synthetic-token",
            }
            link = publish_private_evidence(
                evidence_path=evidence_path, output_bucket_uri=OUTPUT_BUCKET_URI,
                link_path=link_path, environment=env, api=FakeApi(),
            )
            serialized = link_path.read_text(encoding="utf-8")
        self.assertEqual(link["private_object_sha256"], __import__("hashlib").sha256(raw).hexdigest())
        self.assertNotIn(SERVER_REPO, serialized)
        self.assertNotIn(EVALUATOR_REPO, serialized)
        self.assertNotIn(OUTPUT_BUCKET_URI, serialized)
        self.assertNotIn("HF_TOKEN", serialized)

    def test_private_evidence_writer_rejects_wrong_branch_or_event(self):
        raw = json.dumps(_document(), sort_keys=True, separators=(",", ":")).encode()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            evidence_path = root / "evidence.json"
            evidence_path.write_bytes(raw)
            base = {
                "GITHUB_REPOSITORY": EXPECTED_REPOSITORY, "GITHUB_SHA": COMMIT,
                "GITHUB_RUN_ID": RUN_ID, "GITHUB_RUN_ATTEMPT": ATTEMPT,
                "GITHUB_REF_NAME": EXPECTED_BRANCH, "GITHUB_EVENT_NAME": "workflow_dispatch",
                "GITHUB_WORKFLOW": EXPECTED_WORKFLOW_NAME, "HF_TOKEN": "synthetic-token",
            }
            for key, bad_value in (("GITHUB_REF_NAME", "other-branch"), ("GITHUB_EVENT_NAME", "push")):
                env = dict(base)
                env[key] = bad_value
                with self.subTest(key=key), self.assertRaises(ImageEvidenceError):
                    publish_private_evidence(
                        evidence_path=evidence_path, output_bucket_uri=OUTPUT_BUCKET_URI,
                        link_path=root / f"{key}.json", environment=env,
                        api=object(),
                    )

    def test_altered_private_evidence_hash_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            link_path = root / "image-evidence-link.json"
            link_path.write_text("{}", encoding="utf-8")
            raw = json.dumps(_document()).encode()
            link = {
                "schema_version": LINK_SCHEMA, "source_repository": EXPECTED_REPOSITORY,
                "source_commit": COMMIT, "run_id": RUN_ID, "run_attempt": ATTEMPT,
                "artifact_name": f"msa-baseline-a-image-evidence-{RUN_ID}-{ATTEMPT}",
                "private_object_path": f"{PRIVATE_EVIDENCE_PREFIX}/{RUN_ID}/{ATTEMPT}/image-build-evidence.json",
                "private_object_sha256": "0" * 64,
            }
            link_path.write_text(json.dumps(link), encoding="utf-8")
            def runner(args, **kwargs):
                if args[:3] == ["git", "rev-parse", "HEAD"]:
                    return SimpleNamespace(returncode=0, stdout=COMMIT)
                if args[:3] == ["git", "branch", "--show-current"]:
                    return SimpleNamespace(returncode=0, stdout=EXPECTED_BRANCH)
                if args[:4] == ["git", "status", "--porcelain", "--untracked-files=no"]:
                    return SimpleNamespace(returncode=0, stdout="")
                if args[1:3] == ["run", "view"]:
                    return SimpleNamespace(returncode=0, stdout=json.dumps(_run_metadata()))
                if args[1] == "api":
                    return SimpleNamespace(returncode=0, stdout=json.dumps({"total_count": 1, "artifacts": [{
                        "id": 765, "name": link["artifact_name"], "expired": False,
                        "workflow_run": {"id": int(RUN_ID)},
                    }]}))
                if args[1:3] == ["run", "download"]:
                    Path(args[args.index("--dir") + 1], "image-evidence-link.json").write_text(json.dumps(link))
                    return SimpleNamespace(returncode=0, stdout="")
                raise AssertionError(args)
            def bucket_download(**kwargs):
                Path(kwargs["files"][0][1]).write_bytes(raw)
            import os
            old = os.environ.get("HF_TOKEN")
            os.environ["HF_TOKEN"] = "synthetic-token"
            try:
                with self.assertRaisesRegex(ImageEvidenceError, "pinned hash"):
                    retrieve_verified_image_evidence(
                        RUN_ID, expected_source_commit=COMMIT,
                        server_repository=SERVER_REPO, evaluator_repository=EVALUATOR_REPO,
                        output_bucket_uri=OUTPUT_BUCKET_URI, bucket_download=bucket_download,
                        registry_verifier=lambda reference, digest: next(
                            item["registry_readback"] for item in _document()["images"].values()
                            if item["image_reference"] == reference and item["image_digest"] == digest
                        ),
                        gh_executable="gh", run=runner,
                    )
            finally:
                if old is None:
                    os.environ.pop("HF_TOKEN", None)
                else:
                    os.environ["HF_TOKEN"] = old


if __name__ == "__main__":
    unittest.main()
