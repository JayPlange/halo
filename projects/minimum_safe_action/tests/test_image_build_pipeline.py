from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parents[1]
BUILD = PROJECT / "image_build"
sys.path.insert(0, str(BUILD))
sys.path.insert(0, str(PROJECT.parent))
import msa_exec  # noqa: E402
import prepare_contexts  # noqa: E402
import verify_base_manifests  # noqa: E402
from minimum_safe_action import validation_bundle  # noqa: E402

# Synthetic format fixtures only; never inserted into a job spec or build configuration.
SERVER_BASE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@sha256:" + "a" * 64
EVALUATOR_BASE = "python:3.12-slim@sha256:" + "b" * 64


class _FakeResponse:
    def __init__(self, body=b"", *, headers=None, status=200, url=None):
        self.body = body
        self.headers = headers or {}
        self.status = status
        self.url = url or "https://public.ecr.aws/metadata"
        self.offset = 0
        self.read_calls = 0
        self.bytes_delivered = 0
        self.requested_sizes = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def geturl(self):
        return self.url

    def read(self, size=-1):
        self.read_calls += 1
        self.requested_sizes.append(size)
        if size is None or size < 0:
            size = len(self.body) - self.offset
        end = min(len(self.body), self.offset + size)
        chunk = self.body[self.offset : end]
        self.offset = end
        self.bytes_delivered += len(chunk)
        return chunk


def _json_response(value, media_type, *, url, status=200, digest_header=True):
    body = json.dumps(value, separators=(",", ":")).encode()
    headers = {"Content-Type": media_type}
    if digest_header:
        headers["Docker-Content-Digest"] = "sha256:" + hashlib.sha256(body).hexdigest()
    return _FakeResponse(body, headers=headers, status=status, url=url), body


def _use_synthetic_transport(fake_open):
    """Patch only the verifier's private response seam; production callers cannot inject an opener."""
    return patch.object(
        verify_base_manifests,
        "_open_response",
        side_effect=lambda request, *, timeout: fake_open(request, timeout),
    )


class ImageBuildPipelineTests(unittest.TestCase):
    def test_only_approved_digest_qualified_base_repositories_are_accepted(self):
        self.assertEqual(prepare_contexts.validate_base_image(SERVER_BASE, prepare_contexts.SERVER_REPO), SERVER_BASE)
        self.assertEqual(
            prepare_contexts.validate_base_image(EVALUATOR_BASE, prepare_contexts.EVALUATOR_REPO), EVALUATOR_BASE
        )
        for bad in (
            "",
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.1@sha256:" + "a" * 64,
            "public.ecr.aws/whitecircle/other@sha256:" + "a" * 64,
            "evil.example/halo@sha256:" + "a" * 64,
            "public.ecr.aws/whitecircle/halo@sha256:" + "A" * 64,
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                prepare_contexts.validate_base_image(bad, prepare_contexts.SERVER_REPO)

    def test_openai_dependency_closure_is_lock_pinned_and_hashed(self):
        rendered = prepare_contexts.render_requirements(REPO / "uv.lock")
        closure = prepare_contexts.openai_lock_closure(REPO / "uv.lock")
        self.assertTrue(any(p["name"] == "openai" and p["version"] == "1.109.1" for p in closure))
        self.assertIn("openai==1.109.1 " + chr(92), rendered)
        self.assertIn("--hash=sha256:", rendered)
        self.assertIn("pydantic-core==", rendered)
        self.assertEqual(len({p["name"] for p in closure}), len(closure))
        self.assertTrue(hashlib.sha256(rendered.encode()).hexdigest())

    def test_temporary_contexts_are_allow_listed_and_data_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            contexts = prepare_contexts.build_contexts(
                REPO,
                Path(temporary) / "contexts",
                serving_base_image=SERVER_BASE,
                evaluator_base_image=EVALUATOR_BASE,
            )
            serving, evaluator = contexts["serving"], contexts["evaluator"]
            serving_files = {p.relative_to(serving).as_posix() for p in serving.rglob("*") if p.is_file()}
            evaluator_files = {p.relative_to(evaluator).as_posix() for p in evaluator.rglob("*") if p.is_file()}
            self.assertEqual(
                serving_files,
                {"Containerfile", ".dockerignore", "msa_exec.py", "baseline_a_server.py", "context-manifest.json"},
            )
            expected = {
                "Containerfile",
                ".dockerignore",
                "msa_exec.py",
                "requirements.lock",
                "run_baseline_a.py",
                "context-manifest.json",
                *{f"minimum_safe_action/{name}" for name in prepare_contexts.EVALUATOR_FILES},
            }
            self.assertEqual(evaluator_files, expected)
            forbidden = ("requests.jsonl", "records.jsonl", "annotations", "pilot_", "test_split", "safetensors")
            self.assertFalse(
                any(any(term in path.lower() for term in forbidden) for path in serving_files | evaluator_files)
            )
            manifest = json.loads((evaluator / "context-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["base_image"], EVALUATOR_BASE)
            self.assertEqual(set(manifest["files_sha256"]), evaluator_files - {"context-manifest.json"})
            imported = subprocess.run(
                [sys.executable, "-c", "import minimum_safe_action"],
                cwd=temporary,
                env={**os.environ, "PYTHONPATH": str(evaluator), "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(imported.returncode, 0, imported.stderr)

    def test_both_allowlists_equal_the_transitive_runtime_import_closure(self):
        mounted = tuple(validation_bundle._CODE_PACKAGE_FILES)
        self.assertEqual(mounted, prepare_contexts.EVALUATOR_FILES)

        def imported_package_modules(filename):
            tree = ast.parse((PROJECT / filename).read_text(encoding="utf-8"))
            result = set()
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom):
                    continue
                if node.level == 1 and node.module:
                    result.add(node.module.split(".", 1)[0] + ".py")
                elif node.level == 1 and node.module is None:
                    result.update(alias.name.split(".", 1)[0] + ".py" for alias in node.names)
                elif not node.level and node.module and node.module.startswith("minimum_safe_action."):
                    result.add(node.module.removeprefix("minimum_safe_action.").split(".", 1)[0] + ".py")
            return result

        roots = {"__init__.py"} | imported_package_modules("baseline_a_job.py")
        closure = set()
        pending = list(roots)
        while pending:
            module = pending.pop()
            if module in closure:
                continue
            self.assertTrue((PROJECT / module).is_file(), module)
            closure.add(module)
            pending.extend(imported_package_modules(module) - closure)
        self.assertEqual(closure, set(mounted))
        self.assertNotIn("baseline_a_job.py", mounted)  # shipped separately as run_baseline_a.py

    def test_synthetic_mounted_package_has_full_imports_and_excludes_decoys(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, code, server = root / "source", root / "code", root / "server"
            source.mkdir()
            code.mkdir()
            server.mkdir()
            for name in validation_bundle._CODE_PACKAGE_FILES:
                (source / name).write_bytes((PROJECT / name).read_bytes())
            (source / "baseline_a_job.py").write_bytes((PROJECT / "baseline_a_job.py").read_bytes())
            (source / "baseline_a_server.py").write_text("# synthetic server wrapper\\n", encoding="utf-8")
            for name in (
                "pilot_rows.jsonl",
                "annotations.jsonl",
                "evaluator_answers.jsonl",
                "heldout_rows.jsonl",
                "README.md",
            ):
                (source / name).write_text("synthetic decoy only\\n", encoding="utf-8")
            validation_bundle._copy_runtime_package(source, code, server)
            package = code / "minimum_safe_action"
            self.assertEqual(
                {p.name for p in package.iterdir() if p.is_file()}, set(validation_bundle._CODE_PACKAGE_FILES)
            )
            self.assertTrue((package / "execution_evidence.py").is_file())
            self.assertTrue((package / "splitting.py").is_file())
            self.assertFalse((package / "baseline_a_job.py").exists())
            self.assertTrue((code / "run_baseline_a.py").is_file())
            code_outputs = {p.name for p in code.rglob("*") if p.is_file()}
            self.assertFalse(
                any(
                    any(term in name.lower() for term in ("pilot", "annotation", "answer", "heldout"))
                    for name in code_outputs
                )
            )
            result = subprocess.run(
                [sys.executable, str(code / "run_baseline_a.py"), "--help"],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(code), "PYTHONDONTWRITEBYTECODE": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("--input", result.stdout)

    def test_missing_digest_and_existing_output_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "immutable lowercase sha256"):
                prepare_contexts.build_contexts(
                    REPO,
                    Path(temporary) / "bad",
                    serving_base_image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@sha256:bad",
                    evaluator_base_image=EVALUATOR_BASE,
                )
            existing = Path(temporary) / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_contexts.build_contexts(
                    REPO,
                    existing,
                    serving_base_image=SERVER_BASE,
                    evaluator_base_image=EVALUATOR_BASE,
                )

    def test_entrypoint_exec_forwards_exact_argv_without_shell_reparsing(self):
        commands = (
            ["python3", "/msa/server/baseline_a_server.py"],
            ["bash", "-lc", 'exec python /msa/code/run_baseline_a.py --run-id "$MSA_RUN_ID"'],
        )
        for command in commands:
            with self.subTest(command=command), patch.object(msa_exec.os, "execvp") as execvp:
                msa_exec.main(command)
                execvp.assert_called_once_with(command[0], command)

    def test_containerfiles_match_existing_job_commands(self):
        serving = (BUILD / "serving" / "Containerfile").read_text(encoding="utf-8")
        evaluator = (BUILD / "evaluator" / "Containerfile").read_text(encoding="utf-8")
        spec = json.loads((PROJECT / "generated/baseline_a_preparation/job_spec.json").read_text(encoding="utf-8"))
        self.assertIn('ENTRYPOINT ["python3", "/usr/local/bin/msa_exec.py"]', serving)
        self.assertIn('CMD ["python3", "/opt/msa/baseline_a_server.py"]', serving)
        self.assertIn("FROM " + "$" + "{MSA_BASE_IMAGE}", serving)
        self.assertIn("sys.version_info[:2] == (3, 12)", evaluator)
        self.assertIn("openai.__version__ == '1.109.1'", evaluator)
        self.assertIn('ENTRYPOINT ["python", "/usr/local/bin/msa_exec.py"]', evaluator)
        command = " ".join(spec["hf_cli_commands"]["evaluator"])
        self.assertIn("bash -lc", command)
        self.assertIn("exec python /msa/code/run_baseline_a.py", command)
        self.assertEqual(spec["hf_cli_commands"]["server"][-3:], ["--", "python3", "/msa/server/baseline_a_server.py"])

    def test_workflow_is_manual_gated_and_secret_is_auth_only(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", workflow)
        self.assertEqual(workflow.count("default: false"), 3)
        self.assertIn("MSA_IMAGE_PUBLISH_ENABLED", workflow)
        self.assertIn("msa-baseline-a-publish", workflow)
        self.assertIn("cr.hf.co/edplange/halo-msa-baseline-server", workflow)
        self.assertIn("cr.hf.co/edplange/halo-msa-baseline-evaluator", workflow)
        self.assertIn("HF_TOKEN", workflow)
        self.assertIn("--password-stdin", workflow)
        self.assertNotIn("build-arg HF_TOKEN", workflow)
        self.assertNotIn("pull_request:", workflow)
        self.assertNotIn("\npush:", workflow)
        self.assertIn("linux/amd64", workflow)
        self.assertIn("image-digests.txt", workflow)
        self.assertIn("find_spec('vllm')", workflow)
        self.assertIn("openai.__version__", workflow)
        self.assertIn("run_baseline_a.py --help", workflow)
        self.assertIn(".Config.Entrypoint", workflow)
        self.assertIn(".Config.Cmd", workflow)
        self.assertNotIn("records.jsonl", workflow)
        self.assertNotIn("safetensors", workflow)

    def test_manifest_verifier_checks_exact_registry_index_and_amd64_child(self):
        def response(body, media_type, digest=None):
            raw = json.dumps(body, separators=(",", ":")).encode()
            actual = "sha256:" + hashlib.sha256(raw).hexdigest()

            class FakeResponse:
                status = 200
                headers = {"Content-Type": media_type, "Docker-Content-Digest": digest or actual}

                def __init__(self):
                    self.offset = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, size=-1):
                    if size < 0:
                        size = len(raw) - self.offset
                    chunk = raw[self.offset : self.offset + size]
                    self.offset += len(chunk)
                    return chunk

                def geturl(self):
                    return getattr(self, "final_url", "https://public.ecr.aws")

            return FakeResponse(), actual

        for reference in verify_base_manifests.IMAGE_REFERENCES:
            with self.subTest(reference=reference["name"]):
                child_type = "application/vnd.oci.image.manifest.v1+json"
                child_body = {
                    "schemaVersion": 2,
                    "mediaType": child_type,
                    "config": {
                        "mediaType": "application/vnd.oci.image.config.v1+json",
                        "digest": "sha256:" + "a" * 64,
                        "size": 1,
                    },
                    "layers": [],
                }
                child_response, child_digest = response(child_body, child_type)
                index_type = "application/vnd.oci.image.index.v1+json"
                index_body = {
                    "schemaVersion": 2,
                    "mediaType": index_type,
                    "manifests": [
                        {
                            "mediaType": child_type,
                            "digest": child_digest,
                            "size": 1,
                            "platform": {"os": "linux", "architecture": "amd64"},
                        },
                        {
                            "mediaType": child_type,
                            "digest": "sha256:" + "b" * 64,
                            "size": 1,
                            "platform": {"os": "linux", "architecture": "arm64", "variant": "v8"},
                        },
                    ],
                }
                index_response, index_digest = response(index_body, index_type)
                token_body, _ = response({"token": "synthetic-secret-token"}, "application/json")
                queued = [token_body, index_response, child_response]
                requests = []

                def fake_open(request, timeout, queued=queued, requests=requests):
                    requests.append(request)
                    item = queued.pop(0)
                    item.final_url = request.full_url
                    return item

                with _use_synthetic_transport(fake_open):
                    result = verify_base_manifests._resolve_one(reference)
                self.assertEqual(result["status"], "VERIFIED")
                self.assertEqual(result["index_digest"], index_digest)
                self.assertEqual(result["platform_child_digest"], child_digest)
                self.assertEqual(result["platform"], "linux/amd64")
                self.assertEqual(result["platform_descriptors"], ["linux/amd64", "linux/arm64/v8"])
                report = verify_base_manifests._render_report([result], "synthetic-time")
                self.assertIn(index_digest, report)
                self.assertIn(child_digest, report)
                self.assertIn(f"Exact configured reference: `{reference['configured_reference']}`", report)
                self.assertIn(f"Canonical registry reference: `{reference['canonical_reference']}`", report)
                self.assertIn("HTTP 200", report)
                self.assertIn("linux/amd64, linux/arm64/v8", report)
                self.assertIn("SHA-256 of response bytes", report)
                self.assertNotIn("synthetic-secret-token", report)
                self.assertEqual(len(queued), 0)
                self.assertTrue(
                    requests[1].full_url.endswith(f"/v2/{reference['repository']}/manifests/{reference['tag']}")
                )
                self.assertTrue(requests[2].full_url.endswith(f"/manifests/{child_digest}"))

    def test_manifest_verifier_rejects_missing_amd64_and_digest_mismatch(self):
        def response(body, media_type, digest_override=None, current_registry_host="public.ecr.aws"):
            raw = json.dumps(body, separators=(",", ":")).encode()
            digest = digest_override or ("sha256:" + hashlib.sha256(raw).hexdigest())

            class FakeResponse:
                status = 200
                headers = {"Content-Type": media_type, "Docker-Content-Digest": digest}

                def __init__(self):
                    self.offset = 0

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def read(self, size=-1):
                    if size < 0:
                        size = len(raw) - self.offset
                    chunk = raw[self.offset : self.offset + size]
                    self.offset += len(chunk)
                    return chunk

                def geturl(self):
                    return getattr(self, "final_url", "https://public.ecr.aws")

            return FakeResponse()

        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        token = response({"token": "synthetic"}, "application/json")
        index_type = "application/vnd.oci.image.index.v1+json"
        no_amd64 = response(
            {
                "schemaVersion": 2,
                "mediaType": index_type,
                "manifests": [
                    {
                        "mediaType": "application/vnd.oci.image.manifest.v1+json",
                        "digest": "sha256:" + "1" * 64,
                        "platform": {"os": "linux", "architecture": "arm64"},
                    }
                ],
            },
            index_type,
        )
        for queue, message in (([token, no_amd64], "linux/amd64 descriptor"),):

            def fake_open(request, timeout, queue=queue):
                item = queue.pop(0)
                item.final_url = request.full_url
                return item

            with (
                _use_synthetic_transport(fake_open),
                self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, message),
            ):
                verify_base_manifests._resolve_one(reference)

        bad_digest = response(
            {"schemaVersion": 2, "mediaType": index_type, "manifests": []}, index_type, "sha256:" + "f" * 64
        )
        queue = [response({"token": "synthetic"}, "application/json"), bad_digest]

        def fake_open_bad(request, timeout):
            item = queue.pop(0)
            item.final_url = request.full_url
            return item

        with (
            _use_synthetic_transport(fake_open_bad),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "does not match manifest bytes"),
        ):
            verify_base_manifests._resolve_one(reference)

        mismatched_type = response(
            {
                "schemaVersion": 2,
                "mediaType": "application/vnd.docker.distribution.manifest.list.v2+json",
                "manifests": [],
            },
            index_type,
        )
        queue = [response({"token": "synthetic"}, "application/json"), mismatched_type]

        def fake_open_type(request, timeout):
            item = queue.pop(0)
            item.final_url = request.full_url
            return item

        with (
            _use_synthetic_transport(fake_open_type),
            self.assertRaisesRegex(
                verify_base_manifests.ManifestVerificationError, "disagrees with its JSON mediaType"
            ),
        ):
            verify_base_manifests._resolve_one(reference)

    def test_verification_workflow_is_separate_and_never_builds_or_publishes(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertIn("verify_base_images:", workflow)
        self.assertIn("verify-base-manifests:", workflow)
        self.assertIn("runs-on: ubuntu-latest", workflow)
        self.assertIn("verify_base_images }}", workflow)
        self.assertIn("verify_base_manifests.py", workflow)
        verify_job = workflow.split("  verify-base-manifests:", 1)[1].split("  build:", 1)[0]
        self.assertNotRegex(verify_job, r"(?m)^\s*docker\s+(?:build|pull|push|login)\b")
        self.assertNotIn("HF_TOKEN", verify_job)
        self.assertIn(
            "if: ${{ !inputs.verify_base_images && (inputs.build_images || inputs.publish_images) }}", workflow
        )
        self.assertEqual(workflow.count("default: false"), 3)

    def test_docker_manifest_list_and_child_manifest_verify(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        token_url = reference["token_url"]
        root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
        child_type = "application/vnd.docker.distribution.manifest.v2+json"
        child_value = {
            "schemaVersion": 2,
            "mediaType": child_type,
            "config": {"digest": "sha256:" + "a" * 64},
            "layers": [],
        }
        child_response, child_bytes = _json_response(child_value, child_type, url=root + "child")
        child_digest = "sha256:" + hashlib.sha256(child_bytes).hexdigest()
        index_type = "application/vnd.docker.distribution.manifest.list.v2+json"
        index_value = {
            "schemaVersion": 2,
            "mediaType": index_type,
            "manifests": [
                {
                    "mediaType": child_type,
                    "digest": child_digest,
                    "size": len(child_bytes),
                    "platform": {"os": "linux", "architecture": "amd64"},
                },
            ],
        }
        index_response, index_bytes = _json_response(index_value, index_type, url=root + reference["tag"])
        index_digest = "sha256:" + hashlib.sha256(index_bytes).hexdigest()
        token_response, _ = _json_response({"token": "synthetic"}, "application/json", url=token_url)
        queued = [token_response, index_response, child_response]

        def fake_open(request, timeout):
            response = queued.pop(0)
            response.url = request.full_url
            return response

        with _use_synthetic_transport(fake_open):
            result = verify_base_manifests._resolve_one(reference)
        self.assertEqual(result["index_digest"], index_digest)
        self.assertEqual(result["index_media_type"], index_type)
        self.assertEqual(result["platform_child_digest"], child_digest)
        self.assertEqual(result["platform_child_media_type"], child_type)
        self.assertEqual(queued, [])

    def test_redirect_is_rejected_without_contacting_target(self):
        original = "https://public.ecr.aws/token/?service=public.ecr.aws"
        target = "https://attacker.invalid/collect"
        contacted = []
        received_authorization = []

        def redirect_following_opener(request, timeout):
            contacted.append(request.full_url)
            received_authorization.append(request.get_header("Authorization"))
            return _FakeResponse(status=302, headers={"Location": target}, url=request.full_url)

        # The former arbitrary-opener API is gone. An attempted injection fails before
        # the supplied redirect-following opener can contact either endpoint.
        with self.assertRaises(TypeError):
            verify_base_manifests._fetch_json(
                original,
                {"Authorization": "synthetic-bearer"},
                opener=redirect_following_opener,
            )
        self.assertEqual(contacted, [])
        self.assertEqual(received_authorization, [])
        self.assertNotIn(target, contacted)

        # Exercise the actual configured redirect policy directly: it declines the
        # redirect, so urllib's HTTPErrorProcessor terminates instead of opening target.
        request = verify_base_manifests.urllib.request.Request(
            original,
            headers={"Authorization": "synthetic-bearer"},
        )
        handler = next(
            h
            for h in verify_base_manifests._NO_REDIRECT_OPENER.handlers
            if isinstance(h, verify_base_manifests._RejectRedirectHandler)
        )
        redirect_request = handler.redirect_request(
            request,
            None,
            302,
            "Found",
            {"Location": target},
            target,
        )
        self.assertIsNone(redirect_request)
        self.assertEqual(contacted, [])

    def test_http_errors_and_timeouts_fail_closed(self):
        def http_error(request, timeout):
            raise HTTPError(request.full_url, 503, "Unavailable", {}, None)

        with _use_synthetic_transport(http_error):
            report, success = verify_base_manifests.verify_references(timestamp="synthetic")
        self.assertFalse(success)
        self.assertEqual(report.count("Status: **FAILED**"), 2)
        self.assertIn("HTTPError", report)

        def timeout(request, timeout):
            raise TimeoutError("synthetic timeout")

        with _use_synthetic_transport(timeout):
            report, success = verify_base_manifests.verify_references(timestamp="synthetic")
        self.assertFalse(success)
        self.assertEqual(report.count("Status: **FAILED**"), 2)
        self.assertIn("TimeoutError", report)

    def test_malformed_json_fails_closed(self):
        response = _FakeResponse(
            b"{not-json",
            headers={"Content-Type": "application/json"},
            url="https://public.ecr.aws/token/?service=public.ecr.aws",
        )
        with (
            _use_synthetic_transport(lambda request, timeout: response),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "not valid JSON"),
        ):
            verify_base_manifests._fetch_json(
                response.url,
                {},
                expected_media_types={"application/json"},
            )

    def test_oversized_content_length_is_rejected_before_reading(self):
        limit = verify_base_manifests.MAX_METADATA_RESPONSE_BYTES
        response = _FakeResponse(
            b"{}",
            headers={"Content-Type": "application/json", "Content-Length": str(limit + 1)},
            url="https://public.ecr.aws/token/?service=public.ecr.aws",
        )
        with (
            _use_synthetic_transport(lambda request, timeout: response),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "exceeds the metadata size limit"),
        ):
            verify_base_manifests._fetch_json(
                response.url,
                {},
                expected_media_types={"application/json"},
            )
        self.assertEqual(response.read_calls, 0)

    def test_oversized_stream_is_rejected_with_absent_or_misleading_length(self):
        limit = verify_base_manifests.MAX_METADATA_RESPONSE_BYTES
        for content_length in (None, "1"):
            with self.subTest(content_length=content_length):
                headers = {"Content-Type": "application/json"}
                if content_length is not None:
                    headers["Content-Length"] = content_length
                response = _FakeResponse(
                    b"x" * (limit + 100),
                    headers=headers,
                    url="https://public.ecr.aws/token/?service=public.ecr.aws",
                )
                with (
                    _use_synthetic_transport(lambda request, timeout, response=response: response),
                    self.assertRaisesRegex(
                        verify_base_manifests.ManifestVerificationError, "exceeds the metadata size limit"
                    ),
                ):
                    verify_base_manifests._fetch_json(
                        response.url,
                        {},
                        expected_media_types={"application/json"},
                    )
                self.assertLessEqual(response.bytes_delivered, limit + 1)
                self.assertTrue(all(0 < size <= limit + 1 for size in response.requested_sizes))

    def test_token_media_type_is_required_before_json_parsing(self):
        token_url = verify_base_manifests.IMAGE_REFERENCES[0]["token_url"]
        accepted = _FakeResponse(
            b'{"token":"synthetic"}',
            headers={"Content-Type": "application/json; charset=utf-8"},
            url=token_url,
        )
        with _use_synthetic_transport(lambda request, timeout: accepted):
            parsed, media, _, _ = verify_base_manifests._fetch_json(
                token_url,
                {},
                expected_media_types={"application/json"},
            )
        self.assertEqual(parsed["token"], "synthetic")
        self.assertEqual(media, "application/json")
        for media_type in ("text/plain", None):
            with self.subTest(media_type=media_type):
                headers = {} if media_type is None else {"Content-Type": media_type}
                rejected = _FakeResponse(b'{"token":"synthetic"}', headers=headers, url=token_url)
                with (
                    _use_synthetic_transport(lambda request, timeout, rejected=rejected: rejected),
                    self.assertRaisesRegex(
                        verify_base_manifests.ManifestVerificationError, "unexpected registry response media type"
                    ),
                ):
                    verify_base_manifests._fetch_json(
                        token_url,
                        {},
                        expected_media_types={"application/json"},
                    )
                self.assertEqual(rejected.read_calls, 0)

    def test_unexpected_manifest_media_type_fails_before_body_read(self):
        url = "https://public.ecr.aws/v2/whitecircle/halo/manifests/tag"
        response = _FakeResponse(b"{}", headers={"Content-Type": "text/html"}, url=url)
        with (
            _use_synthetic_transport(lambda request, timeout: response),
            self.assertRaisesRegex(
                verify_base_manifests.ManifestVerificationError, "unexpected registry response media type"
            ),
        ):
            verify_base_manifests._fetch_json(
                url,
                {},
                expected_media_types=verify_base_manifests.INDEX_TYPES | verify_base_manifests.MANIFEST_TYPES,
            )
        self.assertEqual(response.read_calls, 0)

    def test_child_digest_mismatch_fails_closed(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
        child_type = "application/vnd.oci.image.manifest.v1+json"
        child_value = {"schemaVersion": 2, "mediaType": child_type, "config": {}, "layers": []}
        child_body = json.dumps(child_value, separators=(",", ":")).encode()
        child_digest = "sha256:" + hashlib.sha256(child_body).hexdigest()
        index_type = "application/vnd.oci.image.index.v1+json"
        index_value = {
            "schemaVersion": 2,
            "mediaType": index_type,
            "manifests": [
                {
                    "mediaType": child_type,
                    "digest": child_digest,
                    "size": len(child_body),
                    "platform": {"os": "linux", "architecture": "amd64"},
                },
            ],
        }
        index_response, _ = _json_response(index_value, index_type, url=root + reference["tag"])
        token_response, _ = _json_response({"token": "synthetic"}, "application/json", url=reference["token_url"])
        bad_child = _FakeResponse(
            child_body,
            headers={
                "Content-Type": child_type,
                "Docker-Content-Digest": "sha256:" + "f" * 64,
            },
            url=root + child_digest,
        )
        queued = [token_response, index_response, bad_child]

        def fake_open(request, timeout):
            response = queued.pop(0)
            response.url = request.full_url
            return response

        with (
            _use_synthetic_transport(fake_open),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "does not match manifest bytes"),
        ):
            verify_base_manifests._resolve_one(reference)

    def test_ambiguous_multiple_linux_amd64_descriptors_are_rejected(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
        manifest_type = "application/vnd.oci.image.manifest.v1+json"
        descriptor = {
            "mediaType": manifest_type,
            "digest": "sha256:" + "a" * 64,
            "size": 1,
            "platform": {"os": "linux", "architecture": "amd64"},
        }
        index_type = "application/vnd.oci.image.index.v1+json"
        index_value = {"schemaVersion": 2, "mediaType": index_type, "manifests": [descriptor, dict(descriptor)]}
        token_response, _ = _json_response({"token": "synthetic"}, "application/json", url=reference["token_url"])
        index_response, _ = _json_response(index_value, index_type, url=root + reference["tag"])
        queued = [token_response, index_response]

        def fake_open(request, timeout):
            response = queued.pop(0)
            response.url = request.full_url
            return response

        with (
            _use_synthetic_transport(fake_open),
            self.assertRaisesRegex(
                verify_base_manifests.ManifestVerificationError, "expected exactly one linux/amd64 descriptor, found 2"
            ),
        ):
            verify_base_manifests._resolve_one(reference)
        self.assertEqual(queued, [])

    def test_duplicate_content_length_headers_are_rejected(self):
        class DuplicateHeaders(dict):
            def __init__(self, values):
                super().__init__({"Content-Type": "application/json"})
                self.values = values

            def get_all(self, name):
                if name.lower() == "content-length":
                    return self.values
                return None

        for values in (("2", "2"), ("2", "9999999")):
            with self.subTest(values=values):
                response = _FakeResponse(b"{}", headers=DuplicateHeaders(values))
                with self.assertRaisesRegex(
                    verify_base_manifests.ManifestVerificationError,
                    "multiple Content-Length headers",
                ):
                    verify_base_manifests._read_limited(response)
                self.assertEqual(response.read_calls, 0)

    def test_invalid_content_length_values_are_rejected(self):
        for value in ("-1", "+1", "1.0", "not-a-number"):
            with self.subTest(value=value):
                response = _FakeResponse(b"{}", headers={"Content-Length": value})
                with self.assertRaisesRegex(
                    verify_base_manifests.ManifestVerificationError,
                    "invalid Content-Length",
                ):
                    verify_base_manifests._read_limited(response)
                self.assertEqual(response.read_calls, 0)


if __name__ == "__main__":
    unittest.main()
