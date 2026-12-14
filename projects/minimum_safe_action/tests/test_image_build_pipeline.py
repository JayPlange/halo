from __future__ import annotations

import ast
import base64
import hashlib
import io
import json
import logging
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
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
SERVER_DIGEST = "sha256:" + "a" * 64
EVALUATOR_DIGEST = "sha256:" + "b" * 64
WORKFLOW_RUN_ID = "12345"
WORKFLOW_RUN_ATTEMPT = "1"
MSA_SOURCE_BRANCH = "msa/baseline-a-image-build-integration"
MSA_SOURCE_REF = f"refs/heads/{MSA_SOURCE_BRANCH}"
_GITHUB_EXPRESSION_PREFIX = "$" + "{{"
os.environ.update({
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-v4-input",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
})
_SYNTHETIC_BUNDLE_SOURCE = {
    "candidate_count": 3,
    "eligible_validation_count": 1,
    "generation_seed": 7,
    "ineligible_validation_count": 0,
    "manifest_digest": "a" * 64,
    "source_input_sha256": "b" * 64,
    "source_version_identifier": "synthetic-generator+sha256:" + "c" * 64,
    "split_counts": {"train": 1, "validation": 1, "test": 1, "UNKNOWN": 0},
    "validation_candidate_count": 1,
}


def _synthetic_verification_report():
    images = {}

    def digest_evidence(digest, *, parent=None, header_present=True):
        return {
            "calculation": "sha256-exact-response-bytes",
            "calculated_digest": digest,
            "registry_header": {
                "present": header_present,
                "value": digest if header_present else None,
                "verified": header_present,
            },
            "parent_descriptor": {
                "compared": parent is not None,
                "expected_digest": parent,
                "passed": True if parent is not None else None,
            },
        }

    for name, expected, digest, tag_digest in (
        ("HALO serving", prepare_contexts.VERIFIED_IMAGES["HALO serving"], SERVER_DIGEST, "sha256:" + "c" * 64),
        ("Python evaluator", prepare_contexts.VERIFIED_IMAGES["Python evaluator"], EVALUATOR_DIGEST, "sha256:" + "d" * 64),
    ):
        root = f"https://{expected['registry']}/v2/{expected['repository']}/manifests/"
        images[name] = {
            **expected,
            "resolution_kind": "index",
            "tag_response": {
                "request": root + expected["tag"],
                "status": "HTTP 200",
                "media_type": "application/vnd.oci.image.index.v1+json",
                "digest": tag_digest,
                "digest_evidence": digest_evidence(tag_digest),
            },
            "platform_manifest": {
                "request": root + digest,
                "status": "HTTP 200",
                "media_type": "application/vnd.oci.image.manifest.v1+json",
                "digest": digest,
                "digest_evidence": digest_evidence(digest, parent=digest),
            },
            "direct_digest_lookup": None,
            "platform": "linux/amd64",
            "platform_evidence_source": "index-descriptor",
            "config_blob": None,
            "build_reference": f"{expected['configured_reference']}@{digest}",
            "status": "VERIFIED",
        }
    return {
        "schema_version": prepare_contexts.VERIFICATION_SCHEMA_VERSION,
        "run_id": WORKFLOW_RUN_ID,
        "run_attempt": WORKFLOW_RUN_ATTEMPT,
        "status": "VERIFIED",
        "images": images,
    }


def _direct_manifest_fixture(
    reference,
    *,
    manifest_type="application/vnd.oci.image.manifest.v1+json",
    json_media_type=None,
    schema_version=2,
    config_body=None,
    config_media_type=None,
    config_digest=None,
    config_size=None,
    config_response_media="application/octet-stream",
    config_content_length=True,
    config_status=200,
    manifest_digest_header=True,
    manifest_digest_header_values=None,
    digest_lookup_header=True,
    digest_lookup_header_values=None,
    digest_lookup_status=200,
    digest_lookup_response_media=None,
    digest_lookup_document_media=None,
    digest_lookup_body=None,
):
    registry_root = f"https://{reference['registry']}/v2/{reference['repository']}/"
    tag_url = registry_root + f"manifests/{reference['tag']}"
    if config_body is None:
        config_body = b'{"os":"linux","architecture":"amd64"}'
    default_config_media = (
        "application/vnd.docker.container.image.v1+json"
        if manifest_type == "application/vnd.docker.distribution.manifest.v2+json"
        else "application/vnd.oci.image.config.v1+json"
    )
    config_media_type = config_media_type or default_config_media
    actual_config_digest = "sha256:" + hashlib.sha256(config_body).hexdigest()
    descriptor_digest = config_digest or actual_config_digest
    descriptor_size = len(config_body) if config_size is None else config_size
    value = {
        "schemaVersion": schema_version,
        "mediaType": json_media_type or manifest_type,
        "config": {
            "mediaType": config_media_type,
            "digest": descriptor_digest,
            "size": descriptor_size,
        },
        "layers": [],
    }
    manifest_response, manifest_bytes = _json_response(
        value,
        manifest_type,
        url=tag_url,
        digest_header=manifest_digest_header,
    )
    if manifest_digest_header_values is not None:
        manifest_response.headers = _HeaderValues(
            {"Content-Type": manifest_type, "Docker-Content-Digest": manifest_digest_header_values}
        )
    tag_digest = "sha256:" + hashlib.sha256(manifest_bytes).hexdigest()
    lookup_value = dict(value)
    if digest_lookup_document_media is not None:
        lookup_value["mediaType"] = digest_lookup_document_media
    if digest_lookup_body is None:
        digest_lookup_response, digest_lookup_bytes = _json_response(
            lookup_value,
            digest_lookup_response_media or manifest_type,
            url=registry_root + f"manifests/{tag_digest}",
            status=digest_lookup_status,
            digest_header=digest_lookup_header,
        )
    else:
        lookup_headers = {"Content-Type": digest_lookup_response_media or manifest_type}
        if digest_lookup_header:
            lookup_headers["Docker-Content-Digest"] = "sha256:" + hashlib.sha256(digest_lookup_body).hexdigest()
        digest_lookup_bytes = digest_lookup_body
        digest_lookup_response = _FakeResponse(
            digest_lookup_bytes,
            headers=lookup_headers,
            status=digest_lookup_status,
            url=registry_root + f"manifests/{tag_digest}",
        )
    if digest_lookup_header_values is not None:
        digest_lookup_response.headers = _HeaderValues(
            {
                "Content-Type": digest_lookup_response_media or manifest_type,
                "Docker-Content-Digest": digest_lookup_header_values,
            }
        )
    token_response, _ = _json_response(
        {"token": "synthetic-token"},
        "application/json",
        url=reference["token_url"],
    )
    headers = {"Content-Type": config_response_media}
    if config_content_length:
        headers["Content-Length"] = str(len(config_body))
    config_response = _FakeResponse(
        config_body,
        headers=headers,
        status=config_status,
        url=registry_root + f"blobs/{descriptor_digest}",
    )
    responses = [token_response, manifest_response, digest_lookup_response, config_response]
    requests = []

    def fake_open(request, timeout):
        requests.append(request)
        response = responses.pop(0)
        response.url = request.full_url
        return response

    return {
        "open": fake_open,
        "requests": requests,
        "responses": responses,
        "tag_digest": tag_digest,
        "tag_bytes": manifest_bytes,
        "digest_lookup_bytes": digest_lookup_bytes,
        "tag_response": manifest_response,
        "digest_lookup_response": digest_lookup_response,
        "digest_url": registry_root + f"manifests/{tag_digest}",
        "config_digest": descriptor_digest,
        "config_body": config_body,
        "tag_url": tag_url,
        "blob_url": registry_root + f"blobs/{descriptor_digest}",
    }


def _yaml_job_block(workflow, job_name):
    lines = workflow.splitlines()
    marker = f"  {job_name}:"
    start = lines.index(marker)
    end = next(
        (
            index
            for index in range(start + 1, len(lines))
            if lines[index].startswith("  ")
            and not lines[index].startswith("    ")
            and lines[index].rstrip().endswith(":")
        ),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _yaml_step_block(job_block, step_name):
    lines = job_block.splitlines()
    marker = f"      - name: {step_name}"
    start = lines.index(marker)
    end = next(
        (index for index in range(start + 1, len(lines)) if lines[index].startswith("      - name:")),
        len(lines),
    )
    return "\n".join(lines[start:end])


def _if_expression(block):
    line = next(line.strip() for line in block.splitlines() if line.strip().startswith("if:"))
    return line[len("if:") :].strip()


def _evaluate_github_condition(expression, *, event_name, ref, inputs, publish_enabled):
    expression = expression.removeprefix(_GITHUB_EXPRESSION_PREFIX).removesuffix("}}").strip()
    for source, target in (
        ("github.event_name", "event_name"),
        ("github.ref", "ref"),
        ("inputs.verify_base_images", "input_verify"),
        ("inputs.build_images", "input_build"),
        ("inputs.publish_images", "input_publish"),
        ("inputs.recover_existing_images", "input_recover"),
        ("vars.MSA_IMAGE_PUBLISH_ENABLED", "publish_enabled"),
    ):
        expression = expression.replace(source, target)
    expression = expression.replace("&&", " and ").replace("||", " or ")
    expression = expression.replace("!", " not ")
    tree = ast.parse(expression, mode="eval")
    values = {
        "event_name": event_name,
        "ref": ref,
        "input_verify": inputs.get("verify_base_images", False),
        "input_build": inputs.get("build_images", False),
        "input_publish": inputs.get("publish_images", False),
        "input_recover": inputs.get("recover_existing_images", False),
        "publish_enabled": "true" if publish_enabled else "false",
    }

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BoolOp):
            parts = [evaluate(value) for value in node.values]
            return all(parts) if isinstance(node.op, ast.And) else any(parts)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not evaluate(node.operand)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq):
            return evaluate(node.left) == evaluate(node.comparators[0])
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "always":
            return True
        raise AssertionError(f"unsupported workflow expression node: {ast.dump(node)}")

    return bool(evaluate(tree))


def _workflow_job_condition(workflow, job_name):
    return _if_expression(_yaml_job_block(workflow, job_name))


def _workflow_step_condition(workflow, job_name, step_name):
    job = _yaml_job_block(workflow, job_name)
    return _if_expression(_yaml_step_block(job, step_name))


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
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False

    def close(self):
        self.closed = True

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


class _HeaderValues(dict):
    def __init__(self, headers):
        super().__init__({"Content-Type": headers["Content-Type"]})
        self.digest_values = headers.get("Docker-Content-Digest", [])

    def get_all(self, name):
        if name.lower() == "docker-content-digest":
            return list(self.digest_values)
        return None


def _use_synthetic_transport(fake_open):
    """Patch only the verifier's private response seam; production callers cannot inject an opener."""
    return patch.object(
        verify_base_manifests,
        "_open_response",
        side_effect=lambda request, *, timeout: fake_open(request, timeout),
    )


def _config_redirect_fixture(
    reference,
    location,
    *,
    config_body=None,
    config_digest=None,
    config_size=None,
    target_body=None,
    target_status=200,
    target_media_type="application/octet-stream",
    target_location=None,
    target_content_length=True,
):
    fixture = _direct_manifest_fixture(
        reference,
        config_body=config_body,
        config_digest=config_digest,
        config_size=config_size,
    )
    descriptor_body = fixture["config_body"]
    target_body = descriptor_body if target_body is None else target_body
    requests = []
    initial_error_body = io.BytesIO(b"initial redirect body is private")
    target_error_body = io.BytesIO(b"second response body is private")
    target_response = None
    calls = 0

    def fake_open(request, timeout):
        nonlocal calls, target_response
        calls += 1
        requests.append(request)
        if calls <= 3:
            return fixture["open"](request, timeout)
        if calls == 4:
            raise HTTPError(
                request.full_url,
                307,
                "Temporary Redirect",
                {"Location": location},
                initial_error_body,
            )
        if calls == 5:
            if target_status != 200:
                raise HTTPError(
                    request.full_url,
                    target_status,
                    "Synthetic target failure",
                    {"Location": target_location} if target_location else {},
                    target_error_body,
                )
            headers = {"Content-Type": target_media_type}
            if target_content_length:
                headers["Content-Length"] = str(len(target_body))
            target_response = _FakeResponse(
                target_body,
                headers=headers,
                status=target_status,
                url=request.full_url,
            )
            return target_response
        raise AssertionError("config redirect transport attempted an unexpected additional request")

    return {
        "open": fake_open,
        "requests": requests,
        "fixture": fixture,
        "descriptor_body": descriptor_body,
        "target_response": lambda: target_response,
        "initial_error_body": initial_error_body,
        "target_error_body": target_error_body,
    }


def _run_verifier_main(reference, fake_open, root):
    report_path = root / "report.md"
    summary_path = root / "GITHUB_STEP_SUMMARY"
    verification_path = root / "verification.json"
    diagnostic_path = root / "verification-diagnostics.json"
    github_output = root / "GITHUB_OUTPUT"
    stdout = io.StringIO()
    stderr = io.StringIO()
    logs = io.StringIO()
    log_handler = logging.StreamHandler(logs)
    log_handler.setLevel(logging.DEBUG)
    root_logger = logging.getLogger()
    previous_root_level = root_logger.level
    root_logger.addHandler(log_handler)
    root_logger.setLevel(logging.DEBUG)
    argv = [
        "verify_base_manifests.py",
        "--report", str(report_path),
        "--verification-output", str(verification_path),
        "--diagnostic-output", str(diagnostic_path),
        "--github-output", str(github_output),
        "--run-id", WORKFLOW_RUN_ID,
        "--run-attempt", WORKFLOW_RUN_ATTEMPT,
    ]
    try:
        with (
            patch.object(verify_base_manifests, "IMAGE_REFERENCES", (reference,)),
            _use_synthetic_transport(fake_open),
            patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_path)}),
            patch.object(sys, "argv", argv),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = verify_base_manifests.main()
    finally:
        root_logger.setLevel(previous_root_level)
        root_logger.removeHandler(log_handler)
        log_handler.close()
    return {
        "exit_code": exit_code,
        "report": report_path.read_text(encoding="utf-8"),
        "summary": summary_path.read_text(encoding="utf-8"),
        "stdout": stdout.getvalue(),
        "stderr": stderr.getvalue(),
        "logs": logs.getvalue(),
        "root_level_restored": root_logger.level == previous_root_level,
        "verification_path": verification_path,
        "diagnostic_path": diagnostic_path,
        "github_output": github_output,
    }


class ImageBuildPipelineTests(unittest.TestCase):
    def test_verified_manifest_evidence_resolves_exact_build_base_references(self):
        report = _synthetic_verification_report()
        self.assertEqual(
            prepare_contexts.verified_base_images(
                report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            ),
            {
                "serving": f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@{SERVER_DIGEST}",
                "evaluator": f"python:3.12-slim@{EVALUATOR_DIGEST}",
            },
        )

    def test_build_contexts_rejects_unverified_or_substituted_base_evidence(self):
        good = _synthetic_verification_report()
        cases = []

        mismatched_digest = json.loads(json.dumps(good))
        mismatched_digest["images"]["HALO serving"]["build_reference"] += "0"
        cases.append(("mismatched digest", mismatched_digest, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        wrong_repository = json.loads(json.dumps(good))
        wrong_repository["images"]["HALO serving"]["repository"] = "attacker/halo"
        cases.append(("wrong repository", wrong_repository, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        wrong_tag = json.loads(json.dumps(good))
        wrong_tag["images"]["HALO serving"]["tag"] = "vllm-0.32.0-1.3.1"
        cases.append(("wrong tag", wrong_tag, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        wrong_platform = json.loads(json.dumps(good))
        wrong_platform["images"]["Python evaluator"]["platform"] = "linux/arm64"
        cases.append(("wrong platform", wrong_platform, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        stale_run = json.loads(json.dumps(good))
        stale_run["run_id"] = "12344"
        cases.append(("stale run", stale_run, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        stale_attempt = json.loads(json.dumps(good))
        stale_attempt["run_attempt"] = "2"
        cases.append(("stale attempt", stale_attempt, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        incomplete_digest_evidence = json.loads(json.dumps(good))
        del incomplete_digest_evidence["images"]["HALO serving"]["tag_response"]["digest_evidence"]
        cases.append(("incomplete digest evidence", incomplete_digest_evidence, WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT))

        missing = None
        with tempfile.TemporaryDirectory() as temporary:
            for label, report, run_id, attempt in cases:
                with self.subTest(case=label), self.assertRaises(ValueError):
                    prepare_contexts.build_contexts(
                        REPO,
                        Path(temporary) / label.replace(" ", "_"),
                        verification_report=report,
                        expected_run_id=run_id,
                        expected_run_attempt=attempt,
                    )
            with self.assertRaises(ValueError):
                prepare_contexts.build_contexts(
                    REPO,
                    Path(temporary) / "missing",
                    verification_report=missing,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                )

            tag_only = json.loads(json.dumps(good))
            tag_only["images"]["HALO serving"]["build_reference"] = tag_only["images"][
                "HALO serving"
            ]["configured_reference"]
            with self.assertRaisesRegex(ValueError, "build reference"):
                prepare_contexts.verified_base_images(
                    tag_only,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                )

    def test_context_builder_outputs_feed_exact_workflow_docker_build_arguments(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = _synthetic_verification_report()
            contexts = prepare_contexts.build_contexts(
                REPO,
                root / "contexts",
                verification_report=report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            output_path = root / "GITHUB_OUTPUT"
            emitted = prepare_contexts.emit_verified_base_image_outputs(
                contexts,
                report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                github_output=output_path,
            )

            output_lines = dict(line.split("=", 1) for line in output_path.read_text().splitlines())
            self.assertEqual(output_lines, emitted)
            self.assertEqual(
                emitted,
                {
                    "serving_base_image": f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@{SERVER_DIGEST}",
                    "evaluator_base_image": f"python:3.12-slim@{EVALUATOR_DIGEST}",
                },
            )

            build_job = _yaml_job_block(workflow, "build")
            server_step = _yaml_step_block(build_job, "Build serving image")
            evaluator_step = _yaml_step_block(build_job, "Build evaluator image")
            for step, env_name, output_name in (
                (server_step, "MSA_VERIFIED_SERVER_BASE_IMAGE", "serving_base_image"),
                (
                    evaluator_step,
                    "MSA_VERIFIED_EVALUATOR_BASE_IMAGE",
                    "evaluator_base_image",
                ),
            ):
                self.assertIn(f"{env_name}: ${{{{ steps.contexts.outputs.{output_name} }}}}", step)
                self.assertIn(f'--build-arg "MSA_BASE_IMAGE=${env_name}"', step)
                self.assertIn(f'test -n "${env_name}"', step)
            self.assertNotIn("$SERVER_BASE_IMAGE", server_step)
            self.assertNotIn("$EVALUATOR_BASE_IMAGE", evaluator_step)

    def test_context_output_rejects_missing_or_substituted_reference(self):
        report = _synthetic_verification_report()
        for missing_image in ("HALO serving", "Python evaluator"):
            incomplete_report = json.loads(json.dumps(report))
            del incomplete_report["images"][missing_image]
            with self.subTest(missing_image=missing_image):
                with self.assertRaisesRegex(ValueError, "exactly the two approved images"):
                    prepare_contexts.verified_base_images(
                        incomplete_report,
                        expected_run_id=WORKFLOW_RUN_ID,
                        expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    )

        for missing_role in ("serving", "evaluator"):
            with self.subTest(missing_role=missing_role), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                contexts = prepare_contexts.build_contexts(
                    REPO,
                    root / "contexts",
                    verification_report=report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                )
                contexts.pop(missing_role)
                with self.assertRaisesRegex(ValueError, "both serving and evaluator"):
                    prepare_contexts.emit_verified_base_image_outputs(
                        contexts,
                        report,
                        expected_run_id=WORKFLOW_RUN_ID,
                        expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                        github_output=root / "GITHUB_OUTPUT",
                    )

        for role, replacement in (
            ("serving", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"),
            ("evaluator", "python:3.12-slim@sha256:" + "f" * 64),
        ):
            with self.subTest(role=role), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                contexts = prepare_contexts.build_contexts(
                    REPO,
                    root / "contexts",
                    verification_report=report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                )
                manifest_path = contexts[role] / "context-manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest["base_image"] = replacement
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "context manifest base image"):
                    prepare_contexts.emit_verified_base_image_outputs(
                        contexts,
                        report,
                        expected_run_id=WORKFLOW_RUN_ID,
                        expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                        github_output=root / "GITHUB_OUTPUT",
                    )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contexts = prepare_contexts.build_contexts(
                REPO,
                root / "contexts",
                verification_report=report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            (contexts["serving"] / "baseline_a_server.py").write_text("# substituted\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "context contents differ"):
                prepare_contexts.emit_verified_base_image_outputs(
                    contexts,
                    report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    github_output=root / "GITHUB_OUTPUT",
                )

    def test_environment_values_cannot_override_verified_build_outputs(self):
        report = _synthetic_verification_report()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contexts = prepare_contexts.build_contexts(
                REPO,
                root / "contexts",
                verification_report=report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            output_path = root / "GITHUB_OUTPUT"
            with patch.dict(
                os.environ,
                {
                    "MSA_VERIFIED_SERVER_BASE_IMAGE": "attacker/server:latest",
                    "MSA_VERIFIED_EVALUATOR_BASE_IMAGE": "attacker/evaluator:latest",
                },
            ):
                outputs = prepare_contexts.emit_verified_base_image_outputs(
                    contexts,
                    report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    github_output=output_path,
                )
            self.assertEqual(
                outputs["serving_base_image"],
                f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@{SERVER_DIGEST}",
            )
            self.assertEqual(outputs["evaluator_base_image"], f"python:3.12-slim@{EVALUATOR_DIGEST}")

    def test_openai_dependency_closure_is_lock_pinned_and_hashed(self):
        rendered = prepare_contexts.render_requirements(REPO / "uv.lock")
        closure = prepare_contexts.openai_lock_closure(REPO / "uv.lock")
        self.assertTrue(any(p["name"] == "openai" and p["version"] == "1.109.1" for p in closure))
        self.assertIn("openai==1.109.1 " + chr(92), rendered)
        self.assertIn("--hash=sha256:", rendered)
        self.assertIn("pydantic-core==", rendered)
        self.assertEqual(len({p["name"] for p in closure}), len(closure))
        self.assertTrue(hashlib.sha256(rendered.encode()).hexdigest())

    def test_direct_bucket_evaluator_lock_includes_pinned_hub_api(self):
        rendered = prepare_contexts.render_requirements(
            REPO / "uv.lock", roots=("openai", "huggingface-hub")
        )
        closure = prepare_contexts.openai_lock_closure(
            REPO / "uv.lock", roots=("openai", "huggingface-hub")
        )
        packages = {p["name"]: p["version"] for p in closure}
        self.assertEqual(packages["openai"], "1.109.1")
        self.assertEqual(packages["huggingface-hub"], "1.33.0")
        self.assertIn("huggingface-hub==1.33.0 " + chr(92), rendered)
        self.assertIn("--hash=sha256:", rendered)

    def test_temporary_contexts_are_allow_listed_and_data_free(self):
        with tempfile.TemporaryDirectory() as temporary:
            contexts = prepare_contexts.build_contexts(
                REPO,
                Path(temporary) / "contexts",
                verification_report=_synthetic_verification_report(),
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            serving, evaluator = contexts["serving"], contexts["evaluator"]
            serving_files = {p.relative_to(serving).as_posix() for p in serving.rglob("*") if p.is_file()}
            evaluator_files = {p.relative_to(evaluator).as_posix() for p in evaluator.rglob("*") if p.is_file()}
            self.assertEqual(
                serving_files,
                {"Containerfile", ".dockerignore", "msa_exec.py", "baseline_a_server.py", "bucket_io.py", "context-manifest.json"},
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
            self.assertEqual(manifest["base_image"], f"python:3.12-slim@{EVALUATOR_DIGEST}")
            self.assertEqual(set(manifest["files_sha256"]), evaluator_files - {"context-manifest.json"})
            serving_manifest = json.loads((serving / "context-manifest.json").read_text(encoding="utf-8"))
            self.assertIn("bucket_io.py", serving_manifest["files_sha256"])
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

    def test_missing_verification_evidence_and_existing_output_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "verification report"):
                prepare_contexts.build_contexts(
                    REPO,
                    Path(temporary) / "bad",
                    verification_report={"status": "FAILED"},
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                )
            existing = Path(temporary) / "existing"
            existing.mkdir()
            with self.assertRaises(FileExistsError):
                prepare_contexts.build_contexts(
                    REPO,
                    existing,
                    verification_report=_synthetic_verification_report(),
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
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

    def test_serving_image_includes_bucket_io_dependency(self):
        containerfile = (BUILD / "serving" / "Containerfile").read_text(encoding="utf-8")
        dockerignore = (BUILD / "serving" / ".dockerignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("COPY bucket_io.py /opt/msa/bucket_io.py", containerfile)
        self.assertIn("!bucket_io.py", dockerignore)
        with tempfile.TemporaryDirectory() as temporary:
            contexts = prepare_contexts.build_contexts(
                REPO,
                Path(temporary) / "contexts",
                verification_report=_synthetic_verification_report(),
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            serving = contexts["serving"]
            self.assertTrue((serving / "bucket_io.py").is_file())
            serving_manifest = json.loads(
                (serving / "context-manifest.json").read_text(encoding="utf-8")
            )
            self.assertIn("bucket_io.py", serving_manifest["files_sha256"])

    def test_containerfiles_match_existing_job_commands(self):
        serving = (BUILD / "serving" / "Containerfile").read_text(encoding="utf-8")
        evaluator = (BUILD / "evaluator" / "Containerfile").read_text(encoding="utf-8")
        spec = validation_bundle._build_job_spec(
            model_input_sha256="a" * 64,
            evaluator_sha256="b" * 64,
            code_hashes={"minimum_safe_action/baseline_a_job.py": "c" * 64},
            harness_fingerprint="d" * 64,
            tokenizer_hashes={},
            server_hash="e" * 64,
            controller_hash="f" * 64,
            source_metadata=_SYNTHETIC_BUNDLE_SOURCE,
            validation_categories=["synthetic-category"],
            categories_without_validation=[],
        )
        self.assertIn('ENTRYPOINT ["python3", "/usr/local/bin/msa_exec.py"]', serving)
        self.assertIn('CMD ["python3", "/opt/msa/baseline_a_server.py"]', serving)
        self.assertIn("FROM " + "$" + "{MSA_BASE_IMAGE}", serving)
        self.assertIn("sys.version_info[:2] == (3, 12)", evaluator)
        self.assertIn("openai.__version__ == '1.109.1'", evaluator)
        self.assertIn('ENTRYPOINT ["python", "/usr/local/bin/msa_exec.py"]', evaluator)
        command = " ".join(spec["hf_cli_commands"]["evaluator"])
        self.assertIn("bash -lc", command)
        self.assertIn("exec python /opt/msa/run_baseline_a.py", command)
        self.assertEqual(spec["hf_cli_commands"]["server"][-3:], ["--", "python3", "/opt/msa/baseline_a_server.py"])

    def test_workflow_is_manual_gated_and_secret_is_auth_only(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertIn("workflow_dispatch:", workflow)
        self.assertEqual(workflow.count("default: false"), 4)
        self.assertIn("MSA_IMAGE_PUBLISH_ENABLED", workflow)
        self.assertIn("msa-baseline-a-publish", workflow)
        self.assertIn("vars.MSA_SERVER_IMAGE_REPOSITORY", workflow)
        self.assertIn("vars.MSA_EVALUATOR_IMAGE_REPOSITORY", workflow)
        self.assertIn("vars.MSA_REGISTRY_USERNAME", workflow)
        self.assertIn("vars.MSA_INPUT_BUCKET_URI", workflow)
        self.assertIn("vars.MSA_OUTPUT_BUCKET_URI", workflow)
        self.assertGreaterEqual(workflow.count("MSA_INPUT_BUCKET_URI\" =~ ^hf://buckets/"), 2)
        self.assertGreaterEqual(workflow.count("MSA_OUTPUT_BUCKET_URI\" =~ ^hf://buckets/"), 2)
        self.assertIn("HF_TOKEN", workflow)
        self.assertIn("--password-stdin", workflow)
        self.assertNotIn("build-arg HF_TOKEN", workflow)
        self.assertNotIn("pull_request:", workflow)
        self.assertIn("  push:\n    branches:\n      - msa/baseline-a-image-build-integration", workflow)
        self.assertIn("linux/amd64", workflow)
        self.assertIn("image-digests.txt", workflow)
        self.assertIn("image-build-evidence.json", workflow)
        self.assertIn("msa-baseline-a-image-evidence-${{ github.run_id }}-${{ github.run_attempt }}", workflow)
        self.assertIn("find_spec('vllm')", workflow)
        self.assertIn("openai.__version__", workflow)
        self.assertIn("run_baseline_a.py --help", workflow)
        self.assertIn(".Config.Entrypoint", workflow)
        self.assertIn(".Config.Cmd", workflow)
        self.assertNotIn("records.jsonl", workflow)
        self.assertNotIn("safetensors", workflow)

    def test_published_image_evidence_values_are_exported_to_later_step(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        build_job = _yaml_job_block(workflow, "build")
        publish = _yaml_step_block(build_job, "Publish unique tags and capture immutable digests")
        evidence = _yaml_step_block(build_job, "Generate image runtime and registry evidence")
        for name in ("SERVER_DIGEST", "EVALUATOR_DIGEST", "SERVER_PUBLISH_TAG", "EVALUATOR_PUBLISH_TAG"):
            self.assertIn(f'echo "{name}=${name}"', publish)
        self.assertIn('} >> "$GITHUB_ENV"', publish)
        self.assertIn("python3 -m projects.minimum_safe_action.image_build.image_evidence", evidence)
        self.assertLess(
            build_job.index("Publish unique tags and capture immutable digests"),
            build_job.index("Generate image runtime and registry evidence"),
        )

    def test_private_destinations_are_masked_and_not_retained_in_public_outputs(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        verify_job = _yaml_job_block(workflow, "verify-base-manifests")
        build_job = _yaml_job_block(workflow, "build")
        verify_validation = _yaml_step_block(
            verify_job, "Validate configured publication destinations before remote verification"
        )
        build_validation = _yaml_step_block(build_job, "Validate private registry configuration")
        self.assertIn("::add-mask::%s\\n", verify_validation)
        self.assertIn("::add-mask::%s\\n", build_validation)

        serving_build = _yaml_step_block(build_job, "Build serving image")
        evaluator_build = _yaml_step_block(build_job, "Build evaluator image")
        self.assertIn('TAG="msa-baseline-a-serving:build-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"', serving_build)
        self.assertIn('TAG="msa-baseline-a-evaluator:build-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"', evaluator_build)
        self.assertNotIn("MSA_SERVER_IMAGE_REPOSITORY:build-", serving_build)
        self.assertNotIn("MSA_EVALUATOR_IMAGE_REPOSITORY:build-", evaluator_build)

        publish = _yaml_step_block(build_job, "Publish unique tags and capture immutable digests")
        self.assertIn('docker push "$SERVER_PUBLISH_TAG" >"$RUNNER_TEMP/server-push.log" 2>&1', publish)
        self.assertIn('docker push "$EVALUATOR_PUBLISH_TAG" >"$RUNNER_TEMP/evaluator-push.log" 2>&1', publish)
        self.assertNotIn("tee", publish)
        self.assertNotIn("SERVER_REPO@", publish)
        self.assertNotIn("EVALUATOR_REPO@", publish)
        self.assertIn('SERVING_DIGEST=$SERVER_DIGEST', publish)
        self.assertIn('EVALUATOR_DIGEST=$EVALUATOR_DIGEST', publish)
        self.assertNotIn('SERVER_IMAGE=', publish)
        self.assertNotIn('EVALUATOR_IMAGE=', publish)
        self.assertNotIn('$MSA_SERVER_IMAGE_REPOSITORY@', publish)
        self.assertNotIn('$MSA_EVALUATOR_IMAGE_REPOSITORY@', publish)

    def test_push_trigger_matches_only_the_integration_branch(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        trigger = workflow.split("permissions:", 1)[0]
        self.assertIn("workflow_dispatch:", trigger)
        push_block = trigger.split("  push:\n", 1)[1].split("  workflow_dispatch:", 1)[0]
        branches = [
            line.strip()[2:]
            for line in push_block.splitlines()
            if line.strip().startswith("- ")
        ]
        self.assertEqual(branches, ["msa/baseline-a-image-build-integration"])

    def test_push_without_dispatch_inputs_selects_verification_only(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        ref = "refs/heads/msa/baseline-a-image-build-integration"
        self.assertTrue(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "verify-base-manifests"),
                event_name="push",
                ref=ref,
                inputs={},
                publish_enabled=False,
            )
        )
        self.assertFalse(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "build"),
                event_name="push",
                ref=ref,
                inputs={},
                publish_enabled=False,
            )
        )

    def test_push_cannot_build_or_publish_even_with_synthetic_true_inputs(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        inputs = {"verify_base_images": True, "build_images": True, "publish_images": True}
        ref = "refs/heads/msa/baseline-a-image-build-integration"
        self.assertFalse(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "build"),
                event_name="push",
                ref=ref,
                inputs=inputs,
                publish_enabled=True,
            )
        )
        self.assertFalse(
            _evaluate_github_condition(
                _workflow_step_condition(workflow, "build", "Publish unique tags and capture immutable digests"),
                event_name="push",
                ref=ref,
                inputs=inputs,
                publish_enabled=True,
            )
        )

    def test_unexpected_push_ref_fails_closed(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        guard = _yaml_step_block(
            _yaml_job_block(workflow, "verify-base-manifests"),
            "Enforce verification-only inputs",
        )
        self.assertFalse(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "verify-base-manifests"),
                event_name="push",
                ref="refs/heads/another-branch",
                inputs={},
                publish_enabled=False,
            )
        )
        self.assertIn("EXPECTED_PUSH_REF: refs/heads/msa/baseline-a-image-build-integration", guard)
        self.assertIn('if [[ "$GITHUB_REF" != "$EXPECTED_PUSH_REF" ]]; then', guard)
        self.assertIn("exit 1", guard)

    def test_manual_verification_remains_selectable(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertTrue(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "verify-base-manifests"),
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"verify_base_images": True, "build_images": False, "publish_images": False},
                publish_enabled=False,
            )
        )

    def test_manual_build_requires_dispatch_and_explicit_build_input(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        condition = _workflow_job_condition(workflow, "build")
        self.assertFalse(
            _evaluate_github_condition(
                condition,
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"verify_base_images": False, "build_images": False, "publish_images": False},
                publish_enabled=True,
            )
        )
        self.assertTrue(
            _evaluate_github_condition(
                condition,
                event_name="workflow_dispatch",
                ref=MSA_SOURCE_REF,
                inputs={"verify_base_images": False, "build_images": True, "publish_images": False},
                publish_enabled=False,
            )
        )
        self.assertFalse(
            _evaluate_github_condition(
                condition,
                event_name="push",
                ref=MSA_SOURCE_REF,
                inputs={"build_images": True},
                publish_enabled=True,
            )
        )

    def test_build_and_publish_are_pinned_to_the_intended_source_ref(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        build_condition = _workflow_job_condition(workflow, "build")
        authorized = {"verify_base_images": False, "build_images": True, "publish_images": True}
        self.assertTrue(
            _evaluate_github_condition(
                build_condition, event_name="workflow_dispatch", ref=MSA_SOURCE_REF,
                inputs=authorized, publish_enabled=True,
            )
        )
        for event_name, ref in (
            ("workflow_dispatch", "refs/heads/other-branch"),
            ("workflow_dispatch", "refs/tags/msa-test"),
            ("push", MSA_SOURCE_REF),
        ):
            with self.subTest(event_name=event_name, ref=ref):
                self.assertFalse(
                    _evaluate_github_condition(
                        build_condition, event_name=event_name, ref=ref,
                        inputs=authorized, publish_enabled=True,
                    )
                )
        for step_name in (
            "Authenticate to private Hugging Face registry",
            "Publish unique tags and capture immutable digests",
            "Retain digest-only workflow artifact",
            "Generate image runtime and registry evidence",
            "Upload private evidence and create sanitized run link",
            "Retain sanitized private-evidence locator",
        ):
            publish_condition = _workflow_step_condition(workflow, "build", step_name)
            self.assertTrue(
                _evaluate_github_condition(
                    publish_condition, event_name="workflow_dispatch", ref=MSA_SOURCE_REF,
                    inputs=authorized, publish_enabled=True,
                )
            )
            for event_name, ref in (
                ("workflow_dispatch", "refs/heads/other-branch"),
                ("push", MSA_SOURCE_REF),
            ):
                self.assertFalse(
                    _evaluate_github_condition(
                        publish_condition, event_name=event_name, ref=ref,
                        inputs=authorized, publish_enabled=True,
                    )
                )

    def test_checkout_uses_exact_event_commit_and_configuration_fails_closed(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertEqual(workflow.count("ref: ${{ github.sha }}"), 3)
        self.assertNotIn("ref: ${{ github.ref }}", workflow)

        build_job = _yaml_job_block(workflow, "build")
        config_step = _yaml_step_block(build_job, "Validate private registry configuration")
        run_script = config_step.split("run: |", 1)[1]
        self.assertIn("set -euo pipefail", run_script)
        for variable in (
            "MSA_SERVER_IMAGE_REPOSITORY", "MSA_EVALUATOR_IMAGE_REPOSITORY",
            "MSA_REGISTRY_USERNAME", "MSA_INPUT_BUCKET_URI", "MSA_OUTPUT_BUCKET_URI",
        ):
            self.assertIn(f'[[ "${variable}" =~ ', run_script)
        self.assertLess(build_job.index("Validate private registry configuration"), build_job.index("Check out source"))
        self.assertLess(build_job.index("Check out source"), build_job.index("Authenticate to private Hugging Face registry"))

        gates = _yaml_step_block(build_job, "Check workflow gates")
        self.assertIn('if [[ "$BUILD_IMAGES" != "true" ]]; then', gates)
        self.assertIn('if [[ "$PUBLISH_IMAGES" == "true" && "$PUBLISH_ENABLED" != "true" ]]; then', gates)

    def test_manual_publish_without_build_authorization_is_denied(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        condition = _workflow_step_condition(
            workflow, "build", "Authenticate to private Hugging Face registry"
        )
        self.assertFalse(
            _evaluate_github_condition(
                condition,
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"build_images": False, "publish_images": True},
                publish_enabled=True,
            )
        )
        gate = _yaml_step_block(_yaml_job_block(workflow, "build"), "Check workflow gates")
        self.assertIn('"$PUBLISH_IMAGES" == "true" && "$BUILD_IMAGES" != "true"', gate)

    def test_manual_publish_requires_all_three_authorizations(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        inputs = {"build_images": True, "publish_images": True}
        for step_name in (
            "Authenticate to private Hugging Face registry",
            "Publish unique tags and capture immutable digests",
            "Retain digest-only workflow artifact",
        ):
            condition = _workflow_step_condition(workflow, "build", step_name)
            self.assertTrue(
                _evaluate_github_condition(
                    condition,
                    event_name="workflow_dispatch",
                    ref="refs/heads/msa/baseline-a-image-build-integration",
                    inputs=inputs,
                    publish_enabled=True,
                )
            )
            for event_name, candidate_inputs, enabled in (
                ("workflow_dispatch", {"build_images": False, "publish_images": True}, True),
                ("workflow_dispatch", {"build_images": True, "publish_images": False}, True),
                ("workflow_dispatch", inputs, False),
                ("push", inputs, True),
            ):
                self.assertFalse(
                    _evaluate_github_condition(
                        condition,
                        event_name=event_name,
                        ref="refs/heads/msa/baseline-a-image-build-integration",
                        inputs=candidate_inputs,
                        publish_enabled=enabled,
                    )
                )

    def test_verification_job_has_no_secret_or_protected_environment_dependency(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        verify_job = _yaml_job_block(workflow, "verify-base-manifests")
        self.assertNotIn("secrets.", verify_job)
        self.assertNotIn("HF_TOKEN", verify_job)
        self.assertNotIn("\n    environment:", verify_job)
        self.assertIn("permissions:\n  contents: read", workflow)

    def test_hf_token_remains_confined_to_gated_publish_authentication(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertEqual(workflow.count(_GITHUB_EXPRESSION_PREFIX + " secrets.HF_TOKEN }}"), 4)
        auth_step = _yaml_step_block(
            _yaml_job_block(workflow, "build"),
            "Authenticate to private Hugging Face registry",
        )
        self.assertIn(_GITHUB_EXPRESSION_PREFIX + " secrets.HF_TOKEN }}", auth_step)
        evidence_upload_step = _yaml_step_block(
            _yaml_job_block(workflow, "build"),
            "Upload private evidence and create sanitized run link",
        )
        self.assertIn(_GITHUB_EXPRESSION_PREFIX + " secrets.HF_TOKEN }}", evidence_upload_step)
        self.assertIn("MSA_OUTPUT_BUCKET_URI", evidence_upload_step)
        self.assertIn('--evidence "$RUNNER_TEMP/image-build-evidence.json"', evidence_upload_step)
        link_artifact = _yaml_step_block(
            _yaml_job_block(workflow, "build"),
            "Retain sanitized private-evidence locator",
        )
        self.assertIn("path: ${{ runner.temp }}/image-evidence-link.json", link_artifact)
        self.assertNotIn("path: ${{ runner.temp }}/image-build-evidence.json", link_artifact)
        self.assertTrue(
            _evaluate_github_condition(
                _if_expression(auth_step),
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"build_images": True, "publish_images": True},
                publish_enabled=True,
            )
        )
        for step_name in (
            "Publish unique tags and capture immutable digests",
            "Retain digest-only workflow artifact",
            "Upload private evidence and create sanitized run link",
        ):
            condition = _workflow_step_condition(workflow, "build", step_name)
            self.assertTrue(
                _evaluate_github_condition(
                    condition,
                    event_name="workflow_dispatch",
                    ref="refs/heads/msa/baseline-a-image-build-integration",
                    inputs={"build_images": True, "publish_images": True},
                    publish_enabled=True,
                )
            )
            self.assertFalse(
                _evaluate_github_condition(
                    condition,
                    event_name="push",
                    ref="refs/heads/msa/baseline-a-image-build-integration",
                    inputs={"build_images": True, "publish_images": True},
                    publish_enabled=True,
                )
            )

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

    def test_verifier_emits_same_run_build_evidence_only_after_both_images_verify(self):
        def digest_evidence(digest, *, parent=None):
            return {
                "calculation": "sha256-exact-response-bytes",
                "calculated_digest": digest,
                "registry_header": {"present": True, "value": digest, "verified": True},
                "parent_descriptor": {
                    "compared": parent is not None,
                    "expected_digest": parent,
                    "passed": True if parent is not None else None,
                },
            }

        def result(reference, digest, tag_digest):
            root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
            return {
                "name": reference["name"],
                "registry": reference["registry"],
                "repository": reference["repository"],
                "tag": reference["tag"],
                "reference": reference["configured_reference"],
                "canonical_reference": reference["canonical_reference"],
                "resolution_kind": "index",
                "tag_response": {
                    "request": root + reference["tag"],
                    "status": "HTTP 200",
                    "media_type": "application/vnd.oci.image.index.v1+json",
                    "digest": tag_digest,
                    "digest_evidence": digest_evidence(tag_digest),
                },
                "platform_manifest": {
                    "request": root + digest,
                    "status": "HTTP 200",
                    "media_type": "application/vnd.oci.image.manifest.v1+json",
                    "digest": digest,
                    "digest_evidence": digest_evidence(digest, parent=digest),
                },
                "direct_digest_lookup": None,
                "platform": "linux/amd64",
                "platform_evidence_source": "index-descriptor",
                "config_blob": None,
                "status": "VERIFIED",
            }

        results = [
            result(verify_base_manifests.IMAGE_REFERENCES[0], SERVER_DIGEST, "sha256:" + "c" * 64),
            result(verify_base_manifests.IMAGE_REFERENCES[1], EVALUATOR_DIGEST, "sha256:" + "d" * 64),
        ]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            verification_path = root / "verification.json"
            output_path = root / "GITHUB_OUTPUT"
            with (
                patch.object(verify_base_manifests, "_resolve_one", side_effect=results),
                patch.object(verify_base_manifests, "_render_report", return_value="synthetic report"),
            ):
                _, success = verify_base_manifests.verify_references(
                    timestamp="synthetic",
                    verification_output=verification_path,
                    github_output=output_path,
                    run_id=WORKFLOW_RUN_ID,
                    run_attempt=WORKFLOW_RUN_ATTEMPT,
                )
            self.assertTrue(success)
            document = json.loads(verification_path.read_text(encoding="utf-8"))
            self.assertEqual(document["schema_version"], "msa.base-image-verification/1.2")
            self.assertEqual(document["run_id"], WORKFLOW_RUN_ID)
            self.assertEqual(document["run_attempt"], WORKFLOW_RUN_ATTEMPT)
            encoded = output_path.read_text(encoding="utf-8").strip().split("=", 1)[1]
            self.assertEqual(json.loads(base64.urlsafe_b64decode(encoded)), document)

            failed_output = root / "FAILED_OUTPUT"
            failed_verification = root / "failed.json"
            failed_results = [dict(results[0]), {**results[1], "status": "FAILED"}]
            with (
                patch.object(verify_base_manifests, "_resolve_one", side_effect=failed_results),
                patch.object(verify_base_manifests, "_render_report", return_value="synthetic report"),
            ):
                _, success = verify_base_manifests.verify_references(
                    timestamp="synthetic",
                    verification_output=failed_verification,
                    github_output=failed_output,
                    run_id=WORKFLOW_RUN_ID,
                    run_attempt=WORKFLOW_RUN_ATTEMPT,
                )
            self.assertFalse(success)
            self.assertFalse(failed_verification.exists())
            self.assertFalse(failed_output.exists())

    def test_direct_digest_lookup_failure_prevents_verification_and_github_outputs(self):
        serving_reference, evaluator_reference = verify_base_manifests.IMAGE_REFERENCES
        changed_lookup_body = b" " + _direct_manifest_fixture(serving_reference)["tag_bytes"]
        serving_fixture = _direct_manifest_fixture(
            serving_reference,
            digest_lookup_body=changed_lookup_body,
        )
        evaluator_fixture = _direct_manifest_fixture(evaluator_reference)

        def fake_open(request, timeout):
            fixture = serving_fixture if "public.ecr.aws" in request.full_url else evaluator_fixture
            return fixture["open"](request, timeout)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            verification_output = root / "verification.json"
            github_output = root / "GITHUB_OUTPUT"
            with _use_synthetic_transport(fake_open):
                report, success = verify_base_manifests.verify_references(
                    timestamp="synthetic-time",
                    verification_output=verification_output,
                    github_output=github_output,
                    run_id=WORKFLOW_RUN_ID,
                    run_attempt=WORKFLOW_RUN_ATTEMPT,
                )

            self.assertFalse(success)
            self.assertIn("digest lookup response bytes differ from the tag manifest", report)
            self.assertEqual(
                [request.full_url for request in serving_fixture["requests"]],
                [
                    serving_reference["token_url"],
                    serving_fixture["tag_url"],
                    serving_fixture["digest_url"],
                ],
            )
            self.assertFalse(verification_output.exists())
            self.assertFalse(github_output.exists())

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

    def test_direct_oci_and_docker_manifests_verify_config_platform_without_layers(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        for media_type in (
            "application/vnd.oci.image.manifest.v1+json",
            "application/vnd.docker.distribution.manifest.v2+json",
        ):
            with self.subTest(media_type=media_type):
                fixture = _direct_manifest_fixture(reference, manifest_type=media_type)
                with _use_synthetic_transport(fixture["open"]):
                    result = verify_base_manifests._resolve_one(reference)
                self.assertEqual(result["resolution_kind"], "manifest")
                self.assertEqual(result["tag_response"]["digest"], fixture["tag_digest"])
                self.assertEqual(result["platform_manifest"]["digest"], fixture["tag_digest"])
                self.assertEqual(result["platform_evidence_source"], "image-config")
                self.assertEqual(result["config_blob"]["digest"], fixture["config_digest"])
                self.assertNotEqual(fixture["config_digest"], fixture["tag_digest"])
                self.assertEqual(result["platform"], "linux/amd64")
                self.assertEqual(
                    [request.full_url for request in fixture["requests"]],
                    [reference["token_url"], fixture["tag_url"], fixture["digest_url"], fixture["blob_url"]],
                )
                self.assertEqual(fixture["responses"], [])
                self.assertFalse(any("/layers/" in request.full_url for request in fixture["requests"]))

                evaluator = _synthetic_verification_report()["images"]["Python evaluator"]
                evaluator_result = {
                    "name": "Python evaluator",
                    "registry": evaluator["registry"],
                    "repository": evaluator["repository"],
                    "tag": evaluator["tag"],
                    "reference": evaluator["configured_reference"],
                    "canonical_reference": evaluator["canonical_reference"],
                    "resolution_kind": evaluator["resolution_kind"],
                    "tag_response": evaluator["tag_response"],
                    "platform_manifest": evaluator["platform_manifest"],
                    "direct_digest_lookup": evaluator["direct_digest_lookup"],
                    "platform": evaluator["platform"],
                    "platform_evidence_source": evaluator["platform_evidence_source"],
                    "config_blob": evaluator["config_blob"],
                    "status": "VERIFIED",
                }
                document = verify_base_manifests._verified_document(
                    [result, evaluator_result],
                    WORKFLOW_RUN_ID,
                    WORKFLOW_RUN_ATTEMPT,
                )
                self.assertEqual(document["images"]["HALO serving"]["config_blob"]["digest"], fixture["config_digest"])
                self.assertEqual(
                    document["images"]["HALO serving"]["build_reference"],
                    f"{reference['configured_reference']}@{fixture['tag_digest']}",
                )
                self.assertNotIn(
                    f"@{fixture['config_digest']}",
                    document["images"]["HALO serving"]["build_reference"],
                )
                self.assertEqual(
                    prepare_contexts.verified_base_images(
                        document,
                        expected_run_id=WORKFLOW_RUN_ID,
                        expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    )["serving"],
                    f"{reference['configured_reference']}@{fixture['tag_digest']}",
                )

    def test_index_missing_digest_headers_uses_local_hash_and_parent_descriptor(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
        child_type = "application/vnd.oci.image.manifest.v1+json"
        index_type = "application/vnd.oci.image.index.v1+json"
        child_value = {
            "schemaVersion": 2,
            "mediaType": child_type,
            "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": "sha256:" + "a" * 64, "size": 1},
            "layers": [],
        }
        child_body = json.dumps(child_value, separators=(",", ":")).encode()
        child_digest = "sha256:" + hashlib.sha256(child_body).hexdigest()
        index_value = {
            "schemaVersion": 2,
            "mediaType": index_type,
            "manifests": [
                {
                    "mediaType": child_type,
                    "digest": child_digest,
                    "size": len(child_body),
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        }

        for missing in ("tag", "child"):
            with self.subTest(missing_header=missing):
                token_response, _ = _json_response(
                    {"token": "synthetic"}, "application/json", url=reference["token_url"]
                )
                index_response, index_body = _json_response(
                    index_value,
                    index_type,
                    url=root + reference["tag"],
                    digest_header=missing != "tag",
                )
                child_response = _FakeResponse(
                    child_body,
                    headers={"Content-Type": child_type}
                    if missing == "child"
                    else {
                        "Content-Type": child_type,
                        "Docker-Content-Digest": child_digest,
                    },
                    url=root + child_digest,
                )
                queued = [token_response, index_response, child_response]

                def fake_open(request, timeout):
                    response = queued.pop(0)
                    response.url = request.full_url
                    return response

                with _use_synthetic_transport(fake_open):
                    result = verify_base_manifests._resolve_one(reference)
                self.assertEqual(result["resolution_kind"], "index")
                self.assertEqual(result["tag_response"]["digest"], "sha256:" + hashlib.sha256(index_body).hexdigest())
                self.assertEqual(result["platform_manifest"]["digest"], child_digest)
                self.assertEqual(
                    result["tag_response"]["digest_evidence"]["registry_header"],
                    {"present": missing != "tag", "value": "sha256:" + hashlib.sha256(index_body).hexdigest() if missing != "tag" else None, "verified": missing != "tag"},
                )
                self.assertEqual(
                    result["platform_manifest"]["digest_evidence"]["registry_header"]["present"],
                    missing != "child",
                )
                self.assertEqual(
                    result["platform_manifest"]["digest_evidence"]["parent_descriptor"],
                    {"compared": True, "expected_digest": child_digest, "passed": True},
                )

    def test_index_child_without_header_still_must_match_parent_descriptor(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        root = f"https://{reference['registry']}/v2/{reference['repository']}/manifests/"
        child_type = "application/vnd.oci.image.manifest.v1+json"
        index_type = "application/vnd.oci.image.index.v1+json"
        child_body = json.dumps(
            {"schemaVersion": 2, "mediaType": child_type, "config": {}, "layers": []},
            separators=(",", ":"),
        ).encode()
        child_response = _FakeResponse(
            child_body,
            headers={"Content-Type": child_type},
            url=root + "manifests/child",
        )
        index_value = {
            "schemaVersion": 2,
            "mediaType": index_type,
            "manifests": [
                {
                    "mediaType": child_type,
                    "digest": "sha256:" + "f" * 64,
                    "size": len(child_body),
                    "platform": {"os": "linux", "architecture": "amd64"},
                }
            ],
        }
        token_response, _ = _json_response({"token": "synthetic"}, "application/json", url=reference["token_url"])
        index_response, _ = _json_response(index_value, index_type, url=root + reference["tag"])
        queue = [token_response, index_response, child_response]

        def fake_open(request, timeout):
            response = queue.pop(0)
            response.url = request.full_url
            return response

        with (
            _use_synthetic_transport(fake_open),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "parent descriptor"),
        ):
            verify_base_manifests._resolve_one(reference)

    def test_direct_manifest_without_digest_headers_performs_digest_lookup(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        fixture = _direct_manifest_fixture(
            reference,
            manifest_digest_header=False,
            digest_lookup_header=False,
        )
        with _use_synthetic_transport(fixture["open"]):
            result = verify_base_manifests._resolve_one(reference)
        self.assertEqual(
            [request.full_url for request in fixture["requests"]],
            [reference["token_url"], fixture["tag_url"], fixture["digest_url"], fixture["blob_url"]],
        )
        self.assertEqual(result["tag_response"]["digest_evidence"]["calculated_digest"], fixture["tag_digest"])
        self.assertEqual(
            result["tag_response"]["digest_evidence"]["registry_header"],
            {"present": False, "value": None, "verified": False},
        )
        lookup = result["direct_digest_lookup"]
        self.assertEqual(lookup["requested_digest"], fixture["tag_digest"])
        self.assertIs(lookup["matches_requested_digest"], True)
        self.assertFalse(lookup["digest_evidence"]["registry_header"]["present"])
        self.assertEqual(result["platform_manifest"]["digest"], fixture["tag_digest"])
        self.assertFalse(any("/layers/" in request.full_url for request in fixture["requests"]))

        image_records = _synthetic_verification_report()["images"]
        evaluator = image_records["Python evaluator"]
        evaluator_result = {
            "name": "Python evaluator",
            "registry": evaluator["registry"],
            "repository": evaluator["repository"],
            "tag": evaluator["tag"],
            "reference": evaluator["configured_reference"],
            "canonical_reference": evaluator["canonical_reference"],
            "resolution_kind": evaluator["resolution_kind"],
            "tag_response": evaluator["tag_response"],
            "platform_manifest": evaluator["platform_manifest"],
            "direct_digest_lookup": evaluator["direct_digest_lookup"],
            "platform": evaluator["platform"],
            "platform_evidence_source": evaluator["platform_evidence_source"],
            "config_blob": evaluator["config_blob"],
            "status": "VERIFIED",
        }
        document = verify_base_manifests._verified_document(
            [result, evaluator_result], WORKFLOW_RUN_ID, WORKFLOW_RUN_ATTEMPT
        )
        self.assertEqual(
            prepare_contexts.verified_base_images(
                document,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )["serving"],
            f"{reference['configured_reference']}@{fixture['tag_digest']}",
        )

    def test_direct_digest_lookup_rejects_changed_bytes_and_media_types(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        changed_body = b" " + _direct_manifest_fixture(reference)["tag_bytes"]
        cases = (
            (
                "changed bytes",
                {"digest_lookup_body": changed_body},
                "digest lookup response bytes differ",
            ),
            (
                "unsupported HTTP media type",
                {"digest_lookup_response_media": "text/plain"},
                "unexpected registry response media type",
            ),
            (
                "different JSON media type",
                {"digest_lookup_document_media": "application/vnd.docker.distribution.manifest.v2+json"},
                "digest lookup media type differs",
            ),
        )
        for label, options, message in cases:
            with self.subTest(case=label):
                fixture = _direct_manifest_fixture(reference, **options)
                with (
                    _use_synthetic_transport(fixture["open"]),
                    self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, message),
                ):
                    verify_base_manifests._resolve_one(reference)

    def test_manifest_digest_header_is_optional_but_strict_when_present(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        valid = _direct_manifest_fixture(reference, manifest_digest_header=False)
        matching_header = _HeaderValues(
            {"Content-Type": "application/vnd.oci.image.manifest.v1+json", "Docker-Content-Digest": [valid["tag_digest"]]}
        )
        valid["tag_response"].headers = matching_header
        with _use_synthetic_transport(valid["open"]):
            result = verify_base_manifests._resolve_one(reference)
        self.assertEqual(
            result["tag_response"]["digest_evidence"]["registry_header"],
            {"present": True, "value": valid["tag_digest"], "verified": True},
        )

        cases = (
            ("malformed", ["sha256:not-a-digest"], "malformed Docker-Content-Digest"),
            ("mismatching", ["sha256:" + "f" * 64], "does not match manifest bytes"),
            ("duplicate identical", [valid["tag_digest"], valid["tag_digest"]], "multiple Docker-Content-Digest"),
            (
                "duplicate conflicting",
                [valid["tag_digest"], "sha256:" + "f" * 64],
                "multiple Docker-Content-Digest",
            ),
        )
        for label, values, message in cases:
            with self.subTest(case=label):
                fixture = _direct_manifest_fixture(reference, manifest_digest_header=False)
                fixture["tag_response"].headers = _HeaderValues(
                    {"Content-Type": "application/vnd.oci.image.manifest.v1+json", "Docker-Content-Digest": values}
                )
                with (
                    _use_synthetic_transport(fixture["open"]),
                    self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, message),
                ):
                    verify_base_manifests._resolve_one(reference)

    def test_direct_manifest_invalid_config_and_manifest_evidence_fails_closed(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        cases = (
            ("missing os", b'{"architecture":"amd64"}', {}, "platform OS"),
            ("wrong os", b'{"os":"windows","architecture":"amd64"}', {}, "platform OS"),
            ("missing architecture", b'{"os":"linux"}', {}, "platform architecture"),
            ("wrong architecture", b'{"os":"linux","architecture":"arm64"}', {}, "platform architecture"),
            ("variant conflict", b'{"os":"linux","architecture":"amd64","variant":"v3"}', {}, "variant conflicts"),
            ("bad config json", b'{bad', {}, "not valid UTF-8 JSON"),
            ("non-object config", b'[]', {}, "JSON must be an object"),
            ("duplicate keys", b'{"os":"linux","os":"windows","architecture":"amd64"}', {}, "duplicate object keys"),
            ("bad config digest", b'{"os":"linux","architecture":"amd64"}', {"config_digest": "sha256:BAD"}, "invalid SHA-256 digest"),
            ("zero config size", b'{"os":"linux","architecture":"amd64"}', {"config_size": 0}, "at least 1"),
            ("size mismatch", b'{"os":"linux","architecture":"amd64"}', {"config_size": 1}, "byte count differs"),
            ("blob digest mismatch", b'{"os":"linux","architecture":"amd64"}', {"config_digest": "sha256:" + "f" * 64}, "SHA-256 differs"),
            ("unsupported config type", b'{"os":"linux","architecture":"amd64"}', {"config_media_type": "application/unknown"}, "unsupported media type"),
            ("malformed config type", b'{"os":"linux","architecture":"amd64"}', {"config_media_type": ["application/unknown"]}, "missing a media type"),
            ("redirect", b'{"os":"linux","architecture":"amd64"}', {"config_status": 302}, "redirect rejected"),
            ("manifest media mismatch", b'{"os":"linux","architecture":"amd64"}', {"json_media_type": "application/vnd.docker.distribution.manifest.v2+json"}, "media type disagrees"),
            ("invalid schema", b'{"os":"linux","architecture":"amd64"}', {"schema_version": 1}, "schemaVersion 2"),
            ("float schema", b'{"os":"linux","architecture":"amd64"}', {"schema_version": 2.0}, "schemaVersion 2"),
            ("boolean schema", b'{"os":"linux","architecture":"amd64"}', {"schema_version": True}, "schemaVersion 2"),
            ("string schema", b'{"os":"linux","architecture":"amd64"}', {"schema_version": "2"}, "schemaVersion 2"),
            ("null schema", b'{"os":"linux","architecture":"amd64"}', {"schema_version": None}, "schemaVersion 2"),
            ("config response media mismatch", b'{"os":"linux","architecture":"amd64"}', {"config_response_media": "application/vnd.docker.container.image.v1+json"}, "differs from its descriptor"),
        )
        for label, body, options, expected_error in cases:
            with self.subTest(case=label):
                fixture = _direct_manifest_fixture(reference, config_body=body, **options)
                with (
                    _use_synthetic_transport(fixture["open"]),
                    self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, expected_error),
                ):
                    verify_base_manifests._resolve_one(reference)

    def test_strict_schema_version_accepts_integer_two_and_rejects_float_bool_and_string(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        fixture = _direct_manifest_fixture(reference, schema_version=2)
        with _use_synthetic_transport(fixture["open"]):
            result = verify_base_manifests._resolve_one(reference)
        self.assertEqual(result["resolution_kind"], "manifest")

        for label, schema_version in (("float", 2.0), ("boolean", True), ("string", "2")):
            with self.subTest(schema_version=label):
                fixture = _direct_manifest_fixture(reference, schema_version=schema_version)
                with (
                    _use_synthetic_transport(fixture["open"]),
                    self.assertRaisesRegex(
                        verify_base_manifests.ManifestVerificationError,
                        "schemaVersion 2",
                    ),
                ):
                    verify_base_manifests._resolve_one(reference)

        child_type = "application/vnd.oci.image.manifest.v1+json"
        index_type = "application/vnd.oci.image.index.v1+json"
        for label, child_schema in (
            ("float child", 2.0),
            ("boolean child", True),
            ("string child", "2"),
            ("null child", None),
        ):
            with self.subTest(schema_version=label):
                child_response, child_bytes = _json_response(
                    {
                        "schemaVersion": child_schema,
                        "mediaType": child_type,
                        "config": {"digest": "sha256:" + "a" * 64},
                        "layers": [],
                    },
                    child_type,
                    url=f"https://{reference['registry']}/v2/{reference['repository']}/manifests/child",
                )
                child_digest = "sha256:" + hashlib.sha256(child_bytes).hexdigest()
                index_response, _ = _json_response(
                    {
                        "schemaVersion": 2,
                        "mediaType": index_type,
                        "manifests": [
                            {
                                "mediaType": child_type,
                                "digest": child_digest,
                                "size": len(child_bytes),
                                "platform": {"os": "linux", "architecture": "amd64"},
                            }
                        ],
                    },
                    index_type,
                    url=f"https://{reference['registry']}/v2/{reference['repository']}/manifests/{reference['tag']}",
                )
                token_response, _ = _json_response(
                    {"token": "synthetic"}, "application/json", url=reference["token_url"]
                )
                queue = [token_response, index_response, child_response]

                def fake_open(request, timeout):
                    response = queue.pop(0)
                    response.url = request.full_url
                    return response

                with (
                    _use_synthetic_transport(fake_open),
                    self.assertRaisesRegex(
                        verify_base_manifests.ManifestVerificationError,
                        "schemaVersion 2",
                    ),
                ):
                    verify_base_manifests._resolve_one(reference)

    def test_duplicate_verification_evidence_keys_fail_before_outputs(self):
        report = _synthetic_verification_report()
        raw = json.dumps(report, separators=(",", ":"))
        duplicate_cases = (
            ("schema version", raw.replace("{", '{"schema_version":"msa.base-image-verification/1.0",', 1)),
            ("run ID", raw.replace("{", '{"run_id":"old-run",', 1)),
            ("run attempt", raw.replace("{", '{"run_attempt":"99",', 1)),
            ("image records", raw.replace('"images":{', '"images":{"HALO serving":{},', 1)),
            (
                "nested image record",
                raw.replace('"HALO serving":{"registry":', '"HALO serving":{"repository":"wrong", "registry":', 1),
            ),
            (
                "nested response evidence",
                raw.replace('"tag_response":{"request":', '"tag_response":{"digest":"sha256:' + "e" * 64 + '","request":', 1),
            ),
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for label, malformed in duplicate_cases:
                with self.subTest(case=label):
                    report_path = root / f"{label.replace(' ', '-')}.json"
                    output_path = root / f"{label.replace(' ', '-')}-github-output"
                    report_path.write_text(malformed, encoding="utf-8")
                    output_root = root / f"{label.replace(' ', '-')}-contexts"
                    with (
                        patch.object(
                            sys,
                            "argv",
                            [
                                "prepare_contexts.py",
                                "--repo-root", str(REPO),
                                "--output-root", str(output_root),
                                "--verification-report", str(report_path),
                                "--expected-run-id", WORKFLOW_RUN_ID,
                                "--expected-run-attempt", WORKFLOW_RUN_ATTEMPT,
                                "--github-output", str(output_path),
                            ],
                        ),
                        self.assertRaisesRegex(ValueError, "duplicate key"),
                    ):
                        prepare_contexts.main()
                    self.assertFalse(output_path.exists())
                    self.assertFalse(output_root.exists())

    def test_evidence_schema_version_requires_exact_v12_string(self):
        valid = _synthetic_verification_report()
        self.assertEqual(
            prepare_contexts.verified_base_images(
                valid,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )["serving"],
            f"public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0@{SERVER_DIGEST}",
        )
        for label, schema_version in (
            ("number 1.2", 1.2),
            ("boolean", True),
            ("old string", "msa.base-image-verification/1.1"),
            ("unsupported string", "msa.base-image-verification/1.3"),
        ):
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                report = json.loads(json.dumps(valid))
                report["schema_version"] = schema_version
                report_path = root / "report.json"
                report_path.write_text(json.dumps(report), encoding="utf-8")
                output_path = root / "GITHUB_OUTPUT"
                with (
                    patch.object(
                        sys,
                        "argv",
                        [
                            "prepare_contexts.py",
                            "--repo-root", str(REPO),
                            "--output-root", str(root / "contexts"),
                            "--verification-report", str(report_path),
                            "--expected-run-id", WORKFLOW_RUN_ID,
                            "--expected-run-attempt", WORKFLOW_RUN_ATTEMPT,
                            "--github-output", str(output_path),
                        ],
                    ),
                    self.assertRaisesRegex(ValueError, "missing, unsuccessful, or stale"),
                ):
                    prepare_contexts.main()
                self.assertFalse(output_path.exists())
                self.assertFalse((root / "contexts").exists())

    def test_duplicate_context_manifest_keys_fail_before_build_outputs(self):
        report = _synthetic_verification_report()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contexts = prepare_contexts.build_contexts(
                REPO,
                root / "contexts",
                verification_report=report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            serving_manifest = contexts["serving"] / "context-manifest.json"
            raw = serving_manifest.read_text(encoding="utf-8")
            malformed = raw.replace(
                '  "base_image":',
                '  "base_image": "ambiguous",\n  "base_image":',
                1,
            )
            serving_manifest.write_text(malformed, encoding="utf-8")
            output_path = root / "GITHUB_OUTPUT"
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                prepare_contexts.emit_verified_base_image_outputs(
                    contexts,
                    report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    github_output=output_path,
                )
            self.assertFalse(output_path.exists())

            # Duplicate keys nested inside context metadata are rejected recursively too.
            contexts = prepare_contexts.build_contexts(
                REPO,
                root / "contexts-nested",
                verification_report=report,
                expected_run_id=WORKFLOW_RUN_ID,
                expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
            )
            serving_manifest = contexts["serving"] / "context-manifest.json"
            raw = serving_manifest.read_text(encoding="utf-8")
            malformed = raw.replace(
                '"files_sha256": {',
                '"files_sha256": {"nested":"a", "nested":"b",',
                1,
            )
            serving_manifest.write_text(malformed, encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                prepare_contexts.emit_verified_base_image_outputs(
                    contexts,
                    report,
                    expected_run_id=WORKFLOW_RUN_ID,
                    expected_run_attempt=WORKFLOW_RUN_ATTEMPT,
                    github_output=output_path,
                )
            self.assertFalse(output_path.exists())

    def test_direct_manifest_rejects_invalid_and_oversized_config_descriptors(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        limit = verify_base_manifests.MAX_METADATA_RESPONSE_BYTES
        for label, options, expected_requests in (
            ("oversized descriptor", {"config_body": b"x", "config_size": limit + 1}, 2),
            ("oversized stream", {"config_body": b"x" * (limit + 10), "config_size": limit}, 4),
        ):
            with self.subTest(case=label):
                fixture = _direct_manifest_fixture(reference, config_content_length=False, **options)
                with (
                    _use_synthetic_transport(fixture["open"]),
                    self.assertRaisesRegex(
                        verify_base_manifests.ManifestVerificationError,
                        "exceeds the metadata size limit",
                    ),
                ):
                    verify_base_manifests._resolve_one(reference)
                self.assertEqual(len(fixture["requests"]), expected_requests)
                self.assertFalse(any("/layers/" in request.full_url for request in fixture["requests"]))

    def test_verification_workflow_is_separate_and_never_builds_or_publishes(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        self.assertIn("verify_base_images:", workflow)
        self.assertIn("verify-base-manifests:", workflow)
        self.assertIn("runs-on: ubuntu-latest", workflow)
        self.assertIn("verify_base_images }}", workflow)
        self.assertIn("verify_base_manifests.py", workflow)
        verify_job = workflow.split("  verify-base-manifests:", 1)[1].split("  recover-existing-images:", 1)[0]
        self.assertNotRegex(verify_job, r"(?m)^\s*docker\s+(?:build|pull|push|login)\b")
        self.assertNotIn("HF_TOKEN", verify_job)
        self.assertIn(
            "if: ${{ github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/msa/baseline-a-image-build-integration' && !inputs.verify_base_images && (inputs.build_images || inputs.publish_images) }}",
            workflow,
        )
        self.assertEqual(workflow.count("default: false"), 4)
        verify_job = _yaml_job_block(workflow, "verify-base-manifests")
        artifact_step = _yaml_step_block(verify_job, "Retain base-image verification evidence")
        self.assertIn("if: ${{ always() }}", artifact_step)
        self.assertIn("actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9", artifact_step)
        self.assertIn("msa-base-image-manifest-report.md", artifact_step)
        self.assertIn("msa-base-image-verification.json", artifact_step)
        self.assertIn("msa-base-image-verification-diagnostics.json", artifact_step)
        self.assertIn("retention-days: 7", artifact_step)
        self.assertIn("if-no-files-found: ignore", artifact_step)
        build_condition = _workflow_job_condition(workflow, "build")
        self.assertFalse(
            _evaluate_github_condition(
                build_condition,
                event_name="push",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={},
                publish_enabled=False,
            )
        )
        self.assertFalse(
            _evaluate_github_condition(
                build_condition,
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"verify_base_images": True, "build_images": False, "publish_images": False},
                publish_enabled=False,
            )
        )

    def test_verification_diagnostics_capture_safe_redirect_outcomes_only(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        approved_host = verify_base_manifests._CONFIG_BLOB_REDIRECT_HOST
        sensitive = (
            "signed-token",
            "opaque-private-path",
            "query-signature-secret",
            "credential-secret",
            "exception-private-message",
        )

        # A successful direct-manifest check without a config redirect records no redirect.
        ordinary_fixture = _direct_manifest_fixture(reference)
        with tempfile.TemporaryDirectory() as temporary:
            ordinary = _run_verifier_main(reference, ordinary_fixture["open"], Path(temporary))
            self.assertEqual(ordinary["exit_code"], 0)
            ordinary_doc = json.loads(ordinary["diagnostic_path"].read_text(encoding="utf-8"))
            ordinary_image = ordinary_doc["images"][reference["name"]]
            self.assertEqual(ordinary_image["config_blob_redirect"]["outcome"], "not_encountered")
            self.assertIsNone(ordinary_image["config_blob_redirect"]["destination_hostname"])

        # An approved 307 is represented only by its fixed allowlisted hostname.
        approved_location = (
            f"https://{approved_host}/opaque-private-path/signed-token"
            "?X-Amz-Signature=query-signature-secret&credential=credential-secret"
        )
        approved_fixture = _config_redirect_fixture(reference, approved_location)
        with tempfile.TemporaryDirectory() as temporary:
            approved = _run_verifier_main(reference, approved_fixture["open"], Path(temporary))
            self.assertEqual(approved["exit_code"], 0)
            approved_text = approved["diagnostic_path"].read_text(encoding="utf-8")
            approved_doc = json.loads(approved_text)
            approved_image = approved_doc["images"][reference["name"]]
            self.assertEqual(approved_image["config_blob_redirect"]["outcome"], "approved_followed")
            self.assertEqual(approved_image["config_blob_redirect"]["destination_hostname"], approved_host)
            self.assertEqual(
                set(approved_image["config_blob_redirect"]),
                {"outcome", "destination_hostname"},
            )
            for secret in sensitive:
                self.assertNotIn(secret, approved_text)
            self.assertNotIn(approved_location, approved_text)
            self.assertNotIn("https://", approved_text)
            self.assertNotIn("/opaque", approved_text)

        # An unapproved redirect fails closed; arbitrary exception text is also never serialized.
        rejected_location = "https://attacker.invalid/opaque-private-path?sig=query-signature-secret"
        rejected_fixture = _config_redirect_fixture(reference, rejected_location)

        with tempfile.TemporaryDirectory() as temporary:
            rejected = _run_verifier_main(reference, rejected_fixture["open"], Path(temporary))
            rejected_doc = json.loads(rejected["diagnostic_path"].read_text(encoding="utf-8"))
            rejected_image = rejected_doc["images"][reference["name"]]
            rejected_text = rejected["diagnostic_path"].read_text(encoding="utf-8")
            combined = "\n".join(
                (
                    rejected_text,
                    rejected["report"],
                    rejected["summary"],
                    rejected["stdout"],
                    rejected["stderr"],
                    rejected["logs"],
                )
            )
            self.assertEqual(rejected["exit_code"], 1)
            self.assertEqual(rejected_image["status"], "FAILED")
            self.assertEqual(rejected_image["config_blob_redirect"]["outcome"], "rejected")
            self.assertIsNone(rejected_image["config_blob_redirect"]["destination_hostname"])
            self.assertEqual(len(rejected_fixture["requests"]), 4)
            self.assertTrue(rejected_fixture["initial_error_body"].closed)
            self.assertIsNone(rejected_fixture["target_response"]())
            self.assertFalse(rejected["verification_path"].exists())
            self.assertFalse(rejected["github_output"].exists())
            for secret in (
                rejected_location,
                "https://",
                "opaque-private-path",
                "query-signature-secret",
                "untrusted response body",
            ):
                self.assertNotIn(secret, combined)
            self.assertNotIn("attacker.invalid", rejected_text)

        # An unexpected exception message cannot enter the diagnostic document.
        exception_requests = []

        def exception_open(request, timeout):
            exception_requests.append(request.full_url)
            if request.full_url == reference["token_url"]:
                return _json_response({"token": "signed-token"}, "application/json", url=request.full_url)[0]
            raise RuntimeError("exception-private-message https://secret.invalid/path?sig=query-signature-secret")

        with tempfile.TemporaryDirectory() as temporary:
            failed = _run_verifier_main(reference, exception_open, Path(temporary))
            failed_text = failed["diagnostic_path"].read_text(encoding="utf-8")
            failed_doc = json.loads(failed_text)
            failed_image = failed_doc["images"][reference["name"]]
            self.assertEqual(failed["exit_code"], 1)
            self.assertEqual(failed_image["config_blob_redirect"]["outcome"], "not_encountered")
            self.assertEqual(failed_image["status"], "FAILED")
            self.assertNotIn("exception-private-message", failed_text)
            self.assertNotIn("secret.invalid", failed_text)
            self.assertNotIn("query-signature-secret", failed_text)
            self.assertFalse(failed["verification_path"].exists())
            self.assertFalse(failed["github_output"].exists())

    def test_untrusted_content_type_is_not_echoed_in_failure_outputs(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        sensitive_media_type = (
            "https://private.example/secret/path?query-key=query-value&marker=content-type-secret"
        )
        sensitive_parts = (
            sensitive_media_type,
            "https://private.example",
            "private.example",
            "/secret/path",
            "query-key",
            "query-value",
            "content-type-secret",
        )

        for label in ("manifest response", "config response"):
            with self.subTest(response=label), tempfile.TemporaryDirectory() as temporary:
                fixture_options = (
                    {"config_response_media": sensitive_media_type}
                    if label == "config response"
                    else {}
                )
                fixture = _direct_manifest_fixture(reference, **fixture_options)
                if label == "manifest response":
                    fixture["tag_response"].headers = {"Content-Type": sensitive_media_type}

                result = _run_verifier_main(reference, fixture["open"], Path(temporary))
                diagnostic_text = result["diagnostic_path"].read_text(encoding="utf-8")
                diagnostic = json.loads(diagnostic_text)
                image_diagnostic = diagnostic["images"][reference["name"]]
                outputs = "\n".join(
                    (
                        result["report"],
                        result["summary"],
                        result["stdout"],
                        result["stderr"],
                        result["logs"],
                        diagnostic_text,
                    )
                )

                self.assertEqual(result["exit_code"], 1)
                self.assertIn("Status: **FAILED**", result["report"])
                self.assertIn("unexpected registry response media type", result["report"])
                self.assertEqual(image_diagnostic["status"], "FAILED")
                self.assertEqual(
                    image_diagnostic["config_blob_redirect"]["outcome"],
                    "not_encountered",
                )
                for sensitive_part in sensitive_parts:
                    self.assertNotIn(sensitive_part, outputs)
                self.assertFalse(result["verification_path"].exists())
                self.assertFalse(result["github_output"].exists())

    def test_build_consumes_same_run_verifier_output_and_checks_vllm_version(self):
        workflow = (REPO / ".github/workflows/msa-baseline-a-images.yml").read_text(encoding="utf-8")
        build_job = _yaml_job_block(workflow, "build")
        verify_job = _yaml_job_block(workflow, "verify-base-manifests")
        self.assertTrue(
            _evaluate_github_condition(
                _workflow_job_condition(workflow, "verify-base-manifests"),
                event_name="workflow_dispatch",
                ref="refs/heads/msa/baseline-a-image-build-integration",
                inputs={"verify_base_images": False, "build_images": True, "publish_images": False},
                publish_enabled=False,
            )
        )
        self.assertNotIn("Manifest verification is a separate read-only mode", verify_job)
        self.assertIn("needs: verify-base-manifests", build_job)
        self.assertIn("needs.verify-base-manifests.outputs.verification_json_b64", build_job)
        self.assertIn("--verification-report", build_job)
        self.assertIn("--expected-run-id", build_job)
        self.assertIn("--expected-run-attempt", build_job)
        self.assertIn("--github-output \"$GITHUB_OUTPUT\"", build_job)
        context_step = _yaml_step_block(build_job, "Generate minimal allow-listed contexts")
        self.assertIn("id: contexts", context_step)
        self.assertIn("steps.contexts.outputs.serving_base_image", build_job)
        self.assertIn("steps.contexts.outputs.evaluator_base_image", build_job)
        self.assertIn("--run-id \"$GITHUB_RUN_ID\"", verify_job)
        self.assertIn("--run-attempt \"$GITHUB_RUN_ATTEMPT\"", verify_job)
        self.assertNotIn("vars.MSA_SERVER_BASE_IMAGE", workflow)
        self.assertNotIn("vars.MSA_EVALUATOR_BASE_IMAGE", workflow)
        self.assertIn("vllm.__version__ == '0.32.0'", workflow)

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

    def test_http_429_retries_once_then_succeeds(self):
        error_body = io.BytesIO(b"throttled")
        error = HTTPError(
            "https://public.ecr.aws/manifest",
            429,
            "Too Many Requests",
            {"Retry-After": "0"},
            error_body,
        )
        response = _FakeResponse(b"ok")
        calls = []

        def fake_open(request, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise error
            return response

        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=fake_open),
            patch.object(verify_base_manifests.time, "sleep") as sleep,
        ):
            self.assertIs(verify_base_manifests._open_response(object(), timeout=20), response)

        self.assertEqual(len(calls), 2)
        sleep.assert_called_once_with(0.0)
        self.assertTrue(error_body.closed)

    def test_http_429_respects_delta_seconds_retry_after(self):
        response = _FakeResponse(b"ok")
        calls = 0

        def fake_open(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPError(
                    "https://public.ecr.aws/manifest",
                    429,
                    "Too Many Requests",
                    {"Retry-After": "3"},
                    io.BytesIO(b"throttled"),
                )
            return response

        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=fake_open),
            patch.object(verify_base_manifests.time, "sleep") as sleep,
        ):
            self.assertIs(verify_base_manifests._open_response(object(), timeout=20), response)
        self.assertEqual(calls, 2)
        sleep.assert_called_once_with(3.0)

    def test_http_429_respects_http_date_retry_after(self):
        response = _FakeResponse(b"ok")
        calls = 0
        retry_after = format_datetime(datetime.now(UTC) + timedelta(seconds=4), usegmt=True)

        def fake_open(request, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise HTTPError(
                    "https://public.ecr.aws/manifest",
                    429,
                    "Too Many Requests",
                    {"Retry-After": retry_after},
                    io.BytesIO(b"throttled"),
                )
            return response

        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=fake_open),
            patch.object(verify_base_manifests.time, "sleep") as sleep,
        ):
            self.assertIs(verify_base_manifests._open_response(object(), timeout=20), response)
        self.assertEqual(calls, 2)
        delay = sleep.call_args.args[0]
        self.assertGreater(delay, 0)
        self.assertLessEqual(delay, 4)

    def test_http_429_missing_or_invalid_retry_after_uses_capped_backoff(self):
        for retry_after in (None, "not-an-http-date"):
            with self.subTest(retry_after=retry_after):
                response = _FakeResponse(b"ok")
                calls = 0

                def fake_open(request, timeout):
                    nonlocal calls
                    calls += 1
                    if calls == 1:
                        headers = {} if retry_after is None else {"Retry-After": retry_after}
                        raise HTTPError(
                            "https://public.ecr.aws/manifest",
                            429,
                            "Too Many Requests",
                            headers,
                            io.BytesIO(b"throttled"),
                        )
                    return response

                with (
                    patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=fake_open),
                    patch.object(verify_base_manifests.time, "sleep") as sleep,
                ):
                    self.assertIs(verify_base_manifests._open_response(object(), timeout=20), response)
                self.assertEqual(calls, 2)
                sleep.assert_called_once_with(1)

    def test_http_429_retry_exhaustion_fails_closed(self):
        errors = [
            HTTPError(
                "https://public.ecr.aws/manifest",
                429,
                "Too Many Requests",
                {"Retry-After": "0"},
                io.BytesIO(b"throttled"),
            )
            for _ in range(verify_base_manifests.HTTP_429_MAX_ATTEMPTS)
        ]
        calls = 0

        def always_throttled(request, timeout):
            nonlocal calls
            error = errors[calls]
            calls += 1
            raise error

        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=always_throttled),
            patch.object(verify_base_manifests.time, "sleep") as sleep,
            self.assertRaises(HTTPError) as raised,
        ):
            verify_base_manifests._open_response(object(), timeout=20)

        self.assertEqual(raised.exception.code, 429)
        self.assertEqual(calls, verify_base_manifests.HTTP_429_MAX_ATTEMPTS)
        self.assertEqual(sleep.call_count, verify_base_manifests.HTTP_429_MAX_ATTEMPTS - 1)
        self.assertTrue(all(error.fp.closed for error in errors[:-1]))

    def test_http_429_does_not_retry_before_a_retry_after_above_the_delay_cap(self):
        error = HTTPError(
            "https://public.ecr.aws/manifest",
            429,
            "Too Many Requests",
            {"Retry-After": "6"},
            io.BytesIO(b"throttled"),
        )
        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=error) as opener,
            patch.object(verify_base_manifests.time, "sleep") as sleep,
            self.assertRaises(HTTPError),
        ):
            verify_base_manifests._open_response(object(), timeout=20)
        opener.assert_called_once()
        sleep.assert_not_called()

    def test_http_429_retry_window_expiry_fails_without_another_attempt(self):
        error = HTTPError(
            "https://public.ecr.aws/manifest",
            429,
            "Too Many Requests",
            {"Retry-After": "0"},
            io.BytesIO(b"throttled"),
        )
        with (
            patch.object(verify_base_manifests.time, "monotonic", side_effect=(0, 0, 30)),
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=error) as opener,
            patch.object(verify_base_manifests.time, "sleep") as sleep,
            self.assertRaises(HTTPError),
        ):
            verify_base_manifests._open_response(object(), timeout=20)
        opener.assert_called_once()
        sleep.assert_not_called()

    def test_non_429_http_errors_are_not_retried(self):
        error = HTTPError(
            "https://public.ecr.aws/manifest",
            503,
            "Service Unavailable",
            {"Retry-After": "0"},
            io.BytesIO(b"unavailable"),
        )
        with (
            patch.object(verify_base_manifests._NO_REDIRECT_OPENER, "open", side_effect=error) as opener,
            patch.object(verify_base_manifests.time, "sleep") as sleep,
            self.assertRaises(HTTPError),
        ):
            verify_base_manifests._open_response(object(), timeout=20)
        opener.assert_called_once()
        sleep.assert_not_called()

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

    def test_http_error_response_is_closed_before_propagating(self):
        body = io.BytesIO(b"registry error")
        error = HTTPError("https://public.ecr.aws/error", 503, "Unavailable", {}, body)
        with (
            patch.object(verify_base_manifests, "_open_response", side_effect=error),
            self.assertRaises(verify_base_manifests.RegistryRequestFailure) as raised,
        ):
            verify_base_manifests._fetch_json("https://public.ecr.aws/error", {})
        self.assertTrue(body.closed)
        self.assertEqual(raised.exception.stage, "manifest_request")
        self.assertEqual(raised.exception.status, 503)

    def test_token_request_redirect_is_stage_aware_and_sanitized(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        token_url = reference["token_url"]
        raw_location = (
            "https://userinfo:password@redirect.example/ecr/token"
            "?X-Amz-Credential=credential-secret&X-Amz-Signature=signature-secret#fragment-secret"
        )
        request_urls = []
        error_body = io.BytesIO(b"redirect response body must not be logged")

        def fake_open(request, timeout):
            request_urls.append(request.full_url)
            raise HTTPError(
                request.full_url,
                307,
                "Temporary Redirect",
                {"Location": raw_location},
                error_body,
            )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            verification_output = root / "verification.json"
            github_output = root / "GITHUB_OUTPUT"
            with (
                patch.object(verify_base_manifests, "IMAGE_REFERENCES", (reference,)),
                _use_synthetic_transport(fake_open),
            ):
                report, success = verify_base_manifests.verify_references(
                    timestamp="synthetic",
                    verification_output=verification_output,
                    github_output=github_output,
                    run_id=WORKFLOW_RUN_ID,
                    run_attempt=WORKFLOW_RUN_ATTEMPT,
                )

        self.assertFalse(success)
        self.assertEqual(request_urls, [token_url])
        self.assertTrue(error_body.closed)
        self.assertIn("Failed request stage: `token_request`", report)
        self.assertIn("Failed request HTTP status: `307`", report)
        self.assertIn("Redirect Location header: present", report)
        self.assertIn("scheme https", report)
        self.assertIn("hostname redirect.example", report)
        self.assertIn("path present true", report)
        self.assertNotIn("/ecr/token", report)
        for secret in (raw_location, "userinfo", "password", "credential-secret", "signature-secret", "fragment-secret"):
            self.assertNotIn(secret, report)
        self.assertNotIn("redirect response body", report)
        self.assertFalse(verification_output.exists())
        self.assertFalse(github_output.exists())

    def test_manifest_redirect_paths_never_disclose_untrusted_content(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        token = "synthetic-bearer-never-log"
        manifest_url = (
            f"https://{reference['registry']}/v2/{reference['repository']}/manifests/{reference['tag']}"
        )
        hostile_locations = (
            (
                f"https://manifest-user:{token}@redirect.example/{token}"
                "?X-Amz-Signature=query-secret#fragment-secret",
                (token, "manifest-user", "query-secret", "fragment-secret"),
            ),
            (
                "https://redirect.example/%73ecret%2Fencoded-secret?credential=query-secret",
                ("%73ecret%2Fencoded-secret", "encoded-secret", "query-secret"),
            ),
            ("https://redirect.example/path`markdown-secret`", ("`markdown-secret`", "markdown-secret")),
            (
                "https://redirect.example/path\nnewline-secret\rreturn-secret\x01control-secret",
                ("newline-secret", "return-secret", "control-secret"),
            ),
            (
                "https://user-info:password-secret@redirect.example/safe"
                "?query-secret=value#fragment-secret",
                ("user-info", "password-secret", "query-secret", "fragment-secret"),
            ),
        )

        for case_index, (raw_location, secrets) in enumerate(hostile_locations):
            with self.subTest(case=case_index):
                token_response, _ = _json_response(
                    {"token": token},
                    "application/json",
                    url=reference["token_url"],
                )
                request_urls = []
                authorization_values = []
                error_body = io.BytesIO(b"manifest redirect body must not be logged")

                def fake_open(request, timeout):
                    request_urls.append(request.full_url)
                    authorization_values.append(request.get_header("Authorization"))
                    if request.full_url == reference["token_url"]:
                        return token_response
                    raise HTTPError(
                        request.full_url,
                        307,
                        "Temporary Redirect",
                        {"Location": raw_location},
                        error_body,
                    )

                with tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    verification_output = root / "verification.json"
                    github_output = root / "GITHUB_OUTPUT"
                    report_path = root / "report.md"
                    summary_path = root / "GITHUB_STEP_SUMMARY"
                    stdout = io.StringIO()
                    stderr = io.StringIO()
                    argv = [
                        "verify_base_manifests.py",
                        "--report",
                        str(report_path),
                        "--verification-output",
                        str(verification_output),
                        "--github-output",
                        str(github_output),
                        "--run-id",
                        WORKFLOW_RUN_ID,
                        "--run-attempt",
                        WORKFLOW_RUN_ATTEMPT,
                    ]
                    with (
                        patch.object(verify_base_manifests, "IMAGE_REFERENCES", (reference,)),
                        _use_synthetic_transport(fake_open),
                        patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary_path)}),
                        patch.object(sys, "argv", argv),
                        redirect_stdout(stdout),
                        redirect_stderr(stderr),
                        self.assertNoLogs(level=logging.DEBUG),
                    ):
                        exit_code = verify_base_manifests.main()

                    self.assertEqual(exit_code, 1)
                    report = report_path.read_text(encoding="utf-8")
                    summary = summary_path.read_text(encoding="utf-8")
                    output_text = stdout.getvalue() + stderr.getvalue()
                    all_diagnostics = report + summary + output_text

                    self.assertEqual(request_urls, [reference["token_url"], manifest_url])
                    self.assertEqual(authorization_values, [None, f"Bearer {token}"])
                    self.assertTrue(error_body.closed)
                    self.assertIn("Failed request stage: `manifest_request`", report)
                    self.assertIn("Failed request HTTP status: `307`", report)
                    self.assertIn("Redirect Location header: present", report)
                    if case_index == 3:
                        self.assertIn("Sanitized redirect destination: unavailable", report)
                    else:
                        self.assertIn("scheme https", report)
                        self.assertIn("hostname redirect.example", report)
                        self.assertIn("path present true", report)
                    self.assertNotIn("/path", all_diagnostics)
                    self.assertIn("Verification error: `HTTPError: registry redirect rejected", report)
                    for secret in (raw_location, *secrets, "manifest redirect body"):
                        self.assertNotIn(secret, all_diagnostics)
                    self.assertFalse(any("redirect.example" in url for url in request_urls))
                    self.assertFalse(verification_output.exists())
                    self.assertFalse(github_output.exists())

    def test_config_blob_redirect_is_scoped_and_does_not_forward_credentials(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        bearer = "synthetic-token"
        signed_query = "X-Amz-Credential=signed-credential-secret&X-Amz-Signature=signed-signature-secret"
        opaque_path = f"/opaque/{bearer}/%73ecret%2Fencoded-secret/path`literal`"
        target_url = f"https://{verify_base_manifests._CONFIG_BLOB_REDIRECT_HOST}{opaque_path}?{signed_query}"
        fixture = _config_redirect_fixture(reference, target_url)

        with tempfile.TemporaryDirectory() as temporary:
            result = _run_verifier_main(reference, fixture["open"], Path(temporary))
            self.assertEqual(result["exit_code"], 0)
            self.assertTrue(result["verification_path"].exists())
            self.assertTrue(result["github_output"].exists())
            evidence = json.loads(result["verification_path"].read_text(encoding="utf-8"))
            encoded_evidence = result["github_output"].read_text(encoding="utf-8").split("=", 1)[1].strip()
            decoded_evidence = json.loads(base64.urlsafe_b64decode(encoded_evidence))
            diagnostics = "\n".join(
                (result["report"], result["summary"], result["stdout"], result["stderr"], result["logs"])
            )
            serialized = json.dumps(evidence) + json.dumps(decoded_evidence) + result["github_output"].read_text()

        requests = fixture["requests"]
        self.assertEqual(len(requests), 5)
        self.assertEqual(requests[0].full_url, reference["token_url"])
        self.assertEqual(requests[3].full_url, fixture["fixture"]["blob_url"])
        self.assertEqual(requests[4].full_url, target_url)
        self.assertEqual(requests[3].get_header("Authorization"), f"Bearer {bearer}")
        self.assertEqual(requests[4].get_header("Authorization"), None)
        self.assertEqual(requests[4].get_header("Cookie"), None)
        self.assertEqual(requests[4].get_header("Referer"), None)
        self.assertEqual(requests[4].get_header("Proxy-authorization"), None)
        self.assertEqual(requests[4].get_header("Accept"), verify_base_manifests.ACCEPT)
        self.assertTrue(fixture["initial_error_body"].closed)
        self.assertTrue(fixture["target_response"]().closed)
        self.assertNotIn(target_url, serialized)
        for secret in (
            bearer,
            signed_query,
            "signed-credential-secret",
            "signed-signature-secret",
            "%73ecret%2Fencoded-secret",
            "encoded-secret",
            "`literal`",
            opaque_path,
        ):
            self.assertNotIn(secret, diagnostics)
            self.assertNotIn(secret, serialized)
        self.assertNotIn("/layers/", "\n".join(request.full_url for request in requests))
        self.assertEqual(evidence["images"][reference["name"]]["config_blob"]["request"], fixture["fixture"]["blob_url"])

    def test_config_blob_redirect_rejects_unexpected_destinations_without_following(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        host = verify_base_manifests._CONFIG_BLOB_REDIRECT_HOST
        rejected = (
            ("unapproved host", "https://attacker.invalid/object?signature=private-query"),
            ("unrecognized CloudFront host", "https://d3glxqk2uabbnd.cloudfront.net/object?signature=private-query"),
            ("cloudfront suffix lookalike", f"https://{host}.attacker.invalid/object?signature=private-query"),
            ("other cloudfront host", "https://other.cloudfront.net/object?signature=private-query"),
            ("http", f"http://{host}/object?signature=private-query"),
            ("unexpected port", f"https://{host}:8443/object?signature=private-query"),
            ("userinfo", f"https://user:private-password@{host}/object?signature=private-query"),
            ("invalid port", f"https://{host}:not-a-port/object?signature=private-query"),
            ("fragment", f"https://{host}/object?signature=private-query#private-fragment"),
            ("relative location", "/v2/redirect?signature=private-query"),
            ("control characters", f"https://{host}/object\nprivate-line\rprivate-return\x01private-control"),
            ("malformed percent escape", f"https://{host}/object?signature=%GG-private-query"),
        )
        for label, target in rejected:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                fixture = _config_redirect_fixture(reference, target)
                result = _run_verifier_main(reference, fixture["open"], Path(temporary))
                diagnostics = "\n".join(
                    (result["report"], result["summary"], result["stdout"], result["stderr"], result["logs"])
                )
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(len(fixture["requests"]), 4)
                self.assertTrue(fixture["initial_error_body"].closed)
                self.assertIsNone(fixture["target_response"]())
                self.assertNotIn(target, diagnostics)
                self.assertNotIn("private-query", diagnostics)
                self.assertNotIn("private-password", diagnostics)
                self.assertNotIn("private-fragment", diagnostics)
                self.assertFalse(result["verification_path"].exists())
                self.assertFalse(result["github_output"].exists())

    def test_config_blob_redirect_allows_verified_cloudfront_host_without_credentials(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        approved_host = "d2glxqk2uabbnd.cloudfront.net"
        target_url = f"https://{approved_host}/opaque-config?signature=synthetic-signature"
        fixture = _config_redirect_fixture(reference, target_url)

        with tempfile.TemporaryDirectory() as temporary:
            result = _run_verifier_main(reference, fixture["open"], Path(temporary))
            self.assertEqual(result["exit_code"], 0)
            diagnostic = json.loads(result["diagnostic_path"].read_text(encoding="utf-8"))
            image = diagnostic["images"][reference["name"]]

        self.assertEqual(len(fixture["requests"]), 5)
        self.assertEqual(fixture["requests"][3].get_header("Authorization"), "Bearer synthetic-token")
        self.assertIsNone(fixture["requests"][4].get_header("Authorization"))
        self.assertEqual(image["config_blob_redirect"]["outcome"], "approved_followed")
        self.assertEqual(image["config_blob_redirect"]["destination_hostname"], approved_host)

    def test_direct_manifest_digest_lookup_redirect_remains_rejected(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        fixture = _direct_manifest_fixture(reference)
        raw_location = (
            "https://attacker.invalid/private-path?X-Amz-Signature=private-signature#private-fragment"
        )
        error_body = io.BytesIO(b"digest lookup redirect response body is private")
        requests = []
        calls = 0
        logger = logging.getLogger("msa.synthetic.digest-lookup-redirect")

        def fake_open(request, timeout):
            nonlocal calls
            calls += 1
            requests.append(request)
            if calls < 3:
                return fixture["open"](request, timeout)
            if calls == 3:
                logger.debug("captured-debug")
                logger.info("captured-info")
                logger.warning("captured-warning")
                logger.error("captured-error")
                raise HTTPError(
                    request.full_url,
                    307,
                    "Temporary Redirect",
                    {"Location": raw_location},
                    error_body,
                )
            raise AssertionError("digest-lookup redirect destination was contacted")

        with tempfile.TemporaryDirectory() as temporary:
            result = _run_verifier_main(reference, fake_open, Path(temporary))
            diagnostics = "\n".join(
                (result["report"], result["summary"], result["stdout"], result["stderr"], result["logs"])
            )
            self.assertEqual(result["exit_code"], 1)
            self.assertIn("Failed request stage: `manifest_request`", result["report"])
            self.assertEqual(calls, 3)
            self.assertEqual(
                [request.full_url for request in requests],
                [reference["token_url"], fixture["tag_url"], fixture["digest_url"]],
            )
            self.assertTrue(error_body.closed)
            self.assertFalse(result["verification_path"].exists())
            self.assertFalse(result["github_output"].exists())
            self.assertTrue(result["root_level_restored"])
            for record in ("captured-debug", "captured-info", "captured-warning", "captured-error"):
                self.assertIn(record, result["logs"])
            for secret in (raw_location, "private-path", "private-signature", "private-fragment", "digest lookup redirect response body"):
                self.assertNotIn(secret, diagnostics)

    def test_config_blob_redirect_rejects_second_redirect_and_non_200(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        host = verify_base_manifests._CONFIG_BLOB_REDIRECT_HOST
        cases = (
            ("second redirect", 307, f"https://attacker.invalid/second?secret=second-signature"),
            ("target forbidden", 403, None),
        )
        for label, status, second_location in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                first_location = f"https://{host}/opaque/first?signature=first-signature"
                fixture = _config_redirect_fixture(
                    reference,
                    first_location,
                    target_status=status,
                    target_location=second_location,
                )
                result = _run_verifier_main(reference, fixture["open"], Path(temporary))
                diagnostics = "\n".join(
                    (result["report"], result["summary"], result["stdout"], result["stderr"], result["logs"])
                )
                self.assertEqual(result["exit_code"], 1)
                self.assertEqual(len(fixture["requests"]), 5)
                self.assertTrue(fixture["initial_error_body"].closed)
                self.assertTrue(fixture["target_error_body"].closed)
                self.assertNotIn("first-signature", diagnostics)
                self.assertNotIn("second-signature", diagnostics)
                self.assertNotIn("attacker.invalid/second", diagnostics)
                self.assertFalse(result["verification_path"].exists())
                self.assertFalse(result["github_output"].exists())

    def test_config_blob_redirect_preserves_size_digest_json_and_platform_checks(self):
        reference = verify_base_manifests.IMAGE_REFERENCES[0]
        limit = verify_base_manifests.MAX_METADATA_RESPONSE_BYTES
        location = f"https://{verify_base_manifests._CONFIG_BLOB_REDIRECT_HOST}/opaque?signature=private-signature"
        wrong_digest = "sha256:" + "0" * 64
        cases = (
            ("descriptor size mismatch", {"config_size": 1}, None, 200, "application/octet-stream", True, "byte count"),
            ("descriptor digest mismatch", {"config_digest": wrong_digest}, None, 200, "application/octet-stream", True, "SHA-256"),
            ("invalid json", {"config_body": b"{malformed"}, None, 200, "application/octet-stream", True, "valid UTF-8 JSON"),
            ("invalid platform", {"config_body": b'{"os":"windows","architecture":"amd64"}'}, None, 200, "application/octet-stream", True, "platform OS"),
            ("wrong config media type", {}, None, 200, "application/json", True, "unexpected registry response media type"),
        )
        for label, descriptor_options, target_body, target_status, media_type, include_length, expected_error in cases:
            with self.subTest(case=label), tempfile.TemporaryDirectory() as temporary:
                fixture = _config_redirect_fixture(
                    reference,
                    location,
                    **descriptor_options,
                    target_body=target_body,
                    target_status=target_status,
                    target_media_type=media_type,
                    target_content_length=include_length,
                )
                result = _run_verifier_main(reference, fixture["open"], Path(temporary))
                self.assertEqual(result["exit_code"], 1)
                self.assertIn(expected_error, result["report"])
                self.assertTrue(fixture["initial_error_body"].closed)
                self.assertTrue(fixture["target_response"]().closed)
                self.assertEqual(len(fixture["requests"]), 5)
                self.assertNotIn("private-signature", result["report"])
                self.assertFalse(result["verification_path"].exists())
                self.assertFalse(result["github_output"].exists())

        with tempfile.TemporaryDirectory() as temporary:
            body = b"x" * limit
            fixture = _config_redirect_fixture(
                reference,
                location,
                config_body=body,
                target_body=body + b"overflow",
                target_content_length=False,
            )
            result = _run_verifier_main(reference, fixture["open"], Path(temporary))
            response = fixture["target_response"]()
            self.assertEqual(result["exit_code"], 1)
            self.assertIn("exceeds the metadata size limit", result["report"])
            self.assertTrue(response.closed)
            self.assertLessEqual(response.bytes_delivered, limit + 1)
            self.assertTrue(fixture["initial_error_body"].closed)
            self.assertFalse(result["verification_path"].exists())
            self.assertFalse(result["github_output"].exists())

    def test_malformed_json_fails_closed(self):
        response = _FakeResponse(
            b"{not-json",
            headers={"Content-Type": "application/json"},
            url="https://public.ecr.aws/token/?service=public.ecr.aws",
        )
        with (
            _use_synthetic_transport(lambda request, timeout: response),
            self.assertRaisesRegex(verify_base_manifests.ManifestVerificationError, "not valid UTF-8 JSON"),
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
