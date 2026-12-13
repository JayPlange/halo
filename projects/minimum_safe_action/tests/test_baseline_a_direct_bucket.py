"""Synthetic regression tests for the explicitly gated direct-bucket baseline path."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from projects.minimum_safe_action import baseline_a_controller as controller
from projects.minimum_safe_action.image_build.image_evidence import _issue_verified_evidence
from projects.minimum_safe_action.tests.test_baseline_a_controller import _prepared_spec
from projects.minimum_safe_action.validation_bundle import (
    DIRECT_BUCKET_MODE, DIRECT_BUCKET_STATUS, EXPECTED_VALIDATION_COUNT,
    INPUT_BUNDLE_PREFIX, OUTPUT_PREFIX, PILOT_DATASET_IDENTIFIER,
    V4_EVALUATION_OBJECTS,
)


TEST_ENV = {
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-eval",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
}
INPUT_URI = TEST_ENV["MSA_INPUT_BUCKET_URI"]
OUTPUT_URI = TEST_ENV["MSA_OUTPUT_BUCKET_URI"]
RUN_ID = "msa-baseline-a-" + "a" * 32
JOB_ID = "1234567890abcdef12345678"
FINGERPRINT = "f" * 64


def direct_private_io():
    return {
        "execution_mode": DIRECT_BUCKET_MODE,
        "preparation_root": controller.PREPARATION_MOUNT_ROOT,
        "storage_status": DIRECT_BUCKET_STATUS,
        "storage_verification": {"status": DIRECT_BUCKET_STATUS, "report": None},
        "input_storage": {
            "bucket_uri": INPUT_URI, "prefix": INPUT_BUNDLE_PREFIX,
            "mount_path": None, "mode": "direct_api", "privacy_status": "UNVERIFIED",
            "bucket_scope_status": "UNVERIFIED", "dataset_identifier": PILOT_DATASET_IDENTIFIER,
            "bundle_identifier": "baseline_a_preparation_v4",
        },
        "output_storage": {
            "bucket_uri": OUTPUT_URI, "prefix": OUTPUT_PREFIX,
            "mount_path": None, "mode": "direct_api", "privacy_status": "UNVERIFIED",
            "bucket_scope_status": "UNVERIFIED",
        },
        "evaluator_job_mounts": [],
        "server_job_mounts": [],
        "direct_bucket_configuration": {
            "schema_version": "msa.baseline-a-direct-bucket/1.0",
            "evaluation_bucket_uri": INPUT_URI,
            "evaluation_prefix": INPUT_BUNDLE_PREFIX,
            "evaluation_split": "validation",
            "expected_count": EXPECTED_VALIDATION_COUNT,
            "file_sha256": dict(V4_EVALUATION_OBJECTS),
            "output_bucket_uri": OUTPUT_URI,
            "output_prefix": OUTPUT_PREFIX,
            "dataset_fingerprint": FINGERPRINT,
            "secret_name": "HF_TOKEN", "secret_scope": "evaluator_job_only",
            "result_files": ["baseline_a_results.json", "baseline_a_report.md"],
        },
    }


def _persisted_result():
    return {
        "schema_version": controller.EVALUATION_SCHEMA_VERSION,
        "run_id": RUN_ID, "split": "validation", "status": "COMPLETE", "finalized": True,
        "completion": {
            "expected_case_count": 42, "completed_case_count": 42,
            "unprocessed_case_count": 0,
        },
        "results": [{"synthetic_case": index} for index in range(42)],
        "run_metadata": {
            "checkpoint_kind": "base", "seed": 42, "dataset_fingerprint": FINGERPRINT,
            "evaluator_job_id": JOB_ID, "server_job_id": "abcdefabcdefabcdefabcdef",
        },
    }


class DirectBucketConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, TEST_ENV)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_valid_direct_configuration_is_explicit_and_unmounted(self):
        inputs, outputs = controller.validate_direct_bucket_configuration(direct_private_io())
        self.assertEqual(inputs["mode"], "direct_api")
        self.assertEqual(outputs["mode"], "direct_api")
        self.assertEqual(direct_private_io()["evaluator_job_mounts"], [])
        self.assertEqual(direct_private_io()["server_job_mounts"], [])

    def test_direct_configuration_rejects_wrong_split_count_hashes_and_secret_scope(self):
        mutations = (
            ("evaluation_split", "test"),
            ("expected_count", 41),
            ("file_sha256", {"requests.jsonl": "0" * 64}),
            ("secret_scope", "all_jobs"),
        )
        for key, value in mutations:
            with self.subTest(key=key):
                private_io = direct_private_io()
                private_io["direct_bucket_configuration"][key] = value
                with self.assertRaises(controller.JobControlError):
                    controller.validate_direct_bucket_configuration(private_io)

    def test_same_bucket_and_mount_fallback_are_rejected(self):
        private_io = direct_private_io()
        private_io["output_storage"]["bucket_uri"] = INPUT_URI
        private_io["direct_bucket_configuration"]["output_bucket_uri"] = INPUT_URI
        with self.assertRaises(controller.JobControlError):
            controller.validate_direct_bucket_configuration(private_io)

    def test_evaluator_command_has_only_evaluator_secret_and_no_bucket_mounts(self):
        private_io = direct_private_io()
        image = f"{TEST_ENV['MSA_EVALUATOR_IMAGE_REPOSITORY']}@sha256:{'b' * 64}"
        command = [
            "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-evaluator",
            "--flavor", "cpu-basic", "--timeout", "60m", "--scheduling-timeout", "10m",
            "--attempts", "1", "--network-group", "msa-baseline-a",
            "--env", "MSA_SERVER_JOB_ID=<server-job-id>",
            "--env", "MSA_RUN_ID=<controller-generated-run-id>",
            "--secrets-file", "<evaluator-secrets-file>",
            "--env", "MSA_OUTPUT_BUCKET_ID=synthetic-owner/synthetic-output",
            image, "--", "bash", "-lc",
            'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            "--evaluation-bucket-id synthetic-owner/synthetic-eval --evaluation-prefix "
            f"{INPUT_BUNDLE_PREFIX} --output-bucket-id synthetic-owner/synthetic-output --output-prefix {OUTPUT_PREFIX} "
            '--checkpoint-kind base --seed 42 --run-id "$MSA_RUN_ID" --server-job-id "$MSA_SERVER_JOB_ID"',
        ]
        controller.validate_submission_command(
            command, allow_evaluator_template=True, storage_configuration=private_io,
        )
        unsafe = list(command)
        unsafe.insert(12, "-v")
        unsafe.insert(13, f"{INPUT_URI}:/msa/input:ro")
        with self.assertRaises(controller.JobControlError):
            controller.validate_submission_command(
                unsafe, allow_evaluator_template=True, storage_configuration=private_io,
            )
        private_io = direct_private_io()
        private_io["evaluator_job_mounts"] = [{"source": INPUT_URI, "target": "/msa/input", "mode": "ro"}]
        with self.assertRaises(controller.JobControlError):
            controller.validate_direct_bucket_configuration(private_io)

    def test_prepared_direct_spec_preserves_image_and_serving_isolation_gates(self):
        spec = _prepared_spec()
        spec["execution_mode"] = DIRECT_BUCKET_MODE
        spec["dataset"]["harness_dataset_fingerprint"] = FINGERPRINT
        spec["private_io"] = direct_private_io()
        spec["identity"].update({
            "output_bucket_id": OUTPUT_URI,
            "storage_validation_job_id": None,
            "storage_validation_job_id_source": "not_applicable_direct_bucket_api",
        })
        direct_command = [
            "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-evaluator",
            "--flavor", "cpu-basic", "--timeout", "60m", "--scheduling-timeout", "10m",
            "--attempts", "1", "--network-group", "msa-baseline-a",
            "--env", "MSA_SERVER_JOB_ID=<server-job-id>",
            "--env", "MSA_RUN_ID=<controller-generated-run-id>",
            "--secrets-file", "<evaluator-secrets-file>",
            "--env", "MSA_OUTPUT_BUCKET_ID=synthetic-owner/synthetic-output",
            f"{TEST_ENV['MSA_EVALUATOR_IMAGE_REPOSITORY']}@sha256:{'b' * 64}", "--", "bash", "-lc",
            'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
            "--evaluation-bucket-id synthetic-owner/synthetic-eval --evaluation-prefix "
            f"{INPUT_BUNDLE_PREFIX} --output-bucket-id synthetic-owner/synthetic-output --output-prefix {OUTPUT_PREFIX} "
            '--checkpoint-kind base --seed 42 --run-id "$MSA_RUN_ID" --server-job-id "$MSA_SERVER_JOB_ID"',
        ]
        spec["hf_cli_commands"]["evaluator"] = direct_command
        image_document = spec["image_build_evidence"]["document"]
        verified_images = _issue_verified_evidence(
            image_document, spec["image_build_evidence"]["artifact_sha256"],
        )
        controller.validate_prepared_launch_spec(spec, image_evidence=verified_images)
        spec["evaluator"]["runtime_verified"] = False
        with self.assertRaisesRegex(controller.JobControlError, "runtime verification"):
            controller.validate_prepared_launch_spec(spec, image_evidence=verified_images)


class DirectBucketOwnerVerificationTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, TEST_ENV)
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def test_privacy_requires_matching_private_bucket_metadata(self):
        def run(command, **_kwargs):
            uri = command[-1]
            return SimpleNamespace(stdout=json.dumps({
                "id": uri.removeprefix("hf://buckets/"), "private": True,
            }))

        controller.verify_direct_bucket_privacy(INPUT_URI, OUTPUT_URI, run=run)
        with self.assertRaisesRegex(controller.JobControlError, "private status"):
            controller.verify_direct_bucket_privacy(
                INPUT_URI, OUTPUT_URI,
                run=lambda command, **_kwargs: SimpleNamespace(stdout=json.dumps({
                    "id": command[-1].removeprefix("hf://buckets/"), "private": False,
                })),
            )

    def test_completed_result_is_downloaded_and_verified_independently(self):
        payloads = {
            "baseline_a_results.json": json.dumps(_persisted_result(), sort_keys=True).encode(),
            "baseline_a_report.md": b"# Synthetic aggregate report\n",
        }
        hashes = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
        marker = {
            "schema_version": "msa.baseline-a-persisted-results/1.0", "run_id": RUN_ID,
            "split": "validation", "status": "COMPLETE", "expected_case_count": 42,
            "completed_case_count": 42, "unprocessed_case_count": 0,
            "remote_prefix": f"{OUTPUT_PREFIX}/{RUN_ID}", "files_sha256": hashes,
        }

        def run(command, **_kwargs):
            remote_uri, local_path = command[-2:]
            name = remote_uri.rsplit("/", 1)[1]
            self.assertEqual(remote_uri, f"{OUTPUT_URI}/{OUTPUT_PREFIX}/{RUN_ID}/{name}")
            Path(local_path).write_bytes(payloads[name])
            return SimpleNamespace(stdout="")

        result = controller.verify_direct_bucket_results(
            job_id=JOB_ID, inspected_job_id=JOB_ID,
            expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID, job_status="COMPLETED",
            log_text=controller.DIRECT_RESULT_MARKER + json.dumps(marker),
            private_io=direct_private_io(), run=run,
        )
        self.assertEqual(result["verified_case_count"], 42)
        self.assertEqual(result["files_sha256"], hashes)

    def test_noncompleted_job_wrong_run_wrong_path_and_hash_mismatch_fail_closed(self):
        marker = {
            "schema_version": "msa.baseline-a-persisted-results/1.0", "run_id": RUN_ID,
            "split": "validation", "status": "COMPLETE", "expected_case_count": 42,
            "completed_case_count": 42, "unprocessed_case_count": 0,
            "remote_prefix": f"{OUTPUT_PREFIX}/{RUN_ID}",
            "files_sha256": {"baseline_a_results.json": "0" * 64, "baseline_a_report.md": "1" * 64},
        }
        log = controller.DIRECT_RESULT_MARKER + json.dumps(marker)
        with self.assertRaisesRegex(controller.JobControlError, "COMPLETED"):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id=JOB_ID,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID,
                job_status="SUCCEEDED", log_text=log, private_io=direct_private_io(),
            )
        with self.assertRaisesRegex(controller.JobControlError, "exact submitted evaluator job"):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id="1" * 24,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID,
                job_status="COMPLETED", log_text=log, private_io=direct_private_io(),
            )
        marker["run_id"] = "msa-baseline-a-" + "b" * 32
        with self.assertRaises(controller.JobControlError):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id=JOB_ID,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID, job_status="COMPLETED",
                log_text=controller.DIRECT_RESULT_MARKER + json.dumps(marker),
                private_io=direct_private_io(),
            )
        marker["run_id"] = RUN_ID
        marker["remote_prefix"] = "another-run"
        with self.assertRaises(controller.JobControlError):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id=JOB_ID,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID, job_status="COMPLETED",
                log_text=controller.DIRECT_RESULT_MARKER + json.dumps(marker),
                private_io=direct_private_io(),
            )

    def test_missing_or_mismatched_remote_readback_fails(self):
        result_data = json.dumps(_persisted_result(), sort_keys=True).encode()
        report_data = b"# Synthetic aggregate report\n"
        marker = {
            "schema_version": "msa.baseline-a-persisted-results/1.0", "run_id": RUN_ID,
            "split": "validation", "status": "COMPLETE", "expected_case_count": 42,
            "completed_case_count": 42, "unprocessed_case_count": 0,
            "remote_prefix": f"{OUTPUT_PREFIX}/{RUN_ID}",
            "files_sha256": {
                "baseline_a_results.json": hashlib.sha256(result_data).hexdigest(),
                "baseline_a_report.md": hashlib.sha256(report_data).hexdigest(),
            },
        }
        log = controller.DIRECT_RESULT_MARKER + json.dumps(marker)
        calls = 0

        def missing(command, **_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                Path(command[-1]).write_bytes(report_data)
            else:
                raise FileNotFoundError("synthetic missing remote report")

        with self.assertRaisesRegex(controller.JobControlError, "readback failed"):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id=JOB_ID,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID,
                job_status="COMPLETED", log_text=log, private_io=direct_private_io(), run=missing,
            )

        def wrong_hash(command, **_kwargs):
            Path(command[-1]).write_bytes(b"different bytes")

        with self.assertRaisesRegex(controller.JobControlError, "hash"):
            controller.verify_direct_bucket_results(
                job_id=JOB_ID, inspected_job_id=JOB_ID,
                expected_server_job_id="abcdefabcdefabcdefabcdef", run_id=RUN_ID,
                job_status="COMPLETED", log_text=log, private_io=direct_private_io(), run=wrong_hash,
            )


if __name__ == "__main__":
    unittest.main()
