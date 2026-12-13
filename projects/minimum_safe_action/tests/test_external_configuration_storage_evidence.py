"""Synthetic tests for external deployment configuration and remote storage evidence."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import baseline_a_job
from projects.minimum_safe_action.schema import ValidationError
from projects.minimum_safe_action.validation_bundle import (
    STORAGE_VALIDATION_CHECKS,
    STORAGE_VERIFIED_STATUS,
    V4_EVALUATION_OBJECTS,
    _build_job_spec,
    validate_external_configuration,
    validate_storage_bucket_configuration,
)


CONFIG = {
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-input",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
}
STORAGE_CONFIG = {
    "MSA_INPUT_BUCKET_URI": CONFIG["MSA_INPUT_BUCKET_URI"],
    "MSA_OUTPUT_BUCKET_URI": CONFIG["MSA_OUTPUT_BUCKET_URI"],
}
RUN_ID = "msa-baseline-a-" + "a" * 32
JOB_ID = "0" * 24


def _synthetic_spec(storage_evidence=None, *, execution_mode="mount"):
    return _build_job_spec(
        model_input_sha256="a" * 64,
        evaluator_sha256="b" * 64,
        code_hashes={},
        harness_fingerprint="c" * 64,
        tokenizer_hashes={},
        server_hash="d" * 64,
        controller_hash="e" * 64,
        source_metadata={
            "source_version_identifier": "synthetic-source",
            "source_input_sha256": "f" * 64,
            "manifest_digest": "1" * 64,
            "generation_seed": 1,
            "candidate_count": 1,
            "validation_candidate_count": 1,
            "eligible_validation_count": 1,
            "ineligible_validation_count": 0,
            "split_counts": {"train": 0, "validation": 1, "test": 0},
            "eligible_counts": {"train": 0, "validation": 1, "test": 0},
        },
        validation_categories=["synthetic"],
        categories_without_validation=[],
        storage_evidence=storage_evidence,
        execution_mode=execution_mode,
    )


def _probe(root: Path, *, output_uri: str | None = None) -> tuple[dict, Path, Path]:
    input_path = root / "synthetic-input.bin"
    input_path.write_bytes(b"synthetic-only-input")
    output = root / "output"
    environment = {**STORAGE_CONFIG, "HF_JOB_ID": JOB_ID}
    if output_uri is not None:
        environment["MSA_OUTPUT_BUCKET_URI"] = output_uri
    with patch.dict(os.environ, environment, clear=True), patch.object(
        baseline_a_job, "_input_mount_is_read_only", return_value=True,
    ):
        report = baseline_a_job.run_storage_mount_probe(
            input_path,
            output,
            run_id=RUN_ID,
            expected_input_sha256=hashlib.sha256(input_path.read_bytes()).hexdigest(),
        )
    run_root = output / RUN_ID
    return report, run_root / "storage-probe-report.json", run_root / "write-readback-probe.bin"


class ExternalConfigurationTests(unittest.TestCase):
    def test_missing_or_malformed_configuration_fails_closed(self):
        with patch.dict(os.environ, {key: "" for key in CONFIG}, clear=True):
            with self.assertRaises(ValidationError):
                validate_external_configuration()
            with self.assertRaises(ValidationError):
                _synthetic_spec()
        for key, value in (
            ("MSA_SERVER_IMAGE_REPOSITORY", "cr.hf.co/synthetic-owner/repo:latest"),
            ("MSA_EVALUATOR_IMAGE_REPOSITORY", "cr.hf.co/synthetic-owner/repo@sha256:bad"),
            ("MSA_INPUT_BUCKET_URI", "hf://buckets/synthetic-owner/input/"),
            ("MSA_OUTPUT_BUCKET_URI", "hf://buckets/synthetic-owner/output?x=1"),
            ("MSA_REGISTRY_USERNAME", "synthetic-owner;echo-bad"),
        ):
            environment = dict(CONFIG)
            environment[key] = value
            with self.subTest(key=key), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValidationError):
                    validate_external_configuration()

    def test_valid_synthetic_configuration_propagates_to_job_spec(self):
        with patch.dict(os.environ, CONFIG, clear=True):
            config = validate_external_configuration()
            spec = _synthetic_spec()
        self.assertEqual(spec["runtime_configuration"], config)
        self.assertTrue(spec["serving"]["image"].startswith(CONFIG["MSA_SERVER_IMAGE_REPOSITORY"] + "@"))
        self.assertTrue(spec["evaluator"]["image"].startswith(CONFIG["MSA_EVALUATOR_IMAGE_REPOSITORY"] + "@"))
        self.assertEqual(spec["private_io"]["input_storage"]["bucket_uri"], CONFIG["MSA_INPUT_BUCKET_URI"])
        self.assertEqual(spec["private_io"]["output_storage"]["bucket_uri"], CONFIG["MSA_OUTPUT_BUCKET_URI"])
        self.assertEqual(set(config), {"server_repository", "evaluator_repository", "input_bucket_uri", "output_bucket_uri", "registry_username"})

    def test_direct_bucket_mode_is_explicit_pinned_and_evaluator_only(self):
        with patch.dict(os.environ, CONFIG, clear=True):
            spec = _synthetic_spec(execution_mode="direct_bucket_api")
        direct = spec["private_io"]["direct_bucket_configuration"]
        self.assertEqual(spec["execution_mode"], "direct_bucket_api")
        self.assertEqual(direct["evaluation_split"], "validation")
        self.assertEqual(direct["expected_count"], 42)
        self.assertEqual(direct["file_sha256"], V4_EVALUATION_OBJECTS)
        self.assertEqual(spec["private_io"]["evaluator_job_mounts"], [])
        self.assertEqual(spec["private_io"]["server_job_mounts"], [])
        self.assertIn("--secrets-file", spec["hf_cli_commands"]["evaluator"])
        self.assertNotIn("--secrets-file", spec["hf_cli_commands"]["server"])
        self.assertTrue(all(value is None for value in (
            spec["private_io"]["input_storage"]["mount_path"],
            spec["private_io"]["output_storage"]["mount_path"],
        )))
        self.assertEqual(spec["private_io"]["storage_status"], "DIRECT_BUCKET_RUNTIME_VERIFICATION_REQUIRED")
        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGES_REQUIRED")

    def test_storage_configuration_needs_only_two_valid_distinct_bucket_uris(self):
        with patch.dict(os.environ, STORAGE_CONFIG, clear=True):
            self.assertEqual(
                validate_storage_bucket_configuration(),
                {
                    "input_bucket_uri": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"],
                    "output_bucket_uri": STORAGE_CONFIG["MSA_OUTPUT_BUCKET_URI"],
                },
            )

        invalid_environments = (
            {},
            {"MSA_INPUT_BUCKET_URI": "", "MSA_OUTPUT_BUCKET_URI": STORAGE_CONFIG["MSA_OUTPUT_BUCKET_URI"]},
            {"MSA_INPUT_BUCKET_URI": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"], "MSA_OUTPUT_BUCKET_URI": "invalid"},
            {"MSA_INPUT_BUCKET_URI": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"], "MSA_OUTPUT_BUCKET_URI": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"]},
        )
        for environment in invalid_environments:
            with self.subTest(environment=environment), patch.dict(os.environ, environment, clear=True):
                with self.assertRaises(ValidationError):
                    validate_storage_bucket_configuration()

    def test_storage_consumers_fail_closed_before_external_calls_on_invalid_buckets(self):
        bad_configurations = (
            {},
            {"MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/input/", "MSA_OUTPUT_BUCKET_URI": STORAGE_CONFIG["MSA_OUTPUT_BUCKET_URI"]},
            {"MSA_INPUT_BUCKET_URI": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"], "MSA_OUTPUT_BUCKET_URI": STORAGE_CONFIG["MSA_INPUT_BUCKET_URI"]},
        )
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "synthetic-input.bin"
            input_path.write_bytes(b"synthetic-only")
            for environment in bad_configurations:
                with self.subTest(environment=environment), patch.dict(
                    os.environ, {**environment, "HF_JOB_ID": JOB_ID}, clear=True,
                ), patch.object(baseline_a_job.subprocess, "run") as command:
                    with self.assertRaises(RuntimeError):
                        baseline_a_job.finalize_storage_validation(run_id=RUN_ID, expected_job_id=JOB_ID)
                    command.assert_not_called()

                with self.subTest(probe_environment=environment), patch.dict(
                    os.environ, {**environment, "HF_JOB_ID": JOB_ID}, clear=True,
                ):
                    with self.assertRaises(RuntimeError):
                        baseline_a_job.run_storage_mount_probe(
                            input_path, Path(directory) / "synthetic-output",
                            run_id=RUN_ID, expected_input_sha256=hashlib.sha256(b"synthetic-only").hexdigest(),
                        )


class RemoteStorageEvidenceTests(unittest.TestCase):
    def _finalize(self, mock, *, run_id=RUN_ID, expected_job_id=JOB_ID, config=CONFIG):
        with patch.dict(os.environ, {**config, "HF_JOB_ID": JOB_ID}, clear=True):
            with patch.object(baseline_a_job.subprocess, "run", side_effect=mock):
                return baseline_a_job.finalize_storage_validation(
                    run_id=run_id, expected_job_id=expected_job_id,
                )

    def _mock_hf(
        self, report_path: Path, probe_path: Path, *, job_status="COMPLETED", missing=None,
        omit_download=None, inspected_job_id=JOB_ID, private=True,
    ):
        calls = []

        def run(command, **kwargs):
            calls.append(command)
            if command[:4] == ["hf", "jobs", "inspect", "--json"]:
                result = [{"id": inspected_job_id, "status": {"stage": job_status}}]
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps(result), stderr="")
            if command[:4] == ["hf", "buckets", "info", "--json"]:
                bucket_id = command[4].removeprefix("hf://buckets/")
                return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"id": bucket_id, "private": private}), stderr="")
            if command[:3] == ["hf", "buckets", "cp"]:
                source, destination = command[3], Path(command[4])
                if missing == source:
                    raise subprocess.CalledProcessError(1, command)
                if omit_download == source:
                    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
                source_path = report_path if source.endswith("storage-probe-report.json") else probe_path
                shutil.copyfile(source_path, destination)
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected command prefix: {command[:3]}")

        return calls, run

    def test_probe_requires_provider_job_identity_and_never_claims_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "synthetic.bin"
            input_path.write_bytes(b"synthetic")
            with patch.dict(os.environ, {**CONFIG, "HF_JOB_ID": ""}, clear=True), patch.object(
                baseline_a_job, "_input_mount_is_read_only", return_value=True,
            ):
                with self.assertRaisesRegex(RuntimeError, "Hugging Face Jobs ID"):
                    baseline_a_job.run_storage_mount_probe(
                        input_path, Path(directory) / "out", run_id=RUN_ID,
                        expected_input_sha256=hashlib.sha256(b"synthetic").hexdigest(),
                    )

    def test_remote_retrieval_requires_completed_job_and_exact_remote_objects(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, report_path, probe_path = _probe(root)
            calls, mock = self._mock_hf(report_path, probe_path)
            evidence = self._finalize(mock)
            report = evidence.report
            with patch.dict(os.environ, CONFIG, clear=True):
                bundle_spec = _synthetic_spec(storage_evidence=evidence)
                self.assertEqual(bundle_spec["private_io"]["storage_status"], STORAGE_VERIFIED_STATUS)
                with self.assertRaisesRegex(ValidationError, "successful owner-session finalization"):
                    _synthetic_spec(storage_evidence=report)
            self.assertEqual(report["status"], STORAGE_VERIFIED_STATUS)
            self.assertEqual(report["job_status"], "COMPLETED")
            self.assertEqual(report["evidence_source"], "owner_session_hf_cli")
            self.assertEqual(report["retrieval_method"], "hf buckets cp")
            self.assertIn("not cryptographic proof", report["trust_limitation"])
            self.assertEqual(report["remote_probe_report_uri"], CONFIG["MSA_OUTPUT_BUCKET_URI"] + f"/baseline-a/storage-validation/{RUN_ID}/storage-probe-report.json")
            self.assertEqual(report["remote_probe_binary_uri"], CONFIG["MSA_OUTPUT_BUCKET_URI"] + f"/baseline-a/storage-validation/{RUN_ID}/write-readback-probe.bin")
            self.assertEqual(report["hashes"]["post_job_readback_sha256"], report["downloaded_binary_sha256"])
            self.assertTrue(all(report["checks"][key] is True for key in STORAGE_VALIDATION_CHECKS))
            cp_calls = [call for call in calls if call[:3] == ["hf", "buckets", "cp"]]
            self.assertEqual(len(cp_calls), 2)
            self.assertEqual(
                [call[3] for call in cp_calls],
                [report["remote_probe_report_uri"], report["remote_probe_binary_uri"]],
            )
            self.assertTrue(all(Path(call[4]).parent.name.startswith("msa-storage-finalize-") for call in cp_calls))
            self.assertEqual(Path(cp_calls[0][4]).parent, Path(cp_calls[1][4]).parent)
            self.assertEqual(calls[0], ["hf", "jobs", "inspect", "--json", JOB_ID])
            self.assertEqual(calls[0][4], JOB_ID)

    def test_finalization_succeeds_without_image_or_registry_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            _, mock = self._mock_hf(report_path, probe_path)
            evidence = self._finalize(mock, config=STORAGE_CONFIG)
        self.assertEqual(evidence.report["status"], STORAGE_VERIFIED_STATUS)

    def test_bucket_privacy_and_report_path_mismatches_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            _, mock = self._mock_hf(report_path, probe_path, private=False)
            with self.assertRaisesRegex(RuntimeError, "privacy is not confirmed"):
                self._finalize(mock, config=STORAGE_CONFIG)

        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            report = json.loads(report_path.read_text(encoding="utf-8"))
            report["probe_report_bucket_path"] = f"baseline-a/storage-validation/{RUN_ID}/wrong.json"
            report_path.write_text(json.dumps(report), encoding="utf-8")
            _, mock = self._mock_hf(report_path, probe_path)
            with self.assertRaisesRegex(RuntimeError, "incomplete or inconsistent"):
                self._finalize(mock, config=STORAGE_CONFIG)

    def test_invalid_run_id_and_successful_download_without_file_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            calls, mock = self._mock_hf(report_path, probe_path)
            with self.assertRaisesRegex(RuntimeError, "run identifier"):
                self._finalize(mock, run_id="../escape")
            self.assertEqual(calls, [])

        for object_name in ("storage-probe-report.json", "write-readback-probe.bin"):
            with tempfile.TemporaryDirectory() as directory:
                _, report_path, probe_path = _probe(Path(directory))
                remote_object = CONFIG["MSA_OUTPUT_BUCKET_URI"] + f"/baseline-a/storage-validation/{RUN_ID}/{object_name}"
                _, mock = self._mock_hf(report_path, probe_path, omit_download=remote_object)
                with self.subTest(object_name=object_name), self.assertRaisesRegex(RuntimeError, "missing or malformed"):
                    self._finalize(mock)

    def test_noncompleted_jobs_and_failed_or_missing_downloads_never_verify(self):
        for status in ("RUNNING", "ERROR", "FAILED", "CANCELED", "DELETED"):
            with tempfile.TemporaryDirectory() as directory:
                _, report_path, probe_path = _probe(Path(directory))
                _, mock = self._mock_hf(report_path, probe_path, job_status=status)
                with self.subTest(status=status):
                    with self.assertRaisesRegex(RuntimeError, "COMPLETED"):
                        self._finalize(mock)
        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            expected = CONFIG["MSA_OUTPUT_BUCKET_URI"] + f"/baseline-a/storage-validation/{RUN_ID}/write-readback-probe.bin"
            _, mock = self._mock_hf(report_path, probe_path, missing=expected)
            with self.assertRaisesRegex(RuntimeError, "download failed"):
                self._finalize(mock)

    def test_wrong_bucket_job_or_hash_and_local_match_without_remote_retrieval_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, report_path, probe_path = _probe(root)
            wrong_input = "hf://buckets/synthetic-owner/wrong-input"
            wrong_output = "hf://buckets/synthetic-owner/wrong-output"
            _, mock = self._mock_hf(report_path, probe_path)
            for key, value in (("MSA_INPUT_BUCKET_URI", wrong_input), ("MSA_OUTPUT_BUCKET_URI", wrong_output)):
                mismatched_config = {**CONFIG, key: value}
                with self.subTest(bucket_key=key), self.assertRaisesRegex(RuntimeError, "incomplete or inconsistent"):
                    self._finalize(mock, config=mismatched_config)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, report_path, probe_path = _probe(root)
            original = json.loads(report_path.read_text(encoding="utf-8"))
            original["job_id"] = "1" * 24
            report_path.write_text(json.dumps(original), encoding="utf-8")
            _, mock = self._mock_hf(report_path, probe_path)
            with self.assertRaisesRegex(RuntimeError, "incomplete or inconsistent"):
                self._finalize(mock)

        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            _, mock = self._mock_hf(report_path, probe_path, inspected_job_id="1" * 24)
            with self.assertRaisesRegex(RuntimeError, "exact COMPLETED job"):
                self._finalize(mock)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, report_path, probe_path = _probe(root)
            probe_path.write_bytes(b"wrong probe bytes")
            _, mock = self._mock_hf(report_path, probe_path)
            with self.assertRaisesRegex(RuntimeError, "hashes differ"):
                self._finalize(mock)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, report_path, probe_path = _probe(root)
            with self.assertRaises(TypeError):
                baseline_a_job.finalize_storage_validation(report_path, probe_path)  # type: ignore[call-arg]

    def test_owner_privacy_and_scope_observations_are_separate_from_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            _, report_path, probe_path = _probe(Path(directory))
            _, mock = self._mock_hf(report_path, probe_path)
            evidence = self._finalize(mock)
            report = evidence.report
        self.assertEqual(report["owner_observations"]["input_privacy"]["method"], "hf buckets info --json")
        self.assertEqual(report["owner_observations"]["output_privacy"]["status"], "OWNER_OBSERVED_PRIVATE")
        self.assertEqual(report["owner_observations"]["dedicated_scope"]["status"], "OWNER_OBSERVED_SEPARATE_BUCKETS")
        self.assertIn("ACL or credential isolation is not established", report["owner_observations"]["dedicated_scope"]["method"])
        self.assertTrue(report["checks"]["output_persistence_after_termination_verified"])
        self.assertNotIn("input_private_verified", report["owner_observations"])
