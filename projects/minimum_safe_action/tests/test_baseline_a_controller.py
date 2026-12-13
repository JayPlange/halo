"""Synthetic safeguards for the Baseline A launch controller."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from projects.minimum_safe_action import baseline_a_controller as controller
from projects.minimum_safe_action.image_build.image_evidence import _issue_verified_evidence
from projects.minimum_safe_action.evaluation_harness import EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, SCORING_VERSION, SIMULATOR_VERSION
from projects.minimum_safe_action.validation_bundle import (
    _issue_finalized_storage_evidence, validate_external_configuration,
)


TEST_EXTERNAL_CONFIG = {
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-v4-input",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
}
os.environ.update(TEST_EXTERNAL_CONFIG)
SERVER_DIGEST = "sha256:" + "a" * 64
EVALUATOR_DIGEST = "sha256:" + "b" * 64
SERVER_IMAGE = f"{TEST_EXTERNAL_CONFIG['MSA_SERVER_IMAGE_REPOSITORY']}@{SERVER_DIGEST}"
EVALUATOR_IMAGE = f"{TEST_EXTERNAL_CONFIG['MSA_EVALUATOR_IMAGE_REPOSITORY']}@{EVALUATOR_DIGEST}"
PREPARATION_ROOT = controller.PREPARATION_MOUNT_ROOT
SYNTHETIC_INPUT = "hf://buckets/synthetic-owner/synthetic-v4-input"
SYNTHETIC_OUTPUT = "hf://buckets/synthetic-owner/synthetic-output"
SYNTHETIC_JOB_ID = "0123456789abcdef01234567"


def _storage_validation_report(*, checks=None, hash_overrides=None, **overrides):
    report = {
        "schema_version": controller.STORAGE_VALIDATION_SCHEMA,
        "provider": "huggingface_jobs",
        "status": "OWNER_SESSION_REMOTE_READBACK_VERIFIED",
        "job_id": SYNTHETIC_JOB_ID,
        "run_id": "msa-baseline-a-" + "c" * 32,
        "job_status": "COMPLETED",
        "verified_by": "synthetic-owner-review",
        "verified_at_utc": "2026-12-12T00:00:00Z",
        "evidence_source": "owner_session_hf_cli",
        "retrieval_method": "hf buckets cp",
        "trust_limitation": controller.STORAGE_TRUST_LIMITATION,
        "job_id_source": "owner-recorded hf jobs run response matched by hf jobs inspect",
        "retrieved_at_utc": "2026-12-12T00:00:00Z",
        "remote_probe_report_uri": SYNTHETIC_OUTPUT + "/baseline-a/storage-validation/msa-baseline-a-" + "c" * 32 + "/storage-probe-report.json",
        "remote_probe_binary_uri": SYNTHETIC_OUTPUT + "/baseline-a/storage-validation/msa-baseline-a-" + "c" * 32 + "/write-readback-probe.bin",
        "downloaded_report_sha256": "d" * 64,
        "downloaded_binary_sha256": "b" * 64,
        "owner_observations": {
            "input_privacy": {"status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": SYNTHETIC_INPUT},
            "output_privacy": {"status": "OWNER_OBSERVED_PRIVATE", "method": "hf buckets info --json", "bucket_uri": SYNTHETIC_OUTPUT},
            "dedicated_scope": {
                "status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
                "method": "distinct bucket roots only; provider ACL or credential isolation is not established",
            },
        },
        "input_bucket_uri": SYNTHETIC_INPUT,
        "input_mount_path": controller.INPUT_MOUNT_PATH,
        "input_mode": "ro",
        "output_bucket_uri": SYNTHETIC_OUTPUT,
        "output_mount_path": controller.OUTPUT_MOUNT_PATH,
        "output_mode": "rw",
        "checks": {name: True for name in controller.STORAGE_VALIDATION_CHECKS},
        "hashes": {
            "input_sha256": "a" * 64,
            "output_probe_sha256": "b" * 64,
            "job_readback_sha256": "b" * 64,
            "post_job_readback_sha256": "b" * 64,
        },
    }
    if checks:
        report["checks"].update(checks)
    if hash_overrides:
        report["hashes"].update(hash_overrides)
    report.update(overrides)
    return report
EVALUATOR_MOUNTS = [
    f"{SYNTHETIC_INPUT}:{controller.INPUT_MOUNT_PATH}:ro",
    f"{SYNTHETIC_OUTPUT}:{controller.OUTPUT_MOUNT_PATH}:rw",
]
EVALUATOR_COMMAND = (
    'exec python /opt/msa/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
    '--input /msa/input/baseline_a_preparation_v4/model_input_bundle/requests.jsonl '
    '--oracles /msa/input/baseline_a_preparation_v4/evaluator_private/records.jsonl '
    '--index /msa/input/baseline_a_preparation_v4/evaluator_private/index.json --run-id "$MSA_RUN_ID" '
    '--server-job-id "$MSA_SERVER_JOB_ID"'
)


def _server_command(image: str = SERVER_IMAGE) -> list[str]:
    return [
        "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-server",
        "--flavor", "l4x1", "--timeout", "60m", "--scheduling-timeout", "10m",
        "--attempts", "1", "--network-group", "msa-baseline-a", "--network-alias", "vllm",
        image, "--", "python3", "/opt/msa/baseline_a_server.py",
    ]


def _evaluator_command(image: str = EVALUATOR_IMAGE) -> list[str]:
    values = [
        "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-evaluator",
        "--flavor", "cpu-basic", "--timeout", "60m", "--scheduling-timeout", "10m",
        "--attempts", "1", "--network-group", "msa-baseline-a",
    ]
    for mount in EVALUATOR_MOUNTS:
        values.extend(["-v", mount])
    values.extend([
        "--env", "MSA_SERVER_JOB_ID=<server-job-id>",
        "--env", "MSA_RUN_ID=<controller-generated-run-id>",
        image, "--", "bash", "-lc", EVALUATOR_COMMAND,
    ])
    return values


def _prepared_spec(*, storage_report=None) -> dict:
    image_document = {
        "images": {
            "serving": {"image_reference": SERVER_IMAGE, "image_digest": SERVER_DIGEST},
            "evaluator": {"image_reference": EVALUATOR_IMAGE, "image_digest": EVALUATOR_DIGEST},
        },
    }
    return {
        "status": "PREPARED_NOT_LAUNCHED",
        "execution_mode": "mount",
        "dataset": {
            "dataset_identifier": controller.PILOT_DATASET_IDENTIFIER,
            "split": "validation",
            "clean_example_count": controller.EXPECTED_VALIDATION_COUNT,
            "eligibility_manifest_sha256": "1" * 64,
            "model_input_bundle_sha256": "2" * 64,
            "evaluator_bundle_sha256": "3" * 64,
        },
        "serving": {
            "image": SERVER_IMAGE,
            "image_digest": SERVER_DIGEST,
            "image_digest_status": "VERIFIED",
            "entrypoint_verified": True,
            "derived_image_entrypoint": ["/bin/sh", "-c", 'exec "$@"', "--"],
        },
        "evaluator": {
            "image": EVALUATOR_IMAGE,
            "image_digest": EVALUATOR_DIGEST,
            "image_digest_status": "VERIFIED",
            "runtime_verified": True,
            "evaluation_schema_version": EVALUATION_SCHEMA_VERSION,
            "harness_version": EVALUATOR_VERSION,
            "simulator_version": SIMULATOR_VERSION,
            "scoring_version": SCORING_VERSION,
        },
        "image_build_evidence": {
            "document": image_document,
            "artifact_sha256": "9" * 64,
        },
        "private_io": {
            "execution_mode": "mount",
            "direct_bucket_configuration": None,
            "preparation_root": PREPARATION_ROOT,
            "storage_status": "OWNER_SESSION_REMOTE_READBACK_VERIFIED",
            "input_storage": {
                "bucket_uri": SYNTHETIC_INPUT,
                "prefix": "baseline_a_preparation_v4",
                "mount_path": controller.INPUT_MOUNT_PATH,
                "mode": "ro",
            "privacy_status": "OWNER_OBSERVED_PRIVATE",
            "bucket_scope_status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
                "dataset_identifier": "pilot_240_v4",
                "bundle_identifier": "baseline_a_preparation_v4",
            },
            "output_storage": {
                "bucket_uri": SYNTHETIC_OUTPUT,
                "prefix": "baseline-a/runs",
                "mount_path": controller.OUTPUT_MOUNT_PATH,
                "mode": "rw",
            "privacy_status": "OWNER_OBSERVED_PRIVATE",
            "bucket_scope_status": "OWNER_OBSERVED_SEPARATE_BUCKETS",
            },
            "storage_verification": {
                "status": "OWNER_SESSION_REMOTE_READBACK_VERIFIED",
                "report": storage_report or _storage_validation_report(),
            },
            "evaluator_job_mounts": [
                {"source": SYNTHETIC_INPUT, "target": controller.INPUT_MOUNT_PATH, "mode": "ro"},
                {"source": SYNTHETIC_OUTPUT, "target": controller.OUTPUT_MOUNT_PATH, "mode": "rw"},
            ],
            "server_job_mounts": [],
        },
        "identity": {
            "output_bucket_id": SYNTHETIC_OUTPUT,
            "storage_validation_job_id": SYNTHETIC_JOB_ID,
            "storage_validation_job_id_source": "Owner-recorded exact ID returned by hf jobs run; supplied again to finalization and controller for exact inspection.",
        },
        "hf_cli_commands": {"server": _server_command(), "evaluator": _evaluator_command()},
        "runtime_configuration": validate_external_configuration(),
    }


def _validate_spec(spec):
    """Supply a synthetic finalized result for tests of downstream validation."""
    if not isinstance(spec, dict):
        return controller.validate_prepared_launch_spec(spec)
    wrapper = spec.get("private_io", {}).get("storage_verification", {})
    report = wrapper.get("report") if isinstance(wrapper, dict) else None
    evidence = _issue_finalized_storage_evidence(report) if isinstance(report, dict) else None
    image_record = spec.get("image_build_evidence")
    image_evidence = (
        _issue_verified_evidence(image_record["document"], image_record["artifact_sha256"])
        if isinstance(image_record, dict) else None
    )
    return controller.validate_prepared_launch_spec(
        spec, storage_evidence=evidence, image_evidence=image_evidence,
    )


def _test_storage_evidence():
    return _issue_finalized_storage_evidence(_storage_validation_report())


class PreparedLaunchSpecTests(unittest.TestCase):
    def test_synthetic_prepared_spec_is_accepted(self):
        _validate_spec(_prepared_spec())

    def test_fabricated_structural_report_without_finalizer_result_is_rejected(self):
        spec = _prepared_spec()
        self.assertEqual(
            spec["private_io"]["storage_verification"]["report"]["status"],
            "OWNER_SESSION_REMOTE_READBACK_VERIFIED",
        )
        image_record = spec["image_build_evidence"]
        image_evidence = _issue_verified_evidence(image_record["document"], image_record["artifact_sha256"])
        with self.assertRaisesRegex(controller.JobControlError, "successful owner-session finalization"):
            controller.validate_prepared_launch_spec(spec, image_evidence=image_evidence)

    def test_caller_supplied_image_evidence_dictionary_is_not_accepted(self):
        spec = _prepared_spec()
        with self.assertRaisesRegex(controller.JobControlError, "GitHub workflow artifact"):
            controller.validate_prepared_launch_spec(spec)

    def test_missing_configuration_or_changed_configuration_blocks_validation(self):
        spec = _prepared_spec()
        with patch.dict(os.environ, {key: "" for key in TEST_EXTERNAL_CONFIG}, clear=True):
            with self.assertRaisesRegex(controller.JobControlError, "external MSA configuration"):
                _validate_spec(spec)
        spec["runtime_configuration"]["output_bucket_uri"] = "hf://buckets/synthetic-owner/other-output"
        with self.assertRaisesRegex(controller.JobControlError, "differs from validated external"):
            _validate_spec(spec)

    def test_old_or_unrelated_preparation_root_is_rejected(self):
        spec = _prepared_spec()
        spec["private_io"]["preparation_root"] = "./generated/baseline_a_preparation"
        with self.assertRaisesRegex(controller.JobControlError, "preparation root"):
            _validate_spec(spec)

    def test_blocked_spec_is_rejected_without_echoing_status(self):
        spec = _prepared_spec()
        spec["status"] = "BLOCKED_DERIVED_IMAGES_AND_SEPARATE_PRIVATE_STORAGE_VERIFICATION_REQUIRED"
        with self.assertRaisesRegex(controller.JobControlError, "not launchable") as caught:
            _validate_spec(spec)
        self.assertNotIn("BLOCKED_DERIVED", str(caught.exception))

    def test_missing_serving_or_evaluator_digest_is_rejected(self):
        for name in ("serving", "evaluator"):
            with self.subTest(name=name):
                spec = _prepared_spec()
                spec[name].pop("image_digest")
                with self.assertRaises(controller.JobControlError):
                    _validate_spec(spec)

    def test_image_digest_must_match_reference(self):
        for name in ("serving", "evaluator"):
            with self.subTest(name=name):
                spec = _prepared_spec()
                spec[name]["image_digest"] = "sha256:" + "c" * 64
                with self.assertRaisesRegex(controller.JobControlError, "does not match"):
                    _validate_spec(spec)

    def test_wrong_repository_and_tag_only_reference_are_rejected(self):
        cases = (
            ("serving", "evaluator", EVALUATOR_IMAGE),
            ("serving", "tag", f"{TEST_EXTERNAL_CONFIG['MSA_SERVER_IMAGE_REPOSITORY']}:latest"),
            ("evaluator", "tag", f"{TEST_EXTERNAL_CONFIG['MSA_EVALUATOR_IMAGE_REPOSITORY']}:latest"),
        )
        for name, case, reference in cases:
            with self.subTest(name=name, case=case):
                spec = _prepared_spec()
                spec[name]["image"] = reference
                key = "server" if name == "serving" else "evaluator"
                spec["hf_cli_commands"][key] = [
                    reference if value in {SERVER_IMAGE, EVALUATOR_IMAGE} else value
                    for value in spec["hf_cli_commands"][key]
                ]
                with self.assertRaises(controller.JobControlError):
                    _validate_spec(spec)

    def test_runtime_verification_must_be_exact_true(self):
        for value in (None, False, 1, "true"):
            with self.subTest(value=value):
                spec = _prepared_spec()
                if value is None:
                    spec["evaluator"].pop("runtime_verified")
                else:
                    spec["evaluator"]["runtime_verified"] = value
                with self.assertRaisesRegex(controller.JobControlError, "runtime verification"):
                    _validate_spec(spec)

    def test_storage_verification_is_required(self):
        spec = _prepared_spec()
        spec["private_io"]["storage_verification"] = {"status": "REMOTE_STORAGE_VALIDATION_REQUIRED", "report": None}
        spec["private_io"]["storage_status"] = "REMOTE_STORAGE_VALIDATION_REQUIRED"
        with self.assertRaisesRegex(controller.JobControlError, "storage status must reflect"):
            _validate_spec(spec)

    def test_completed_job_report_must_bind_exact_mounts_and_roots(self):
        for field, value in (
            ("input_bucket_uri", "hf://buckets/synthetic-owner/other-input"),
            ("output_bucket_uri", "hf://buckets/synthetic-owner/other-output"),
            ("input_mode", "rw"),
            ("output_mode", "ro"),
        ):
            with self.subTest(field=field):
                report = _storage_validation_report(**{field: value})
                with self.assertRaisesRegex(controller.JobControlError, "incomplete or inconsistent"):
                    _validate_spec(_prepared_spec(storage_report=report))

        report = _storage_validation_report(trust_limitation="Owner-session evidence is cryptographic proof.")
        with self.assertRaisesRegex(controller.JobControlError, "incomplete or inconsistent"):
            _validate_spec(_prepared_spec(storage_report=report))

    def test_failed_checks_and_hash_mismatches_are_rejected(self):
        for check in controller.STORAGE_VALIDATION_CHECKS:
            with self.subTest(check=check):
                report = _storage_validation_report(checks={check: False})
                with self.assertRaisesRegex(controller.JobControlError, "incomplete or inconsistent"):
                    _validate_spec(_prepared_spec(storage_report=report))
        report = _storage_validation_report(hash_overrides={"post_job_readback_sha256": "c" * 64})
        with self.assertRaisesRegex(controller.JobControlError, "incomplete or inconsistent"):
            _validate_spec(_prepared_spec(storage_report=report))

    def test_storage_validation_job_identity_is_bound(self):
        spec = _prepared_spec()
        spec["identity"]["storage_validation_job_id"] = "fedcba9876543210fedcba98"
        with self.assertRaisesRegex(controller.JobControlError, "validation job do not match"):
            _validate_spec(spec)

    def test_same_input_and_output_bucket_is_rejected(self):
        spec = _prepared_spec()
        private_io = spec["private_io"]
        private_io["output_storage"]["bucket_uri"] = SYNTHETIC_INPUT
        private_io["evaluator_job_mounts"][1]["source"] = SYNTHETIC_INPUT
        with self.assertRaisesRegex(controller.JobControlError, "storage URIs differ|separate bucket"):
            _validate_spec(spec)

    def test_missing_input_or_output_bucket_is_rejected(self):
        for section in ("input_storage", "output_storage"):
            with self.subTest(section=section):
                spec = _prepared_spec()
                spec["private_io"][section]["bucket_uri"] = None
                with self.assertRaisesRegex(controller.JobControlError, "bucket URI"):
                    _validate_spec(spec)

    def test_input_must_be_read_only_and_output_must_be_read_write(self):
        for section, mode in (("input_storage", "rw"), ("output_storage", "ro")):
            with self.subTest(section=section):
                spec = _prepared_spec()
                spec["private_io"][section]["mode"] = mode
                with self.assertRaisesRegex(controller.JobControlError, "read-only|read-write"):
                    _validate_spec(spec)

    def test_unresolved_bucket_placeholders_are_rejected(self):
        for uri in ("<input-bucket>", "hf://buckets/<owner>/<bucket>", "hf://buckets/owner/bucket?x=1"):
            with self.subTest(uri=uri):
                spec = _prepared_spec()
                spec["private_io"]["input_storage"]["bucket_uri"] = uri
                with self.assertRaises(controller.JobControlError):
                    _validate_spec(spec)

    def test_privacy_status_must_be_verified_before_launch(self):
        spec = _prepared_spec()
        spec["private_io"]["output_storage"]["privacy_status"] = "UNVERIFIED"
        with self.assertRaisesRegex(controller.JobControlError, "output must be verified private"):
            _validate_spec(spec)

    def test_wrong_dataset_split_count_or_component_version_is_rejected(self):
        cases = (
            ("dataset", "split", "test"),
            ("dataset", "clean_example_count", 126),
            ("evaluator", "harness_version", "stale"),
        )
        for section, key, value in cases:
            with self.subTest(section=section, key=key):
                spec = _prepared_spec()
                if section == "dataset":
                    spec[section][key] = value
                else:
                    spec[section][key] = value
                with self.assertRaisesRegex(controller.JobControlError, "v4 validation bundle"):
                    _validate_spec(spec)

    def test_input_bundle_and_output_prefix_are_fixed(self):
        spec = _prepared_spec()
        spec["private_io"]["input_storage"]["bundle_identifier"] = "pilot_240_v3"
        with self.assertRaisesRegex(controller.JobControlError, "v4 input"):
            _validate_spec(spec)
        spec = _prepared_spec()
        spec["private_io"]["output_storage"]["prefix"] = "other-experiment/runs"
        with self.assertRaisesRegex(controller.JobControlError, "Baseline A scope"):
            _validate_spec(spec)

    def test_private_evaluator_records_are_not_mounted_in_serving_job(self):
        spec = _prepared_spec()
        self.assertEqual(spec["private_io"]["server_job_mounts"], [])
        self.assertEqual(controller._extract_mount_arguments(_server_command()), [])
        mounts = controller._extract_mount_arguments(_evaluator_command())
        self.assertEqual(mounts, EVALUATOR_MOUNTS)
        self.assertNotIn("/msa/oracle", " ".join(_server_command()))
        self.assertNotIn("/msa/input", " ".join(_server_command()))

    def test_malformed_sections_and_unsafe_mounts_fail_closed(self):
        for spec in (None, [], {"status": "PREPARED_NOT_LAUNCHED"}):
            with self.subTest(spec_type=type(spec).__name__):
                with self.assertRaises(controller.JobControlError):
                    _validate_spec(spec)
        spec = _prepared_spec()
        spec["private_io"]["evaluator_job_mounts"][-1]["source"] = "hf://buckets/other/results"
        with self.assertRaises(controller.JobControlError):
            _validate_spec(spec)

    def test_run_id_rejects_path_traversal(self):
        safe = "msa-baseline-a-" + "1" * 32
        self.assertEqual(controller.validate_run_id(safe), safe)
        for unsafe in ("../escape", safe + "/..", "msa-baseline-a-../x", ""):
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(controller.JobControlError):
                    controller.validate_run_id(unsafe)
        with self.assertRaises(controller.JobControlError):
            controller.validate_run_id(None)

    def test_duplicate_json_keys_fail_before_hf_cli_is_constructed(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec_path = Path(temporary) / "duplicate.json"
            spec_path.write_text(
                '{"status":"BLOCKED","status":"PREPARED_NOT_LAUNCHED"}', encoding="utf-8"
            )
            with patch.object(controller, "HfJobsCli") as jobs:
                with self.assertRaisesRegex(SystemExit, "unreadable or invalid"):
                    controller.main(["--spec", str(spec_path), "--storage-validation-job-id", SYNTHETIC_JOB_ID])
                jobs.assert_not_called()

    def test_controller_job_id_must_match_owner_recorded_submission_id(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec_path = Path(temporary) / "launch.json"
            spec_path.write_text(json.dumps(_prepared_spec()), encoding="utf-8")
            with patch.object(controller, "finalize_storage_validation") as finalize:
                with self.assertRaisesRegex(SystemExit, "launch BLOCKED"):
                    controller.main([
                        "--spec", str(spec_path),
                        "--storage-validation-job-id", "f" * 24,
                    ])
            finalize.assert_not_called()

    def test_current_prepared_spec_stops_before_hf_cli_submission(self):
        path = Path("projects/minimum_safe_action/generated/baseline_a_preparation_v4/job_spec.json")
        with patch.object(controller, "HfJobsCli") as jobs:
            with self.assertRaisesRegex(SystemExit, "launch BLOCKED"):
                controller.main(["--spec", str(path), "--storage-validation-job-id", SYNTHETIC_JOB_ID])
            jobs.assert_not_called()

    def test_direct_submit_and_low_level_run_cannot_bypass_blocked_spec(self):
        blocked = _prepared_spec()
        blocked["status"] = "BLOCKED_DERIVED_IMAGES_AND_SEPARATE_PRIVATE_STORAGE_VERIFICATION_REQUIRED"
        runner = Mock()
        client = controller.HfJobsCli(executable="hf", run=runner, launch_spec=blocked)
        with self.assertRaises(controller.JobControlError):
            client.submit(_server_command())
        with self.assertRaises(controller.JobControlError):
            client._call(_server_command()[1:])
        runner.assert_not_called()

    def test_main_requires_repository_root_for_relative_mount_sources(self):
        with patch.object(Path, "cwd", return_value=Path("C:/outside-repository")):
            with self.assertRaisesRegex(SystemExit, "repository root"):
                controller.main(["--spec", "missing.json", "--storage-validation-job-id", SYNTHETIC_JOB_ID])


class ControllerCleanupTests(unittest.TestCase):
    class FakeJobs:
        def __init__(self, *, ready: bool, evaluator_status: str = "RUNNING"):
            self.ready = ready
            self.evaluator_status = evaluator_status
            self.submissions: list[list[str]] = []
            self.cancellations: list[str] = []

        def submit(self, command):
            self.submissions.append(list(command))
            return "server-job" if "msa-baseline-a-server" in command else "evaluator-job"

        def inspect(self, job_id):
            if job_id == "server-job":
                return {"status": "RUNNING"}
            return {"status": self.evaluator_status}

        def logs(self, _job_id):
            if not self.ready:
                return ""
            evidence = {
                "job_id": "server-job",
                "model_id": controller.MODEL_ID,
                "pinned_revision": controller.MODEL_REVISION,
                "resolved_revision": controller.MODEL_REVISION,
                "served_model_alias": controller.MODEL_ID,
                "readiness_check": "GET /v1/models",
            }
            return controller.READY_PREFIX + json.dumps(evidence)

        def cancel(self, job_id):
            self.cancellations.append(job_id)
            return controller.CancellationOutcome("CANCELLED")

    def test_readiness_failure_cancels_server_without_submitting_evaluator(self):
        jobs = self.FakeJobs(ready=False)
        with self.assertRaisesRegex(controller.JobControlError, "readiness timed out"):
            controller.execute_two_job_plan(
                _server_command(), _evaluator_command(), EVALUATOR_IMAGE,
                jobs=jobs, storage_configuration=_prepared_spec()["private_io"], readiness_timeout=0, monitor_timeout=1,
                storage_evidence=_test_storage_evidence(),
                clock=lambda: 0, sleep=lambda _duration: None,
            )
        self.assertEqual(len(jobs.submissions), 1)
        self.assertIn("msa-baseline-a-server", jobs.submissions[0])
        self.assertEqual(jobs.cancellations, ["server-job"])

    def test_evaluator_failure_cancels_evaluator_and_server(self):
        jobs = self.FakeJobs(ready=True, evaluator_status="FAILED")
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(controller.JobControlError, "evaluator job ended unsuccessfully"):
                controller.execute_two_job_plan(
                    _server_command(), _evaluator_command(), EVALUATOR_IMAGE,
                    jobs=jobs, storage_configuration=_prepared_spec()["private_io"], readiness_timeout=1, monitor_timeout=1,
                    storage_evidence=_test_storage_evidence(),
                    clock=lambda: 0, sleep=lambda _duration: None,
                )
        self.assertEqual(len(jobs.submissions), 2)
        self.assertIn("msa-baseline-a-server", jobs.submissions[0])
        self.assertIn("msa-baseline-a-evaluator", jobs.submissions[1])
        self.assertEqual(jobs.cancellations, ["evaluator-job", "server-job"])


if __name__ == "__main__":
    unittest.main()
