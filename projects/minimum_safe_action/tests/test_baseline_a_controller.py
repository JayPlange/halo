"""Synthetic safeguards for the Baseline A launch controller."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from projects.minimum_safe_action import baseline_a_controller as controller


SERVER_DIGEST = "sha256:" + "a" * 64
EVALUATOR_DIGEST = "sha256:" + "b" * 64
SERVER_IMAGE = f"{controller.SERVER_IMAGE_REPOSITORY}@{SERVER_DIGEST}"
EVALUATOR_IMAGE = f"{controller.EVALUATOR_IMAGE_REPOSITORY}@{EVALUATOR_DIGEST}"
SERVER_MOUNT = "./generated/baseline_a_preparation/server_package:/msa/server:ro"
EVALUATOR_MOUNTS = [
    "./generated/baseline_a_preparation/model_input_bundle:/msa/input:ro",
    "./generated/baseline_a_preparation/evaluator_private:/msa/oracle:ro",
    "./generated/baseline_a_preparation/code_package:/msa/code:ro",
    f"{controller.RUN_RESULTS_BUCKET}:/msa/output:rw",
]
EVALUATOR_COMMAND = (
    'exec python /msa/code/run_baseline_a.py --base-url "http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1" '
    '--input /msa/input/requests.jsonl --oracles /msa/oracle/records.jsonl '
    '--index /msa/oracle/index.json --run-id "$MSA_RUN_ID" '
    '--server-job-id "$MSA_SERVER_JOB_ID"'
)


def _server_command(image: str = SERVER_IMAGE) -> list[str]:
    return [
        "hf", "jobs", "run", "--detach", "--quiet", "--name", "msa-baseline-a-server",
        "--flavor", "l4x1", "--timeout", "60m", "--scheduling-timeout", "10m",
        "--attempts", "1", "--network-group", "msa-baseline-a", "--network-alias", "vllm",
        "-v", SERVER_MOUNT, image, "--", "python3", "/msa/server/baseline_a_server.py",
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


def _prepared_spec() -> dict:
    return {
        "status": "PREPARED_NOT_LAUNCHED",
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
        },
        "private_io": {
            "storage_status": "VERIFIED",
            "evaluator_job_mounts": [
                {"source": "./generated/baseline_a_preparation/model_input_bundle", "target": "/msa/input", "mode": "ro"},
                {"source": "./generated/baseline_a_preparation/evaluator_private", "target": "/msa/oracle", "mode": "ro"},
                {"source": "./generated/baseline_a_preparation/code_package", "target": "/msa/code", "mode": "ro"},
                {"source": controller.RUN_RESULTS_BUCKET, "target": "/msa/output", "mode": "rw"},
            ],
            "server_job_mounts": [
                {"source": "./generated/baseline_a_preparation/server_package", "target": "/msa/server", "mode": "ro"}
            ],
        },
        "identity": {"output_bucket_id": "halo-msa-baseline-results"},
        "hf_cli_commands": {"server": _server_command(), "evaluator": _evaluator_command()},
    }


class PreparedLaunchSpecTests(unittest.TestCase):
    def test_synthetic_prepared_spec_is_accepted(self):
        controller.validate_prepared_launch_spec(_prepared_spec())

    def test_blocked_spec_is_rejected_without_echoing_status(self):
        spec = _prepared_spec()
        spec["status"] = "BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED"
        with self.assertRaisesRegex(controller.JobControlError, "not launchable") as caught:
            controller.validate_prepared_launch_spec(spec)
        self.assertNotIn("BLOCKED_DERIVED", str(caught.exception))

    def test_missing_serving_or_evaluator_digest_is_rejected(self):
        for name in ("serving", "evaluator"):
            with self.subTest(name=name):
                spec = _prepared_spec()
                spec[name].pop("image_digest")
                with self.assertRaises(controller.JobControlError):
                    controller.validate_prepared_launch_spec(spec)

    def test_image_digest_must_match_reference(self):
        for name in ("serving", "evaluator"):
            with self.subTest(name=name):
                spec = _prepared_spec()
                spec[name]["image_digest"] = "sha256:" + "c" * 64
                with self.assertRaisesRegex(controller.JobControlError, "does not match"):
                    controller.validate_prepared_launch_spec(spec)

    def test_wrong_repository_and_tag_only_reference_are_rejected(self):
        cases = (
            ("serving", "evaluator", EVALUATOR_IMAGE),
            ("serving", "tag", f"{controller.SERVER_IMAGE_REPOSITORY}:latest"),
            ("evaluator", "tag", f"{controller.EVALUATOR_IMAGE_REPOSITORY}:latest"),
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
                    controller.validate_prepared_launch_spec(spec)

    def test_runtime_verification_must_be_exact_true(self):
        for value in (None, False, 1, "true"):
            with self.subTest(value=value):
                spec = _prepared_spec()
                if value is None:
                    spec["evaluator"].pop("runtime_verified")
                else:
                    spec["evaluator"]["runtime_verified"] = value
                with self.assertRaisesRegex(controller.JobControlError, "runtime verification"):
                    controller.validate_prepared_launch_spec(spec)

    def test_storage_verification_is_required(self):
        spec = _prepared_spec()
        spec["private_io"].pop("storage_status")
        with self.assertRaisesRegex(controller.JobControlError, "bucket ACL"):
            controller.validate_prepared_launch_spec(spec)

    def test_malformed_sections_and_unsafe_mounts_fail_closed(self):
        for spec in (None, [], {"status": "PREPARED_NOT_LAUNCHED"}):
            with self.subTest(spec_type=type(spec).__name__):
                with self.assertRaises(controller.JobControlError):
                    controller.validate_prepared_launch_spec(spec)
        spec = _prepared_spec()
        spec["private_io"]["evaluator_job_mounts"][-1]["source"] = "hf://buckets/other/results"
        with self.assertRaises(controller.JobControlError):
            controller.validate_prepared_launch_spec(spec)

    def test_run_id_rejects_path_traversal(self):
        safe = "msa-baseline-a-" + "1" * 32
        self.assertEqual(controller.validate_run_id(safe), safe)
        for unsafe in ("../escape", safe + "/..", "msa-baseline-a-../x", ""):
            with self.subTest(unsafe=unsafe):
                with self.assertRaises(controller.JobControlError):
                    controller.validate_run_id(unsafe)

    def test_duplicate_json_keys_fail_before_hf_cli_is_constructed(self):
        with tempfile.TemporaryDirectory() as temporary:
            spec_path = Path(temporary) / "duplicate.json"
            spec_path.write_text(
                '{"status":"BLOCKED","status":"PREPARED_NOT_LAUNCHED"}', encoding="utf-8"
            )
            with patch.object(controller, "HfJobsCli") as jobs:
                with self.assertRaisesRegex(SystemExit, "unreadable or invalid"):
                    controller.main(["--spec", str(spec_path)])
                jobs.assert_not_called()

    def test_current_prepared_spec_stops_before_hf_cli_submission(self):
        path = Path("projects/minimum_safe_action/generated/baseline_a_preparation/job_spec.json")
        with patch.object(controller, "HfJobsCli") as jobs:
            with self.assertRaisesRegex(SystemExit, "launch BLOCKED"):
                controller.main(["--spec", str(path)])
            jobs.assert_not_called()

    def test_direct_submit_and_low_level_run_cannot_bypass_blocked_spec(self):
        blocked = _prepared_spec()
        blocked["status"] = "BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED"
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
                controller.main(["--spec", "missing.json"])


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
                jobs=jobs, readiness_timeout=0, monitor_timeout=1,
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
                    jobs=jobs, readiness_timeout=1, monitor_timeout=1,
                    clock=lambda: 0, sleep=lambda _duration: None,
                )
        self.assertEqual(len(jobs.submissions), 2)
        self.assertIn("msa-baseline-a-server", jobs.submissions[0])
        self.assertIn("msa-baseline-a-evaluator", jobs.submissions[1])
        self.assertEqual(jobs.cancellations, ["evaluator-job", "server-job"])


if __name__ == "__main__":
    unittest.main()
