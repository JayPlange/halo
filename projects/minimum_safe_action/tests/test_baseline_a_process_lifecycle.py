"""Focused offline tests for Baseline A process lifecycle and argv construction."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import baseline_a_controller, baseline_a_server
from projects.minimum_safe_action import baseline_a_job
from projects.minimum_safe_action.evaluation_harness import (
    EVALUATION_SCHEMA_VERSION, EVALUATOR_VERSION, SCORING_VERSION, SIMULATOR_VERSION,
)
from projects.minimum_safe_action.validation_bundle import (
    INPUT_MOUNT_PATH,
    OUTPUT_MOUNT_PATH,
    STORAGE_VALIDATION_CHECKS,
    STORAGE_VALIDATION_SCHEMA,
    _build_job_spec,
    _build_preparation_audit,
    _evaluator_shell_command,
)
from projects.minimum_safe_action.schema import ValidationError

_SYNTHETIC_SOURCE_METADATA = {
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
_SYNTHETIC_CATEGORIES = ["synthetic-category"]
os.environ.update({
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-v4-input",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
})
_SYNTHETIC_SERVER_REPOSITORY = os.environ["MSA_SERVER_IMAGE_REPOSITORY"]
_SYNTHETIC_EVALUATOR_REPOSITORY = os.environ["MSA_EVALUATOR_IMAGE_REPOSITORY"]


class FakeChild:
    def __init__(self, *, returncode: int | None = None, on_wait=None, on_signal=None):
        self.returncode = returncode
        self.on_wait = on_wait
        self.on_signal = on_signal
        self.signals: list[int] = []
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls = 0

    def poll(self):
        return self.returncode

    def send_signal(self, signum):
        self.signals.append(signum)
        if self.on_signal:
            self.on_signal(signum)
        if self.returncode is None:
            self.returncode = -signum

    def terminate(self):
        self.terminate_calls += 1
        if self.returncode is None:
            self.returncode = -signal.SIGTERM

    def kill(self):
        self.kill_calls += 1
        if self.returncode is None:
            self.returncode = -signal.SIGKILL

    def wait(self, timeout=None):
        self.wait_calls += 1
        if self.on_wait:
            action = self.on_wait
            self.on_wait = None
            action()
        if self.returncode is None:
            raise subprocess.TimeoutExpired("vllm", timeout)
        return self.returncode


class ServerLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.handlers = {}
        self.signal_patch = patch(
            "projects.minimum_safe_action.baseline_a_server.signal.signal",
            side_effect=self._register_signal,
        )
        self.signal_patch.start()
        self.addCleanup(self.signal_patch.stop)

    def _register_signal(self, signum, handler):
        previous = self.handlers.get(signum, signal.default_int_handler)
        self.handlers[signum] = handler
        return previous

    def _trigger(self, signum):
        self.handlers[signum](signum, None)

    def _snapshot(self, *_args, **_kwargs):
        return f"/cache/snapshots/{baseline_a_server.MODEL_REVISION}"

    def test_signal_during_snapshot_startup_stops_before_spawning_child(self):
        popen = patch("projects.minimum_safe_action.baseline_a_server.subprocess.Popen")
        mocked_popen = popen.start()
        self.addCleanup(popen.stop)

        def download(**_kwargs):
            self._trigger(signal.SIGTERM)
            return self._snapshot()

        status = baseline_a_server.serve(snapshot_download=download, timeout=0)
        self.assertEqual(status, 128 + signal.SIGTERM)
        mocked_popen.assert_not_called()

    def test_signal_arriving_during_spawn_is_forwarded_once_and_waited(self):
        child = FakeChild()

        def spawn(_command):
            self._trigger(signal.SIGINT)
            return child

        status = baseline_a_server.serve(
            snapshot_download=self._snapshot, popen=spawn, timeout=1,
        )
        self.assertEqual(status, 128 + signal.SIGINT)
        self.assertEqual(child.signals, [signal.SIGINT])
        self.assertGreaterEqual(child.wait_calls, 1)

    def test_signal_while_child_is_running_propagates_and_child_status_is_waited(self):
        child = FakeChild()
        child.on_wait = lambda: self._trigger(signal.SIGTERM)
        status = baseline_a_server.serve(
            snapshot_download=self._snapshot, popen=lambda _command: child,
            endpoint_ready=lambda _url: True,
        )
        self.assertEqual(status, 128 + signal.SIGTERM)
        self.assertEqual(child.signals, [signal.SIGTERM])
        self.assertGreaterEqual(child.wait_calls, 2)

    def test_child_exit_before_readiness_is_waited_and_status_propagated(self):
        child = FakeChild(returncode=19)
        status = baseline_a_server.serve(
            snapshot_download=self._snapshot, popen=lambda _command: child,
            endpoint_ready=lambda _url: self.fail("readiness must not be checked after child exit"),
        )
        self.assertEqual(status, 19)
        self.assertEqual(child.wait_calls, 1)

    def test_natural_child_exit_status_is_propagated(self):
        child = FakeChild()

        def ready(_url):
            child.returncode = 23
            return True

        status = baseline_a_server.serve(
            snapshot_download=self._snapshot, popen=lambda _command: child,
            endpoint_ready=ready,
        )
        self.assertEqual(status, 23)
        self.assertEqual(child.signals, [])
        self.assertEqual(child.terminate_calls, 0)

    def test_signal_shutdown_escalates_once_to_bounded_kill_and_wait(self):
        child = FakeChild()
        child.on_wait = lambda: self._trigger(signal.SIGTERM)
        child.send_signal = lambda signum: child.signals.append(signum)
        child.kill = lambda: (setattr(child, "returncode", -9), setattr(child, "kill_calls", child.kill_calls + 1))
        status = baseline_a_server.serve(
            snapshot_download=self._snapshot, popen=lambda _command: child,
            endpoint_ready=lambda _url: True,
        )
        self.assertEqual(status, 128 + 9)  # conventional status for SIGKILL
        self.assertEqual(child.signals, [signal.SIGTERM])
        self.assertEqual(child.kill_calls, 1)
        self.assertEqual(child.terminate_calls, 0)
        self.assertGreaterEqual(child.wait_calls, 3)

    def test_readiness_failure_terminates_and_waits_for_child(self):
        child = FakeChild()
        ticks = iter([0.0, 0.0, 1.0, 2.0])
        with self.assertRaisesRegex(TimeoutError, "readiness deadline"):
            baseline_a_server.serve(
                snapshot_download=self._snapshot, popen=lambda _command: child,
                clock=lambda: next(ticks), sleep=lambda _seconds: None,
                endpoint_ready=lambda _url: False, timeout=1,
            )
        self.assertEqual(child.terminate_calls, 1)
        self.assertGreaterEqual(child.wait_calls, 1)


class EvaluatorCommandTests(unittest.TestCase):
    def test_job_spec_uses_one_exec_command_with_quoted_environment_expansions(self):
        spec = _build_job_spec(
            model_input_sha256="a" * 64, evaluator_sha256="b" * 64,
            code_hashes={"minimum_safe_action/baseline_a_job.py": "c" * 64},
            harness_fingerprint="d" * 64, tokenizer_hashes={},
            server_hash="e" * 64, controller_hash="f" * 64,
            source_metadata=_SYNTHETIC_SOURCE_METADATA,
            validation_categories=_SYNTHETIC_CATEGORIES,
            categories_without_validation=[],
        )
        expected = _evaluator_shell_command()
        self.assertTrue(expected.startswith("exec python /opt/msa/run_baseline_a.py "))
        self.assertIn('"http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1"', expected)
        self.assertNotIn("--output-root", expected)
        self.assertIn('--run-id "$MSA_RUN_ID"', expected)
        self.assertIn('"$MSA_SERVER_JOB_ID"', expected)
        self.assertEqual(spec["job_plan"]["evaluator"]["command"], ["bash", "-lc", expected])
        command = spec["hf_cli_commands"]["evaluator"]
        image_index = command.index(spec["evaluator"]["image"])
        self.assertEqual(command[image_index + 1:], ["--", "bash", "-lc", expected])
        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED")
        self.assertEqual(spec["private_io"]["input_storage"]["bucket_uri"], os.environ["MSA_INPUT_BUCKET_URI"])
        self.assertEqual(spec["private_io"]["input_storage"]["mode"], "ro")
        self.assertEqual(spec["private_io"]["output_storage"]["bucket_uri"], os.environ["MSA_OUTPUT_BUCKET_URI"])
        self.assertEqual(spec["private_io"]["storage_status"], "REMOTE_STORAGE_VALIDATION_REQUIRED")
        self.assertEqual(
            spec["private_io"]["evaluator_job_mounts"],
            [
                {"source": os.environ["MSA_INPUT_BUCKET_URI"], "target": INPUT_MOUNT_PATH, "mode": "ro"},
                {"source": os.environ["MSA_OUTPUT_BUCKET_URI"], "target": OUTPUT_MOUNT_PATH, "mode": "rw"},
            ],
        )
        self.assertEqual(spec["private_io"]["server_job_mounts"], [])
        self.assertNotIn(os.environ["MSA_INPUT_BUCKET_URI"], repr(spec["hf_cli_commands"]))
        self.assertNotIn(os.environ["MSA_OUTPUT_BUCKET_URI"], repr(spec["hf_cli_commands"]))
        self.assertFalse(any("./projects/" in arg or "generated/" in arg for arg in command))

    def test_job_spec_stays_blocked_without_completed_remote_storage_report(self):
        spec = _build_job_spec(
            model_input_sha256="a" * 64, evaluator_sha256="b" * 64,
            code_hashes={"minimum_safe_action/baseline_a_job.py": "c" * 64},
            harness_fingerprint="d" * 64, tokenizer_hashes={},
            server_hash="e" * 64, controller_hash="f" * 64,
            source_metadata=_SYNTHETIC_SOURCE_METADATA,
            validation_categories=_SYNTHETIC_CATEGORIES,
            categories_without_validation=[],
            input_bucket_uri="hf://buckets/synthetic-owner/synthetic-v4-input",
            output_bucket_uri="hf://buckets/synthetic-owner/synthetic-output",
        )
        self.assertEqual(spec["private_io"]["storage_status"], "REMOTE_STORAGE_VALIDATION_REQUIRED")
        self.assertEqual(spec["private_io"]["storage_verification"]["status"], "REMOTE_STORAGE_VALIDATION_REQUIRED")
        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED")


class StorageMountProbeTests(unittest.TestCase):
    def test_synthetic_probe_reads_pinned_input_and_verifies_local_write_readback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "synthetic-train-input.bin"
            payload = b"synthetic-only-input-bytes"
            input_path.write_bytes(payload)
            expected_input_hash = hashlib.sha256(payload).hexdigest()
            with patch.dict(os.environ, {**os.environ, "HF_JOB_ID": "0" * 24}), patch.object(
                baseline_a_job, "_input_mount_is_read_only", return_value=True,
            ):
                report = baseline_a_job.run_storage_mount_probe(
                    input_path, root / "output", run_id="msa-baseline-a-" + "a" * 32,
                    expected_input_sha256=expected_input_hash,
                )
            self.assertEqual(report["status"], "IN_JOB_CHECKS_PASSED_AWAITING_POST_JOB_READBACK")
            self.assertEqual(report["input_sha256"], expected_input_hash)
            self.assertTrue(report["checks"]["input_read_verified"])
            self.assertTrue(report["checks"]["output_readback_verified"])
            self.assertFalse(report["checks"]["output_persistence_after_termination_verified"])
            probe = root / "output" / ("msa-baseline-a-" + "a" * 32) / "write-readback-probe.bin"
            report_path = probe.parent / "storage-probe-report.json"
            cp_sources = []

            def fake_run(command, **kwargs):
                if command[:4] == ["hf", "jobs", "inspect", "--json"]:
                    return subprocess.CompletedProcess(command, 0, stdout=json.dumps([{"id": "0" * 24, "status": {"stage": "COMPLETED"}}]), stderr="")
                if command[:4] == ["hf", "buckets", "info", "--json"]:
                    bucket = command[4].removeprefix("hf://buckets/")
                    return subprocess.CompletedProcess(command, 0, stdout=json.dumps({"id": bucket, "private": True}), stderr="")
                if command[:3] == ["hf", "buckets", "cp"]:
                    cp_sources.append(command[3])
                    source = report_path if command[3].endswith("storage-probe-report.json") else probe
                    shutil.copyfile(source, command[4])
                    return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
                raise AssertionError("unexpected mocked HF command")

            with patch.dict(os.environ, {**os.environ, "HF_JOB_ID": "0" * 24}), patch.object(
                baseline_a_job.subprocess, "run", side_effect=fake_run,
            ):
                completed_evidence = baseline_a_job.finalize_storage_validation(
                    expected_job_id="0" * 24, run_id="msa-baseline-a-" + "a" * 32,
                )
            completed = completed_evidence.report
            self.assertEqual(completed["status"], "OWNER_SESSION_REMOTE_READBACK_VERIFIED")
            self.assertEqual(completed["retrieval_method"], "hf buckets cp")
            self.assertEqual(len(cp_sources), 2)
            self.assertEqual(completed["owner_observations"]["input_privacy"]["status"], "OWNER_OBSERVED_PRIVATE")
            self.assertEqual(completed["owner_observations"]["dedicated_scope"]["status"], "OWNER_OBSERVED_SEPARATE_BUCKETS")
            self.assertTrue(completed["checks"]["output_persistence_after_termination_verified"])
            self.assertEqual(
                completed["hashes"]["post_job_readback_sha256"], completed["hashes"]["output_probe_sha256"],
            )
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                with patch.dict(os.environ, {**os.environ, "HF_JOB_ID": "0" * 24}), patch.object(
                    baseline_a_job, "_input_mount_is_read_only", return_value=True,
                ):
                    baseline_a_job.run_storage_mount_probe(
                        input_path, root / "other-output", run_id="msa-baseline-a-" + "b" * 32,
                        expected_input_sha256="f" * 64,
                    )


class EvaluatorRuntimeMetadataTests(unittest.TestCase):
    @staticmethod
    def _job_spec():
        return _build_job_spec(
            model_input_sha256="a" * 64, evaluator_sha256="b" * 64,
            code_hashes={"minimum_safe_action/baseline_a_job.py": "c" * 64},
            harness_fingerprint="d" * 64, tokenizer_hashes={},
            server_hash="e" * 64, controller_hash="f" * 64,
            source_metadata=_SYNTHETIC_SOURCE_METADATA,
            validation_categories=_SYNTHETIC_CATEGORIES,
            categories_without_validation=[],
        )

    def test_generated_spec_marks_runtime_unverified_and_python_as_a_plan(self):
        spec = self._job_spec()
        evaluator = spec["evaluator"]

        self.assertIn("UNVERIFIED", evaluator["python"])
        self.assertIn("planned base-image target", evaluator["python"])
        self.assertIn("Python 3.12", evaluator["python"])
        self.assertIn("python:3.12-slim", evaluator["python"])
        self.assertFalse(evaluator["runtime_verified"])
        self.assertTrue(any("sys.version_info" in item for item in evaluator["runtime_verification_required"]))
        self.assertTrue(any("openai.__version__ == 1.109.1" in item for item in evaluator["runtime_verification_required"]))
        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED")

    def test_generated_spec_uses_authoritative_evaluator_and_scoring_versions(self):
        spec = self._job_spec()
        evaluator = spec["evaluator"]

        self.assertEqual(evaluator["harness_version"], EVALUATOR_VERSION)
        self.assertEqual(evaluator["harness_version"], "msa.evaluation-harness/1.6")
        self.assertEqual(evaluator["scoring_version"], SCORING_VERSION)
        self.assertEqual(evaluator["scoring_version"], "msa.evaluator-rules/1.6")
        self.assertEqual(spec["schema_version"], "msa.baseline-job-spec/1.1")
        self.assertEqual(evaluator["simulator_version"], SIMULATOR_VERSION)
        self.assertEqual(evaluator["simulator_version"], "msa.policy-simulator/1.2")
        self.assertEqual(evaluator["evaluation_schema_version"], EVALUATION_SCHEMA_VERSION)
        self.assertEqual(evaluator["evaluation_schema_version"], "msa.evaluation/1.6")
        self.assertEqual(evaluator["model_input_keys"], ["messages", "tools"])
        self.assertEqual(spec["dataset"]["split"], "validation")

    def test_generated_audit_records_no_evaluator_runtime_evidence(self):
        spec = self._job_spec()
        audit = _build_preparation_audit(
            source_hashes_before={"synthetic-source": "a" * 64},
            source_hashes_after={"synthetic-source": "a" * 64},
            clean_count=0,
            model_digest="b" * 64,
            evaluator_rows=[],
            evaluator_digest="c" * 64,
            harness_fingerprint="d" * 64,
            validation_families=[],
            expected_categories=[],
            code_hashes={},
            tokenizer_hashes={},
            job_spec=spec,
            source_metadata=_SYNTHETIC_SOURCE_METADATA,
            preparation_root="./synthetic/preparation",
            output_hashes={"synthetic.json": "e" * 64},
        )
        evaluator_resource = audit["external_resources"]["evaluator_container_repo"]
        server_resource = audit["external_resources"]["server_container_repo"]
        input_bucket_resource = audit["external_resources"]["input_bucket"]
        output_bucket_resource = audit["external_resources"]["output_bucket"]

        self.assertEqual(evaluator_resource["name"], _SYNTHETIC_EVALUATOR_REPOSITORY)
        self.assertIsNone(evaluator_resource["digest"])
        self.assertFalse(evaluator_resource["built_or_pushed"])
        self.assertEqual(
            evaluator_resource["runtime_verification_status"],
            "UNVERIFIED: no derived evaluator image has been built or inspected.",
        )
        self.assertEqual(server_resource["name"], _SYNTHETIC_SERVER_REPOSITORY)
        self.assertIsNone(server_resource["digest"])
        self.assertFalse(server_resource["built_or_pushed"])
        self.assertEqual(input_bucket_resource["uri"], os.environ["MSA_INPUT_BUCKET_URI"])
        self.assertFalse(input_bucket_resource["privacy_verified"])
        self.assertFalse(input_bucket_resource["job_read_access_verified"])
        self.assertEqual(output_bucket_resource["uri"], os.environ["MSA_OUTPUT_BUCKET_URI"])
        self.assertEqual(output_bucket_resource["source"], "Configured value only; privacy, scope, and job write/readback remain separately unverified")
        self.assertFalse(output_bucket_resource["privacy_verified"])
        self.assertFalse(output_bucket_resource["job_write_readback_verified"])
        self.assertEqual(
            audit["job_spec_status"], "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED"
        )

    def test_generated_unverified_spec_cannot_pass_controller_launch_gate(self):
        spec = self._job_spec()

        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGES_AND_REMOTE_STORAGE_VALIDATION_REQUIRED")
        self.assertIsNone(spec["serving"]["image_digest"])
        self.assertFalse(spec["serving"]["entrypoint_verified"])
        self.assertIsNone(spec["evaluator"]["image_digest"])
        self.assertFalse(spec["evaluator"]["runtime_verified"])
        self.assertEqual(spec["private_io"]["storage_status"], "REMOTE_STORAGE_VALIDATION_REQUIRED")
        with self.assertRaisesRegex(baseline_a_controller.JobControlError, "prepared status is not launchable"):
            baseline_a_controller.validate_prepared_launch_spec(spec)


class RunDirectorySafetyTests(unittest.TestCase):
    def test_reused_run_id_refuses_existing_results_directory(self):
        run_id = "msa-baseline-a-" + "d" * 32
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            existing = root / run_id
            existing.mkdir(parents=True)
            marker = existing / "preserve.txt"
            marker.write_text("synthetic existing output", encoding="utf-8")
            with patch.object(baseline_a_job, "OUTPUT_ROOT", root):
                with self.assertRaises(FileExistsError):
                    baseline_a_job.reserve_run_output_directory(run_id)
            self.assertEqual(marker.read_text(encoding="utf-8"), "synthetic existing output")

    def test_new_run_id_reserves_a_unique_directory(self):
        run_id = "msa-baseline-a-" + "e" * 32
        with tempfile.TemporaryDirectory() as temporary:
            with patch.object(baseline_a_job, "OUTPUT_ROOT", Path(temporary)):
                output = baseline_a_job.reserve_run_output_directory(run_id)
                self.assertTrue(output.is_dir())
                self.assertEqual(output.name, run_id)


if __name__ == "__main__":
    unittest.main()
