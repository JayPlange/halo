"""Focused offline tests for Baseline A process lifecycle and argv construction."""

from __future__ import annotations

import signal
import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import baseline_a_server
from projects.minimum_safe_action.validation_bundle import _build_job_spec, _evaluator_shell_command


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
        )
        expected = _evaluator_shell_command()
        self.assertTrue(expected.startswith("exec python /msa/code/run_baseline_a.py "))
        self.assertIn('"http://${HF_NETWORK_GROUP_PREFIX}vllm:8000/v1"', expected)
        self.assertNotIn("--output-root", expected)
        self.assertIn('--run-id "$MSA_RUN_ID"', expected)
        self.assertIn('"$MSA_SERVER_JOB_ID"', expected)
        self.assertEqual(spec["job_plan"]["evaluator"]["command"], ["bash", "-lc", expected])
        command = spec["hf_cli_commands"]["evaluator"]
        image_index = command.index(spec["evaluator"]["image"])
        self.assertEqual(command[image_index + 1:], ["--", "bash", "-lc", expected])
        self.assertEqual(spec["status"], "BLOCKED_DERIVED_IMAGE_AND_PRIVATE_RESULTS_BUCKET_REQUIRED")


if __name__ == "__main__":
    unittest.main()
