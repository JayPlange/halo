from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import baseline_a_server as server


TRAINING_RUN_ID = "msa-baseline-a-sft-" + "a" * 32
BUCKET_ID = "synthetic-owner/synthetic-output"
WEIGHT_BYTES = b"synthetic-adapter-weights"
CONFIG_BYTES = json.dumps({
    "base_model_name_or_path": server.MODEL_ID,
    "r": 64,
    "lora_alpha": 128,
}).encode()


def _metadata() -> dict[str, object]:
    return {
        "schema_version": "msa.baseline-a-training-run/1.0",
        "run_id": TRAINING_RUN_ID,
        "checkpoint_kind": "lora",
        "model_id": server.MODEL_ID,
        "model_revision": server.MODEL_REVISION,
        "dataset_sha256": server.TRAIN_EXPORT_SHA256,
        "training_row_count": 126,
        "split_eligibility_manifest_file_sha256": server.TRAIN_MANIFEST_FILE_SHA256,
        "split_eligibility_manifest_digest": server.TRAIN_MANIFEST_DIGEST,
        "adapter_rank": 64,
        "adapter_files": {
            "adapter_config.json": hashlib.sha256(CONFIG_BYTES).hexdigest(),
            "adapter_model.safetensors": hashlib.sha256(WEIGHT_BYTES).hexdigest(),
        },
    }


class AdapterRetrievalTests(unittest.TestCase):
    def test_downloads_only_pinned_adapter_files_with_output_read_token(self):
        metadata_bytes = json.dumps(_metadata(), sort_keys=True).encode()
        calls = []

        def download(bucket_id, remote_to_local, expected_sha256, *, token):
            calls.append((bucket_id, dict(remote_to_local), dict(expected_sha256), token))
            for remote, destination in remote_to_local.items():
                path = Path(destination)
                path.parent.mkdir(parents=True, exist_ok=True)
                if remote.endswith("msa_training_metadata.json"):
                    path.write_bytes(metadata_bytes)
                elif remote.endswith("adapter_config.json"):
                    path.write_bytes(CONFIG_BYTES)
                elif remote.endswith("adapter_model.safetensors"):
                    path.write_bytes(WEIGHT_BYTES)
                else:
                    self.fail("unexpected object requested")

        with tempfile.TemporaryDirectory() as directory, patch.object(server, "download_verified_files", side_effect=download):
            result = server.load_verified_lora_adapter(
                bucket_id=BUCKET_ID,
                training_run_id=TRAINING_RUN_ID,
                expected_metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
                token="synthetic-output-read-token",
                output_dir=Path(directory) / "adapter",
            )
            self.assertEqual(result["adapter_path"], str(Path(directory) / "adapter"))
            self.assertEqual(result["adapter_sha256"], hashlib.sha256(WEIGHT_BYTES).hexdigest())
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(call[0] == BUCKET_ID for call in calls))
        self.assertTrue(all(call[3] == "synthetic-output-read-token" for call in calls))
        self.assertTrue(all(not any("evaluation" in path for path in call[1]) for call in calls))

    def test_wrong_run_provenance_and_adapter_base_fail_closed(self):
        def run_with_objects(metadata, config_bytes=CONFIG_BYTES):
            payload = json.dumps(metadata, sort_keys=True).encode()

            def download(_bucket, paths, _hashes, *, token):
                for remote, destination in paths.items():
                    path = Path(destination)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload if remote.endswith("msa_training_metadata.json") else config_bytes if remote.endswith("adapter_config.json") else WEIGHT_BYTES)

            with tempfile.TemporaryDirectory() as directory, patch.object(server, "download_verified_files", side_effect=download):
                return server.load_verified_lora_adapter(
                    bucket_id=BUCKET_ID,
                    training_run_id=TRAINING_RUN_ID,
                    expected_metadata_sha256=hashlib.sha256(payload).hexdigest(),
                    token="synthetic-output-read-token",
                    output_dir=Path(directory) / "adapter",
                )

        wrong_run = _metadata()
        wrong_run["run_id"] = "msa-baseline-a-sft-" + "b" * 32
        with self.assertRaisesRegex(RuntimeError, "provenance"):
            run_with_objects(wrong_run)
        with self.assertRaisesRegex(RuntimeError, "adapter configuration"):
            run_with_objects(_metadata(), b'{"base_model_name_or_path":"wrong/model","r":64,"lora_alpha":128}')

    def test_vllm_adapter_arguments_and_alias_are_explicit(self):
        child = type("Child", (), {
            "poll": lambda self: 0,
            "wait": lambda self, timeout=None: 0,
            "terminate": lambda self: None,
            "kill": lambda self: None,
            "send_signal": lambda self, _signal: None,
        })()
        captured = []

        def spawn(command):
            captured.append(list(command))
            return child

        with patch("projects.minimum_safe_action.baseline_a_server.subprocess.Popen", side_effect=spawn):
            status = server.serve(
                snapshot_download=lambda **_kwargs: f"/cache/{server.MODEL_REVISION}",
                popen=spawn,
                endpoint_ready=lambda _url: True,
                timeout=1,
                adapter={
                    "run_id": TRAINING_RUN_ID,
                    "adapter_path": "/tmp/adapter",
                    "cleanup_root": "/tmp/cleanup",
                    "adapter_sha256": "b" * 64,
                },
            )
        self.assertEqual(status, 0)
        command = captured[0]
        self.assertIn("--enable-lora", command)
        self.assertIn("--max-lora-rank", command)
        self.assertIn(f"{server.ADAPTER_ALIAS}=/tmp/adapter", command)


if __name__ == "__main__":
    unittest.main()
