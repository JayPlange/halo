from __future__ import annotations

import hashlib
import tempfile
import sys
from types import ModuleType
import unittest
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import bucket_io


class BucketIoTests(unittest.TestCase):
    def test_download_verifies_pins_before_returning_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "request.jsonl"
            payload = b'{"messages":[],"tools":[]}\n'

            def download_bucket_files(*, files, **kwargs):
                self.assertEqual(kwargs["bucket_id"], "owner/eval")
                self.assertEqual(kwargs["token"], "synthetic-secret")
                Path(files[0][1]).write_bytes(payload)

            fake_hub = ModuleType("huggingface_hub")
            fake_hub.download_bucket_files = download_bucket_files
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                result = bucket_io.download_verified_files(
                    "owner/eval", {"v4/requests.jsonl": destination},
                    {"v4/requests.jsonl": hashlib.sha256(payload).hexdigest()}, token="synthetic-secret",
                )
            self.assertEqual(result["v4/requests.jsonl"], destination)
            self.assertEqual(destination.read_bytes(), payload)

    def test_download_rejects_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "request.jsonl"

            def download_bucket_files(*, files, **kwargs):
                Path(files[0][1]).write_bytes(b"wrong")

            fake_hub = ModuleType("huggingface_hub")
            fake_hub.download_bucket_files = download_bucket_files
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                with self.assertRaisesRegex(RuntimeError, "SHA-256"):
                    bucket_io.download_verified_files(
                        "owner/eval", {"v4/requests.jsonl": destination},
                        {"v4/requests.jsonl": "0" * 64}, token="synthetic-secret",
                    )

    def test_upload_requires_remote_readback_hash_match(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "result.json"
            source.write_text('{"status":"COMPLETE"}\n', encoding="utf-8")
            uploaded: dict[str, bytes] = {}

            def batch_bucket_files(bucket_id, *, add, token):
                self.assertEqual(bucket_id, "owner/output")
                self.assertEqual(token, "synthetic-secret")
                uploaded[add[0][1]] = Path(add[0][0]).read_bytes()

            def download_bucket_files(*, bucket_id, files, token, **kwargs):
                self.assertEqual(bucket_id, "owner/output")
                Path(files[0][1]).write_bytes(uploaded[files[0][0]])

            fake_hub = ModuleType("huggingface_hub")
            fake_hub.batch_bucket_files = batch_bucket_files
            fake_hub.download_bucket_files = download_bucket_files
            with patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
                hashes = bucket_io.upload_and_verify_files(
                    "owner/output", "runs/run-1", {"result.json": source}, token="synthetic-secret",
                )
            self.assertEqual(hashes["runs/run-1/result.json"], bucket_io.sha256_file(source))

    def test_bad_bucket_paths_and_hashes_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "x"
            for bucket in ("", "owner", "owner/bucket/extra"):
                with self.subTest(bucket=bucket), self.assertRaises(ValueError):
                    bucket_io.download_verified_files(bucket, {"x": path}, {"x": "0" * 64}, token="t")
            with self.assertRaises(ValueError):
                bucket_io.download_verified_files("owner/bucket", {"x": path}, {"x": "bad"}, token="t")
            with self.assertRaises(ValueError):
                bucket_io.upload_and_verify_files("owner/bucket", "../escape", {"x": path}, token="t")


if __name__ == "__main__":
    unittest.main()
