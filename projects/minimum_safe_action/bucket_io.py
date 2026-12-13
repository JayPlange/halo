"""Hash-checked, explicit Hugging Face Storage Bucket transfers for MSA jobs."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path
from typing import Mapping

BUCKET_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z")
SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _token(token: str | None) -> str:
    value = token if token is not None else os.environ.get("HF_TOKEN", "")
    if not isinstance(value, str) or not value:
        raise RuntimeError("a scoped HF_TOKEN secret is required for bucket transfer")
    return value


def download_verified_files(
    bucket_id: str,
    remote_to_local: Mapping[str, str | Path],
    expected_sha256: Mapping[str, str],
    *,
    token: str | None = None,
) -> dict[str, Path]:
    """Download exact object paths, then verify independent pins before callers parse them."""
    if not isinstance(bucket_id, str) or not BUCKET_ID_RE.fullmatch(bucket_id):
        raise ValueError("bucket ID is malformed")
    if not remote_to_local or set(remote_to_local) != set(expected_sha256):
        raise ValueError("download paths and independent hash pins must match exactly")
    for digest in expected_sha256.values():
        if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
            raise ValueError("download requires lowercase SHA-256 pins")
    destinations = {remote: Path(local) for remote, local in remote_to_local.items()}
    if len({str(path.resolve()) for path in destinations.values()}) != len(destinations):
        raise ValueError("each bucket object must have a unique local destination")
    for path in destinations.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import download_bucket_files

    download_bucket_files(
        bucket_id=bucket_id,
        files=[(remote, str(local)) for remote, local in destinations.items()],
        raise_on_missing_files=True,
        token=_token(token),
    )
    for remote, path in destinations.items():
        if not path.is_file() or sha256_file(path) != expected_sha256[remote]:
            raise RuntimeError("downloaded bucket object is missing or failed its trusted SHA-256 check")
    return destinations


def upload_and_verify_files(
    bucket_id: str,
    remote_prefix: str,
    local_files: Mapping[str, str | Path],
    *,
    token: str | None = None,
) -> dict[str, str]:
    """Upload run-unique files and independently download them to verify byte identity."""
    if not isinstance(bucket_id, str) or not BUCKET_ID_RE.fullmatch(bucket_id):
        raise ValueError("bucket ID is malformed")
    if not isinstance(remote_prefix, str) or not remote_prefix or remote_prefix.startswith("/") or ".." in remote_prefix.split("/"):
        raise ValueError("output prefix is malformed")
    if not local_files:
        raise ValueError("at least one output file is required")
    files = {name: Path(path) for name, path in local_files.items()}
    if any(
        not isinstance(name, str) or not name or name.startswith("/") or "\\" in name
        or any(part in {"", ".", ".."} for part in name.split("/"))
        or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", part) for part in name.split("/"))
        for name in files
    ):
        raise ValueError("output names must be safe relative object paths")
    if any(not path.is_file() for path in files.values()):
        raise FileNotFoundError("an expected output file is missing")
    expected = {name: sha256_file(path) for name, path in files.items()}
    remote_paths = {name: f"{remote_prefix.rstrip('/')}/{name}" for name in files}
    from huggingface_hub import batch_bucket_files, download_bucket_files

    secret = _token(token)
    batch_bucket_files(
        bucket_id,
        add=[(str(files[name]), remote_paths[name]) for name in files],
        token=secret,
    )
    with tempfile.TemporaryDirectory(prefix="msa-output-readback-") as temporary:
        readback = {name: Path(temporary) / name for name in files}
        for path in readback.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        download_bucket_files(
            bucket_id=bucket_id,
            files=[(remote_paths[name], str(readback[name])) for name in files],
            raise_on_missing_files=True,
            token=secret,
        )
        if any(not readback[name].is_file() or sha256_file(readback[name]) != expected[name] for name in files):
            raise RuntimeError("remote result readback failed its SHA-256 check")
    return {remote_paths[name]: expected[name] for name in files}
