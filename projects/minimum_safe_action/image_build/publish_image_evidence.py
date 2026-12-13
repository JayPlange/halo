"""Store full image evidence privately and create a sanitized GitHub link artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from .image_evidence import (
    EXPECTED_BRANCH,
    EXPECTED_REPOSITORY,
    EXPECTED_WORKFLOW_NAME,
    PRIVATE_EVIDENCE_PREFIX,
    PRIVATE_EVIDENCE_SCHEMA,
    ImageEvidenceError,
)

LINK_SCHEMA = "msa.baseline-a-image-evidence-link/1.0"
_RUN_ID = re.compile(r"[1-9][0-9]*\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_COMMIT = re.compile(r"[0-9a-f]{40}\Z")


def publish_private_evidence(
    *, evidence_path: Path, output_bucket_uri: str, link_path: Path,
    environment: dict[str, str] | None = None, api: Any = None,
) -> dict[str, Any]:
    """Upload one immutable-by-convention run object, read it back, and emit a safe link."""
    env = os.environ if environment is None else environment
    match = re.fullmatch(
        r"hf://buckets/([A-Za-z0-9][A-Za-z0-9_-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95})",
        output_bucket_uri,
    )
    run_id, attempt = env.get("GITHUB_RUN_ID", ""), env.get("GITHUB_RUN_ATTEMPT", "")
    source, commit = env.get("GITHUB_REPOSITORY", ""), env.get("GITHUB_SHA", "")
    artifact_name = f"msa-baseline-a-image-evidence-{run_id}-{attempt}"
    if (
        not match or not _RUN_ID.fullmatch(run_id) or not _RUN_ID.fullmatch(attempt)
        or source != EXPECTED_REPOSITORY or env.get("GITHUB_REF_NAME") != EXPECTED_BRANCH
        or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
        or env.get("GITHUB_WORKFLOW") != EXPECTED_WORKFLOW_NAME
        or not _COMMIT.fullmatch(commit)
        or not evidence_path.is_file() or evidence_path.is_symlink()
        or link_path.exists()
    ):
        raise ImageEvidenceError("private image evidence publication inputs are invalid")
    raw = evidence_path.read_bytes()
    evidence_hash = hashlib.sha256(raw).hexdigest()
    try:
        evidence = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("private image evidence is malformed") from exc
    expected_object = f"{PRIVATE_EVIDENCE_PREFIX}/{run_id}/{attempt}/image-build-evidence.json"
    if (
        not isinstance(evidence, dict)
        or evidence.get("schema_version") != "msa.baseline-a-image-build-evidence/1.0"
        or evidence.get("source", {}).get("repository") != source
        or evidence.get("source", {}).get("branch") != EXPECTED_BRANCH
        or evidence.get("source", {}).get("commit") != commit
        or evidence.get("workflow", {}).get("name") != EXPECTED_WORKFLOW_NAME
        or evidence.get("workflow", {}).get("event") != "workflow_dispatch"
        or evidence.get("workflow", {}).get("run_id") != run_id
        or evidence.get("workflow", {}).get("run_attempt") != attempt
        or evidence.get("artifact_identity") != {
            "bucket_uri": output_bucket_uri,
            "private_object_path": expected_object,
            "github_link_artifact_name": artifact_name,
        }
    ):
        raise ImageEvidenceError("private evidence does not match this workflow run or destination")
    token = env.get("HF_TOKEN", "")
    if not token:
        raise ImageEvidenceError("private bucket write credential is unavailable")
    if api is None:
        import huggingface_hub
        if huggingface_hub.__version__ != "1.33.0":
            raise ImageEvidenceError("workflow bucket API version must be huggingface_hub==1.33.0")
        from huggingface_hub import HfApi
        import logging
        logging.getLogger("huggingface_hub").setLevel(logging.CRITICAL)
        api = HfApi(token=token)
    bucket_id = match.group(1)
    try:
        existing = list(api.list_bucket_tree(bucket_id, prefix=expected_object, recursive=True, token=token))
        if any(getattr(item, "path", None) == expected_object for item in existing):
            raise ImageEvidenceError("refusing to overwrite an existing private image evidence object")
        api.batch_bucket_files(bucket_id, add=[(evidence_path, expected_object)], token=token)
        with tempfile.TemporaryDirectory(prefix="msa-private-image-evidence-") as temporary:
            downloaded = Path(temporary) / "image-build-evidence.json"
            api.download_bucket_files(
                bucket_id, [(expected_object, downloaded)], raise_on_missing_files=True, token=token,
            )
            if not downloaded.is_file() or hashlib.sha256(downloaded.read_bytes()).hexdigest() != evidence_hash:
                raise ImageEvidenceError("private image evidence readback hash mismatch")
    except ImageEvidenceError:
        raise
    except Exception as exc:
        raise ImageEvidenceError("private image evidence upload or readback failed") from exc
    link = {
        "schema_version": LINK_SCHEMA,
        "source_repository": source,
        "source_commit": commit,
        "run_id": run_id,
        "run_attempt": attempt,
        "artifact_name": artifact_name,
        "private_object_path": expected_object,
        "private_object_sha256": evidence_hash,
    }
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists():
        raise ImageEvidenceError("refusing to overwrite an existing public evidence link")
    with link_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(link, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return link


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish private image evidence and a sanitized run link.")
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--link-output", type=Path, required=True)
    parser.add_argument("--output-bucket-uri", default=os.environ.get("MSA_OUTPUT_BUCKET_URI", ""))
    args = parser.parse_args(argv)
    try:
        publish_private_evidence(
            evidence_path=args.evidence,
            output_bucket_uri=args.output_bucket_uri,
            link_path=args.link_output,
        )
    except (ImageEvidenceError, OSError, ValueError):
        print("Private image evidence publication failed.", file=sys.stderr)
        return 1
    print("Private image evidence uploaded and independently read back; sanitized link created.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
