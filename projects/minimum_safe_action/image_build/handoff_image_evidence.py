"""Create a launch-spec copy from a successful, downloaded GitHub image artifact."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .image_evidence import (
    ImageEvidenceError,
    apply_image_evidence_to_spec,
    retrieve_verified_image_evidence,
)
from ..validation_bundle import validate_external_configuration


def handoff(
    *,
    spec_path: Path,
    output_path: Path,
    run_id: str,
    gh_executable: str | None = None,
    run: Any = None,
) -> Path:
    """Read the prepared spec and write a new launchable copy without overwriting."""
    if output_path.exists() or output_path.resolve().parent != spec_path.resolve().parent:
        raise ImageEvidenceError("handoff output must be a new sibling of the prepared launch specification")
    try:
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ImageEvidenceError("prepared launch specification is missing or malformed") from exc
    config = validate_external_configuration()
    if spec.get("runtime_configuration") != config:
        raise ImageEvidenceError("prepared specification differs from validated image repositories or bucket settings")
    try:
        import subprocess
        command_runner = subprocess.run if run is None else run
        head = command_runner(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if head.returncode != 0:
            raise ImageEvidenceError("local reviewed source commit could not be established")
        evidence = retrieve_verified_image_evidence(
            run_id,
            expected_source_commit=head.stdout.strip(),
            server_repository=config["server_repository"],
            evaluator_repository=config["evaluator_repository"],
            output_bucket_uri=config["output_bucket_uri"],
            gh_executable=gh_executable,
            run=command_runner,
        )
    except ImageEvidenceError:
        raise
    except Exception as exc:
        raise ImageEvidenceError("image evidence handoff failed closed") from exc
    updated = apply_image_evidence_to_spec(spec, evidence)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(updated, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output_path.parent, prefix=".image-spec-", delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        # Hard-link publication is atomic and fails if the destination exists.
        os.link(temporary_path, output_path)
        temporary_path.unlink()
    except FileExistsError as exc:
        raise ImageEvidenceError("refusing to overwrite an existing image-verified launch specification") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return output_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify a GitHub image build artifact and prepare a launch spec.")
    parser.add_argument("--spec", type=Path, default=Path("projects/minimum_safe_action/generated/baseline_a_preparation_v4/job_spec.json"))
    parser.add_argument("--output", type=Path, default=Path("projects/minimum_safe_action/generated/baseline_a_preparation_v4/job_spec_image_verified.json"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gh-executable")
    args = parser.parse_args(argv)
    try:
        path = handoff(
            spec_path=args.spec, output_path=args.output, run_id=args.run_id,
            gh_executable=args.gh_executable,
        )
    except (ImageEvidenceError, OSError, ValueError):
        print("Baseline A image-evidence handoff BLOCKED.")
        return 1
    print(f"Prepared launch-spec copy: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
