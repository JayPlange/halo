from __future__ import annotations
"""Build allow-listed Baseline A image contexts; never reads generated data."""
import argparse
import hashlib
import json
import re
import shutil
import tomllib
from pathlib import Path
from typing import Any

PROJECT = Path("projects/minimum_safe_action")
IMAGE_BUILD = PROJECT / "image_build"
OPENAI_VERSION = "1.109.1"
VERIFICATION_SCHEMA_VERSION = "msa.base-image-verification/1.2"
_DIGEST_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_RUN_ID_RE = re.compile(r"[0-9]+\Z")
INDEX_MEDIA_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
MANIFEST_MEDIA_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}
CONFIG_MEDIA_TYPES = {
    "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.container.image.v1+json",
}
CONFIG_RESPONSE_MEDIA_TYPES = CONFIG_MEDIA_TYPES | {"application/octet-stream"}


def _reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON object contains duplicate key: {key!r}")
        result[key] = value
    return result


def _load_json_document(path: Path, label: str) -> Any:
    try:
        return json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is missing or invalid JSON") from exc


def _validate_digest_evidence(
    evidence: Any,
    digest: str,
    *,
    parent_descriptor_digest: str | None,
    label: str,
) -> None:
    if not isinstance(evidence, dict) or set(evidence) != {
        "calculation", "calculated_digest", "registry_header", "parent_descriptor"
    }:
        raise ValueError(f"{label} digest evidence is malformed")
    if (
        evidence["calculation"] != "sha256-exact-response-bytes"
        or evidence["calculated_digest"] != digest
        or not _DIGEST_RE.fullmatch(digest)
    ):
        raise ValueError(f"{label} calculated digest is inconsistent")

    header = evidence["registry_header"]
    if not isinstance(header, dict) or set(header) != {"present", "value", "verified"}:
        raise ValueError(f"{label} registry digest-header evidence is malformed")
    if type(header["present"]) is not bool or type(header["verified"]) is not bool:
        raise ValueError(f"{label} registry digest-header flags must be booleans")
    if header["present"]:
        if (
            header["value"] != digest
            or not isinstance(header["value"], str)
            or not _DIGEST_RE.fullmatch(header["value"])
            or header["verified"] is not True
        ):
            raise ValueError(f"{label} registry digest header was not verified")
    elif header["value"] is not None or header["verified"] is not False:
        raise ValueError(f"{label} absent registry digest header is misrepresented")

    parent = evidence["parent_descriptor"]
    if not isinstance(parent, dict) or set(parent) != {"compared", "expected_digest", "passed"}:
        raise ValueError(f"{label} parent-descriptor evidence is malformed")
    if type(parent["compared"]) is not bool:
        raise ValueError(f"{label} parent-descriptor comparison flag must be a boolean")
    if parent_descriptor_digest is None:
        if (
            parent["compared"] is not False
            or parent["expected_digest"] is not None
            or parent["passed"] is not None
        ):
            raise ValueError(f"{label} unexpectedly claims a parent-descriptor comparison")
    elif (
        parent["compared"] is not True
        or parent["expected_digest"] != parent_descriptor_digest
        or parent["passed"] is not True
        or parent_descriptor_digest != digest
    ):
        raise ValueError(f"{label} parent-descriptor comparison is missing or failed")
VERIFIED_IMAGES = {
    "HALO serving": {
        "registry": "public.ecr.aws",
        "repository": "whitecircle/halo",
        "tag": "vllm-0.32.0-1.3.0",
        "configured_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        "canonical_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
    },
    "Python evaluator": {
        "registry": "registry-1.docker.io",
        "repository": "library/python",
        "tag": "3.12-slim",
        "configured_reference": "python:3.12-slim",
        "canonical_reference": "docker.io/library/python:3.12-slim",
    },
}
EVALUATOR_FILES = (
    "__init__.py", "authorization.py", "bucket_io.py", "evaluation_harness.py",
    "execution_evidence.py", "halo_export.py", "input_leakage.py", "review_ledger.py",
    "schema.py", "splitting.py", "validation_bundle.py",
)


def _name(dependency) -> str:
    name = dependency.get("name") if isinstance(dependency, dict) else str(dependency).split(";", 1)[0].strip().split(" ", 1)[0].split("[", 1)[0]
    if not name:
        raise ValueError(f"invalid lock dependency: {dependency!r}")
    return re.sub(r"[-_.]+", "-", name).lower()


def verified_base_images(
    report: Any,
    *,
    expected_run_id: str,
    expected_run_attempt: str,
) -> dict[str, str]:
    """Resolve exact build references from successful, same-run manifest evidence."""
    if not isinstance(expected_run_id, str) or not _RUN_ID_RE.fullmatch(expected_run_id):
        raise ValueError("expected verification run ID must be a decimal GitHub Actions run ID")
    if not isinstance(expected_run_attempt, str) or not _RUN_ID_RE.fullmatch(expected_run_attempt):
        raise ValueError("expected verification run attempt must be a decimal GitHub Actions run attempt")
    if not isinstance(report, dict) or set(report) != {
        "schema_version", "run_id", "run_attempt", "status", "images"
    }:
        raise ValueError("base-image verification report has missing or unexpected fields")
    if (
        type(report["schema_version"]) is not str
        or report["schema_version"] != VERIFICATION_SCHEMA_VERSION
        or report["status"] != "VERIFIED"
        or report["run_id"] != expected_run_id
        or report["run_attempt"] != expected_run_attempt
    ):
        raise ValueError("base-image verification is missing, unsuccessful, or stale for this workflow run")
    images = report["images"]
    if not isinstance(images, dict) or set(images) != set(VERIFIED_IMAGES):
        raise ValueError("base-image verification must contain exactly the two approved images")

    resolved: dict[str, str] = {}
    required_fields = {
        "registry", "repository", "tag", "configured_reference", "canonical_reference",
        "resolution_kind", "tag_response", "platform_manifest", "direct_digest_lookup", "platform",
        "platform_evidence_source", "config_blob", "build_reference", "status",
    }
    destinations = {"HALO serving": "serving", "Python evaluator": "evaluator"}
    for name, expected in VERIFIED_IMAGES.items():
        item = images[name]
        if not isinstance(item, dict) or set(item) != required_fields:
            raise ValueError(f"{name} verification record has missing or unexpected fields")
        if any(item[field] != value for field, value in expected.items()):
            raise ValueError(f"{name} verification record does not match the approved repository and tag")
        if item["status"] != "VERIFIED" or item["platform"] != "linux/amd64":
            raise ValueError(f"{name} verification is not VERIFIED for linux/amd64")

        tag_request = f"https://{expected['registry']}/v2/{expected['repository']}/manifests/{expected['tag']}"
        response_fields = {"request", "status", "media_type", "digest", "digest_evidence"}
        tag_response = item["tag_response"]
        if not isinstance(tag_response, dict) or set(tag_response) != response_fields:
            raise ValueError(f"{name} tag response evidence is malformed")
        if (
            tag_response["request"] != tag_request
            or tag_response["status"] != "HTTP 200"
            or not isinstance(tag_response["media_type"], str)
            or not isinstance(tag_response["digest"], str)
            or not _DIGEST_RE.fullmatch(tag_response["digest"])
        ):
            raise ValueError(f"{name} tag response evidence is invalid")
        _validate_digest_evidence(
            tag_response["digest_evidence"],
            tag_response["digest"],
            parent_descriptor_digest=None,
            label=f"{name} tag response",
        )

        platform_manifest = item["platform_manifest"]
        if not isinstance(platform_manifest, dict) or set(platform_manifest) != response_fields:
            raise ValueError(f"{name} platform manifest evidence is malformed")
        if (
            platform_manifest["status"] != "HTTP 200"
            or not isinstance(platform_manifest["media_type"], str)
            or platform_manifest["media_type"] not in MANIFEST_MEDIA_TYPES
            or not isinstance(platform_manifest["digest"], str)
            or not _DIGEST_RE.fullmatch(platform_manifest["digest"])
        ):
            raise ValueError(f"{name} platform manifest evidence is invalid")

        if item["resolution_kind"] == "index":
            if (
                tag_response["media_type"] not in INDEX_MEDIA_TYPES
                or item["platform_evidence_source"] != "index-descriptor"
                or item["config_blob"] is not None
                or item["direct_digest_lookup"] is not None
            ):
                raise ValueError(f"{name} index resolution evidence is inconsistent")
            _validate_digest_evidence(
                platform_manifest["digest_evidence"],
                platform_manifest["digest"],
                parent_descriptor_digest=platform_manifest["digest"],
                label=f"{name} platform manifest",
            )
            expected_platform_request = (
                f"https://{expected['registry']}/v2/{expected['repository']}/manifests/{platform_manifest['digest']}"
            )
        elif item["resolution_kind"] == "manifest":
            if (
                tag_response["media_type"] not in MANIFEST_MEDIA_TYPES
                or item["platform_evidence_source"] != "image-config"
                or tag_response["digest"] != platform_manifest["digest"]
                or platform_manifest["media_type"] != tag_response["media_type"]
            ):
                raise ValueError(f"{name} direct manifest evidence is inconsistent")
            _validate_digest_evidence(
                platform_manifest["digest_evidence"],
                platform_manifest["digest"],
                parent_descriptor_digest=None,
                label=f"{name} digest-resolved platform manifest",
            )
            lookup = item["direct_digest_lookup"]
            lookup_fields = {
                "request", "status", "media_type", "requested_digest", "calculated_digest",
                "matches_requested_digest", "digest_evidence",
            }
            if not isinstance(lookup, dict) or set(lookup) != lookup_fields:
                raise ValueError(f"{name} direct digest lookup evidence is malformed")
            if (
                lookup["request"] != f"https://{expected['registry']}/v2/{expected['repository']}/manifests/{tag_response['digest']}"
                or lookup["status"] != "HTTP 200"
                or lookup["media_type"] != tag_response["media_type"]
                or lookup["requested_digest"] != tag_response["digest"]
                or lookup["calculated_digest"] != tag_response["digest"]
                or lookup["matches_requested_digest"] is not True
                or lookup["request"] != platform_manifest["request"]
                or lookup["status"] != platform_manifest["status"]
                or lookup["media_type"] != platform_manifest["media_type"]
                or lookup["calculated_digest"] != platform_manifest["digest"]
                or lookup["digest_evidence"] != platform_manifest["digest_evidence"]
            ):
                raise ValueError(f"{name} direct digest lookup result is inconsistent")
            _validate_digest_evidence(
                lookup["digest_evidence"],
                lookup["calculated_digest"],
                parent_descriptor_digest=None,
                label=f"{name} direct digest lookup",
            )
            config_blob = item["config_blob"]
            config_fields = {
                "request", "status", "media_type", "descriptor_media_type", "digest", "size"
            }
            if not isinstance(config_blob, dict) or set(config_blob) != config_fields:
                raise ValueError(f"{name} image config evidence is malformed")
            if (
                not isinstance(config_blob["digest"], str)
                or not _DIGEST_RE.fullmatch(config_blob["digest"])
                or config_blob["request"] !=
                f"https://{expected['registry']}/v2/{expected['repository']}/blobs/{config_blob['digest']}"
                or config_blob["status"] != "HTTP 200"
                or not isinstance(config_blob["media_type"], str)
                or config_blob["media_type"] not in CONFIG_RESPONSE_MEDIA_TYPES
                or not isinstance(config_blob["descriptor_media_type"], str)
                or config_blob["descriptor_media_type"] not in CONFIG_MEDIA_TYPES
                or isinstance(config_blob["size"], bool)
                or not isinstance(config_blob["size"], int)
                or config_blob["size"] <= 0
                or config_blob["size"] > 1024 * 1024
            ):
                raise ValueError(f"{name} image config response evidence is invalid")
            expected_platform_request = lookup["request"]
        else:
            raise ValueError(f"{name} verification has an unsupported resolution kind")

        if platform_manifest["request"] != expected_platform_request:
            raise ValueError(f"{name} platform manifest request is inconsistent")
        expected_build_reference = f"{item['configured_reference']}@{platform_manifest['digest']}"
        if item["build_reference"] != expected_build_reference:
            raise ValueError(f"{name} build reference does not match its verified platform manifest digest")
        resolved[destinations[name]] = item["build_reference"]
    return resolved


def openai_lock_closure(lock_path: Path, roots: tuple[str, ...] = ("openai",)) -> list[dict]:
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    packages = {}
    for package in lock.get("package", []):
        packages.setdefault(_name(package["name"]), []).append(package)
    normalized_roots = tuple(dict.fromkeys(_name(root) for root in roots))
    if not normalized_roots:
        raise ValueError("at least one locked runtime package is required")
    found, pending = {}, list(normalized_roots)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        candidates = packages.get(name, [])
        if len(candidates) != 1:
            raise ValueError(f"expected exactly one uv.lock package for {name}, found {len(candidates)}")
        package = candidates[0]
        if name == "openai" and package["version"] != OPENAI_VERSION:
            raise ValueError(f"expected openai=={OPENAI_VERSION}, got {package['version']}")
        if name == "huggingface-hub" and package["version"] != "1.33.0":
            raise ValueError(f"expected huggingface-hub==1.33.0, got {package['version']}")
        hashes = [wheel.get("hash") for wheel in package.get("wheels", [])]
        if not hashes or any(not isinstance(h, str) or not h.startswith("sha256:") for h in hashes):
            raise ValueError(f"missing locked wheel hashes for {name}")
        found[name] = package
        pending.extend(_name(dep) for dep in package.get("dependencies", []) if _name(dep) not in found)
    return [found[name] for name in sorted(found)]


def render_requirements(lock_path: Path, roots: tuple[str, ...] = ("openai",)) -> str:
    slash = chr(92)
    lines = [f"# Generated from uv.lock; runtime roots: {', '.join(roots)}.",
             "# Install with pip --require-hashes --only-binary=:all:."]
    for package in openai_lock_closure(lock_path, roots):
        hashes = sorted({wheel["hash"] for wheel in package["wheels"]})
        lines.append(f"{_name(package['name'])}=={package['version']} {slash}")
        for index, digest in enumerate(hashes):
            suffix = f" {slash}" if index + 1 < len(hashes) else ""
            lines.append(f"    --hash={digest}{suffix}")
    return "\n".join(lines) + "\n"


def _copy(source: Path, target: Path) -> None:
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(f"required regular source file missing: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _context_file_hashes(folder: Path) -> dict[str, str]:
    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and path.name != "context-manifest.json"
    }


def _manifest(folder: Path, base: str) -> dict:
    return {"base_image": base, "files_sha256": _context_file_hashes(folder)}


def build_contexts(
    repo_root: Path,
    output_root: Path,
    *,
    verification_report: Any,
    expected_run_id: str,
    expected_run_attempt: str,
) -> dict[str, Path]:
    base_images = verified_base_images(
        verification_report,
        expected_run_id=expected_run_id,
        expected_run_attempt=expected_run_attempt,
    )
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite context output: {output_root}")
    output_root.mkdir(parents=True)
    root = repo_root.resolve()
    source, definitions = root / PROJECT, root / IMAGE_BUILD
    contexts = {"serving": output_root / "serving", "evaluator": output_root / "evaluator"}
    for name, base in base_images.items():
        context = contexts[name]
        context.mkdir()
        for filename in ("Containerfile", ".dockerignore"):
            _copy(definitions / name / filename, context / filename)
        _copy(definitions / "msa_exec.py", context / "msa_exec.py")
        if name == "serving":
            _copy(source / "baseline_a_server.py", context / "baseline_a_server.py")
            _copy(source / "bucket_io.py", context / "bucket_io.py")
        else:
            (context / "requirements.lock").write_text(render_requirements(root / "uv.lock", roots=("openai", "huggingface-hub")), encoding="utf-8")
            _copy(source / "baseline_a_job.py", context / "run_baseline_a.py")
            for filename in EVALUATOR_FILES:
                _copy(source / filename, context / "minimum_safe_action" / filename)
        (context / "context-manifest.json").write_text(
            json.dumps(_manifest(context, base), sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
    return contexts


def emit_verified_base_image_outputs(
    contexts: dict[str, Path],
    verification_report: Any,
    *,
    expected_run_id: str,
    expected_run_attempt: str,
    github_output: Path,
) -> dict[str, str]:
    """Emit build-step outputs only when generated context manifests match verified refs."""
    references = verified_base_images(
        verification_report,
        expected_run_id=expected_run_id,
        expected_run_attempt=expected_run_attempt,
    )
    if set(contexts) != set(references):
        raise ValueError("both serving and evaluator contexts are required for Docker build outputs")

    for role, reference in references.items():
        context = contexts[role]
        try:
            manifest = _load_json_document(context / "context-manifest.json", f"{role} context manifest")
        except ValueError as exc:
            raise ValueError(f"{role} context manifest is missing or invalid: {exc}") from exc
        if not isinstance(manifest, dict) or set(manifest) != {"base_image", "files_sha256"}:
            raise ValueError(f"{role} context manifest has missing or unexpected fields")
        if manifest["base_image"] != reference:
            raise ValueError(f"{role} context manifest base image differs from verified output")
        if manifest["files_sha256"] != _context_file_hashes(context):
            raise ValueError(f"{role} context contents differ from their manifest")

    # References have already been checked against fixed repository/tag values and
    # a lowercase SHA-256 digest. This also prevents GITHUB_OUTPUT line injection.
    outputs = {
        "serving_base_image": references["serving"],
        "evaluator_base_image": references["evaluator"],
    }
    github_output.parent.mkdir(parents=True, exist_ok=True)
    with github_output.open("a", encoding="utf-8", newline="\n") as stream:
        for name, reference in outputs.items():
            stream.write(f"{name}={reference}\n")
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--verification-report", type=Path, required=True)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--expected-run-attempt", required=True)
    parser.add_argument("--github-output", type=Path, required=True)
    args = parser.parse_args()
    report = _load_json_document(args.verification_report, "base-image verification report")
    contexts = build_contexts(
        args.repo_root,
        args.output_root,
        verification_report=report,
        expected_run_id=args.expected_run_id,
        expected_run_attempt=args.expected_run_attempt,
    )
    emit_verified_base_image_outputs(
        contexts,
        report,
        expected_run_id=args.expected_run_id,
        expected_run_attempt=args.expected_run_attempt,
        github_output=args.github_output,
    )
    for name, path in contexts.items():
        print(f"{name}_context={path}")


if __name__ == "__main__":
    main()
