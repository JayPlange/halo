"""Read-only OCI manifest verification for the two approved MSA build bases."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

ACCEPT = ", ".join(
    (
        "application/vnd.oci.image.index.v1+json",
        "application/vnd.docker.distribution.manifest.list.v2+json",
        "application/vnd.oci.image.manifest.v1+json",
        "application/vnd.docker.distribution.manifest.v2+json",
    )
)
INDEX_TYPES = {
    "application/vnd.oci.image.index.v1+json",
    "application/vnd.docker.distribution.manifest.list.v2+json",
}
MANIFEST_TYPES = {
    "application/vnd.oci.image.manifest.v1+json",
    "application/vnd.docker.distribution.manifest.v2+json",
}
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_METADATA_RESPONSE_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024


class _RejectRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_RejectRedirectHandler())


def _open_response(request, *, timeout: int):
    """Open one request with the fixed no-redirect transport."""
    return _NO_REDIRECT_OPENER.open(request, timeout=timeout)


IMAGE_REFERENCES = (
    {
        "name": "HALO serving",
        "registry": "public.ecr.aws",
        "repository": "whitecircle/halo",
        "tag": "vllm-0.32.0-1.3.0",
        "configured_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        "canonical_reference": "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        "token_url": "https://public.ecr.aws/token/?service=public.ecr.aws",
    },
    {
        "name": "Python evaluator",
        "registry": "registry-1.docker.io",
        "repository": "library/python",
        "tag": "3.12-slim",
        "configured_reference": "python:3.12-slim",
        "canonical_reference": "docker.io/library/python:3.12-slim",
        "token_url": "https://auth.docker.io/token?"
        + urllib.parse.urlencode(
            {
                "service": "registry.docker.io",
                "scope": "repository:library/python:pull",
            }
        ),
    },
)


class ManifestVerificationError(RuntimeError):
    """Raised when registry metadata cannot prove the expected immutable manifests."""


VERIFICATION_SCHEMA_VERSION = "msa.base-image-verification/1.0"


def _media_type(headers) -> str:
    value = headers.get("Content-Type", "")
    return value.split(";", 1)[0].strip().lower()


def _digest_header(headers, body: bytes, expected: str | None = None) -> str:
    digest = headers.get("Docker-Content-Digest")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise ManifestVerificationError("registry omitted a valid Docker-Content-Digest header")
    calculated = "sha256:" + hashlib.sha256(body).hexdigest()
    if digest != calculated:
        raise ManifestVerificationError("registry digest header does not match manifest bytes")
    if expected is not None and digest != expected:
        raise ManifestVerificationError("manifest digest differs from the parent descriptor")
    return digest


def _read_limited(response, *, limit: int = MAX_METADATA_RESPONSE_BYTES) -> bytes:
    headers = response.headers
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        content_lengths = get_all("Content-Length") or []
    else:
        content_lengths = [
            value for name, value in headers.items() if isinstance(name, str) and name.lower() == "content-length"
        ]
    if len(content_lengths) > 1:
        raise ManifestVerificationError("registry returned multiple Content-Length headers")
    content_length = content_lengths[0] if content_lengths else None
    if content_length is not None:
        if not isinstance(content_length, str) or not re.fullmatch(r"[0-9]+", content_length.strip()):
            raise ManifestVerificationError("registry returned an invalid Content-Length")
        normalized_length = content_length.strip().lstrip("0") or "0"
        limit_text = str(limit)
        if len(normalized_length) > len(limit_text) or (
            len(normalized_length) == len(limit_text) and normalized_length > limit_text
        ):
            raise ManifestVerificationError("registry response exceeds the metadata size limit")

    body = bytearray()
    while True:
        requested = min(_READ_CHUNK_BYTES, limit + 1 - len(body))
        chunk = response.read(requested)
        if not isinstance(chunk, (bytes, bytearray)):
            raise ManifestVerificationError("registry response body is not bytes")
        if not chunk:
            return bytes(body)
        body.extend(chunk)
        if len(body) > limit:
            raise ManifestVerificationError("registry response exceeds the metadata size limit")


def _fetch_json(
    url: str,
    headers: dict[str, str],
    *,
    expected_media_types: set[str] | None = None,
):
    request = urllib.request.Request(url, headers={"User-Agent": "MSA-readonly-manifest-verifier/1.0", **headers})
    try:
        response = _open_response(request, timeout=20)
    except urllib.error.HTTPError as error:
        error.close()
        raise
    with response:
        status = getattr(response, "status", None)
        if status is None and hasattr(response, "getcode"):
            status = response.getcode()
        if isinstance(status, int) and 300 <= status < 400:
            raise ManifestVerificationError(f"registry redirect rejected (HTTP {status})")
        if status != 200:
            raise ManifestVerificationError(f"registry returned HTTP {status}")

        final_url = response.geturl() if hasattr(response, "geturl") else url
        original = urllib.parse.urlsplit(url)
        final = urllib.parse.urlsplit(final_url)
        if (
            original.scheme != "https"
            or final.scheme != "https"
            or final.hostname != original.hostname
            or final.port != original.port
            or final.path != original.path
            or final.query != original.query
            or final.username is not None
            or final.password is not None
            or final.fragment
        ):
            raise ManifestVerificationError("registry response URL differs from the exact HTTPS request URL")

        media = _media_type(response.headers)
        if expected_media_types is not None and media not in expected_media_types:
            raise ManifestVerificationError(f"unexpected registry response media type: {media or '<missing>'}")
        body = _read_limited(response)
        digest = response.headers.get("Docker-Content-Digest")
    try:
        parsed = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestVerificationError("registry response is not valid JSON") from exc
    if not isinstance(parsed, dict):
        raise ManifestVerificationError("registry response JSON must be an object")
    return parsed, media, digest, body


def _resolve_one(reference: dict) -> dict:
    token_body, _, _, _ = _fetch_json(
        reference["token_url"],
        {"Accept": "application/json"},
        expected_media_types={"application/json"},
    )
    token = token_body.get("token") or token_body.get("access_token")
    if not isinstance(token, str) or not token:
        raise ManifestVerificationError("public registry token endpoint returned no bearer token")

    registry = reference["registry"]
    repository = reference["repository"]
    tag = reference["tag"]
    registry_root = f"https://{registry}/v2/{repository}/manifests/"
    auth = {"Authorization": "Bearer " + token, "Accept": ACCEPT}
    index, index_media, index_header, index_raw = _fetch_json(
        registry_root + tag,
        auth,
        expected_media_types=INDEX_TYPES | MANIFEST_TYPES,
    )
    if index_media not in INDEX_TYPES or index.get("mediaType") not in INDEX_TYPES:
        raise ManifestVerificationError("tag response is not an OCI index or Docker manifest list")
    if index_media != index.get("mediaType"):
        raise ManifestVerificationError("index response media type disagrees with its JSON mediaType")
    index_digest = _digest_header({"Docker-Content-Digest": index_header}, index_raw)
    if index.get("schemaVersion") != 2 or not isinstance(index.get("manifests"), list):
        raise ManifestVerificationError("index is missing schemaVersion 2 or its manifest descriptors")

    platform_descriptors = []
    for item in index["manifests"]:
        if not isinstance(item, dict) or item.get("mediaType") not in MANIFEST_TYPES:
            raise ManifestVerificationError("index contains a malformed or unsupported manifest descriptor")
        if not isinstance(item.get("digest"), str) or not DIGEST_RE.fullmatch(item["digest"]):
            raise ManifestVerificationError("index contains a descriptor with an invalid digest")
        platform = item.get("platform")
        if platform is not None and not isinstance(platform, dict):
            raise ManifestVerificationError("index descriptor platform must be an object when present")
        if platform and isinstance(platform.get("os"), str) and isinstance(platform.get("architecture"), str):
            suffix = "/" + platform["variant"] if isinstance(platform.get("variant"), str) else ""
            platform_descriptors.append(platform["os"] + "/" + platform["architecture"] + suffix)
    amd64 = []
    for descriptor in index["manifests"]:
        platform = descriptor.get("platform") or {}
        if platform.get("os") == "linux" and platform.get("architecture") == "amd64" and not platform.get("variant"):
            amd64.append(descriptor)
    if len(amd64) != 1:
        raise ManifestVerificationError(f"expected exactly one linux/amd64 descriptor, found {len(amd64)}")
    descriptor = amd64[0]
    child_digest = descriptor.get("digest")
    child_media = descriptor.get("mediaType")
    if not isinstance(child_digest, str) or not DIGEST_RE.fullmatch(child_digest):
        raise ManifestVerificationError("linux/amd64 descriptor has an invalid digest")
    if child_media not in MANIFEST_TYPES:
        raise ManifestVerificationError("linux/amd64 descriptor has an unsupported image manifest media type")

    child, child_response_media, child_header, child_raw = _fetch_json(
        registry_root + child_digest,
        auth,
        expected_media_types={child_media},
    )
    resolved_child = _digest_header({"Docker-Content-Digest": child_header}, child_raw, child_digest)
    if child_response_media != child_media or child.get("mediaType") != child_media:
        raise ManifestVerificationError("child manifest media type disagrees with its index descriptor")
    if child.get("schemaVersion") != 2 or "manifests" in child:
        raise ManifestVerificationError("linux/amd64 child is not a schemaVersion 2 image manifest")

    return {
        "name": reference["name"],
        "registry": registry,
        "repository": repository,
        "tag": tag,
        "reference": reference["configured_reference"],
        "canonical_reference": reference["canonical_reference"],
        "tag_manifest_request": registry_root + tag,
        "tag_response_status": "HTTP 200",
        "index_digest": index_digest,
        "index_digest_evidence": "Docker-Content-Digest matched SHA-256 of response bytes",
        "index_media_type": index_media,
        "platform_descriptors": sorted(set(platform_descriptors)),
        "platform": "linux/amd64",
        "platform_descriptor_media_type": child_media,
        "platform_child_request": registry_root + child_digest,
        "platform_child_response_status": "HTTP 200",
        "platform_child_digest": resolved_child,
        "platform_child_digest_evidence": "child digest matched index descriptor, Docker-Content-Digest, and SHA-256 of response bytes",
        "platform_child_media_type": child_response_media,
        "status": "VERIFIED",
    }


def _render_report(results: list[dict], timestamp: str) -> str:
    lines = [
        "# MSA base-image registry manifest verification",
        "",
        f"Retrieved at: `{timestamp}`",
        "",
        "Read-only registry manifest requests only. No image config blobs or layers were requested.",
        "",
    ]
    for result in results:
        lines.extend((f"## {result['name']}", ""))
        lines.append(f"- Status: **{result['status']}**")
        lines.append(f"- Exact configured reference: `{result['reference']}`")
        lines.append(f"- Canonical registry reference: `{result['canonical_reference']}`")
        lines.append(
            f"- Registry/repository/tag: `{result['registry']}` / `{result['repository']}` / `{result['tag']}`"
        )
        lines.append(
            f"- Tag manifest request: `GET {result['tag_manifest_request']}` ({result.get('tag_response_status', 'not verified')})"
        )
        if result.get("index_digest"):
            lines.append(f"- OCI index digest: `{result['index_digest']}`")
            lines.append(f"- Index media type: `{result['index_media_type']}`")
            lines.append(f"- Platform descriptors in index: `{', '.join(result['platform_descriptors'])}`")
            lines.append(f"- Index digest evidence: {result['index_digest_evidence']}.")
        if result.get("platform"):
            lines.append(f"- Platform descriptor: `{result['platform']}` ({result['platform_descriptor_media_type']})")
            lines.append(
                f"- Child manifest request: `GET {result['platform_child_request']}` ({result['platform_child_response_status']})"
            )
            lines.append(f"- Platform child manifest digest: `{result['platform_child_digest']}`")
            lines.append(f"- Child manifest digest evidence: {result['platform_child_digest_evidence']}.")
            lines.append(f"- Child manifest media type: `{result['platform_child_media_type']}`")
        if result.get("error"):
            lines.append(f"- Verification error: `{result['error']}`")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _verified_document(results: list[dict], run_id: str, run_attempt: str) -> dict:
    expected_names = {reference["name"] for reference in IMAGE_REFERENCES}
    if {result.get("name") for result in results} != expected_names or any(
        result.get("status") != "VERIFIED" for result in results
    ):
        raise ManifestVerificationError("cannot create build evidence unless both expected base images verified")
    images = {}
    for result in results:
        images[result["name"]] = {
            "registry": result["registry"],
            "repository": result["repository"],
            "tag": result["tag"],
            "configured_reference": result["reference"],
            "canonical_reference": result["canonical_reference"],
            "platform": result["platform"],
            "index_digest": result["index_digest"],
            "platform_child_digest": result["platform_child_digest"],
            "build_reference": f"{result['reference']}@{result['platform_child_digest']}",
            "status": "VERIFIED",
        }
    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "run_id": run_id,
        "run_attempt": run_attempt,
        "status": "VERIFIED",
        "images": images,
    }


def verify_references(
    timestamp: str | None = None,
    *,
    verification_output: Path | None = None,
    github_output: Path | None = None,
    run_id: str | None = None,
    run_attempt: str | None = None,
) -> tuple[str, bool]:
    results = []
    for reference in IMAGE_REFERENCES:
        try:
            results.append(_resolve_one(reference))
        except Exception as exc:
            results.append(
                {
                    "name": reference["name"],
                    "registry": reference["registry"],
                    "repository": reference["repository"],
                    "tag": reference["tag"],
                    "reference": reference["configured_reference"],
                    "canonical_reference": reference["canonical_reference"],
                    "tag_manifest_request": f"https://{reference['registry']}/v2/{reference['repository']}/manifests/{reference['tag']}",
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                }
            )
    report = _render_report(results, timestamp or datetime.now(UTC).isoformat())
    success = all(result["status"] == "VERIFIED" for result in results)
    if success and (verification_output is not None or github_output is not None):
        if not isinstance(run_id, str) or not re.fullmatch(r"[0-9]+", run_id):
            raise ValueError("a decimal workflow run ID is required to emit build verification evidence")
        if not isinstance(run_attempt, str) or not re.fullmatch(r"[0-9]+", run_attempt):
            raise ValueError("a decimal workflow run attempt is required to emit build verification evidence")
        document = _verified_document(results, run_id, run_attempt)
        encoded = base64.urlsafe_b64encode(
            json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).decode("ascii")
        if verification_output is not None:
            verification_output.parent.mkdir(parents=True, exist_ok=True)
            with verification_output.open("x", encoding="utf-8") as stream:
                json.dump(document, stream, sort_keys=True, separators=(",", ":"))
                stream.write("\n")
        if github_output is not None:
            with github_output.open("a", encoding="utf-8") as stream:
                stream.write(f"verification_json_b64={encoded}\n")
    return report, success


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--verification-output", type=Path)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--run-attempt")
    args = parser.parse_args()
    report, success = verify_references(
        verification_output=args.verification_output,
        github_output=args.github_output,
        run_id=args.run_id,
        run_attempt=args.run_attempt,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with Path(summary).open("a", encoding="utf-8") as stream:
            stream.write(report + "\n")
    sys.stdout.write(report)
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
