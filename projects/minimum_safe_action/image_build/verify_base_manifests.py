"""Read-only OCI manifest verification for the two approved MSA build bases."""

from __future__ import annotations

import argparse
import base64
import hashlib
import ipaddress
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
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
CONFIG_TYPES = {
    "application/vnd.oci.image.config.v1+json",
    "application/vnd.docker.container.image.v1+json",
}
DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
MAX_METADATA_RESPONSE_BYTES = 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_CONFIG_BLOB_REDIRECT_HOST = "d5l0dvt14r5h8.cloudfront.net"
_CONFIG_BLOB_REDIRECT_HOSTS = frozenset(
    {_CONFIG_BLOB_REDIRECT_HOST, "d2glxqk2uabbnd.cloudfront.net"}
)
_USER_AGENT = "MSA-readonly-manifest-verifier/1.0"
HTTP_429_MAX_ATTEMPTS = 4  # Four total requests, including the initial attempt.
HTTP_429_MAX_DELAY_SECONDS = 5
HTTP_429_RETRY_WINDOW_SECONDS = 30


class _RejectRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_NO_REDIRECT_OPENER = urllib.request.build_opener(_RejectRedirectHandler())


def _open_response(request, *, timeout: int):
    """Open a request, retrying only HTTP 429 within a bounded retry budget.

    A valid Retry-After delay above the per-delay cap is not shortened: the
    429 is returned to the caller instead. The total retry window is 30s,
    there are at most four attempts, and fallback delays are 1s, 2s, then 4s.
    """
    deadline = time.monotonic() + HTTP_429_RETRY_WINDOW_SECONDS
    last_429 = None
    for attempt in range(1, HTTP_429_MAX_ATTEMPTS + 1):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if last_429 is not None:
                raise last_429
            raise TimeoutError("registry retry window expired")
        try:
            return _NO_REDIRECT_OPENER.open(request, timeout=min(timeout, remaining))
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == HTTP_429_MAX_ATTEMPTS:
                raise
            last_429 = error
            retry_after = _retry_after_seconds(error.headers)
            if retry_after is None:
                delay = min(2 ** (attempt - 1), HTTP_429_MAX_DELAY_SECONDS)
            elif retry_after > HTTP_429_MAX_DELAY_SECONDS:
                # Do not retry sooner than a valid server-provided delay.
                raise
            else:
                delay = retry_after
            remaining = deadline - time.monotonic()
            if remaining <= delay:
                raise
            error.close()
            time.sleep(delay)


def _retry_after_seconds(headers) -> float | None:
    """Parse one Retry-After value as delta-seconds or an HTTP-date."""
    values = _header_values(headers, "Retry-After") if headers is not None else []
    if len(values) != 1 or not isinstance(values[0], str):
        return None
    value = values[0].strip()
    if re.fullmatch(r"[0-9]+", value):
        return float(int(value))
    try:
        retry_at = parsedate_to_datetime(value)
        if retry_at.tzinfo is None:
            return None
        return max(0.0, (retry_at - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return None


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


class RegistryRequestFailure(ManifestVerificationError):
    """A safe, stage-aware summary of a failed registry request."""

    def __init__(
        self,
        stage: str,
        *,
        status: int | None = None,
        location_present: bool | None = None,
        redirect_destination: dict | None = None,
        error_type: str | None = None,
    ) -> None:
        self.stage = stage
        self.status = status
        self.location_present = location_present
        self.redirect_destination = redirect_destination
        self.error_type = error_type

        if status is not None and 300 <= status < 400:
            parts = [f"{error_type or 'HTTPError'}: registry redirect rejected during {stage} (HTTP {status})"]
        else:
            parts = [f"{error_type or 'HTTPError'} during {stage}"]
            if status is not None:
                parts.append(f"HTTP {status}")
        if location_present:
            parts.append("Location present")
            if redirect_destination is not None:
                safe_fields = []
                if redirect_destination.get("scheme") is not None:
                    safe_fields.append(f"scheme={redirect_destination['scheme']}")
                if redirect_destination.get("hostname") is not None:
                    safe_fields.append(f"hostname={redirect_destination['hostname']}")
                if type(redirect_destination.get("path_present")) is bool:
                    safe_fields.append(f"path_present={str(redirect_destination['path_present']).lower()}")
                parts.append(
                    "redirect destination (" + ", ".join(safe_fields) + ")"
                    if safe_fields
                    else "redirect destination unavailable; raw value suppressed"
                )
            else:
                parts.append("redirect destination could not be safely parsed")
        super().__init__(": ".join(parts))

    def as_record(self) -> dict:
        return {
            "stage": self.stage,
            "http_status": self.status,
            "location_present": self.location_present,
            "redirect_destination": self.redirect_destination,
        }


VERIFICATION_SCHEMA_VERSION = "msa.base-image-verification/1.2"
DIAGNOSTIC_SCHEMA_VERSION = "msa.base-image-verification-diagnostics/1.0"
_CONFIG_REDIRECT_OUTCOMES = {"not_encountered", "approved_followed", "rejected"}


def _set_config_redirect_diagnostic(
    diagnostic: dict | None,
    outcome: str,
    destination_hostname: str | None = None,
) -> None:
    if diagnostic is None:
        return
    diagnostic["outcome"] = outcome
    diagnostic["destination_hostname"] = (
        destination_hostname if outcome == "approved_followed" else None
    )


def _media_type(headers) -> str:
    value = headers.get("Content-Type", "")
    return value.split(";", 1)[0].strip().lower()


def _header_values(headers, name: str) -> list[str]:
    get_all = getattr(headers, "get_all", None)
    if callable(get_all):
        values = get_all(name) or []
    else:
        values = [
            value
            for key, value in headers.items()
            if isinstance(key, str) and key.lower() == name.lower()
        ]
    return list(values)


def _validated_redirect_hostname(hostname: str | None) -> str | None:
    if not isinstance(hostname, str) or not hostname or any(ord(char) < 0x21 or ord(char) == 0x7F for char in hostname):
        return None
    if "%" in hostname:
        return None
    try:
        return ipaddress.ip_address(hostname).compressed
    except ValueError:
        pass
    try:
        ascii_hostname = hostname.encode("idna").decode("ascii").lower().removesuffix(".")
    except UnicodeError:
        return None
    if not ascii_hostname or len(ascii_hostname) > 253:
        return None
    labels = ascii_hostname.split(".")
    if any(
        not re.fullmatch(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?", label)
        for label in labels
    ):
        return None
    return ascii_hostname


def _safe_redirect_destination(headers, request_url: str) -> tuple[bool, dict | None]:
    if headers is None:
        return False, None
    values = _header_values(headers, "Location")
    if not values:
        return False, None
    if len(values) != 1 or not isinstance(values[0], str):
        return True, None
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in values[0]):
        return True, None
    try:
        parsed = urllib.parse.urlsplit(urllib.parse.urljoin(request_url, values[0]))
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return True, None
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            return True, None
        hostname = _validated_redirect_hostname(parsed.hostname)
        if hostname is None:
            return True, None
        return True, {
            "scheme": scheme,
            "hostname": hostname,
            "path_present": bool(parsed.path),
        }
    except (TypeError, ValueError):
        return True, None


def _digest_evidence(
    header_values: list[str],
    body: bytes,
    *,
    parent_descriptor_digest: str | None = None,
) -> dict:
    calculated = "sha256:" + hashlib.sha256(body).hexdigest()
    if len(header_values) > 1:
        raise ManifestVerificationError("registry returned multiple Docker-Content-Digest headers")
    header_present = bool(header_values)
    header_digest = header_values[0] if header_present else None
    if header_present:
        if not isinstance(header_digest, str) or not DIGEST_RE.fullmatch(header_digest):
            raise ManifestVerificationError("registry returned a malformed Docker-Content-Digest header")
        if header_digest != calculated:
            raise ManifestVerificationError("registry digest header does not match manifest bytes")
    parent_compared = parent_descriptor_digest is not None
    parent_passed = None
    if parent_compared:
        if not DIGEST_RE.fullmatch(parent_descriptor_digest):
            raise ManifestVerificationError("parent descriptor has an invalid SHA-256 digest")
        if calculated != parent_descriptor_digest:
            raise ManifestVerificationError("manifest digest differs from the parent descriptor")
        parent_passed = True
    return {
        "calculation": "sha256-exact-response-bytes",
        "calculated_digest": calculated,
        "registry_header": {
            "present": header_present,
            "value": header_digest,
            "verified": header_present,
        },
        "parent_descriptor": {
            "compared": parent_compared,
            "expected_digest": parent_descriptor_digest,
            "passed": parent_passed,
        },
    }


def _validate_image_manifest(document: dict, response_media: str, label: str) -> dict:
    if response_media not in MANIFEST_TYPES or document.get("mediaType") != response_media:
        raise ManifestVerificationError(f"{label} media type is unsupported or disagrees with its JSON mediaType")
    if type(document.get("schemaVersion")) is not int or document["schemaVersion"] != 2:
        raise ManifestVerificationError(f"{label} is not schemaVersion 2")
    if "manifests" in document:
        raise ManifestVerificationError(f"{label} must not contain an index manifests field")
    layers = document.get("layers")
    if not isinstance(layers, list):
        raise ManifestVerificationError(f"{label} is missing its layers array")
    for layer in layers:
        _validate_descriptor(
            layer,
            "image layer",
            allowed_media_types=None,
            min_size=0,
            max_size=None,
        )
    config_descriptor = document.get("config")
    _validate_descriptor(
        config_descriptor,
        "image config",
        allowed_media_types=CONFIG_TYPES,
        max_size=MAX_METADATA_RESPONSE_BYTES,
    )
    return config_descriptor


def _validate_index_schema(document: dict, label: str) -> None:
    if type(document.get("schemaVersion")) is not int or document["schemaVersion"] != 2:
        raise ManifestVerificationError(f"{label} is not schemaVersion 2")


def _validate_optional_digest_header(header_values: list[str], calculated: str) -> None:
    if len(header_values) > 1:
        raise ManifestVerificationError("registry returned multiple Docker-Content-Digest headers")
    if header_values:
        value = header_values[0]
        if not isinstance(value, str) or not DIGEST_RE.fullmatch(value) or value != calculated:
            raise ManifestVerificationError("image config registry digest header does not match response bytes")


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


def _reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ManifestVerificationError("registry JSON contains duplicate object keys")
        result[key] = value
    return result


def _reject_nonfinite_json(value):
    raise ManifestVerificationError(f"registry JSON contains unsupported numeric constant: {value}")


def _parse_json_object(body: bytes, label: str) -> dict:
    try:
        parsed = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_nonfinite_json,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ManifestVerificationError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(parsed, dict):
        raise ManifestVerificationError(f"{label} JSON must be an object")
    return parsed


def _fetch_bytes(
    url: str,
    headers: dict[str, str],
    *,
    stage: str = "manifest_request",
    expected_media_types: set[str] | None = None,
) -> tuple[bytes, str, list[str], str]:
    request = urllib.request.Request(url, headers={"User-Agent": "MSA-readonly-manifest-verifier/1.0", **headers})
    try:
        response = _open_response(request, timeout=20)
    except urllib.error.HTTPError as error:
        location_present, destination = _safe_redirect_destination(error.headers, url)
        status = error.code
        error.close()
        raise RegistryRequestFailure(
            stage,
            status=status,
            location_present=location_present,
            redirect_destination=destination,
        ) from None
    except Exception as error:
        raise RegistryRequestFailure(stage, error_type=type(error).__name__) from None
    with response:
        status = getattr(response, "status", None)
        if status is None and hasattr(response, "getcode"):
            status = response.getcode()
        if isinstance(status, int) and 300 <= status < 400:
            location_present, destination = _safe_redirect_destination(response.headers, url)
            raise RegistryRequestFailure(
                stage,
                status=status,
                location_present=location_present,
                redirect_destination=destination,
            )
        if status != 200:
            location_present, destination = _safe_redirect_destination(response.headers, url)
            raise RegistryRequestFailure(
                stage,
                status=status if isinstance(status, int) else None,
                location_present=location_present,
                redirect_destination=destination,
            )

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
            raise ManifestVerificationError("unexpected registry response media type")
        body = _read_limited(response)
        digest_headers = _header_values(response.headers, "Docker-Content-Digest")
    return body, media, digest_headers, "HTTP 200"


def _fetch_json(
    url: str,
    headers: dict[str, str],
    *,
    stage: str = "manifest_request",
    expected_media_types: set[str] | None = None,
):
    body, media, digest, _ = _fetch_bytes(
        url,
        headers,
        stage=stage,
        expected_media_types=expected_media_types,
    )
    return _parse_json_object(body, "registry response"), media, digest, body


def _validate_descriptor(
    descriptor: object,
    label: str,
    *,
    allowed_media_types: set[str] | None,
    min_size: int = 1,
    max_size: int | None,
):
    if not isinstance(descriptor, dict):
        raise ManifestVerificationError(f"{label} descriptor must be an object")
    media_type = descriptor.get("mediaType")
    digest = descriptor.get("digest")
    size = descriptor.get("size")
    if not isinstance(media_type, str) or not media_type:
        raise ManifestVerificationError(f"{label} descriptor is missing a media type")
    if allowed_media_types is not None and media_type not in allowed_media_types:
        raise ManifestVerificationError(f"{label} descriptor has an unsupported media type")
    if not isinstance(digest, str) or not DIGEST_RE.fullmatch(digest):
        raise ManifestVerificationError(f"{label} descriptor has an invalid SHA-256 digest")
    if isinstance(size, bool) or not isinstance(size, int) or size < min_size:
        raise ManifestVerificationError(f"{label} descriptor size must be at least {min_size}")
    if max_size is not None and size > max_size:
        raise ManifestVerificationError(f"{label} descriptor exceeds the metadata size limit")
    return media_type, digest, size


def _validated_config_blob_redirect(location_headers) -> str | None:
    values = _header_values(location_headers, "Location")
    if len(values) != 1 or not isinstance(values[0], str):
        return None
    location = values[0]
    if (
        not location
        or any(ord(char) < 0x21 or ord(char) == 0x7F or char.isspace() for char in location)
        or "\\" in location
        or "#" in location
        or re.search(r"%(?![0-9A-Fa-f]{2})", location)
    ):
        return None
    if not location.lower().startswith("https://"):
        return None
    try:
        parsed = urllib.parse.urlsplit(location)
        if parsed.scheme.lower() != "https":
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        if (
            parsed.hostname is None
            or parsed.hostname.lower() not in _CONFIG_BLOB_REDIRECT_HOSTS
        ):
            return None
        if parsed.port not in (None, 443):
            return None
        if parsed.netloc.lower() not in {
            host_variant
            for hostname in _CONFIG_BLOB_REDIRECT_HOSTS
            for host_variant in (hostname, hostname + ":443")
        }:
            return None
        if not parsed.path.startswith("/") or not parsed.path or parsed.fragment:
            return None
    except (TypeError, ValueError):
        return None
    return location


def _config_redirect_failure(status: int | None, headers, request_url: str) -> RegistryRequestFailure:
    location_present, destination = _safe_redirect_destination(headers, request_url)
    return RegistryRequestFailure(
        "image_config_request",
        status=status,
        location_present=location_present,
        redirect_destination=destination,
    )


def _response_status(response) -> int | None:
    status = getattr(response, "status", None)
    if status is None and hasattr(response, "getcode"):
        status = response.getcode()
    return status if isinstance(status, int) else None


def _open_redirected_config_blob(target_url: str, redirect_diagnostic: dict | None = None):
    request = urllib.request.Request(
        target_url,
        headers={"User-Agent": _USER_AGENT, "Accept": ACCEPT},
    )
    try:
        response = _open_response(request, timeout=20)
    except urllib.error.HTTPError as error:
        status = error.code
        error_headers = error.headers
        try:
            if 300 <= status < 400:
                _set_config_redirect_diagnostic(redirect_diagnostic, "rejected")
            failure = _config_redirect_failure(status, error_headers, target_url)
        finally:
            error.close()
        raise failure from None
    except Exception as error:
        raise RegistryRequestFailure("image_config_request", error_type=type(error).__name__) from None

    status = _response_status(response)
    if status is not None and 300 <= status < 400:
        _set_config_redirect_diagnostic(redirect_diagnostic, "rejected")
        failure = _config_redirect_failure(status, response.headers, target_url)
        response.close()
        raise failure
    return response


def _open_config_blob_response(
    request_url: str,
    headers: dict[str, str],
    redirect_diagnostic: dict | None = None,
):
    request = urllib.request.Request(
        request_url,
        headers={"User-Agent": _USER_AGENT, **headers},
    )
    try:
        response = _open_response(request, timeout=20)
    except urllib.error.HTTPError as error:
        status = error.code
        error_headers = error.headers
        try:
            location_present, destination = _safe_redirect_destination(error_headers, request_url)
            target_url = _validated_config_blob_redirect(error_headers) if status == 307 else None
        finally:
            error.close()
        if 300 <= status < 400:
            _set_config_redirect_diagnostic(
                redirect_diagnostic,
                "approved_followed" if target_url is not None else "rejected",
                (
                    urllib.parse.urlsplit(target_url).hostname.lower()
                    if target_url is not None
                    else None
                ),
            )
        if target_url is None:
            raise RegistryRequestFailure(
                "image_config_request",
                status=status,
                location_present=location_present,
                redirect_destination=destination,
            ) from None
        return _open_redirected_config_blob(target_url, redirect_diagnostic), target_url
    except Exception as error:
        raise RegistryRequestFailure("image_config_request", error_type=type(error).__name__) from None

    status = _response_status(response)
    if status is not None and 300 <= status < 400:
        location_present, destination = _safe_redirect_destination(response.headers, request_url)
        target_url = _validated_config_blob_redirect(response.headers) if status == 307 else None
        response.close()
        _set_config_redirect_diagnostic(
            redirect_diagnostic,
            "approved_followed" if target_url is not None else "rejected",
            (
                urllib.parse.urlsplit(target_url).hostname.lower()
                if target_url is not None
                else None
            ),
        )
        if target_url is None:
            raise RegistryRequestFailure(
                "image_config_request",
                status=status,
                location_present=location_present,
                redirect_destination=destination,
            )
        return _open_redirected_config_blob(target_url, redirect_diagnostic), target_url
    return response, request_url


def _config_response_url_matches(response_url: str, request_url: str) -> bool:
    try:
        actual = urllib.parse.urlsplit(response_url)
        requested = urllib.parse.urlsplit(request_url)
        return (
            actual.scheme.lower() == "https"
            and requested.scheme.lower() == "https"
            and actual.hostname is not None
            and actual.hostname.lower() == requested.hostname.lower()
            and actual.port == requested.port
            and actual.path == requested.path
            and actual.query == requested.query
            and actual.username is None
            and actual.password is None
            and not actual.fragment
        )
    except (TypeError, ValueError):
        return False


def _fetch_config_blob_bytes(
    request_url: str,
    headers: dict[str, str],
    redirect_diagnostic: dict | None = None,
) -> tuple[bytes, str, list[str], str]:
    response, expected_response_url = _open_config_blob_response(
        request_url,
        headers,
        redirect_diagnostic,
    )
    with response:
        status = _response_status(response)
        if status is not None and 300 <= status < 400:
            raise _config_redirect_failure(status, response.headers, expected_response_url)
        if status != 200:
            location_present, destination = _safe_redirect_destination(response.headers, expected_response_url)
            raise RegistryRequestFailure(
                "image_config_request",
                status=status,
                location_present=location_present,
                redirect_destination=destination,
            )

        final_url = response.geturl() if hasattr(response, "geturl") else expected_response_url
        if not _config_response_url_matches(final_url, expected_response_url):
            raise ManifestVerificationError("image config response URL differs from the exact HTTPS request URL")

        media = _media_type(response.headers)
        if media not in CONFIG_TYPES | {"application/octet-stream"}:
            raise ManifestVerificationError("unexpected registry response media type")
        body = _read_limited(response)
        digest_headers = _header_values(response.headers, "Docker-Content-Digest")
    return body, media, digest_headers, "HTTP 200"


def _verify_config_blob(
    *,
    registry: str,
    repository: str,
    config_descriptor: dict,
    authorization: dict[str, str],
    redirect_diagnostic: dict | None = None,
) -> dict:
    descriptor_media, digest, size = _validate_descriptor(
        config_descriptor,
        "image config",
        allowed_media_types=CONFIG_TYPES,
        max_size=MAX_METADATA_RESPONSE_BYTES,
    )
    request_url = f"https://{registry}/v2/{repository}/blobs/{digest}"
    body, response_media, response_digest, response_status = _fetch_config_blob_bytes(
        request_url,
        authorization,
        redirect_diagnostic,
    )
    if response_media not in {descriptor_media, "application/octet-stream"}:
        raise ManifestVerificationError("image config response media type differs from its descriptor")
    if len(body) != size:
        raise ManifestVerificationError("image config byte count differs from its descriptor size")
    calculated_digest = "sha256:" + hashlib.sha256(body).hexdigest()
    if calculated_digest != digest:
        raise ManifestVerificationError("image config SHA-256 differs from its manifest descriptor")
    _validate_optional_digest_header(response_digest, calculated_digest)
    config = _parse_json_object(body, "image config")
    if config.get("os") != "linux":
        raise ManifestVerificationError("image config platform OS must be exactly linux")
    if config.get("architecture") != "amd64":
        raise ManifestVerificationError("image config platform architecture must be exactly amd64")
    if "variant" in config and config["variant"] not in (None, ""):
        raise ManifestVerificationError("image config platform variant conflicts with unqualified amd64")
    return {
        "request": request_url,
        "status": response_status,
        "media_type": response_media,
        "descriptor_media_type": descriptor_media,
        "digest": digest,
        "size": size,
    }


def _resolve_one(reference: dict, redirect_diagnostic: dict | None = None) -> dict:
    token_body, _, _, _ = _fetch_json(
        reference["token_url"],
        {"Accept": "application/json"},
        stage="token_request",
        expected_media_types={"application/json"},
    )
    token = token_body.get("token") or token_body.get("access_token")
    if not isinstance(token, str) or not token:
        raise ManifestVerificationError("public registry token endpoint returned no bearer token")

    registry = reference["registry"]
    repository = reference["repository"]
    tag = reference["tag"]
    registry_root = f"https://{registry}/v2/{repository}/manifests/"
    tag_request = registry_root + tag
    auth = {"Authorization": "Bearer " + token, "Accept": ACCEPT}
    tag_document, tag_media, tag_digest_headers, tag_raw = _fetch_json(
        tag_request,
        auth,
        stage="manifest_request",
        expected_media_types=INDEX_TYPES | MANIFEST_TYPES,
    )
    if tag_media != tag_document.get("mediaType"):
        raise ManifestVerificationError("tag response media type disagrees with its JSON mediaType")
    if tag_media in INDEX_TYPES:
        _validate_index_schema(tag_document, "tag response")
    tag_digest_evidence = _digest_evidence(tag_digest_headers, tag_raw)
    tag_digest = tag_digest_evidence["calculated_digest"]
    common = {
        "name": reference["name"],
        "registry": registry,
        "repository": repository,
        "tag": tag,
        "reference": reference["configured_reference"],
        "canonical_reference": reference["canonical_reference"],
        "tag_response": {
            "request": tag_request,
            "status": "HTTP 200",
            "media_type": tag_media,
            "digest": tag_digest,
            "digest_evidence": tag_digest_evidence,
        },
        "platform": "linux/amd64",
        "status": "VERIFIED",
    }
    if tag_media in MANIFEST_TYPES:
        config_descriptor = _validate_image_manifest(tag_document, tag_media, "tag image manifest")

        digest_request = registry_root + tag_digest
        digest_document, digest_media, digest_headers, digest_raw = _fetch_json(
            digest_request,
            auth,
            stage="manifest_request",
            expected_media_types={tag_media},
        )
        if digest_media != tag_media or digest_document.get("mediaType") != tag_media:
            raise ManifestVerificationError("digest lookup media type differs from the tag response")
        digest_config_descriptor = _validate_image_manifest(
            digest_document,
            digest_media,
            "digest-resolved image manifest",
        )
        lookup_evidence = _digest_evidence(digest_headers, digest_raw)
        if lookup_evidence["calculated_digest"] != tag_digest:
            raise ManifestVerificationError("digest lookup response bytes differ from the tag manifest")
        if digest_document != tag_document or digest_config_descriptor != config_descriptor:
            raise ManifestVerificationError("digest lookup manifest structure differs from the tag response")
        direct_digest_lookup = {
            "request": digest_request,
            "status": "HTTP 200",
            "media_type": digest_media,
            "requested_digest": tag_digest,
            "calculated_digest": lookup_evidence["calculated_digest"],
            "matches_requested_digest": True,
            "digest_evidence": lookup_evidence,
        }
        config_blob = _verify_config_blob(
            registry=registry,
            repository=repository,
            config_descriptor=config_descriptor,
            authorization=auth,
            redirect_diagnostic=redirect_diagnostic,
        )
        return {
            **common,
            "resolution_kind": "manifest",
            "direct_digest_lookup": direct_digest_lookup,
            "platform_manifest": {
                "request": digest_request,
                "status": "HTTP 200",
                "media_type": digest_media,
                "digest": lookup_evidence["calculated_digest"],
                "digest_evidence": lookup_evidence,
            },
            "platform_evidence_source": "image-config",
            "config_blob": config_blob,
        }
    if tag_media not in INDEX_TYPES or tag_document.get("mediaType") not in INDEX_TYPES:
        raise ManifestVerificationError("tag response has an unsupported index media type")
    index_digest = tag_digest
    if not isinstance(tag_document.get("manifests"), list):
        raise ManifestVerificationError("index is missing schemaVersion 2 or its manifest descriptors")

    platform_descriptors = []
    for item in tag_document["manifests"]:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("mediaType"), str)
            or item.get("mediaType") not in MANIFEST_TYPES
        ):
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
    for descriptor in tag_document["manifests"]:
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

    child, child_response_media, child_header_values, child_raw = _fetch_json(
        registry_root + child_digest,
        auth,
        stage="manifest_request",
        expected_media_types={child_media},
    )
    child_digest_evidence = _digest_evidence(
        child_header_values,
        child_raw,
        parent_descriptor_digest=child_digest,
    )
    resolved_child = child_digest_evidence["calculated_digest"]
    if child_response_media != child_media or child.get("mediaType") != child_media:
        raise ManifestVerificationError("child manifest media type disagrees with its index descriptor")
    if (
        type(child.get("schemaVersion")) is not int
        or child["schemaVersion"] != 2
        or "manifests" in child
    ):
        raise ManifestVerificationError("linux/amd64 child is not a schemaVersion 2 image manifest")

    return {
        **common,
        "resolution_kind": "index",
        "direct_digest_lookup": None,
        "platform_manifest": {
            "request": registry_root + child_digest,
            "status": "HTTP 200",
            "media_type": child_response_media,
            "digest": resolved_child,
            "digest_evidence": child_digest_evidence,
        },
        "platform_evidence_source": "index-descriptor",
        "config_blob": None,
        "name": reference["name"],
        "registry": registry,
        "repository": repository,
        "tag": tag,
        "reference": reference["configured_reference"],
        "canonical_reference": reference["canonical_reference"],
        "tag_manifest_request": registry_root + tag,
        "tag_response_status": "HTTP 200",
        "index_digest": index_digest,
        "index_digest_evidence": "SHA-256 of response bytes calculated locally; registry digest header status is recorded in digest evidence",
        "index_media_type": tag_media,
        "platform_descriptors": sorted(set(platform_descriptors)),
        "platform": "linux/amd64",
        "platform_descriptor_media_type": child_media,
        "platform_child_request": registry_root + child_digest,
        "platform_child_response_status": "HTTP 200",
        "platform_child_digest": resolved_child,
        "platform_child_digest_evidence": "child SHA-256 of response bytes matched its parent index descriptor; registry digest header status is recorded in digest evidence",
        "platform_child_media_type": child_response_media,
        "status": "VERIFIED",
    }


def _render_report(results: list[dict], timestamp: str) -> str:
    lines = [
        "# MSA base-image registry manifest verification",
        "",
        f"Retrieved at: `{timestamp}`",
        "",
        "Read-only registry metadata requests only. No image layer blobs were requested; direct image manifests require a bounded config-blob request to verify the declared platform.",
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
        q = chr(96)
        lines.append(f"- Resolution kind: {q}{result.get('resolution_kind', 'unverified')}{q}")
        request_failure = result.get("request_failure")
        if request_failure:
            lines.append(f"- Failed request stage: `{request_failure['stage']}`")
            if request_failure["http_status"] is not None:
                lines.append(f"- Failed request HTTP status: `{request_failure['http_status']}`")
            if request_failure["location_present"] is not None:
                lines.append(
                    "- Redirect Location header: "
                    + ("present" if request_failure["location_present"] else "absent")
                )
            destination = request_failure["redirect_destination"]
            if destination is not None:
                safe_fields = []
                if destination.get("scheme") is not None:
                    safe_fields.append(f"scheme {destination['scheme']}")
                if destination.get("hostname") is not None:
                    safe_fields.append(f"hostname {destination['hostname']}")
                if type(destination.get("path_present")) is bool:
                    safe_fields.append(f"path present {str(destination['path_present']).lower()}")
                if safe_fields:
                    lines.append("- Sanitized redirect destination: " + ", ".join(safe_fields) + ".")
                else:
                    lines.append("- Sanitized redirect destination unavailable; raw value suppressed.")
            elif request_failure["location_present"]:
                lines.append("- Sanitized redirect destination: unavailable; raw value suppressed.")
        tag_response = result.get("tag_response")
        if tag_response:
            lines.append(
                f"- Tag manifest request: GET {tag_response['request']} ({tag_response['status']}, {tag_response['media_type']})"
            )
            lines.append(f"- Tag-response manifest digest: {tag_response['digest']}")
            digest_evidence = tag_response["digest_evidence"]
            registry_header = digest_evidence["registry_header"]
            if registry_header["present"]:
                lines.append("- Tag-response Docker-Content-Digest: present and matched the locally calculated SHA-256.")
            else:
                lines.append("- Tag-response Docker-Content-Digest: absent; SHA-256 was calculated locally from exact response bytes.")
        if result.get("index_digest"):
            lines.append(f"- OCI index digest: `{result['index_digest']}`")
            lines.append(f"- Index media type: `{result['index_media_type']}`")
            lines.append(f"- Platform descriptors in index: `{', '.join(result['platform_descriptors'])}`")
            lines.append(f"- Index digest evidence: {result['index_digest_evidence']}.")
        platform_manifest = result.get("platform_manifest")
        if platform_manifest:
            lines.append(f"- Platform evidence source: {result['platform_evidence_source']}")
            lines.append(
                f"- Platform manifest request: GET {platform_manifest['request']} ({platform_manifest['status']}, {platform_manifest['media_type']})"
            )
            lines.append(f"- Platform manifest digest: {platform_manifest['digest']}")
            parent_evidence = platform_manifest["digest_evidence"]["parent_descriptor"]
            if parent_evidence["compared"]:
                lines.append("- Parent descriptor comparison: performed and passed.")
            else:
                lines.append("- Parent descriptor comparison: not applicable.")
        direct_lookup = result.get("direct_digest_lookup")
        if direct_lookup:
            lines.append(
                f"- Direct manifest digest lookup: GET {direct_lookup['request']} returned {direct_lookup['status']}; "
                f"calculated bytes matched requested digest `{direct_lookup['requested_digest']}`."
            )
            lookup_header = direct_lookup["digest_evidence"]["registry_header"]
            if lookup_header["present"]:
                lines.append("- Direct digest lookup Docker-Content-Digest: present and verified.")
            else:
                lines.append("- Direct digest lookup Docker-Content-Digest: absent; digest was locally calculated.")
        if result.get("config_blob"):
            config_blob = result["config_blob"]
            lines.append(
                f"- Config blob request: GET {config_blob['request']} ({config_blob['status']}, {config_blob['media_type']})"
            )
            lines.append(
                f"- Config descriptor media type/digest/size: {config_blob['descriptor_media_type']} / {config_blob['digest']} / {config_blob['size']} bytes"
            )
        if result.get("platform_child_digest"):
            lines.append(f"- Child manifest digest evidence: {result['platform_child_digest_evidence']}.")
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
        platform_manifest = result["platform_manifest"]
        images[result["name"]] = {
            "registry": result["registry"],
            "repository": result["repository"],
            "tag": result["tag"],
            "configured_reference": result["reference"],
            "canonical_reference": result["canonical_reference"],
            "resolution_kind": result["resolution_kind"],
            "tag_response": result["tag_response"],
            "platform_manifest": platform_manifest,
            "direct_digest_lookup": result["direct_digest_lookup"],
            "platform": result["platform"],
            "platform_evidence_source": result["platform_evidence_source"],
            "config_blob": result["config_blob"],
            "build_reference": f"{result['reference']}@{platform_manifest['digest']}",
            "status": "VERIFIED",
        }
    return {
        "schema_version": VERIFICATION_SCHEMA_VERSION,
        "run_id": run_id,
        "run_attempt": run_attempt,
        "status": "VERIFIED",
        "images": images,
    }


def _verification_diagnostic_document(
    results: list[dict],
    redirect_diagnostics: dict[str, dict],
    run_id: str | None,
    run_attempt: str | None,
) -> dict:
    result_by_name = {result["name"]: result for result in results}
    images = {}
    for reference in IMAGE_REFERENCES:
        name = reference["name"]
        redirect = redirect_diagnostics.get(name, {})
        outcome = redirect.get("outcome")
        if outcome not in _CONFIG_REDIRECT_OUTCOMES:
            outcome = "rejected"
        hostname = (
            redirect.get("destination_hostname")
            if outcome == "approved_followed"
            else None
        )
        result = result_by_name.get(name, {})
        images[name] = {
            "status": (
                result.get("status")
                if result.get("status") in {"VERIFIED", "FAILED"}
                else "FAILED"
            ),
            "config_blob_redirect": {
                "outcome": outcome,
                "destination_hostname": hostname,
            },
        }
    success = bool(results) and all(result.get("status") == "VERIFIED" for result in results)
    return {
        "schema_version": DIAGNOSTIC_SCHEMA_VERSION,
        "run_id": (
            run_id
            if isinstance(run_id, str) and re.fullmatch(r"[0-9]+", run_id)
            else None
        ),
        "run_attempt": (
            run_attempt if isinstance(run_attempt, str) and re.fullmatch(r"[0-9]+", run_attempt) else None
        ),
        "status": "VERIFIED" if success else "FAILED",
        "images": images,
    }


def verify_references(
    timestamp: str | None = None,
    *,
    verification_output: Path | None = None,
    diagnostic_output: Path | None = None,
    github_output: Path | None = None,
    run_id: str | None = None,
    run_attempt: str | None = None,
) -> tuple[str, bool]:
    results = []
    redirect_diagnostics = {
        reference["name"]: {"outcome": "not_encountered", "destination_hostname": None}
        for reference in IMAGE_REFERENCES
    }
    for reference in IMAGE_REFERENCES:
        try:
            results.append(_resolve_one(reference, redirect_diagnostics[reference["name"]]))
        except Exception as exc:
            if isinstance(exc, RegistryRequestFailure):
                failure_record = exc.as_record()
                error_message = str(exc)
            elif isinstance(exc, ManifestVerificationError):
                failure_record = None
                error_message = str(exc)
            else:
                failure_record = None
                error_message = f"Unexpected {type(exc).__name__}; details suppressed"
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
                    "error": error_message[:500],
                    "request_failure": failure_record,
                }
            )
    report = _render_report(results, timestamp or datetime.now(UTC).isoformat())
    success = all(result["status"] == "VERIFIED" for result in results)
    if diagnostic_output is not None:
        document = _verification_diagnostic_document(
            results,
            redirect_diagnostics,
            run_id,
            run_attempt,
        )
        diagnostic_output.parent.mkdir(parents=True, exist_ok=True)
        with diagnostic_output.open("x", encoding="utf-8") as stream:
            json.dump(document, stream, sort_keys=True, separators=(",", ":"))
            stream.write("\n")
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
    parser.add_argument("--diagnostic-output", type=Path)
    parser.add_argument("--github-output", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--run-attempt")
    args = parser.parse_args()
    report, success = verify_references(
        verification_output=args.verification_output,
        diagnostic_output=args.diagnostic_output,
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
