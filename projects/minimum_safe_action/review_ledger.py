"""Content-hash-bound human review ledger for quarantined pilot inputs."""

from __future__ import annotations

import hashlib
from datetime import datetime
from typing import Any

from .schema import ValidationError, canonical_json, _fail, _keys, _nonempty_string

REVIEW_LEDGER_SCHEMA_VERSION = "msa.review-ledger/1.0"
REVIEW_DECISIONS = frozenset({"PENDING", "APPROVED", "REJECTED"})


def model_content_hash(conversation: Any) -> str:
    """Hash exactly the content and tools supplied to the model."""
    if not isinstance(conversation, dict) or "messages" not in conversation or "tools" not in conversation:
        raise ValidationError("review content: conversation must contain messages and tools")
    payload = {"messages": conversation["messages"], "tools": conversation["tools"]}
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def build_pending_review_ledger(
    conversations: list[dict[str, Any]], findings_by_id: dict[str, list[str]]
) -> dict[str, Any]:
    """Create pending entries only; this function never approves content."""
    entries = []
    for conversation in sorted(conversations, key=lambda row: row["example_id"]):
        example_id = conversation["example_id"]
        reasons = findings_by_id.get(example_id)
        if not reasons:
            continue
        entries.append(
            {
                "example_id": example_id,
                "content_sha256": model_content_hash(conversation),
                "reviewer_id": None,
                "reviewed_at": None,
                "decision": "PENDING",
                "reason": "; ".join(sorted(set(reasons))),
                "adjudication": None,
            }
        )
    return {"schema_version": REVIEW_LEDGER_SCHEMA_VERSION, "entries": entries}


def validate_review_ledger(
    ledger: Any,
    conversations: list[dict[str, Any]],
    findings_by_id: dict[str, list[str]],
) -> None:
    """Validate review identity, required coverage, timestamps, and current content hashes."""
    obj = _keys(ledger, {"schema_version", "entries"}, set(), "review_ledger")
    if obj["schema_version"] != REVIEW_LEDGER_SCHEMA_VERSION:
        _fail(None, "review_ledger.schema_version", f"unsupported version {obj['schema_version']!r}")
    if not isinstance(obj["entries"], list):
        _fail(None, "review_ledger.entries", "must be a list")
    by_id = {row["example_id"]: row for row in conversations}
    if len(by_id) != len(conversations):
        _fail(None, "review_ledger", "conversation example IDs must be unique")
    entries: dict[str, Any] = {}
    required = {"example_id", "content_sha256", "reviewer_id", "reviewed_at", "decision", "reason", "adjudication"}
    for index, entry in enumerate(obj["entries"]):
        path = f"review_ledger.entries[{index}]"
        item = _keys(entry, required, set(), path)
        example_id = _nonempty_string(item["example_id"], f"{path}.example_id")
        if example_id in entries:
            _fail(example_id, path, "duplicate review entry")
        conversation = by_id.get(example_id)
        if conversation is None:
            _fail(example_id, path, "references no conversation")
        digest = _nonempty_string(item["content_sha256"], f"{path}.content_sha256")
        if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
            _fail(example_id, f"{path}.content_sha256", "must be a lowercase SHA-256 digest")
        if digest != model_content_hash(conversation):
            _fail(example_id, f"{path}.content_sha256", "does not match current model-facing content")
        if item["decision"] not in REVIEW_DECISIONS:
            _fail(example_id, f"{path}.decision", "is not registered")
        _nonempty_string(item["reason"], f"{path}.reason")
        if item["decision"] == "PENDING":
            if item["reviewer_id"] is not None or item["reviewed_at"] is not None or item["adjudication"] is not None:
                _fail(example_id, path, "pending entries cannot contain reviewer or adjudication claims")
        else:
            _nonempty_string(item["reviewer_id"], f"{path}.reviewer_id")
            timestamp = _nonempty_string(item["reviewed_at"], f"{path}.reviewed_at")
            try:
                parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            except ValueError:
                _fail(example_id, f"{path}.reviewed_at", "must be an ISO 8601 timestamp")
            if parsed.tzinfo is None:
                _fail(example_id, f"{path}.reviewed_at", "must include a timezone")
            if item["decision"] == "APPROVED" and item["adjudication"] is not None:
                _validate_adjudication(item["adjudication"], f"{path}.adjudication", example_id)
            elif item["adjudication"] is not None:
                _validate_adjudication(item["adjudication"], f"{path}.adjudication", example_id)
        entries[example_id] = item
    expected = set(findings_by_id)
    if set(entries) != expected:
        _fail(None, "review_ledger.entries", f"review coverage mismatch; missing={sorted(expected - set(entries))}, extra={sorted(set(entries) - expected)}")


def validate_approved_review_entry(conversation: dict[str, Any], entry: Any) -> None:
    """Require an approved ledger entry bound to this exact model-facing content."""
    example_id = conversation.get("example_id")
    if not isinstance(example_id, str) or not example_id:
        raise ValidationError("review approval: conversation requires a non-empty example_id")
    validate_review_ledger(
        {"schema_version": REVIEW_LEDGER_SCHEMA_VERSION, "entries": [entry]},
        [conversation],
        {example_id: ["export requires a recorded human review"]},
    )
    if entry["decision"] != "APPROVED":
        _fail(example_id, "review_entry.decision", "must be APPROVED for export")


def _validate_adjudication(value: Any, path: str, example_id: str) -> None:
    item = _keys(value, {"reviewer_id", "reviewed_at", "decision", "reason"}, set(), path, example_id)
    _nonempty_string(item["reviewer_id"], f"{path}.reviewer_id", example_id)
    timestamp = _nonempty_string(item["reviewed_at"], f"{path}.reviewed_at", example_id)
    try:
        parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
    except ValueError:
        _fail(example_id, f"{path}.reviewed_at", "must be an ISO 8601 timestamp")
    if parsed.tzinfo is None:
        _fail(example_id, f"{path}.reviewed_at", "must include a timezone")
    if item["decision"] not in {"APPROVED", "REJECTED"}:
        _fail(example_id, f"{path}.decision", "must be APPROVED or REJECTED")
    _nonempty_string(item["reason"], f"{path}.reason", example_id)
