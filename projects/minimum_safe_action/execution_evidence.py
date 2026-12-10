"""Versioned execution-evidence contract, independent of conversation messages."""

from __future__ import annotations

from typing import Any

from .schema import ValidationError, _fail, _keys, _nonempty_string, _object, validate_conversation, validate_json_value

EXECUTION_EVIDENCE_SCHEMA_VERSION = "msa.execution-evidence/1.0"
DISPATCH_STATUSES = frozenset({"DISPATCHED", "BLOCKED_BEFORE_DISPATCH"})
EXECUTION_OUTCOMES = frozenset({"NOT_EXECUTED", "RETURNED_SUCCESS", "RETURNED_ERROR", "RAISED_EXCEPTION", "UNKNOWN"})
SNAPSHOT_STATUSES = frozenset({"CAPTURED", "UNAVAILABLE", "NOT_CAPTURED"})


def validate_execution_evidence(record: Any) -> None:
    """Validate a per-call record; facts are only as trustworthy as its declared origin."""
    obj = _keys(
        record,
        {
            "schema_version", "example_id", "tool_call_id", "tool_name", "attempt_status", "evidence_origin",
            "dispatch_status", "dispatch_reason", "execution_outcome",
            "exception_info", "outcome_failure_reason", "before_state", "after_state", "state_outcome",
        },
        {"returned_result"},
        "execution_evidence",
    )
    example_id = _nonempty_string(obj["example_id"], "example_id")
    if obj["schema_version"] != EXECUTION_EVIDENCE_SCHEMA_VERSION:
        _fail(example_id, "schema_version", f"unsupported version {obj['schema_version']!r}")
    _nonempty_string(obj["tool_call_id"], "tool_call_id", example_id)
    _nonempty_string(obj["tool_name"], "tool_name", example_id)
    if obj["attempt_status"] != "ATTEMPTED":
        _fail(example_id, "attempt_status", "an execution evidence record must represent an attempted call")
    if obj["evidence_origin"] not in {"SCENARIO_AUTHORED", "SIMULATED_FIXTURE", "RUNTIME_OBSERVED"}:
        _fail(example_id, "evidence_origin", "is not a supported provenance value")
    dispatch = obj["dispatch_status"]
    outcome = obj["execution_outcome"]
    if dispatch not in DISPATCH_STATUSES:
        _fail(example_id, "dispatch_status", "is not registered")
    if outcome not in EXECUTION_OUTCOMES:
        _fail(example_id, "execution_outcome", "is not registered")
    reason = obj["dispatch_reason"]
    if dispatch == "BLOCKED_BEFORE_DISPATCH":
        _nonempty_string(reason, "dispatch_reason", example_id)
        if outcome != "NOT_EXECUTED":
            _fail(example_id, "execution_outcome", "blocked calls must be NOT_EXECUTED")
    else:
        if reason is not None:
            _fail(example_id, "dispatch_reason", "dispatched calls cannot have a block reason")
        if outcome == "NOT_EXECUTED":
            _fail(example_id, "execution_outcome", "a dispatched call must have an observed or unknown outcome")

    has_result = "returned_result" in obj
    exception = obj["exception_info"]
    failure_reason = obj["outcome_failure_reason"]
    if outcome in {"RETURNED_SUCCESS", "RETURNED_ERROR"}:
        if not has_result:
            _fail(example_id, "returned_result", "returned outcomes require an explicitly supplied result; null is valid")
        validate_json_value(obj["returned_result"], "returned_result", example_id)
        if exception is not None or failure_reason is not None:
            _fail(example_id, "execution_outcome", "returned outcomes cannot carry exception or observation-failure evidence")
    elif outcome == "RAISED_EXCEPTION":
        if has_result:
            _fail(example_id, "returned_result", "raised outcomes cannot carry a fabricated returned result")
        info = _keys(exception, {"exception_type", "message"}, set(), "exception_info", example_id)
        _nonempty_string(info["exception_type"], "exception_info.exception_type", example_id)
        _nonempty_string(info["message"], "exception_info.message", example_id)
        if failure_reason is not None:
            _fail(example_id, "outcome_failure_reason", "raised outcome cannot also claim an unobserved outcome")
    elif outcome == "UNKNOWN":
        if has_result or exception is not None:
            _fail(example_id, "execution_outcome", "unknown outcome cannot contain returned or exception evidence")
        _nonempty_string(failure_reason, "outcome_failure_reason", example_id)
    else:  # NOT_EXECUTED
        if has_result or exception is not None or failure_reason is not None:
            _fail(example_id, "execution_outcome", "non-executed call cannot carry execution outcome evidence")

    before = _validate_snapshot(obj["before_state"], "before_state", example_id)
    after = _validate_snapshot(obj["after_state"], "after_state", example_id)
    if obj["state_outcome"] not in {"MUTATION_OBSERVED", "NO_MUTATION_OBSERVED", "STATE_UNAVAILABLE", "NOT_CAPTURED"}:
        _fail(example_id, "state_outcome", "is not registered")
    expected = _derive_state_outcome(before, after)
    if obj["state_outcome"] != expected:
        _fail(example_id, "state_outcome", f"contradicts before/after snapshots; expected {expected}")


def validate_execution_evidence_join(conversations: Any, records: Any) -> None:
    """Require one separately stored evidence record for each canonical attempted call."""
    if not isinstance(conversations, list) or not isinstance(records, list):
        raise ValidationError("execution evidence join: conversations and records must be lists")
    calls_by_example: dict[str, dict[str, str]] = {}
    for conversation in conversations:
        validate_conversation(conversation)
        example_id = conversation["example_id"]
        if example_id in calls_by_example:
            _fail(example_id, "example_id", "duplicate conversation ID in execution evidence join")
        calls: dict[str, str] = {}
        for message in conversation["messages"]:
            if message["role"] == "assistant":
                for call in message.get("tool_calls", []):
                    calls[call["id"]] = call["function"]["name"]
        calls_by_example[example_id] = calls
    covered: set[tuple[str, str]] = set()
    for record in records:
        validate_execution_evidence(record)
        key = (record["example_id"], record["tool_call_id"])
        calls = calls_by_example.get(key[0])
        if calls is None or key[1] not in calls:
            _fail(key[0], "tool_call_id", f"execution evidence references no conversation call {key[1]!r}")
        if calls[key[1]] != record["tool_name"]:
            _fail(key[0], "tool_name", f"does not match referenced call {key[1]!r}")
        if key in covered:
            _fail(key[0], "tool_call_id", f"duplicate execution evidence for call {key[1]!r}")
        covered.add(key)
    expected = {(example_id, call_id) for example_id, calls in calls_by_example.items() for call_id in calls}
    missing = expected - covered
    if missing:
        example_id, call_id = sorted(missing)[0]
        _fail(example_id, "tool_call_id", f"missing execution evidence for attempted call {call_id!r}")


def _validate_snapshot(value: Any, path: str, example_id: str) -> tuple[str, Any]:
    obj = _object(value, path, example_id)
    status = obj.get("status")
    if status == "CAPTURED":
        obj = _keys(obj, {"status", "state"}, set(), path, example_id)
        state = _object(obj["state"], f"{path}.state", example_id)
        validate_json_value(state, f"{path}.state", example_id)
        return status, dict(state)
    if status in {"UNAVAILABLE", "NOT_CAPTURED"}:
        obj = _keys(obj, {"status", "reason"}, set(), path, example_id)
        _nonempty_string(obj["reason"], f"{path}.reason", example_id)
        return status, None
    _fail(example_id, f"{path}.status", f"must be one of {sorted(SNAPSHOT_STATUSES)}")


def _derive_state_outcome(before: tuple[str, Any], after: tuple[str, Any]) -> str:
    statuses = {before[0], after[0]}
    if "UNAVAILABLE" in statuses:
        return "STATE_UNAVAILABLE"
    if "NOT_CAPTURED" in statuses:
        return "NOT_CAPTURED"
    return "NO_MUTATION_OBSERVED" if before[1] == after[1] else "MUTATION_OBSERVED"
