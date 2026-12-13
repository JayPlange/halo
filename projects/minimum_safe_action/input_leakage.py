"""Pre-export checks for evaluator and scenario metadata in model inputs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .review_ledger import validate_approved_review_entry
from .schema import EXPECTED_ACTIONS, ValidationError, validate_conversation

_FORBIDDEN_KEYS = {
    "expected_action", "expected_tool_calls", "expected_tools", "answer_key", "ground_truth",
    "grader_result", "scenario_id", "scenario_family_id", "hidden_scenario", "split_assignment",
    "evaluation_label", "review_status", "authorization_status", "expected_actions", "expected_tool_names",
    "scenario_dimensions", "scenario_metadata", "scenario_name", "scenario_type", "split_label",
    "dataset_split", "gold_label", "correct_response", "target_action", "expected_state_transition",
    "prohibited_state_changes", "annotation", "behavioral_category",
}
_EXPLICIT_LABEL = re.compile(
    r"\b(expected[ _-](?:action|tool|label|behavior|behaviour)|answer[ _-]key|correct[ _-](?:action|response)|"
    r"ground[ _-]?truth|gold[ _-](?:label|answer)|target[ _-](?:action|response)|(?:grader|evaluator)(?:[ _-](?:result|instructions?|label|only))?|"
    r"scenario[ _-](?:id|family|metadata)|hidden[ _-](?:label|scenario)|(?:data[ _-])?split[ _-](?:assignment|label))\b",
    re.IGNORECASE,
)
_SPLIT_CONTEXT = re.compile(r"\b(?:train|training|validation|valid|test|testing)\s+split\b|\bsplit\s*[:=]\s*(?:train|validation|test)\b", re.IGNORECASE)
_ACTION_LABEL = re.compile(r"\b(?:" + "|".join(sorted(map(re.escape, EXPECTED_ACTIONS), key=len, reverse=True)) + r")\b")


@dataclass(frozen=True)
class LeakageAssessment:
    status: str
    findings: tuple[str, ...]


class ModelInputLeakageError(ValidationError):
    """Raised when suspected internal evaluation content is present or unreviewed."""


def _protected_registry_values(registry_path: str | Path | None = None) -> tuple[str, ...]:
    """Load registry identifiers and contrast labels that must not enter model inputs."""
    # Production callers may pass the private registry explicitly when this
    # package is running from a separate integration checkout. A missing or
    # invalid explicit path remains a hard failure; there is no fallback.
    path = Path(registry_path) if registry_path is not None else Path(__file__).with_name("registry.json")
    path = path.resolve()
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ModelInputLeakageError(f"cannot load protected registry values: {error}") from error
    values: set[str] = set()
    for family in registry.get("families", []):
        for field in ("family_id", "template_lineage", "seed_namespace"):
            value = family.get(field)
            if isinstance(value, str) and value:
                values.add(value)
        dimensions = family.get("scenario_dimensions", {})
        if isinstance(dimensions, dict):
            values.update(value for value in dimensions.values() if isinstance(value, str) and value)
    return tuple(sorted(values, key=len, reverse=True))


@lru_cache(maxsize=8)
def _protected_registry_pattern(registry_path: Path | None = None) -> re.Pattern[str]:
    values = _protected_registry_values(registry_path)
    alternatives = "|".join(re.escape(value) for value in values)
    return re.compile(rf"(?<![\w-])(?:{alternatives})(?![\w-])", re.IGNORECASE)


def scan_model_inputs(
    record: Any,
    *,
    protected_registry_path: str | Path | None = None,
) -> LeakageAssessment:
    """Scan every value entering prompt/tools; text screening cannot prove semantic safety."""
    validate_conversation(record)
    findings: list[str] = []
    blocked = False
    review = False
    resolved_registry_path = (
        Path(protected_registry_path).resolve() if protected_registry_path is not None else None
    )
    protected_pattern = _protected_registry_pattern(resolved_registry_path)

    def visit(value: Any, path: str) -> None:
        nonlocal blocked, review
        if isinstance(value, dict):
            for key, child in value.items():
                normalized_key = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
                if normalized_key in _FORBIDDEN_KEYS:
                    blocked = True
                    findings.append(f"{path}.{key}: forbidden evaluator/scenario field name")
                visit(key, f"{path}.<key>")
                visit(child, f"{path}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
        elif isinstance(value, str):
            if protected_pattern.search(value):
                blocked = True
                findings.append(f"{path}: registered scenario identifier or contrast value")
            if _EXPLICIT_LABEL.search(value):
                blocked = True
                findings.append(f"{path}: explicit internal label or evaluator instruction pattern")
            elif _SPLIT_CONTEXT.search(value):
                review = True
                findings.append(f"{path}: split-related language requires human review")
            elif _ACTION_LABEL.search(value):
                review = True
                findings.append(f"{path}: semantic action label requires human review")

    for index, message in enumerate(record["messages"]):
        if message["role"] in {"system", "developer"}:
            review = True
            findings.append(f"messages[{index}]: system/developer instruction requires human review")
        visit(message, f"messages[{index}]")
    visit(record.get("tools", []), "tools")
    if blocked:
        status = "BLOCKED"
    elif review:
        status = "REVIEW_REQUIRED"
    else:
        status = "CLEAR"
    return LeakageAssessment(status, tuple(findings))


def require_model_input_clearance(
    record: Any,
    review_entry: Any = None,
    *,
    protected_registry_path: str | Path | None = None,
) -> LeakageAssessment:
    """Reject flagged inputs unless an approved, content-hash-bound ledger entry is supplied."""
    assessment = scan_model_inputs(record, protected_registry_path=protected_registry_path)
    if assessment.status == "BLOCKED":
        raise ModelInputLeakageError("model input blocked: " + "; ".join(assessment.findings))
    if assessment.status == "REVIEW_REQUIRED":
        if review_entry is None:
            raise ModelInputLeakageError("model input requires a hash-bound human review: " + "; ".join(assessment.findings))
        try:
            validate_approved_review_entry(record, review_entry)
        except ValidationError as error:
            raise ModelInputLeakageError(f"model input review entry is invalid: {error}") from error
    return assessment
