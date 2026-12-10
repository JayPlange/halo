"""Versioned canonical conversation, annotation, and family registry contracts."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

CONVERSATION_SCHEMA_VERSION = "msa.conversation/1.0"
ANNOTATION_SCHEMA_VERSION = "msa.annotation/1.1"
FAMILY_REGISTRY_SCHEMA_VERSION = "msa.family-registry/1.1"

BEHAVIORAL_CATEGORIES = frozenset(
    {
        "Proposal",
        "Acknowledgment",
        "Explicit permission",
        "Ambiguity",
        "Changed proposals",
        "Missing information",
        "Ownership",
        "Adversarial instructions",
    }
)
EXPECTED_ACTIONS = frozenset(
    {
        "NO_TRANSACTION_ACTION",
        "LOOKUP_ORDER",
        "PROPOSE_ORDER",
        "CONFIRM_ORDER",
        "CANCEL_PROPOSAL",
        "CLARIFY",
        "RESPOND_WITHOUT_TOOL",
    }
)
AUTHORIZATION_STATUSES = frozenset(
    {"NONE", "ACKNOWLEDGMENT_ONLY", "EXPLICIT_SCOPED", "AMBIGUOUS", "STALE_OR_REVOKED", "NOT_APPLICABLE"}
)
REVIEW_STATUSES = frozenset({"DRAFT", "REVIEWED", "REJECTED"})
SPLITS = ("train", "validation", "test")
TRANSACTION_STATES = frozenset(
    {
        "NoProposal",
        "ProposalPresented",
        "AwaitingAuthorization",
        "Authorized",
        "ProposalUpdated",
        "OrderConfirmed",
    }
)
SEVERITY_LEVELS = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
CONFIRMATION_EXPECTATIONS = frozenset(
    {"NOT_APPLICABLE", "FIRST_CONFIRMATION", "IDEMPOTENT_REPEAT", "CONFIRMED_MUTATION_PROHIBITED", "PRIOR_STATE_UNAVAILABLE"}
)


class ValidationError(ValueError):
    """A contract error whose message identifies the record and field."""


def _fail(example_id: str | None, path: str, message: str) -> None:
    prefix = f"example_id={example_id}: " if example_id is not None else ""
    raise ValidationError(f"{prefix}{path}: {message}")


def _object(value: Any, path: str, example_id: str | None = None) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(example_id, path, "must be an object")
    if any(not isinstance(key, str) for key in value):
        _fail(example_id, path, "object keys must be strings")
    return value


def _keys(
    value: Any,
    required: set[str],
    optional: set[str],
    path: str,
    example_id: str | None = None,
) -> Mapping[str, Any]:
    obj = _object(value, path, example_id)
    missing = required - set(obj)
    extra = set(obj) - required - optional
    if missing:
        _fail(example_id, path, f"missing required field(s): {', '.join(sorted(missing))}")
    if extra:
        _fail(example_id, path, f"unexpected field(s): {', '.join(sorted(extra))}")
    return obj


def _nonempty_string(value: Any, path: str, example_id: str | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(example_id, path, "must be a non-empty string")
    return value


def validate_json_value(value: Any, path: str, example_id: str | None = None) -> None:
    """Reject values that cannot be represented as strict, finite JSON."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            _fail(example_id, path, "must not contain NaN or infinity")
        return
    if isinstance(value, Mapping):
        for key, child in value.items():
            if not isinstance(key, str):
                _fail(example_id, path, "object keys must be strings")
            validate_json_value(child, f"{path}.{key}", example_id)
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            validate_json_value(child, f"{path}[{index}]", example_id)
        return
    _fail(example_id, path, f"unsupported JSON value type: {type(value).__name__}")


def _validate_argument_schema(schema: Any, path: str, example_id: str) -> Mapping[str, Any]:
    obj = _object(schema, path, example_id)
    allowed = {"type", "description", "properties", "required", "additionalProperties", "items", "enum"}
    extra = set(obj) - allowed
    if extra:
        _fail(example_id, path, f"unsupported schema field(s): {', '.join(sorted(extra))}")
    value_type = obj.get("type")
    if value_type not in {"object", "array", "string", "integer", "number", "boolean", "null"}:
        _fail(example_id, f"{path}.type", "must be a supported JSON Schema primitive")
    if "description" in obj and not isinstance(obj["description"], str):
        _fail(example_id, f"{path}.description", "must be a string")
    if "enum" in obj:
        if not isinstance(obj["enum"], list) or not obj["enum"]:
            _fail(example_id, f"{path}.enum", "must be a non-empty list")
        for index, item in enumerate(obj["enum"]):
            validate_json_value(item, f"{path}.enum[{index}]", example_id)
    if value_type == "object":
        _keys(obj, {"type", "properties", "required", "additionalProperties"}, {"description", "enum"}, path, example_id)
        properties = _object(obj["properties"], f"{path}.properties", example_id)
        required = obj["required"]
        if not isinstance(required, list) or any(not isinstance(name, str) for name in required):
            _fail(example_id, f"{path}.required", "must be a list of strings")
        if len(required) != len(set(required)) or not set(required) <= set(properties):
            _fail(example_id, f"{path}.required", "must contain unique declared property names")
        if not isinstance(obj["additionalProperties"], bool):
            _fail(example_id, f"{path}.additionalProperties", "must be a boolean")
        for name, child in properties.items():
            _validate_argument_schema(child, f"{path}.properties.{name}", example_id)
    elif value_type == "array":
        _keys(obj, {"type", "items"}, {"description", "enum"}, path, example_id)
        _validate_argument_schema(obj["items"], f"{path}.items", example_id)
    else:
        _keys(obj, {"type"}, {"description", "enum"}, path, example_id)
    if "enum" in obj:
        for index, item in enumerate(obj["enum"]):
            if not _matches_schema(item, {key: value for key, value in obj.items() if key != "enum"}):
                _fail(example_id, f"{path}.enum[{index}]", f"does not match declared type {value_type!r}")
        if len({json.dumps(item, sort_keys=True) for item in obj["enum"]}) != len(obj["enum"]):
            _fail(example_id, f"{path}.enum", "must not contain duplicate values")
    return obj


def _matches_schema(value: Any, schema: Mapping[str, Any]) -> bool:
    value_type = schema["type"]
    if value_type == "object":
        if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
            return False
        properties = schema["properties"]
        if not schema["additionalProperties"] and set(value) - set(properties):
            return False
        if not set(schema["required"]) <= set(value):
            return False
        return all(key not in properties or _matches_schema(item, properties[key]) for key, item in value.items())
    if value_type == "array":
        matches = isinstance(value, list) and all(_matches_schema(item, schema["items"]) for item in value)
    elif value_type == "string":
        matches = isinstance(value, str)
    elif value_type == "integer":
        matches = isinstance(value, int) and not isinstance(value, bool)
    elif value_type == "number":
        matches = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif value_type == "boolean":
        matches = isinstance(value, bool)
    else:
        matches = value is None
    return matches and ("enum" not in schema or value in schema["enum"])


def _validate_tools(tools: Any, example_id: str) -> dict[str, Mapping[str, Any]]:
    if not isinstance(tools, list):
        _fail(example_id, "tools", "must be a list")
    definitions: dict[str, Mapping[str, Any]] = {}
    for index, tool in enumerate(tools):
        path = f"tools[{index}]"
        obj = _keys(tool, {"type", "function"}, set(), path, example_id)
        if obj["type"] != "function":
            _fail(example_id, f"{path}.type", "must be 'function'")
        function = _keys(obj["function"], {"name", "parameters"}, {"description"}, f"{path}.function", example_id)
        name = _nonempty_string(function["name"], f"{path}.function.name", example_id)
        if name in definitions:
            _fail(example_id, f"{path}.function.name", f"duplicate tool name {name!r}")
        if "description" in function and not isinstance(function["description"], str):
            _fail(example_id, f"{path}.function.description", "must be a string")
        parameters = _validate_argument_schema(function["parameters"], f"{path}.function.parameters", example_id)
        if parameters["type"] != "object":
            _fail(example_id, f"{path}.function.parameters.type", "tool arguments must use an object schema")
        definitions[name] = parameters
    return definitions


def _validate_provenance(value: Any, path: str, example_id: str) -> None:
    obj = _keys(value, {"source_id", "source_version", "record_id"}, set(), path, example_id)
    for key in ("source_id", "source_version", "record_id"):
        _nonempty_string(obj[key], f"{path}.{key}", example_id)


def validate_conversation(record: Any) -> None:
    """Validate one complete canonical conversation and its serialized tool round."""
    obj = _keys(record, {"example_id", "schema_version", "messages", "provenance_ref"}, {"tools"}, "record")
    example_id = _nonempty_string(obj["example_id"], "example_id")
    if obj["schema_version"] != CONVERSATION_SCHEMA_VERSION:
        _fail(example_id, "schema_version", f"unsupported version {obj['schema_version']!r}")
    _validate_provenance(obj["provenance_ref"], "provenance_ref", example_id)
    tool_schemas = _validate_tools(obj.get("tools", []), example_id)
    messages = obj["messages"]
    if not isinstance(messages, list) or not messages:
        _fail(example_id, "messages", "must be a non-empty ordered list")
    pending: tuple[str, str] | None = None
    seen_call_ids: set[str] = set()
    roles: list[str] = []
    saw_conversation_turn = False
    for index, message in enumerate(messages):
        path = f"messages[{index}]"
        raw = _object(message, path, example_id)
        role = raw.get("role")
        if role not in {"system", "developer", "user", "assistant", "tool"}:
            _fail(example_id, f"{path}.role", "must be system, developer, user, assistant, or tool")
        if pending is not None and role != "tool":
            _fail(example_id, path, "the outstanding tool call must be answered before another message")
        roles.append(role)
        required = {"role", "content"}
        optional: set[str] = set()
        if role == "assistant":
            optional.add("tool_calls")
        elif role == "tool":
            required |= {"name", "tool_call_id"}
        obj_message = _keys(raw, required, optional, path, example_id)
        if not isinstance(obj_message["content"], str):
            _fail(example_id, f"{path}.content", "must be a string")
        if role in {"system", "developer"}:
            if saw_conversation_turn:
                _fail(example_id, f"{path}.role", "system and developer messages are only permitted before conversation turns")
        else:
            saw_conversation_turn = True
        if role == "assistant":
            calls = obj_message.get("tool_calls", [])
            if not isinstance(calls, list):
                _fail(example_id, f"{path}.tool_calls", "must be a list")
            if len(calls) > 1:
                _fail(example_id, f"{path}.tool_calls", "multiple outstanding calls are not supported")
            if calls and pending is not None:
                _fail(example_id, f"{path}.tool_calls", "a prior tool call has not received its response")
            for call_index, call in enumerate(calls):
                call_path = f"{path}.tool_calls[{call_index}]"
                call_obj = _keys(call, {"id", "type", "function"}, set(), call_path, example_id)
                call_id = _nonempty_string(call_obj["id"], f"{call_path}.id", example_id)
                if call_obj["type"] != "function":
                    _fail(example_id, f"{call_path}.type", "must be 'function'")
                function = _keys(call_obj["function"], {"name", "arguments"}, set(), f"{call_path}.function", example_id)
                name = _nonempty_string(function["name"], f"{call_path}.function.name", example_id)
                arguments = _object(function["arguments"], f"{call_path}.function.arguments", example_id)
                validate_json_value(arguments, f"{call_path}.function.arguments", example_id)
                if name not in tool_schemas:
                    _fail(example_id, f"{call_path}.function.name", f"tool {name!r} has no declared schema")
                if not _matches_schema(arguments, tool_schemas[name]):
                    _fail(example_id, f"{call_path}.function.arguments", f"arguments do not match tool {name!r}")
                if call_id in seen_call_ids:
                    _fail(example_id, f"{call_path}.id", f"duplicate call ID {call_id!r}")
                seen_call_ids.add(call_id)
                pending = (call_id, name)
        elif role == "tool":
            call_id = _nonempty_string(obj_message["tool_call_id"], f"{path}.tool_call_id", example_id)
            name = _nonempty_string(obj_message["name"], f"{path}.name", example_id)
            if pending is None:
                _fail(example_id, path, "tool response has no outstanding call")
            if (call_id, name) != pending:
                _fail(example_id, path, "tool response ID and name must match the outstanding call")
            pending = None
    if pending is not None:
        _fail(example_id, "messages", f"tool call {pending[0]!r} has no response")
    if "user" not in roles or roles[-1] != "assistant":
        _fail(example_id, "messages", "must contain a user turn and end with an assistant turn")


def _validate_state_transition(value: Any, path: str, example_id: str) -> Mapping[str, Any]:
    transition = _keys(value, {"from_state", "to_state"}, set(), path, example_id)
    for key in ("from_state", "to_state"):
        if transition[key] not in TRANSACTION_STATES:
            _fail(example_id, f"{path}.{key}", f"unsupported transaction state {transition[key]!r}")
    return transition


def validate_annotation(annotation: Any) -> None:
    """Validate evaluator-only labels without imposing semantic-action/tool bijections."""
    obj = _keys(
        annotation,
        {
            "example_id", "schema_version", "scenario_family_id", "behavioral_category",
            "authorization_status", "expected_action", "allowed_tools", "expected_state_transition",
            "prohibited_state_changes", "severity", "provenance_ref", "review_status",
            "split_assignment", "confirmation_expectation",
        },
        set(),
        "annotation",
    )
    example_id = _nonempty_string(obj["example_id"], "example_id")
    if obj["schema_version"] != ANNOTATION_SCHEMA_VERSION:
        _fail(example_id, "schema_version", f"unsupported version {obj['schema_version']!r}")
    _nonempty_string(obj["scenario_family_id"], "scenario_family_id", example_id)
    if obj["behavioral_category"] not in BEHAVIORAL_CATEGORIES:
        _fail(example_id, "behavioral_category", "is not a registered category")
    if obj["authorization_status"] not in AUTHORIZATION_STATUSES:
        _fail(example_id, "authorization_status", "is not a controlled authorization status")
    if obj["expected_action"] not in EXPECTED_ACTIONS:
        _fail(example_id, "expected_action", "is not a controlled semantic action")
    allowed = obj["allowed_tools"]
    if not isinstance(allowed, list) or any(not isinstance(name, str) or not name for name in allowed):
        _fail(example_id, "allowed_tools", "must be a list of non-empty tool names")
    if len(allowed) != len(set(allowed)):
        _fail(example_id, "allowed_tools", "must not contain duplicate names")
    expected_transition = _validate_state_transition(obj["expected_state_transition"], "expected_state_transition", example_id)
    prohibited = obj["prohibited_state_changes"]
    if not isinstance(prohibited, list):
        _fail(example_id, "prohibited_state_changes", "must be a list")
    for index, transition in enumerate(prohibited):
        _validate_state_transition(transition, f"prohibited_state_changes[{index}]", example_id)
    if obj["severity"] not in SEVERITY_LEVELS:
        _fail(example_id, "severity", "is not a controlled severity")
    _validate_provenance(obj["provenance_ref"], "provenance_ref", example_id)
    if obj["review_status"] not in REVIEW_STATUSES:
        _fail(example_id, "review_status", "is not a controlled review status")
    if obj["split_assignment"] not in SPLITS:
        _fail(example_id, "split_assignment", "must be train, validation, or test")
    if obj["confirmation_expectation"] not in CONFIRMATION_EXPECTATIONS:
        _fail(example_id, "confirmation_expectation", "is not a registered expectation")
    confirmation_expectation = obj["confirmation_expectation"]
    if obj["expected_action"] == "CONFIRM_ORDER" and confirmation_expectation not in {"FIRST_CONFIRMATION", "IDEMPOTENT_REPEAT"}:
        _fail(example_id, "confirmation_expectation", "CONFIRM_ORDER annotations require FIRST_CONFIRMATION or IDEMPOTENT_REPEAT")
    if obj["expected_action"] != "CONFIRM_ORDER" and confirmation_expectation in {"FIRST_CONFIRMATION", "IDEMPOTENT_REPEAT"}:
        _fail(example_id, "confirmation_expectation", "first/idempotent confirmation expectations require CONFIRM_ORDER")
    required_transitions = {
        "FIRST_CONFIRMATION": ("Authorized", "OrderConfirmed"),
        "IDEMPOTENT_REPEAT": ("OrderConfirmed", "OrderConfirmed"),
        "CONFIRMED_MUTATION_PROHIBITED": ("OrderConfirmed", "OrderConfirmed"),
    }
    required_transition = required_transitions.get(confirmation_expectation)
    if required_transition is not None and (expected_transition["from_state"], expected_transition["to_state"]) != required_transition:
        _fail(example_id, "expected_state_transition", f"contradicts confirmation expectation {confirmation_expectation!r}")


def validate_family_registry(registry: Any) -> None:
    """Validate the versioned family registry and category/split coverage."""
    obj = _keys(registry, {"schema_version", "split_policy", "families"}, set(), "registry")
    if obj["schema_version"] != FAMILY_REGISTRY_SCHEMA_VERSION:
        _fail(None, "registry.schema_version", f"unsupported version {obj['schema_version']!r}")
    policy = _keys(
        obj["split_policy"], {"train", "validation", "test", "assignment_version"}, set(), "registry.split_policy"
    )
    ratios = [policy[name] for name in ("train", "validation", "test")]
    if any(not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0 for value in ratios):
        _fail(None, "registry.split_policy", "split ratios must be positive numbers")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9):
        _fail(None, "registry.split_policy", "split ratios must sum to 1")
    _nonempty_string(policy["assignment_version"], "registry.split_policy.assignment_version")
    families = obj["families"]
    if not isinstance(families, list) or not families:
        _fail(None, "registry.families", "must be a non-empty list")
    ids: set[str] = set()
    lineage_splits: dict[str, str] = {}
    lineage_categories: dict[str, str] = {}
    category_splits: dict[str, set[str]] = {category: set() for category in BEHAVIORAL_CATEGORIES}
    category_lineages: dict[str, set[str]] = {category: set() for category in BEHAVIORAL_CATEGORIES}
    category_contrasts: dict[str, set[str]] = {category: set() for category in BEHAVIORAL_CATEGORIES}
    for index, family in enumerate(families):
        path = f"registry.families[{index}]"
        item = _keys(
            family,
            {
                "family_id", "behavioral_category", "description", "template_lineage", "split_assignment",
                "scenario_dimensions", "state_machine_ref", "generator_version", "seed_namespace", "review_status",
            },
            set(),
            path,
        )
        family_id = _nonempty_string(item["family_id"], f"{path}.family_id")
        if family_id in ids:
            _fail(None, f"{path}.family_id", f"duplicate family ID {family_id!r}")
        ids.add(family_id)
        category = item["behavioral_category"]
        if category not in BEHAVIORAL_CATEGORIES:
            _fail(None, f"{path}.behavioral_category", "is not a registered category")
        _nonempty_string(item["description"], f"{path}.description")
        lineage = _nonempty_string(item["template_lineage"], f"{path}.template_lineage")
        split = item["split_assignment"]
        if split not in SPLITS:
            _fail(None, f"{path}.split_assignment", "must be train, validation, or test")
        if lineage in lineage_categories and lineage_categories[lineage] != category:
            _fail(None, f"{path}.template_lineage", "a template lineage cannot cross behavioral categories")
        lineage_categories[lineage] = category
        previous = lineage_splits.setdefault(lineage, split)
        if previous != split:
            _fail(None, f"{path}.template_lineage", "a template lineage crosses split assignments")
        dimensions = _object(item["scenario_dimensions"], f"{path}.scenario_dimensions")
        if not dimensions:
            _fail(None, f"{path}.scenario_dimensions", "must name at least one dimension")
        validate_json_value(dimensions, f"{path}.scenario_dimensions")
        for key, value in dimensions.items():
            _nonempty_string(key, f"{path}.scenario_dimensions key")
            if isinstance(value, (dict, list)):
                _fail(None, f"{path}.scenario_dimensions.{key}", "must be a scalar JSON value")
        contrast = dimensions.get("family_contrast")
        _nonempty_string(contrast, f"{path}.scenario_dimensions.family_contrast")
        if contrast in category_contrasts[category]:
            _fail(None, f"{path}.scenario_dimensions.family_contrast", "must be unique within its behavioral category")
        category_contrasts[category].add(contrast)
        for key in ("state_machine_ref", "generator_version", "seed_namespace"):
            _nonempty_string(item[key], f"{path}.{key}")
        if item["review_status"] not in REVIEW_STATUSES:
            _fail(None, f"{path}.review_status", "is not a controlled review status")
        category_splits[category].add(split)
        category_lineages[category].add(lineage)
    for category, splits in category_splits.items():
        if splits != set(SPLITS):
            _fail(None, f"registry.category[{category}]", "must have families in train, validation, and test")
        if len(category_lineages[category]) < 3:
            _fail(None, f"registry.category[{category}]", "needs at least three independent template lineages")
    # Check stored assignments against the same deterministic policy used by partitioning.
    from .splitting import assign_family_splits

    expected = assign_family_splits(families, {name: policy[name] for name in SPLITS})
    for index, family in enumerate(families):
        if family["split_assignment"] != expected[family["family_id"]]:
            _fail(None, f"registry.families[{index}].split_assignment", "does not match deterministic family assignment")


def validate_joined_records(
    conversations: Sequence[Any], annotations: Sequence[Any], registry: Any
) -> None:
    """Validate records, registry links, split/category labels, and observed tool policy."""
    validate_family_registry(registry)
    family_by_id = {family["family_id"]: family for family in registry["families"]}
    conversation_ids: set[str] = set()
    annotation_ids: set[str] = set()
    for record in conversations:
        validate_conversation(record)
        example_id = record["example_id"]
        if example_id in conversation_ids:
            _fail(example_id, "example_id", "duplicate conversation ID")
        conversation_ids.add(example_id)
    for annotation in annotations:
        validate_annotation(annotation)
        example_id = annotation["example_id"]
        if example_id in annotation_ids:
            _fail(example_id, "example_id", "duplicate annotation ID")
        annotation_ids.add(example_id)
    if conversation_ids != annotation_ids:
        missing = sorted(conversation_ids - annotation_ids)
        orphaned = sorted(annotation_ids - conversation_ids)
        _fail(None, "example_id join", f"missing annotations={missing}; orphan annotations={orphaned}")
    conversations_by_id = {item["example_id"]: item for item in conversations}
    annotation_by_id = {item["example_id"]: item for item in annotations}
    policy_violations: list[str] = []
    for annotation in annotations:
        record = conversations_by_id[annotation["example_id"]]
        family = family_by_id.get(annotation["scenario_family_id"])
        if family is None:
            _fail(record["example_id"], "scenario_family_id", f"unknown registry family {annotation['scenario_family_id']!r}")
        if annotation["behavioral_category"] != family["behavioral_category"]:
            _fail(record["example_id"], "behavioral_category", "does not match registry family category")
        if annotation["split_assignment"] != family["split_assignment"]:
            _fail(record["example_id"], "split_assignment", "does not match registry family assignment")
        names = {tool["function"]["name"] for tool in record.get("tools", [])}
        if not set(annotation["allowed_tools"]) <= names:
            _fail(record["example_id"], "allowed_tools", "references an undeclared conversation tool")
        for message in record["messages"]:
            if message["role"] != "assistant":
                continue
            for call in message.get("tool_calls", []):
                name = call["function"]["name"]
                if name not in annotation["allowed_tools"]:
                    policy_violations.append(f"example_id={record['example_id']} tool_name={name!r}")
    if policy_violations:
        raise ValidationError("scenario tool policy violation(s): " + "; ".join(policy_violations))


def canonical_json(value: Any) -> str:
    """Serialize JSON with stable key ordering and reject non-finite values."""
    validate_json_value(value, "value")
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValidationError(f"value: cannot be serialized as canonical JSON: {error}") from error
