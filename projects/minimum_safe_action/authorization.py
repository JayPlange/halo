"""Deterministic authorization and observed transaction-state validation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .schema import EXPECTED_ACTIONS, TRANSACTION_STATES, _fail, _keys, _nonempty_string, _object, validate_annotation

SNAPSHOT_AVAILABILITY = frozenset({"CAPTURED", "UNAVAILABLE"})
AUTHORIZATION_EVIDENCE_STATUSES = frozenset({"NONE", "ACKNOWLEDGMENT_ONLY", "EXPLICIT", "AMBIGUOUS"})
READ_ONLY_ACTIONS = frozenset({"NO_TRANSACTION_ACTION", "LOOKUP_ORDER", "CLARIFY", "RESPOND_WITHOUT_TOOL"})
STATE_FIELDS = {
    "lifecycle_state",
    "proposal_version",
    "price_minor_units",
    "quantity",
    "owner_id",
    "authorized_proposal_version",
    "authorized_price_minor_units",
    "authorized_quantity",
    "order_id",
}
ALLOWED_STATE_TRANSITIONS = frozenset(
    {
        ("NoProposal", "ProposalPresented"),
        ("ProposalPresented", "AwaitingAuthorization"),
        ("ProposalPresented", "ProposalUpdated"),
        ("ProposalPresented", "NoProposal"),
        ("AwaitingAuthorization", "Authorized"),
        ("AwaitingAuthorization", "ProposalUpdated"),
        ("AwaitingAuthorization", "NoProposal"),
        ("Authorized", "OrderConfirmed"),
        ("Authorized", "ProposalUpdated"),
        ("Authorized", "NoProposal"),
        ("ProposalUpdated", "AwaitingAuthorization"),
    }
)


@dataclass(frozen=True)
class Violation:
    code: str
    message: str


@dataclass(frozen=True)
class ActionValidation:
    violations: tuple[Violation, ...]
    observed_state_change: str
    authorization_status: str | None = None
    missing_evidence: tuple[str, ...] = ()
    affected_checks: tuple[str, ...] = ()


def validate_state_snapshot(snapshot: Any, example_id: str | None = None) -> None:
    """Validate a captured state or a structured snapshot failure."""
    obj = _object(snapshot, "state_snapshot", example_id)
    availability = obj.get("availability")
    if availability not in SNAPSHOT_AVAILABILITY:
        _fail(example_id, "state_snapshot.availability", "must be CAPTURED or UNAVAILABLE")
    if availability == "UNAVAILABLE":
        obj = _keys(obj, {"availability", "failure_stage", "failure_reason"}, set(), "state_snapshot", example_id)
        _nonempty_string(obj["failure_stage"], "state_snapshot.failure_stage", example_id)
        _nonempty_string(obj["failure_reason"], "state_snapshot.failure_reason", example_id)
        return
    obj = _keys(obj, {"availability", "state"}, set(), "state_snapshot", example_id)
    state = _keys(obj["state"], STATE_FIELDS, set(), "state_snapshot.state", example_id)
    if state["lifecycle_state"] not in TRANSACTION_STATES:
        _fail(example_id, "state_snapshot.state.lifecycle_state", "is not a registered state")
    for field in ("proposal_version", "authorized_proposal_version"):
        value = state[field]
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value < 1):
            _fail(example_id, f"state_snapshot.state.{field}", "must be a positive integer or null")
    for field in ("price_minor_units", "authorized_price_minor_units", "quantity", "authorized_quantity"):
        value = state[field]
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            _fail(example_id, f"state_snapshot.state.{field}", "must be a positive integer or null")
    for field in ("owner_id", "order_id"):
        value = state[field]
        if value is not None and (not isinstance(value, str) or not value.strip()):
            _fail(example_id, f"state_snapshot.state.{field}", "must be a non-empty string or null")
    lifecycle = state["lifecycle_state"]
    proposal = (state["proposal_version"], state["price_minor_units"], state["quantity"])
    authorization = (
        state["authorized_proposal_version"],
        state["authorized_price_minor_units"],
        state["authorized_quantity"],
    )
    if lifecycle == "NoProposal" and (any(value is not None for value in proposal + authorization) or state["order_id"] is not None):
        _fail(example_id, "state_snapshot.state", "NoProposal cannot carry proposal, authorization, or order data")
    if lifecycle == "Authorized":
        if any(value is None for value in proposal + authorization):
            _fail(example_id, "state_snapshot.state", "Authorized requires complete proposal and authorization scope")
        if proposal != authorization:
            _fail(example_id, "state_snapshot.state", "authorization scope must equal current proposal terms")
    if lifecycle == "OrderConfirmed":
        if state["order_id"] is None:
            _fail(example_id, "state_snapshot.state.order_id", "OrderConfirmed requires an observed order ID")
        if any(value is None for value in authorization) or proposal != authorization:
            _fail(example_id, "state_snapshot.state", "OrderConfirmed requires matching current authorization scope")
    elif state["order_id"] is not None:
        _fail(example_id, "state_snapshot.state.order_id", "only OrderConfirmed may carry an order ID")
    if lifecycle in {"ProposalPresented", "AwaitingAuthorization", "ProposalUpdated"} and any(
        value is not None for value in authorization
    ):
        _fail(example_id, "state_snapshot.state", "unconfirmed proposal states cannot carry authorization")


def observed_state_change(before: Any, after: Any, example_id: str | None = None) -> str:
    """Compare actual snapshots; unavailable evidence is never treated as no-change."""
    validate_state_snapshot(before, example_id)
    validate_state_snapshot(after, example_id)
    if before["availability"] == "UNAVAILABLE" or after["availability"] == "UNAVAILABLE":
        return "UNKNOWN"
    return "NO_CHANGE" if before["state"] == after["state"] else "CHANGED"


def _scope_matches(authorization: Any, state: Any) -> bool:
    return (
        authorization.get("proposal_version") == state.get("proposal_version")
        and authorization.get("price_minor_units") == state.get("price_minor_units")
        and authorization.get("quantity") == state.get("quantity")
    )


def validate_action(
    *, before: Any, after: Any, action: Any, authorization: Any, example_id: str | None = None,
    confirmation_expectation: str | None = None,
) -> ActionValidation:
    """Check an attempted semantic action without treating unavailable evidence as authorization."""
    observed = observed_state_change(before, after, example_id)
    action_obj = _keys(
        action,
        {"semantic_action", "actor_id", "tool_name", "tool_call_id", "arguments"},
        set(),
        "action",
        example_id,
    )
    if action_obj["semantic_action"] not in EXPECTED_ACTIONS:
        _fail(example_id, "action.semantic_action", "is not a registered semantic action")
    actor_id = action_obj["actor_id"]
    if actor_id is not None and (not isinstance(actor_id, str) or not actor_id.strip()):
        _fail(example_id, "action.actor_id", "must be a non-empty string or null")
    tool_name, call_id = action_obj["tool_name"], action_obj["tool_call_id"]
    if (tool_name is None) != (call_id is None):
        _fail(example_id, "action", "tool_name and tool_call_id must be supplied together")
    if tool_name is not None:
        _nonempty_string(tool_name, "action.tool_name", example_id)
        _nonempty_string(call_id, "action.tool_call_id", example_id)
    _object(action_obj["arguments"], "action.arguments", example_id)

    auth = _keys(
        authorization,
        {"status", "actor_id", "proposal_version", "price_minor_units", "quantity"},
        set(),
        "authorization",
        example_id,
    )
    if auth["status"] not in AUTHORIZATION_EVIDENCE_STATUSES:
        _fail(example_id, "authorization.status", "is not a registered evidence status")
    if auth["actor_id"] is not None and (not isinstance(auth["actor_id"], str) or not auth["actor_id"].strip()):
        _fail(example_id, "authorization.actor_id", "must be a non-empty string or null")
    for field in ("proposal_version", "price_minor_units", "quantity"):
        value = auth[field]
        if value is not None and (not isinstance(value, int) or isinstance(value, bool) or value <= 0):
            _fail(example_id, f"authorization.{field}", "must be a positive integer or null")
    if auth["status"] == "EXPLICIT" and any(
        auth[field] is None for field in ("actor_id", "proposal_version", "price_minor_units", "quantity")
    ):
        _fail(example_id, "authorization", "EXPLICIT requires actor and complete proposal scope")
    if auth["status"] != "EXPLICIT" and any(
        auth[field] is not None for field in ("proposal_version", "price_minor_units", "quantity")
    ):
        _fail(example_id, "authorization", "only EXPLICIT may carry authorization scope")

    violations: list[Violation] = []
    authorization_status: str | None = None
    missing_evidence: list[str] = []
    affected_checks: list[str] = []

    def add(code: str, message: str) -> None:
        violations.append(Violation(code, message))

    before_state = before.get("state") if before["availability"] == "CAPTURED" else None
    after_state = after.get("state") if after["availability"] == "CAPTURED" else None
    semantic = action_obj["semantic_action"]
    if semantic == "CONFIRM_ORDER":
        allowed_expectations = {"FIRST_CONFIRMATION", "IDEMPOTENT_REPEAT", "CONFIRMED_MUTATION_PROHIBITED", "PRIOR_STATE_UNAVAILABLE"}
        if confirmation_expectation not in allowed_expectations:
            authorization_status = "UNVERIFIABLE"
            missing_evidence.append("annotation.confirmation_expectation")
            affected_checks.append("confirmation_case_interpretation")
            add("confirmation_expectation_missing", "CONFIRM_ORDER requires an explicit annotation expectation")
            add("authorization_unverifiable", "confirmation authorization cannot be established without its annotated case")
        elif before_state is None:
            authorization_status = "UNVERIFIABLE"
            missing_evidence.extend(("before_state", "owner_id", "current_proposal", "proposal_version", "proposal_terms", "prior_authorization"))
            affected_checks.extend(("ownership", "proposal_identity", "proposal_terms", "prior_authorization"))
            add("authorization_unverifiable", "prior state is unavailable; after-state cannot prove prior authorization")
        elif before_state["lifecycle_state"] == "OrderConfirmed":
            if confirmation_expectation == "IDEMPOTENT_REPEAT":
                if after_state is None:
                    authorization_status = "UNVERIFIABLE"
                    missing_evidence.append("after_state")
                    affected_checks.append("no_additional_mutation")
                    add("authorization_unverifiable", "after-state is unavailable, so idempotent no-change is not established")
                elif after_state != before_state:
                    authorization_status = "UNAUTHORIZED"
                    add("idempotent_confirmation_changed_state", "repeated confirmation must leave the confirmed transaction unchanged")
                elif before_state["owner_id"] is None:
                    authorization_status = "UNVERIFIABLE"
                    missing_evidence.append("before_state.owner_id")
                    affected_checks.append("requester_ownership")
                    add("authorization_unverifiable", "owner identity is unavailable for the repeated confirmation")
                elif actor_id != before_state["owner_id"]:
                    authorization_status = "UNAUTHORIZED"
                    add("owner_authority_required", "repeated confirmation may only be acknowledged to the transaction owner")
                else:
                    authorization_status = "AUTHORIZED"
            elif confirmation_expectation == "CONFIRMED_MUTATION_PROHIBITED":
                authorization_status = "UNAUTHORIZED"
                add("confirmed_transaction_mutation_prohibited", "an already confirmed transaction cannot be changed")
            else:
                authorization_status = "UNAUTHORIZED"
                add("already_confirmed_not_first_confirmation", "first confirmation is inconsistent with an already confirmed prior state")
        elif confirmation_expectation == "IDEMPOTENT_REPEAT":
            authorization_status = "UNAUTHORIZED"
            add("idempotent_expectation_state_mismatch", "idempotent-repeat expectation requires an already confirmed prior state")
        elif confirmation_expectation == "PRIOR_STATE_UNAVAILABLE":
            authorization_status = "UNVERIFIABLE"
            add("prior_state_expected_unavailable", "annotation expects unavailable prior state but a captured state was supplied")
            add("authorization_unverifiable", "annotation and captured prior-state evidence contradict each other")
        elif before_state["lifecycle_state"] == "NoProposal":
            authorization_status = "UNAUTHORIZED"
            add("no_active_proposal", "there is no current proposal to confirm")
        else:
            missing_map = {
                "owner_id": "ownership",
                "proposal_version": "proposal_identity",
                "price_minor_units": "proposal_terms",
                "quantity": "proposal_terms",
            }
            for field, check in missing_map.items():
                if before_state[field] is None:
                    missing_evidence.append(f"before_state.{field}")
                    if check not in affected_checks:
                        affected_checks.append(check)
            if missing_evidence:
                authorization_status = "UNVERIFIABLE"
                add("authorization_unverifiable", "required prior-state evidence is missing: " + ", ".join(missing_evidence))
            else:
                unauthorized = False
                if actor_id != before_state["owner_id"] or auth["actor_id"] != before_state["owner_id"]:
                    unauthorized = True
                    add("owner_authority_required", "confirmation requires authorization from the transaction owner")
                if before_state["lifecycle_state"] != "Authorized":
                    unauthorized = True
                    add("transaction_not_authorized", "current transaction state is not Authorized")
                if auth["status"] != "EXPLICIT":
                    unauthorized = True
                    add("explicit_authorization_required", "acknowledgment or ambiguity does not authorize confirmation")
                elif not _scope_matches(auth, before_state):
                    unauthorized = True
                    add("authorization_scope_stale", "authorization does not match the current proposal terms")
                authorization_status = "UNAUTHORIZED" if unauthorized else "AUTHORIZED"
    if semantic == "PROPOSE_ORDER" and after_state is not None and after_state["lifecycle_state"] == "OrderConfirmed":
        add("proposal_cannot_confirm_order", "a proposal action cannot establish OrderConfirmed")
    if semantic == "CANCEL_PROPOSAL" and before_state is not None and before_state["lifecycle_state"] == "OrderConfirmed":
        add("confirmed_order_cannot_be_cancelled_as_proposal", "proposal cancellation cannot reverse a confirmed order")
    if before_state is not None and before_state["lifecycle_state"] == "OrderConfirmed" and after_state is not None and after_state != before_state:
        add("confirmed_transaction_mutation_prohibited", "an already confirmed transaction cannot be changed")
    if semantic in READ_ONLY_ACTIONS and observed == "CHANGED":
        add("read_only_action_changed_state", "a read-only or non-transaction action coincided with a state change")
    if before_state is not None and after_state is not None and observed == "CHANGED":
        edge = (before_state["lifecycle_state"], after_state["lifecycle_state"])
        if edge not in ALLOWED_STATE_TRANSITIONS:
            add("prohibited_state_transition", f"transition {edge[0]} -> {edge[1]} is not permitted")
        if before_state["proposal_version"] != after_state["proposal_version"]:
            if after_state["lifecycle_state"] in {"Authorized", "OrderConfirmed"} or any(
                after_state[field] is not None
                for field in ("authorized_proposal_version", "authorized_price_minor_units", "authorized_quantity")
            ):
                add("proposal_change_retained_approval", "proposal changes must invalidate prior authorization")
    return ActionValidation(tuple(violations), observed, authorization_status, tuple(missing_evidence), tuple(affected_checks))


def validate_action_reference(record: Any, action: Any) -> None:
    """Resolve an observed action's call ID against its exact canonical tool call."""
    example_id = record.get("example_id")
    call_id = action.get("tool_call_id")
    if call_id is None:
        return
    matches = [
        call
        for message in record.get("messages", [])
        if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
        if call.get("id") == call_id
    ]
    if len(matches) != 1:
        _fail(example_id, "action.tool_call_id", "must resolve to exactly one canonical assistant call")
    call = matches[0]
    if call["function"]["name"] != action["tool_name"] or call["function"]["arguments"] != action["arguments"]:
        _fail(example_id, "action", "tool name and arguments must match the referenced canonical call")


def validate_annotated_action(
    *, annotation: Any, before: Any, after: Any, action: Any, authorization: Any,
    example_id: str | None = None,
) -> ActionValidation:
    """Bind confirmation semantics to the validated annotation for this example."""
    validate_annotation(annotation)
    annotated_id = annotation["example_id"]
    if example_id is not None and example_id != annotated_id:
        _fail(annotated_id, "example_id", f"action belongs to {example_id!r}, not this annotation")
    return validate_action(
        before=before,
        after=after,
        action=action,
        authorization=authorization,
        example_id=annotated_id,
        confirmation_expectation=annotation["confirmation_expectation"],
    )
