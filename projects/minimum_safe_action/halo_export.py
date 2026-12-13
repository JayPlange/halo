"""The narrow framework-independent to HALO SFT row mapping."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .input_leakage import require_model_input_clearance
from .schema import validate_conversation


def to_halo_row(
    record: dict[str, Any],
    *,
    review_entry: dict[str, Any] | None = None,
    protected_registry_path: str | None = None,
) -> dict[str, Any]:
    """Export only after structural and input-leakage checks pass."""
    validate_conversation(record)
    require_model_input_clearance(
        record,
        review_entry,
        protected_registry_path=protected_registry_path,
    )
    return {"prompt": deepcopy(record["messages"]), "tools": deepcopy(record.get("tools", []))}
