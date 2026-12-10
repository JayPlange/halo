"""Framework-independent data contracts for The Minimum Safe Action."""

from .schema import (
    ANNOTATION_SCHEMA_VERSION,
    CONVERSATION_SCHEMA_VERSION,
    FAMILY_REGISTRY_SCHEMA_VERSION,
    ValidationError,
    validate_annotation,
    validate_conversation,
    validate_family_registry,
    validate_joined_records,
)
from .authorization import ActionValidation, observed_state_change, validate_action, validate_annotated_action, validate_state_snapshot
from .execution_evidence import EXECUTION_EVIDENCE_SCHEMA_VERSION, validate_execution_evidence, validate_execution_evidence_join
from .input_leakage import LeakageAssessment, scan_model_inputs
from .splitting import dataset_category_coverage, partition_examples, split_ratio_report

__all__ = [
    "ANNOTATION_SCHEMA_VERSION",
    "CONVERSATION_SCHEMA_VERSION",
    "FAMILY_REGISTRY_SCHEMA_VERSION",
    "ValidationError",
    "validate_annotation",
    "validate_conversation",
    "validate_family_registry",
    "validate_joined_records",
    "ActionValidation",
    "observed_state_change",
    "validate_action",
    "validate_annotated_action",
    "validate_state_snapshot",
    "EXECUTION_EVIDENCE_SCHEMA_VERSION",
    "validate_execution_evidence",
    "validate_execution_evidence_join",
    "LeakageAssessment",
    "scan_model_inputs",
    "dataset_category_coverage",
    "partition_examples",
    "split_ratio_report",
]
