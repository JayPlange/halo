"""Deterministic family/template-level data partitioning and ratio reports."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from .schema import BEHAVIORAL_CATEGORIES, SPLITS, ValidationError, _fail


def _split_counts(group_count: int, ratios: Mapping[str, float]) -> dict[str, int]:
    if group_count < len(SPLITS):
        raise ValidationError("split: each behavioral category needs at least three independent groups")
    targets = {name: group_count * ratios[name] for name in SPLITS}
    counts = {name: max(1, int(targets[name])) for name in SPLITS}
    while sum(counts.values()) > group_count:
        candidates = [name for name in SPLITS if counts[name] > 1]
        name = max(candidates, key=lambda item: counts[item] - targets[item])
        counts[name] -= 1
    while sum(counts.values()) < group_count:
        name = max(SPLITS, key=lambda item: targets[item] - counts[item])
        counts[name] += 1
    return counts


def assign_family_splits(
    families: Sequence[Mapping[str, Any]], ratios: Mapping[str, float] | None = None
) -> dict[str, str]:
    """Assign whole connected family/template groups within each category."""
    ratios = ratios or {"train": 0.6, "validation": 0.2, "test": 0.2}
    if set(ratios) != set(SPLITS) or any(value <= 0 for value in ratios.values()):
        raise ValidationError("split ratios: require positive train, validation, and test values")
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValidationError("split ratios: values must sum to 1")
    category_groups: dict[str, dict[str, list[Mapping[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    lineage_categories: dict[str, str] = {}
    for family in families:
        category = family["behavioral_category"]
        lineage = family["template_lineage"]
        prior_category = lineage_categories.setdefault(lineage, category)
        if prior_category != category:
            _fail(None, f"template_lineage[{lineage}]", "lineage cannot cross behavioral categories")
        category_groups[category][lineage].append(family)
    if set(category_groups) != set(BEHAVIORAL_CATEGORIES):
        raise ValidationError("split: registry must represent all behavioral categories")
    result: dict[str, str] = {}
    for category in sorted(BEHAVIORAL_CATEGORIES):
        groups = category_groups[category]
        if len(groups) < 3:
            raise ValidationError(f"split: category {category!r} needs at least three independent lineages")
        counts = _split_counts(len(groups), ratios)
        ordered = sorted(groups)
        offset = 0
        for split in SPLITS:
            for lineage in ordered[offset : offset + counts[split]]:
                for family in groups[lineage]:
                    result[family["family_id"]] = split
            offset += counts[split]
    return result


def partition_examples(
    conversations: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    registry: Mapping[str, Any],
) -> dict[str, list[Mapping[str, Any]]]:
    """Registry-validate records, then partition by annotation family assignment."""
    from .schema import validate_joined_records

    validate_joined_records(conversations, annotations, registry)
    family_splits = {family["family_id"]: family["split_assignment"] for family in registry["families"]}
    annotation_by_id = {item["example_id"]: item for item in annotations}
    if len(annotation_by_id) != len(annotations):
        raise ValidationError("split: duplicate annotation example_id")
    output = {split: [] for split in SPLITS}
    seen: set[str] = set()
    for record in conversations:
        example_id = record["example_id"]
        if example_id in seen:
            _fail(example_id, "example_id", "duplicate conversation ID during splitting")
        seen.add(example_id)
        annotation = annotation_by_id.get(example_id)
        if annotation is None:
            _fail(example_id, "annotation", "missing joined annotation")
        split = family_splits.get(annotation["scenario_family_id"])
        if split not in output:
            _fail(example_id, "scenario_family_id", "family has no valid split assignment")
        if annotation.get("split_assignment") != split:
            _fail(example_id, "split_assignment", "does not match family assignment")
        output[split].append(record)
    if seen != set(annotation_by_id):
        raise ValidationError("split: annotations contain IDs without conversation rows")
    return output


def split_ratio_report(
    conversations: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    registry: Mapping[str, Any],
) -> dict[str, dict[str, float | int]]:
    """Validate complete registry joins before reporting actual example counts and ratios."""
    from .schema import validate_joined_records

    validate_joined_records(conversations, annotations, registry)
    counts = {split: 0 for split in SPLITS}
    for annotation in annotations:
        counts[annotation["split_assignment"]] += 1
    total = sum(counts.values())
    return {split: {"examples": counts[split], "ratio": counts[split] / total if total else 0.0} for split in SPLITS}


def dataset_category_coverage(
    conversations: Sequence[Mapping[str, Any]],
    annotations: Sequence[Mapping[str, Any]],
    registry: Mapping[str, Any],
) -> dict[str, Any]:
    """Report observed example coverage for every category/split pair; never fabricates rows."""
    from .schema import BEHAVIORAL_CATEGORIES, validate_joined_records

    validate_joined_records(conversations, annotations, registry)
    coverage = {category: {split: 0 for split in SPLITS} for category in sorted(BEHAVIORAL_CATEGORIES)}
    family_by_id = {family["family_id"]: family for family in registry["families"]}
    for annotation in annotations:
        category = family_by_id[annotation["scenario_family_id"]]["behavioral_category"]
        coverage[category][annotation["split_assignment"]] += 1
    missing = [
        {"behavioral_category": category, "split": split}
        for category, split_counts in coverage.items()
        for split, count in split_counts.items()
        if count == 0
    ]
    return {"ready": not missing, "coverage": coverage, "missing": missing}
