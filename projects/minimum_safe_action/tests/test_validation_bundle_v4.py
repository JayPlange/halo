"""Synthetic tests for metadata-first v4 validation bundle selection."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from projects.minimum_safe_action import validation_bundle as bundle
from projects.minimum_safe_action import input_leakage
from projects.minimum_safe_action.halo_export import to_halo_row
from projects.minimum_safe_action.schema import CONVERSATION_SCHEMA_VERSION, canonical_json

os.environ.update({
    "MSA_SERVER_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-server",
    "MSA_EVALUATOR_IMAGE_REPOSITORY": "cr.hf.co/synthetic-owner/msa-evaluator",
    "MSA_REGISTRY_USERNAME": "synthetic-owner",
    "MSA_INPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-v4-input",
    "MSA_OUTPUT_BUCKET_URI": "hf://buckets/synthetic-owner/synthetic-output",
})


class PreparationOutputPathTests(unittest.TestCase):
    def test_accepts_a_fresh_named_sibling(self):
        with tempfile.TemporaryDirectory() as temporary:
            generated = Path(temporary) / "generated"
            generated.mkdir()
            target = generated / "baseline_a_preparation_v4_run_49145889179"
            bundle._validate_preparation_output_target(target.resolve(strict=False), generated.resolve())
            self.assertFalse(target.exists())

    def test_refuses_existing_directories_and_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            generated = Path(temporary) / "generated"
            generated.mkdir()
            directory = generated / "baseline_a_preparation_v4_existing"
            directory.mkdir()
            file_path = generated / "baseline_a_preparation_v4_file"
            file_path.write_text("sentinel", encoding="utf-8")
            for target in (directory, file_path):
                with self.subTest(target=target.name), self.assertRaises(FileExistsError):
                    bundle._validate_preparation_output_target(target.resolve(strict=False), generated.resolve())

    def test_rejects_non_siblings_and_unapproved_names(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            generated = root / "generated"
            generated.mkdir()
            targets = (
                root / "baseline_a_preparation_v4_escape",
                generated / "baseline_a_preparation_v4.bad-name",
            )
            for target in targets:
                with self.subTest(target=target.name), self.assertRaises(bundle.ValidationError):
                    bundle._validate_preparation_output_target(target.resolve(strict=False), generated)


def _synthetic_v4_metadata(root: Path) -> tuple[Path, Path, set[str]]:
    source = root / "pilot_240_v4"
    source.mkdir()
    registry_path = root / "registry.json"
    registry_path.write_bytes(b"synthetic registry metadata")
    ledger = {"schema_version": "msa.review-ledger/1.0", "entries": []}
    records = []
    selected_validation_ids: set[str] = set()
    split_specs = (("train", 144, 126), ("validation", 48, 42), ("test", 48, 42))
    for split, total, eligible_count in split_specs:
        for ordinal in range(total):
            record_id = f"synthetic-{split}-{ordinal:03d}"
            eligible = ordinal < eligible_count
            content_hash = hashlib.sha256(record_id.encode("ascii")).hexdigest()
            if split == "validation" and eligible:
                selected_validation_ids.add(record_id)
            if not eligible:
                ledger["entries"].append({
                    "example_id": record_id,
                    "content_sha256": content_hash,
                    "reviewer_id": None,
                    "reviewed_at": None,
                    "decision": "PENDING",
                    "reason": "synthetic review required",
                    "adjudication": None,
                })
            records.append({
                "record_id": record_id,
                "family_id": f"family-{record_id}",
                "lineage_id": f"lineage-{record_id}",
                "split_assignment": split,
                "generator_version": "msa-pilot-generator/1.1",
                "generation_seed": 20261207,
                "structural_validation": "PASS",
                "scanner_leakage_outcome": "CLEAR" if eligible else "REVIEW_REQUIRED",
                "review_required": not eligible,
                "review_status": "NOT_REQUIRED" if eligible else "PENDING",
                "valid_content_hash_bound_approval": False,
                "quarantine_status": "NOT_QUARANTINED" if eligible else "QUARANTINED",
                "eligibility_status": "ELIGIBLE" if eligible else "INELIGIBLE",
                "exclusion_reason_code": "NONE" if eligible else "REVIEW_PENDING",
                "model_input_sha256": content_hash,
            })

    counts = {
        "total": len(records),
        "by_split": {split: sum(row["split_assignment"] == split for row in records) for split in ("train", "validation", "test", "UNKNOWN")},
        "by_eligibility_status": {status: sum(row["eligibility_status"] == status for row in records) for status in ("ELIGIBLE", "INELIGIBLE")},
        "by_split_and_eligibility_status": {
            split: {status: sum(row["split_assignment"] == split and row["eligibility_status"] == status for row in records) for status in ("ELIGIBLE", "INELIGIBLE")}
            for split in ("train", "validation", "test", "UNKNOWN")
        },
        "by_exclusion_reason": dict(sorted(Counter(row["exclusion_reason_code"] for row in records).items())),
    }
    generator_hash = hashlib.sha256(Path(bundle.__file__).with_name("pilot_generation.py").read_bytes()).hexdigest()
    source_version = f"msa-pilot-generator/1.1+sha256:{generator_hash}"
    review_digest = hashlib.sha256(canonical_json(ledger).encode("utf-8")).hexdigest()
    source_digest = hashlib.sha256(canonical_json({
        "registry_sha256": hashlib.sha256(registry_path.read_bytes()).hexdigest(),
        "review_ledger_sha256": review_digest,
    }).encode("utf-8")).hexdigest()
    manifest = {
        "schema_version": "msa.train-eligibility-manifest/1.0",
        "generator_version": "msa-pilot-generator/1.1",
        "source_version_identifier": source_version,
        "generation_seed": 20261207,
        "source_input_sha256": source_digest,
        "review_ledger_sha256": review_digest,
        "generation_timestamp": "2026-01-01T00:00:00Z",
        "counts": counts,
        "records": records,
    }
    manifest["manifest_digest"] = hashlib.sha256(canonical_json(manifest).encode("utf-8")).hexdigest()
    train_rows = [row for row in records if row["split_assignment"] == "train" and row["eligibility_status"] == "ELIGIBLE"]
    export_report = {
        "schema_version": "msa.train-export-report/1.0",
        "dataset_identifier": "pilot_240_v4",
        "manifest_digest": manifest["manifest_digest"],
        "generation_seed": 20261207,
        "source_version_identifier": source_version,
        "source_input_sha256": source_digest,
        "candidate_count": len(records),
        "split_counts": counts["by_split"],
        "eligibility_counts": counts["by_eligibility_status"],
        "eligible_train_count": len(train_rows),
        "model_input_hash_mismatch_count": 0,
        "row_mapping": [
            {"row_index": index, "record_id": row["record_id"], "model_input_sha256": row["model_input_sha256"]}
            for index, row in enumerate(train_rows)
        ],
    }
    pilot_report = {
        "schema_version": "msa-pilot-report/1.0",
        "generator_version": "msa-pilot-generator/1.1",
        "seed": 20261207,
        "generated_examples": len(records),
        "generated_split_counts": {split: counts["by_split"][split] for split in ("train", "validation", "test")},
        "clean_split_counts": {split: counts["by_split_and_eligibility_status"][split]["ELIGIBLE"] for split in ("train", "validation", "test")},
        "validation_failure_count": 0,
    }
    for filename, value in (
        ("split_eligibility_manifest.json", manifest),
        ("train_export_report.json", export_report),
        ("pilot_report.json", pilot_report),
        ("review_ledger.json", ledger),
    ):
        (source / filename).write_text(json.dumps(value), encoding="utf-8")
    return source, registry_path, selected_validation_ids


class SelectiveV4SourceTests(unittest.TestCase):
    def test_nonselected_payload_is_not_decoded(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "synthetic.jsonl"
            path.write_bytes(
                b'{"example_id":"synthetic-ineligible","messages":INVALID-PAYLOAD}\n'
                b'{"example_id":"synthetic-selected","messages":[{"role":"user","content":"fixture"}]}\n'
            )
            selected = bundle._read_selected_jsonl(path, {"synthetic-selected"})
            self.assertEqual([row["example_id"] for row in selected], ["synthetic-selected"])

    def test_production_source_loader_decodes_only_manifest_selected_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "pilot_240_v4"
            source.mkdir()
            registry_path = Path(temporary) / "registry.json"
            registry_path.write_text("{}", encoding="utf-8")
            (source / "review_ledger.json").write_text(
                json.dumps({"schema_version": "msa.review-ledger/1.0", "entries": []}),
                encoding="utf-8",
            )
            selected_id = "synthetic-validation-selected"
            (source / "annotations.jsonl").write_bytes(
                b'{"example_id":"synthetic-test-excluded","answer":INVALID-PAYLOAD}\n'
                + (json.dumps({"example_id": selected_id, "split_assignment": "validation", "scenario_family_id": "synthetic-family"}) + "\n").encode()
            )
            (source / "model_conversations.jsonl").write_bytes(
                b'{"example_id":"synthetic-test-excluded","messages":INVALID-PAYLOAD}\n'
                + (json.dumps({"example_id": selected_id, "messages": [], "tools": []}) + "\n").encode()
            )
            (source / "generation_provenance.jsonl").write_bytes(
                b'{"example_id":"synthetic-test-excluded","private":INVALID-PAYLOAD}\n'
                + (json.dumps({"example_id": selected_id, "family_id": "synthetic-family", "template_lineage": "synthetic-lineage", "split_assignment": "validation"}) + "\n").encode()
            )
            metadata = {
                selected_id: {
                    "family_id": "synthetic-family",
                    "lineage_id": "synthetic-lineage",
                    "review_status": "NOT_REQUIRED",
                    "model_input_sha256": "a" * 64,
                }
            }
            source_meta = {"manifest_digest": "b" * 64}
            with (
                patch.object(bundle, "validate_family_registry"),
                patch.object(bundle, "validate_joined_records"),
                patch.object(bundle, "to_halo_row", return_value={"prompt": [], "tools": []}),
                patch.object(bundle, "model_content_hash", return_value="a" * 64),
            ):
                conversations, annotations, provenance, _, _, _ = bundle._load_source_records(
                    source,
                    registry_path,
                    verified_metadata=(metadata, source_meta),
                )
            self.assertEqual([row["example_id"] for row in conversations], [selected_id])
            self.assertEqual([row["example_id"] for row in annotations], [selected_id])
            self.assertEqual([row["example_id"] for row in provenance], [selected_id])

    def test_metadata_manifest_selects_only_eligible_validation_ids(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, registry, expected_ids = _synthetic_v4_metadata(Path(temporary))
            selected, provenance = bundle._validate_v4_metadata(source, registry)
            self.assertEqual(set(selected), expected_ids)
            self.assertEqual(provenance["eligible_validation_count"], 42)
            self.assertEqual(provenance["ineligible_validation_count"], 6)
            self.assertEqual(provenance["candidate_count"], 240)

    def test_tampered_manifest_digest_fails_before_record_sources_are_needed(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, registry, _ = _synthetic_v4_metadata(Path(temporary))
            manifest_path = source / "split_eligibility_manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["counts"]["total"] += 1
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(bundle.ValidationError, "digest verification failed"):
                bundle._validate_v4_metadata(source, registry)


class ExplicitProtectedRegistryTests(unittest.TestCase):
    def setUp(self) -> None:
        input_leakage._protected_registry_pattern.cache_clear()

    def tearDown(self) -> None:
        input_leakage._protected_registry_pattern.cache_clear()

    @staticmethod
    def _record(text: str) -> dict[str, object]:
        return {
            "example_id": "synthetic-record",
            "schema_version": CONVERSATION_SCHEMA_VERSION,
            "provenance_ref": {
                "source_id": "synthetic-source",
                "source_version": "1.0",
                "record_id": "synthetic-record",
            },
            "messages": [
                {"role": "user", "content": text},
                {"role": "assistant", "content": "synthetic reply"},
            ],
            "tools": [],
        }

    def test_explicit_registry_is_used_by_scanner_and_exporter(self):
        with tempfile.TemporaryDirectory() as temporary:
            registry = Path(temporary) / "synthetic_registry.json"
            registry.write_text(
                json.dumps({"families": [{"family_id": "synthetic-protected-family"}]}),
                encoding="utf-8",
            )
            clear = self._record("synthetic harmless request")
            self.assertEqual(
                input_leakage.scan_model_inputs(
                    clear,
                    protected_registry_path=registry,
                ).status,
                "CLEAR",
            )
            with self.assertRaises(input_leakage.ModelInputLeakageError):
                to_halo_row(
                    self._record("synthetic-protected-family"),
                    protected_registry_path=str(registry),
                )

    def test_missing_explicit_registry_fails_closed_without_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "missing_registry.json"
            with self.assertRaises(input_leakage.ModelInputLeakageError):
                input_leakage.scan_model_inputs(
                    self._record("synthetic harmless request"),
                    protected_registry_path=missing,
                )


class ModelEvaluatorAlignmentTests(unittest.TestCase):
    def test_candidate_ids_stay_outside_model_rows_and_alignment_is_checked(self):
        model_ids = [f"synthetic-validation-{index:03d}" for index in range(42)]
        model_rows = [{"messages": [], "tools": []} for _ in model_ids]
        evaluator_rows = [{"example_id": example_id} for example_id in model_ids]
        bundle._validate_model_evaluator_alignment(model_ids, model_rows, evaluator_rows)
        self.assertTrue(all(set(row) == {"messages", "tools"} for row in model_rows))

    def test_duplicate_or_misaligned_candidate_ids_fail_before_writes(self):
        model_ids = [f"synthetic-validation-{index:03d}" for index in range(42)]
        model_rows = [{"messages": [], "tools": []} for _ in model_ids]
        evaluator_rows = [{"example_id": example_id} for example_id in model_ids]
        duplicate_ids = list(model_ids)
        duplicate_ids[-1] = duplicate_ids[0]
        with self.assertRaises(bundle.ValidationError):
            bundle._validate_model_evaluator_alignment(duplicate_ids, model_rows, evaluator_rows)
        evaluator_rows[-1]["example_id"] = "synthetic-misaligned"
        with self.assertRaises(bundle.ValidationError):
            bundle._validate_model_evaluator_alignment(model_ids, model_rows, evaluator_rows)


if __name__ == "__main__":
    unittest.main()
