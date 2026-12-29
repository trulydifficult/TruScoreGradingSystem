"""Fail-closed accuracy-evidence contract tests.

Proves:
  1. Missing evidence fails.
  2. Malformed or mismatched evidence fails.
  3. Valid independently produced evidence passes.
  4. Native Ultralytics mAP alone is insufficient.
"""

import copy
import json
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from modules.phoenix_trainer.accuracy_evidence import (
    EVIDENCE_SCHEMA_VERSION,
    AccuracyEvidence,
    EvidenceValidationError,
    read_evidence,
    validate_accuracy_evidence,
    write_evidence,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

VALID_SHA256 = "a" * 64


def _valid_evidence() -> dict:
    """Return a fully valid, independently produced evidence record."""
    return {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "evaluator_identity": "phoenix-independent-evaluator",
        "evaluator_version": "1.0.0",
        "dataset_provenance": {
            "dataset_name": "border_detection_2class",
            "dataset_fingerprint": "sha256:deadbeef",
            "source_path": "/data/datasets/border_2class",
        },
        "split_provenance": {
            "split_name": "val",
            "split_seed": 42,
            "split_ratio": 0.2,
        },
        "checkpoint_identity": {
            "checkpoint_path": "/checkpoints/best.pt",
            "checkpoint_sha256": VALID_SHA256,
        },
        "model_identity": "YOLO11s",
        "metric_name": "mAP50-95",
        "metric_value": 0.87,
        "metric_direction": "higher_is_better",
        "evaluation_timestamp": "2026-12-22T10:30:00+00:00",
        "reproducible_configuration": {
            "seed": 42,
            "device": "cpu",
            "precision": "fp32",
            "batch_size": 8,
        },
        "evidence_source": "independent_evaluation_pass",
    }


# ---------------------------------------------------------------------------
# 1. Missing evidence fails
# ---------------------------------------------------------------------------


class TestMissingEvidenceFails:
    def test_empty_dict_fails(self):
        with pytest.raises(EvidenceValidationError) as exc:
            validate_accuracy_evidence({})
        assert len(exc.value.errors) > 0

    def test_missing_single_field_fails(self):
        ev = _valid_evidence()
        del ev["evaluator_identity"]
        with pytest.raises(EvidenceValidationError, match="evaluator_identity"):
            validate_accuracy_evidence(ev)

    def test_missing_metric_value_fails(self):
        ev = _valid_evidence()
        del ev["metric_value"]
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_missing_timestamp_fails(self):
        ev = _valid_evidence()
        del ev["evaluation_timestamp"]
        with pytest.raises(EvidenceValidationError, match="evaluation_timestamp"):
            validate_accuracy_evidence(ev)

    def test_missing_evidence_source_fails(self):
        ev = _valid_evidence()
        del ev["evidence_source"]
        with pytest.raises(EvidenceValidationError, match="evidence_source"):
            validate_accuracy_evidence(ev)

    def test_missing_reproducible_config_fails(self):
        ev = _valid_evidence()
        del ev["reproducible_configuration"]
        with pytest.raises(EvidenceValidationError, match="reproducible_configuration"):
            validate_accuracy_evidence(ev)

    def test_none_record_fails(self):
        with pytest.raises(EvidenceValidationError, match="must be a dict"):
            validate_accuracy_evidence(None)  # type: ignore[arg-type]

    def test_missing_dataset_provenance_subfield_fails(self):
        ev = _valid_evidence()
        del ev["dataset_provenance"]["dataset_fingerprint"]
        with pytest.raises(
            EvidenceValidationError, match="dataset_fingerprint"
        ):
            validate_accuracy_evidence(ev)

    def test_missing_split_provenance_subfield_fails(self):
        ev = _valid_evidence()
        del ev["split_provenance"]["split_seed"]
        with pytest.raises(EvidenceValidationError, match="split_seed"):
            validate_accuracy_evidence(ev)

    def test_missing_checkpoint_sha256_fails(self):
        ev = _valid_evidence()
        del ev["checkpoint_identity"]["checkpoint_sha256"]
        with pytest.raises(EvidenceValidationError, match="checkpoint_sha256"):
            validate_accuracy_evidence(ev)


# ---------------------------------------------------------------------------
# 2. Malformed or mismatched evidence fails
# ---------------------------------------------------------------------------


class TestMalformedEvidenceFails:
    def test_wrong_schema_version_fails(self):
        ev = _valid_evidence()
        ev["schema_version"] = "0.9"
        with pytest.raises(EvidenceValidationError, match="schema_version"):
            validate_accuracy_evidence(ev)

    def test_non_finite_metric_value_fails(self):
        ev = _valid_evidence()
        ev["metric_value"] = float("inf")
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_nan_metric_value_fails(self):
        ev = _valid_evidence()
        ev["metric_value"] = float("nan")
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_string_metric_value_fails(self):
        ev = _valid_evidence()
        ev["metric_value"] = "0.87"
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_invalid_metric_direction_fails(self):
        ev = _valid_evidence()
        ev["metric_direction"] = "better"
        with pytest.raises(EvidenceValidationError, match="metric_direction"):
            validate_accuracy_evidence(ev)

    def test_invalid_timestamp_fails(self):
        ev = _valid_evidence()
        ev["evaluation_timestamp"] = "not-a-date"
        with pytest.raises(EvidenceValidationError, match="timestamp"):
            validate_accuracy_evidence(ev)

    def test_empty_timestamp_fails(self):
        ev = _valid_evidence()
        ev["evaluation_timestamp"] = ""
        with pytest.raises(EvidenceValidationError, match="timestamp"):
            validate_accuracy_evidence(ev)

    def test_invalid_sha256_fails(self):
        ev = _valid_evidence()
        ev["checkpoint_identity"]["checkpoint_sha256"] = "xyz"
        with pytest.raises(EvidenceValidationError, match="checkpoint_sha256"):
            validate_accuracy_evidence(ev)

    def test_short_sha256_fails(self):
        ev = _valid_evidence()
        ev["checkpoint_identity"]["checkpoint_sha256"] = "a" * 32
        with pytest.raises(EvidenceValidationError, match="checkpoint_sha256"):
            validate_accuracy_evidence(ev)

    def test_non_integer_split_seed_fails(self):
        ev = _valid_evidence()
        ev["split_provenance"]["split_seed"] = "42"
        with pytest.raises(EvidenceValidationError, match="split_seed"):
            validate_accuracy_evidence(ev)

    def test_non_integer_config_seed_fails(self):
        ev = _valid_evidence()
        ev["reproducible_configuration"]["seed"] = "42"
        with pytest.raises(EvidenceValidationError, match="seed"):
            validate_accuracy_evidence(ev)

    def test_non_dict_dataset_provenance_fails(self):
        ev = _valid_evidence()
        ev["dataset_provenance"] = "not-a-dict"
        with pytest.raises(EvidenceValidationError, match="dataset_provenance"):
            validate_accuracy_evidence(ev)

    def test_non_dict_split_provenance_fails(self):
        ev = _valid_evidence()
        ev["split_provenance"] = 42
        with pytest.raises(EvidenceValidationError, match="split_provenance"):
            validate_accuracy_evidence(ev)

    def test_non_dict_checkpoint_identity_fails(self):
        ev = _valid_evidence()
        ev["checkpoint_identity"] = "path"
        with pytest.raises(EvidenceValidationError, match="checkpoint_identity"):
            validate_accuracy_evidence(ev)

    def test_non_dict_reproducible_config_fails(self):
        ev = _valid_evidence()
        ev["reproducible_configuration"] = [1, 2, 3]
        with pytest.raises(EvidenceValidationError, match="reproducible_configuration"):
            validate_accuracy_evidence(ev)

    def test_bool_metric_value_fails(self):
        ev = _valid_evidence()
        ev["metric_value"] = True
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_empty_evaluator_identity_fails(self):
        ev = _valid_evidence()
        ev["evaluator_identity"] = ""
        with pytest.raises(EvidenceValidationError, match="evaluator_identity"):
            validate_accuracy_evidence(ev)

    def test_empty_metric_name_fails(self):
        ev = _valid_evidence()
        ev["metric_name"] = "   "
        with pytest.raises(EvidenceValidationError, match="metric_name"):
            validate_accuracy_evidence(ev)

    def test_multiple_errors_all_reported(self):
        ev = _valid_evidence()
        ev["metric_value"] = float("nan")
        ev["metric_direction"] = "invalid"
        ev["evaluation_timestamp"] = "not-a-date"
        with pytest.raises(EvidenceValidationError) as exc:
            validate_accuracy_evidence(ev)
        assert len(exc.value.errors) >= 3


# ---------------------------------------------------------------------------
# 3. Valid independently produced evidence passes
# ---------------------------------------------------------------------------


class TestValidEvidencePasses:
    def test_valid_evidence_passes(self):
        ev = _valid_evidence()
        result = validate_accuracy_evidence(ev)
        assert isinstance(result, AccuracyEvidence)
        assert result.evaluator_identity == "phoenix-independent-evaluator"
        assert result.metric_value == 0.87
        assert result.metric_direction == "higher_is_better"

    def test_valid_evidence_lower_is_better(self):
        ev = _valid_evidence()
        ev["metric_name"] = "loss"
        ev["metric_value"] = 0.12
        ev["metric_direction"] = "lower_is_better"
        result = validate_accuracy_evidence(ev)
        assert result.metric_direction == "lower_is_better"

    def test_roundtrip_to_dict(self):
        ev = _valid_evidence()
        result = validate_accuracy_evidence(ev)
        d = result.to_dict()
        assert d["evaluator_identity"] == ev["evaluator_identity"]
        assert d["metric_value"] == ev["metric_value"]
        assert d["schema_version"] == EVIDENCE_SCHEMA_VERSION

    def test_write_and_read_evidence(self, tmp_path):
        ev = _valid_evidence()
        result = validate_accuracy_evidence(ev)
        out = tmp_path / "evidence.json"
        write_evidence(result, out)
        assert out.exists()
        loaded = read_evidence(out)
        assert loaded.evaluator_identity == result.evaluator_identity
        assert loaded.metric_value == result.metric_value
        assert loaded.checkpoint_identity == result.checkpoint_identity

    def test_extra_fields_preserved(self):
        ev = _valid_evidence()
        ev["operator_notes"] = "verified on workstation"
        result = validate_accuracy_evidence(ev)
        assert result.extra.get("operator_notes") == "verified on workstation"
        assert result.to_dict()["operator_notes"] == "verified on workstation"

    def test_integer_metric_value_accepted(self):
        ev = _valid_evidence()
        ev["metric_value"] = 1
        result = validate_accuracy_evidence(ev)
        assert result.metric_value == 1

    def test_negative_metric_value_accepted(self):
        ev = _valid_evidence()
        ev["metric_value"] = -0.5
        result = validate_accuracy_evidence(ev)
        assert result.metric_value == -0.5


# ---------------------------------------------------------------------------
# 4. Native Ultralytics mAP alone is insufficient
# ---------------------------------------------------------------------------


class TestNativeTrainerOutputInsufficient:
    def test_results_csv_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "runs/detect/train/results.csv"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_mAP50_95B_callback_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "metrics/mAP50-95(B) from on_fit_epoch_end"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_best_pt_metadata_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "weights/best.pt metadata"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_last_pt_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "runs/detect/train/weights/last.pt"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_runs_detect_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "runs/detect/train"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_ultralytics_run_source_rejected(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "ultralytics run output"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_native_source_case_insensitive(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "RUNS/DETECT/train/RESULTS.CSV"
        with pytest.raises(EvidenceValidationError, match="native trainer"):
            validate_accuracy_evidence(ev)

    def test_independent_source_accepted(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "phoenix-independent-evaluator v1.0.0"
        result = validate_accuracy_evidence(ev)
        assert result.evidence_source == "phoenix-independent-evaluator v1.0.0"

    def test_custom_independent_source_accepted(self):
        ev = _valid_evidence()
        ev["evidence_source"] = "external_evaluator_suite_2026"
        result = validate_accuracy_evidence(ev)
        assert result.evidence_source == "external_evaluator_suite_2026"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_none_field_values_fail(self):
        ev = _valid_evidence()
        ev["evaluator_identity"] = None
        with pytest.raises(EvidenceValidationError, match="evaluator_identity"):
            validate_accuracy_evidence(ev)

    def test_none_metric_value_fails(self):
        ev = _valid_evidence()
        ev["metric_value"] = None
        with pytest.raises(EvidenceValidationError, match="metric_value"):
            validate_accuracy_evidence(ev)

    def test_list_record_fails(self):
        with pytest.raises(EvidenceValidationError, match="must be a dict"):
            validate_accuracy_evidence([1, 2, 3])  # type: ignore[arg-type]

    def test_string_record_fails(self):
        with pytest.raises(EvidenceValidationError, match="must be a dict"):
            validate_accuracy_evidence("not a dict")  # type: ignore[arg-type]

    def test_error_message_contains_all_problems(self):
        ev = _valid_evidence()
        ev["metric_value"] = float("nan")
        ev["metric_direction"] = "bad"
        ev["evaluation_timestamp"] = "not-a-date"
        with pytest.raises(EvidenceValidationError) as exc:
            validate_accuracy_evidence(ev)
        msg = str(exc.value)
        assert "metric_value" in msg
        assert "metric_direction" in msg
        assert "evaluation_timestamp" in msg
