"""Gate dle (monitoring-evidence, gap-analysis) for the corner pair.

Pair: corner_quality_classification + ConvNext Classification (epic 9g2).
Acceptance (gap-analysis scope): "Link independent evaluator to held-out split,
checkpoint, settings + command; report failures; queue_gui/native_training/
evaluation all pending." This gate is gap-analysis ONLY — it does not fix the
gap, does not touch production code, and MUST NOT be closed on fabricated
evidence.

Honest current state (verified against shipped source, read-only):
- ``validate_accuracy_evidence``
  (src/modules/phoenix_trainer/accuracy_evidence.py:261) is a fail-closed
  validator. A record is valid ONLY when every required field is present,
  well-formed, and internally consistent: an independent
  ``evaluator_identity`` / ``evaluator_version``, a ``split_provenance`` (the
  held-out split), a ``checkpoint_identity`` (path + SHA-256), a measured
  ``metric_name`` / ``metric_value`` / ``metric_direction`` triple, a
  ``reproducible_configuration`` (seed / device / precision / batch_size), a
  valid ISO-8601 timestamp, and an ``evidence_source`` that is NOT native
  trainer output.
- Any missing, malformed, or non-independent field raises
  ``EvidenceValidationError`` (fail-closed).
- The corner pair's contract evidence block (from the
  ``tools/dataset_pipeline_packet.py`` draft) is all ``pending``:
  ``queue_gui`` / ``native_training`` / ``evaluation`` = "pending",
  ``source_tests`` = [], ``publication_state`` = "planned". There is NO real
  training run, NO checkpoint, NO independent evaluation, and NO measured metric.

The rule: this gate closes ONLY on real, independently-measured evidence — a
distinct evidence class from headless-CI / workstation-GUI / unit-test. The real
run is the operator-authorized bead 9g2.1.

Green tests verify the validator's REJECTION mechanism plus one ACCEPT path that
defines the exact shape a REAL corner evaluation would need to fill. The red
gap-pin FAILS today because the corner pair has no real evidence to validate —
and it must stay red until a genuine run + independent evaluation exists. No
value asserted is a fabricated metric, checkpoint, or model.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modules.phoenix_trainer.accuracy_evidence import (
    AccuracyEvidence,
    EvidenceValidationError,
    validate_accuracy_evidence,
)


# The exact corner pair, as chosen in the picker (display name, not model key).
CORNER = {
    "dataset_type": "corner_quality_classification",
    "pipeline": "ConvNext Classification",
    "picker_key": "convnext_classification",
}


def _valid_evidence() -> dict:
    """A complete, well-formed, independently-sourced evidence record.

    EVERY value here is a synthetic placeholder — none is a measured metric, a
    real checkpoint path, or a real evaluator identity. It exists ONLY to prove
    the validator's ACCEPT path (and therefore to define the exact shape a REAL
    corner evaluation must fill). The rejection tests derive their "valid
    baseline" from this same dict, so the GREEN assertions are grounded in the
    validator's real behavior rather than guesses.
    """
    return {
        "schema_version": "1.0",
        "evaluator_identity": "independent-evaluator",
        "evaluator_version": "1.0.0",
        "dataset_provenance": {
            "dataset_name": "corner_quality_classification",
            "dataset_fingerprint": "placeholder-fingerprint",
            "source_path": "data/corner",
        },
        "split_provenance": {
            "split_name": "held-out-physical-card",
            "split_seed": 7,
            "split_ratio": 0.2,
        },
        "checkpoint_identity": {
            "checkpoint_path": "checkpoint-placeholder",
            "checkpoint_sha256": "ab" * 32,  # 64-char lowercase hex placeholder
        },
        "model_identity": "convnext_classification",
        "metric_name": "top1_accuracy",
        "metric_value": 0.0,  # placeholder, NOT a measured metric
        "metric_direction": "higher_is_better",
        "evaluation_timestamp": "2026-01-01T00:00:00+00:00",
        "reproducible_configuration": {
            "seed": 7,
            "device": "cpu",
            "precision": "fp32",
            "batch_size": 16,
        },
        "evidence_source": "independent_evaluator_output.json",
    }


def _expect_rejected(data: dict, *expected_substrings: str) -> None:
    """Assert the fail-closed validator REJECTS *data*, and that the reported
    errors mention every *expected_substring*.

    Grounded in ``accuracy_evidence.py``: a rejected record raises
    ``EvidenceValidationError`` with one message per problem. If the validator
    ACCEPTS the record instead, that violates the fail-closed contract and this
    helper fails loudly.
    """
    try:
        validate_accuracy_evidence(data)
    except EvidenceValidationError as exc:
        joined = " ; ".join(exc.errors)
        for sub in expected_substrings:
            assert sub in joined, (
                f"rejected, but expected error text {sub!r} not found.\n  "
                f"errors: {joined}"
            )
        return
    raise AssertionError(
        "evidence was ACCEPTED but MUST be rejected (fail-closed validator)."
    )


# --- GREEN (a): metrics present but NO independent evaluator -> rejected. ---
def test_rejects_metrics_without_independent_evaluator():
    """Green: an evidence record that carries a measured metric but names NO
    independent evaluator is rejected (required field ``evaluator_identity``
    missing or empty)."""
    data = _valid_evidence()
    del data["evaluator_identity"]
    del data["evaluator_version"]
    _expect_rejected(data, "evaluator_identity")


# --- GREEN (b): metrics present but NO held-out split AND NO checkpoint. ---
def test_rejects_metrics_without_held_out_split_or_checkpoint():
    """Green: an evidence record with a measured metric but NO held-out split and
    NO checkpoint is rejected (both ``split_provenance`` and
    ``checkpoint_identity`` missing or empty)."""
    data = _valid_evidence()
    del data["split_provenance"]
    del data["checkpoint_identity"]
    _expect_rejected(data, "split_provenance", "checkpoint_identity")


# --- GREEN (c): evaluator == trainer (non-independent source) -> rejected. ---
def test_rejects_evidence_sourced_from_native_trainer_output():
    """Green: an evidence record whose source IS the trainer's own run output
    (``best.pt`` / ``results.csv``) is rejected as NOT independently produced —
    the "evaluator is the same as the trainer" case. A genuine independent
    evaluator must be a distinct evidence source from the native trainer loop."""
    data = _valid_evidence()
    data["evidence_source"] = "runs/classify/corner_quality/best.pt"
    _expect_rejected(data, "independently produced")


# --- GREEN (valid path): a complete, well-formed, independent record is
#     ACCEPTED and returns AccuracyEvidence (defines the real shape). ---
def test_accepts_well_formed_independent_evidence():
    """Green: the validator ACCEPTS a complete, well-formed, independently-sourced
    record and returns an :class:`AccuracyEvidence`. This proves the mechanism
    works and defines the exact shape a REAL corner evaluation must fill
    (independent evaluator + held-out split + checkpoint + measured metric +
    reproducible settings + a non-native evidence source). The values are
    synthetic placeholders, not measured evidence."""
    evidence = validate_accuracy_evidence(_valid_evidence())
    assert isinstance(evidence, AccuracyEvidence)
    # The shape a REAL corner evaluation would need is fully populated:
    assert evidence.evaluator_identity
    assert evidence.split_provenance["split_name"] == "held-out-physical-card"
    assert evidence.checkpoint_identity["checkpoint_sha256"]
    assert evidence.metric_name and evidence.metric_direction
    assert evidence.reproducible_configuration["seed"] == 7


# --- RED gap-pin (core): the corner pair has NO real evidence to validate. ---
def test_corner_pair_evidence_record_passes_validation():
    """RED GAP dle (core): the corner pair has no real training/evaluation
    evidence (all pending, publication planned).

    Positive-direction expectation: a corner pair that has been genuinely trained
    + independently evaluated would produce an evidence record that
    ``validate_accuracy_evidence`` ACCEPTS. Today the corner pair has none — its
    contract evidence block is all ``pending`` and ``publication_state: planned``
    — so validating that representative "no evidence" record is REJECTED.

    Missing inputs: a real GPU training run (bead 9g2.1) + an independent
    evaluation on a held-out physical-card split, linked to the checkpoint, exact
    settings, and command. This gate is gap-analysis only — no production edit,
    and it MUST NOT be closed on fabricated evidence.

    This test FAILS today and turns GREEN only when a real, independently-measured
    evidence record for the corner pair exists.
    """
    from tools import dataset_pipeline_packet as helper

    record = helper.draft(
        CORNER["dataset_type"], CORNER["picker_key"], CORNER["pipeline"], None
    )
    evidence_block = record["contract"]["evidence"]

    # Honest current state (documents the gap; these stay GREEN):
    assert record["handoff"] is None
    assert record["contract"]["publication_state"] == "planned"
    assert evidence_block["queue_gui"] == "pending"
    assert evidence_block["native_training"] == "pending"
    assert evidence_block["evaluation"] == "pending"
    assert not evidence_block["source_tests"]

    # The pin: a real corner evaluation would yield a record the validator
    # ACCEPTS. Today there is none, so validation is REJECTED (fail-closed).
    try:
        evidence = validate_accuracy_evidence(evidence_block)
    except EvidenceValidationError as exc:
        raise AssertionError(
            "GAP dle: the corner pair has no real training/evaluation evidence "
            "(all pending, publication planned). validate_accuracy_evidence "
            f"rejected the contract evidence block with {len(exc.errors)} errors: "
            + "; ".join(exc.errors)
            + ". Missing inputs: a real GPU training run (bead 9g2.1) + an "
            "independent evaluation on a held-out physical-card split, linked to "
            "the checkpoint, exact settings, and command. This gate is "
            "gap-analysis only — no production edit, and it MUST NOT be closed on "
            "fabricated evidence."
        ) from exc
    assert isinstance(evidence, AccuracyEvidence)
