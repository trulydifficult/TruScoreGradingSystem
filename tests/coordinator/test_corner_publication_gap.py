"""Gate 4lq (capability-publication) gap-analysis for the corner pair.

Pair: corner_quality_classification + ConvNext Classification (epic 9g2).
Acceptance (gap-analysis scope): "Reconcile source, test, native UI, runtime
+ independent evidence before any promotion; publication_state: planned."
This gate is gap-analysis ONLY — it pins the gap, does NOT fix it, and does
NOT touch production code.

The promotion rule is reconcile-before-publish across all five evidence
classes: source, test, native UI, runtime, and independent evaluation.
Nothing here may be closed on fabricated or absent evidence.

Honest current state (verified against shipped source):
- The corner pair is NOT in the publication inventory: ``supported_handoffs()``
  returns exactly the two ``border_detection_2class`` pairs and no corner pair.
- ``resolve_handoff`` for the corner config raises
  ``UnsupportedDatasetHandoff`` because the pair is absent from
  ``_CAPABILITIES`` (there is no registered capability to reconcile).
- The generated corner contract reports ``draft_only: true``,
  ``handoff: null`` and ``publication_state: planned`` (NOT published).

So the gap is that there is nothing yet to reconcile or promote: the corner
pair is ``publication_state: planned``. The real evidence is the
operator-authorized 9g2.1 bead (a real run + independent evaluation), which
does not exist yet.

Green tests (1)-(2) pin the honest, bounded inventory and confirm the
publication mechanism (an explicit registered capability) works for the two
border pairs that ARE verified + registered. Red gap-pin (3, core) FAILS
today: it asserts the positive-direction expectation that a fully reconciled
corner pair would appear in ``supported_handoffs()`` and be resolvable. It
does not, so the pin stays red until the missing evidence exists.

The fix (register the pair in ``_CAPABILITIES`` alongside a tested concrete
trainer/format adapter, plus the five evidence classes) is a SEPARATE build
gate. Every value asserted is imported from shipped source; nothing is retyped
or fabricated.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from shared.dataset_tools import phoenix_contract as pc
from shared.dataset_tools.phoenix_contract import supported_handoffs, resolve_handoff


# The exact corner pair, as chosen in the picker (display name, not model key).
CORNER = {
    "dataset_type": "corner_quality_classification",
    "pipeline": "ConvNext Classification",
    "picker_key": "convnext_classification",
}

# The two verified + registered border pairs that make up the honest inventory.
BORDER_PAIRS = {
    ("border_detection_2class", "YOLO11s Optimized"): "yolo11s",
    ("border_detection_2class",
     "High-Resolution RGB Dual-Contour Segmentation"): "dual_contour_unet",
}


# --- GREEN (1): the publication inventory is honest AND bounded. ---
def test_publication_inventory_is_exactly_the_two_registered_border_pairs():
    """Green: supported_handoffs() is exactly the two registered border pairs.

    The inventory the picker/CI audit rely on must name only the verified +
    registered pairs. Asserting the exact set is what catches a regression
    that silently adds an UNVERIFIED corner pair to the publication surface.
    """
    handoffs = supported_handoffs()
    pairs = {(c.dataset_type, c.pipeline) for c in handoffs}
    assert pairs == set(BORDER_PAIRS)
    assert len(handoffs) == len(pairs) == 2
    # Bounded + honest: NONE of the registered pairs is a corner pair.
    assert not any(c.dataset_type == CORNER["dataset_type"] for c in handoffs)
    assert (CORNER["dataset_type"], CORNER["pipeline"]) not in pairs


# --- GREEN (2): the publication mechanism works for the registered pairs. ---
def test_resolve_handoff_succeeds_for_both_registered_border_pairs():
    """Green: resolve_handoff succeeds for the two registered border pairs.

    Requiring an explicit registered capability (rather than auto-substituting
    a model) is what enforces the reconcile-before-promote rule: a pair is
    publishable only if it carries a tested, registered capability.
    """
    for (dataset_type, pipeline), model_key in BORDER_PAIRS.items():
        config = {"dataset_type": dataset_type, "pipeline": pipeline}
        cap = resolve_handoff(config)
        assert isinstance(cap, pc.HandoffCapability)
        assert cap.dataset_type == dataset_type
        assert cap.pipeline == pipeline
        assert cap.model_key == model_key
        assert cap.class_names == ("outer_border", "graphic_border")
        # The registered pair is present in the inventory (mechanism + registry
        # agree), confirming publication is gated on an explicit registration.
        assert (cap.dataset_type, cap.pipeline) in {(c.dataset_type, c.pipeline)
                                                    for c in supported_handoffs()}


# --- RED gap-pin (3, core): the corner pair is NOT publishable. ---
def test_corner_pair_is_publishable_only_after_full_reconciliation():
    """RED GAP 4lq (core): the corner pair is not publishable.

    GAP 4lq: the corner pair is not publishable — not in supported_handoffs,
    resolve_handoff raises, publication_state is 'planned'. Publishing requires
    reconciling source + test + native UI + runtime + independent evidence first.
    Missing inputs: the 9g2.2 export build, the trainer fix (64r), the real run
    + independent evaluation (9g2.1), and explicit operator authorization to
    publish. This gate is gap-analysis only — no promotion, no production edit.

    Positive-direction expectation: a corner pair that has been FULLY reconciled
    (source + test + native UI + runtime + independent evidence) would appear in
    ``supported_handoffs()`` and be resolvable via ``resolve_handoff``. Today
    neither holds: it is absent from the inventory, ``resolve_handoff`` raises
    ``UnsupportedDatasetHandoff``, and the generated contract reports
    ``publication_state: planned`` (NOT published). Written in the positive
    direction so this test FAILS today and turns GREEN only when the corner pair
    is genuinely registered with the reconciling evidence.
    """
    corner_pair = (CORNER["dataset_type"], CORNER["pipeline"])
    pairs = {(c.dataset_type, c.pipeline) for c in supported_handoffs()}
    assert corner_pair in pairs, (
        "GAP 4lq: the corner pair is not publishable — not in supported_handoffs, "
        "resolve_handoff raises, publication_state is 'planned'. Publishing "
        "requires reconciling source + test + native UI + runtime + independent "
        "evidence first. Missing inputs: the 9g2.2 export build, the trainer fix "
        "(64r), the real run + independent evaluation (9g2.1), and explicit "
        "operator authorization to publish. This gate is gap-analysis only — no "
        "promotion, no production edit."
    )
    # Only reachable once the pair is registered (not today). Kept so the test
    # turns GREEN end-to-end once registration + reconciling evidence exist.
    cap = resolve_handoff(dict(CORNER))
    assert isinstance(cap, pc.HandoffCapability)
    assert cap.dataset_type == CORNER["dataset_type"]
    assert cap.pipeline == CORNER["pipeline"]
    assert cap.model_key, "a registered corner pair must carry a model_key"
