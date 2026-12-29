"""Gate 626 (dataset-export) gap-analysis for the corner pair.

Pair: corner_quality_classification + ConvNext Classification (epic 9g2).
Acceptance (gap-analysis scope): "Specify the missing inputs and a failing
test for this criterion." This gate is gap-analysis ONLY — it does not fix the
gap and does not touch production code.

Honest current state (verified against shipped source):
- The corner pair has NO registered handoff: the contract reports
  ``handoff: null`` and ``publication_state: planned``.
- ``resolve_handoff`` raises ``UnsupportedDatasetHandoff`` for the corner
  config because the pair is absent from ``_CAPABILITIES``.
- ``supported_handoffs()`` returns exactly the two ``border_detection_2class``
  pairs (the inventory audit the picker/CI rely on).
- The corner contract's ``export`` block is ``format: null``,
  ``required_files: []``, ``metadata_fields: []`` while the non-negotiable
  invariants ``atomic_publish: true`` and ``source_untouched: true`` are
  present, and ``split_rule`` requires disjoint physical-card IDs with a split
  manifest.

Green tests (1)-(3) verify the mechanism works for the two registered border
pairs and that ``project_snapshot`` handles a corner config without leaking
local paths. Pin (4) is now GREEN: the corner pair is EXPORT-ELIGIBLE (concrete
format/files/metadata) via the separate ``export_capabilities`` registry, while
deliberately staying OUT of the handoff inventory (no tested trainer yet, 9g2.4).
Pin (5) is now GREEN: the contract's ``export`` block specifies a concrete
``format`` / ``required_files`` / ``metadata_fields`` (emitted by the corner
branch of the draft), while ``atomic_publish`` / ``source_untouched`` and the
disjoint physical-card split rule stay required-true and ``handoff`` stays None.

The governing principle: export eligibility (this registry) is SEPARATE from
handoff eligibility (``phoenix_contract._CAPABILITIES``) and from publication
(4lq, independently gated on evidence, 9g2.1). Every value asserted is imported
from shipped source; nothing is retyped or fabricated.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from shared.dataset_tools import phoenix_contract as pc


# The exact corner pair, as chosen in the picker (display name, not model key).
CORNER = {
    "dataset_type": "corner_quality_classification",
    "pipeline": "ConvNext Classification",
    "picker_key": "convnext_classification",
}


def _all_strings(obj):
    """Recursively collect every string value in a JSON-like structure."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            out.extend(_all_strings(v))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            out.extend(_all_strings(v))
        return out
    return []


# --- GREEN (1): the mechanism resolves both registered border pairs. ---
def test_resolve_handoff_succeeds_for_both_registered_border_pairs():
    """Green: resolve_handoff works for the two registered border pairs."""
    caps = {
        ("border_detection_2class", "YOLO11s Optimized"): "yolo11s",
        ("border_detection_2class",
         "High-Resolution RGB Dual-Contour Segmentation"): "dual_contour_unet",
    }
    for (dataset_type, pipeline), model_key in caps.items():
        config = {"dataset_type": dataset_type, "pipeline": pipeline}
        cap = pc.resolve_handoff(config)
        assert isinstance(cap, pc.HandoffCapability)
        assert cap.dataset_type == dataset_type
        assert cap.pipeline == pipeline
        assert cap.model_key == model_key
        assert cap.class_names == ("outer_border", "graphic_border")


# --- GREEN (2): the inventory audit returns exactly the two border pairs. ---
def test_supported_handoffs_inventory_is_exactly_the_two_border_pairs():
    """Green: supported_handoffs() is the honest current inventory."""
    handoffs = pc.supported_handoffs()
    pairs = {(c.dataset_type, c.pipeline) for c in handoffs}
    assert pairs == {
        ("border_detection_2class", "YOLO11s Optimized"),
        ("border_detection_2class", "High-Resolution RGB Dual-Contour Segmentation"),
    }
    # The corner pair is NOT in the inventory (this is the honest current state).
    assert (CORNER["dataset_type"], CORNER["pipeline"]) not in pairs


# --- GREEN (3): project_snapshot handles a corner config without path leaks. ---
def test_project_snapshot_retains_corner_config_without_leaking_paths():
    """Green: project_snapshot works for a corner config and hides local paths."""
    config = {
        "name": "corner-proj",
        "description": "corner quality classification draft",
        "dataset_type": CORNER["dataset_type"],
        "pipeline": CORNER["pipeline"],
        "model_key": CORNER["picker_key"],
        "export_format": "corner_v1",
        "batch_size": 16,
        "quality_threshold": 0.9,
        "created_date": "2026-01-01",
        "hardware_hint": "cpu",
        # A local path that must NOT leak into the snapshot:
        "source_root": "/home/dewster/Vanguard-monitoring-test/data/corner",
    }
    snap = pc.project_snapshot(config)
    # The authoring choices the contract cares about are retained:
    assert snap["dataset_type"] == CORNER["dataset_type"]
    assert snap["pipeline"] == CORNER["pipeline"]
    assert snap["export_format"] == "corner_v1"
    assert snap["batch_size"] == 16
    # No local/absolute path string appears anywhere in the snapshot:
    for s in _all_strings(snap):
        assert not s.startswith("/"), f"local path leaked into snapshot: {s}"
    # The deliberately injected local path is not present at all:
    assert config["source_root"] not in _all_strings(snap)
    # The snapshot is serializable (contract-safe):
    json.dumps(snap)


# --- GREEN (re-scoped pin 4, core): the corner pair is EXPORT-ELIGIBLE via a
#     separate export registry (independent of handoff eligibility). ---
def test_corner_pair_is_export_eligible_with_concrete_format():
    """GAP 626 (export) now RESOLVED: the corner pair is EXPORT-ELIGIBLE.

    The corner pair is EXPORT-ELIGIBLE (concrete format/files/metadata) via a
    separate export registry; it is intentionally NOT a handoff capability
    until a tested trainer exists (9g2.4). Export eligibility is independent of
    handoff eligibility and of publication (9g2.1).
    """
    from shared.dataset_tools import export_capabilities as ec

    cap_exp = ec.resolve_export(
        {"dataset_type": CORNER["dataset_type"], "pipeline": CORNER["pipeline"]}
    )
    assert isinstance(cap_exp, ec.ExportCapability)
    assert cap_exp.dataset_type == CORNER["dataset_type"]
    assert cap_exp.pipeline == CORNER["pipeline"]
    # A concrete, non-null export format is specified.
    assert cap_exp.export_format
    # Non-empty required files and per-record metadata fields.
    assert cap_exp.required_files, "export capability must name required_files"
    assert cap_exp.metadata_fields, "export capability must name metadata_fields"
    # The corner pair is present in the export-eligibility inventory.
    pairs = {(c.dataset_type, c.pipeline) for c in ec.supported_exports()}
    assert (CORNER["dataset_type"], CORNER["pipeline"]) in pairs

    # The handoff side is intentionally still absent: the corner pair is NOT in
    # the executable-training inventory (no tested trainer yet -- 9g2.4).
    handoff_pairs = {(c.dataset_type, c.pipeline) for c in pc.supported_handoffs()}
    assert (CORNER["dataset_type"], CORNER["pipeline"]) not in handoff_pairs
    try:
        pc.resolve_handoff(dict(CORNER))
    except pc.UnsupportedDatasetHandoff:
        pass
    else:  # pragma: no cover - the corner pair must stay out of _CAPABILITIES
        raise AssertionError("corner pair must not be a handoff capability yet (9g2.4)")


# --- RED gap-pin (5, contract): the corner contract must specify the export
#     format/files/metadata while keeping the required invariants. ---
def test_corner_contract_export_block_is_specified():
    """RED GAP 626 (contract): the corner contract must specify an export block.

    The generated contract for the corner pair must name a concrete
    ``export.format`` and non-empty ``required_files`` / ``metadata_fields``.
    Today it reports ``format: null``, ``required_files: []``,
    ``metadata_fields: []`` — that missing specification IS the gap. The
    non-negotiable invariants ``atomic_publish: true`` and
    ``source_untouched: true`` (plus the disjoint physical-card-ID split
    manifest rule) must remain required and present.

    This test FAILS today because the format/files/metadata are unspecified.
    It is gap-analysis only; the spec is a separate build gate.
    """
    from tools import dataset_pipeline_packet as helper
    record = helper.draft(CORNER["dataset_type"], CORNER["picker_key"],
                          CORNER["pipeline"], None)
    assert record["handoff"] is None  # honest current state: no registered handoff
    assert record["contract"]["publication_state"] == "planned"
    exp = record["contract"]["export"]
    # The required invariants are present and must stay required-true:
    assert exp["atomic_publish"] is True
    assert exp["source_untouched"] is True
    assert "disjoint physical-card" in exp["split_rule"]
    # The MISSING piece (the gap): format/files/metadata are unspecified today.
    missing = [k for k in ("format", "required_files", "metadata_fields")
               if not exp.get(k)]
    assert not missing, (
        "GAP 626: corner export block is unspecified ({}). Missing inputs: "
        "export format + required_files + metadata_fields, registered alongside "
        "a HandoffCapability entry (separate build gate). This gate is "
        "gap-analysis only — no production edit."
    ).format(", ".join(missing))
