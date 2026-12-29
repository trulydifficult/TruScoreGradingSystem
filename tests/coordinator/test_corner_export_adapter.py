"""Green: the corner export adapter and export-eligibility registry.

These tests exercise the concrete, tested export adapter for the corner pair
(corner_quality_classification + ConvNext Classification) DIRECTLY, independent
of any trainer registration. They use SYNTHETIC corner ``target`` dicts shaped
like ``modules.annotation_studio.corner_targets.read_corner_targets`` output
(schema ``corner_targets_v1``); they do not read real annotation data.

The governing principle under test: export eligibility (a concrete export
adapter exists) is SEPARATE from handoff eligibility (``phoenix_contract.
_CAPABILITIES``, a tested trainer exists) and from publication (4lq evidence).
The corner pair is export-eligible, NOT handoff-eligible, and NOT published.
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from shared.dataset_tools import export_capabilities as ec
from shared.dataset_tools import corner_export_adapter as cx
from shared.dataset_tools import phoenix_contract as pc


CORNER = {
    "dataset_type": "corner_quality_classification",
    "pipeline": "ConvNext Classification",
    "picker_key": "convnext_classification",
}
CORNERS = cx.CORNERS  # ("TL", "TR", "BL", "BR")
DEFECTS = cx.DEFECT_ORDER  # the eleven defect names, in shipped order


def _target(card, corner, *, severity=None, tip_loss=2, wear=1):
    """A synthetic corner target shaped like read_corner_targets output."""
    sev = [0] * len(DEFECTS)
    if severity is not None:
        for i, value in severity.items():
            sev[i] = value
    presence = [None if value is None else int(value > 0) for value in sev]
    return {
        "schema": "corner_targets_v1",
        "physical_card_id": card,
        "corner": corner,
        "face": "front",
        "revision": "rev-1",
        "defect_order": list(DEFECTS),
        "severity": sev,
        "presence": presence,
        "dense_valid": [True] * len(DEFECTS),
        "tip_loss": tip_loss,
        "wear": wear,
        "label_sha256": {c: (c.lower() * 40) for c in CORNERS},
        "coordinate_frame": "tip_tl_pixels",
        "crop_xywh": [0, 0, 300, 300],
        "crop_origin": "image_bounds",
        "tip_xy_scan": [10, 10],
        "normalize_ccw": 0,
        "findings": [],
        "condition_findings": [],
        "pristine": False,
    }


def _card_targets(card):
    return [_target(card, corner) for corner in CORNERS]


# --- build_corner_export_record ---
def test_record_preserves_severity_none_and_scalars():
    severity = {0: 3, 4: 5, 7: 1}
    severity[10] = None  # one unknown defect, preserved (NOT coerced to 0)
    rec = cx.build_corner_export_record(_target("000123", "TL", severity=severity,
                                                tip_loss=7, wear=5))
    assert rec["physical_card_id"] == "000123"
    assert rec["corner"] == "TL"
    assert rec["tip_loss"] == 7
    assert rec["wear"] == 5
    assert len(rec["severity"]) == 11
    assert rec["severity"][0] == 3 and rec["severity"][4] == 5 and rec["severity"][7] == 1
    assert rec["severity"][10] is None, "None (unknown) must be preserved, not 0"
    assert rec["defect_order"] == list(DEFECTS)
    assert rec["coordinate_frame"] == "tip_tl_pixels"
    assert rec["crop_xywh"] == [0, 0, 300, 300]
    # JSON-serializable end to end.
    json.dumps(rec)


def test_record_rejects_malformed_targets():
    # Missing physical_card_id.
    bad = _target("000123", "TL")
    del bad["physical_card_id"]
    with pytest.raises(cx.CornerExportError):
        cx.build_corner_export_record(bad)
    # Wrong severity length.
    bad = _target("000123", "TL")
    bad["severity"] = bad["severity"][:5]
    with pytest.raises(cx.CornerExportError):
        cx.build_corner_export_record(bad)
    # Non-int / out-of-range severity value.
    bad = _target("000123", "TL")
    bad["severity"][2] = 9
    with pytest.raises(cx.CornerExportError):
        cx.build_corner_export_record(bad)
    # Non-int severity value (float).
    bad = _target("000123", "TL")
    bad["severity"][3] = 2.5
    with pytest.raises(cx.CornerExportError):
        cx.build_corner_export_record(bad)


# --- split_corner_by_physical_card ---
def test_split_keeps_cards_together_and_is_disjoint():
    targets = _card_targets("111111") + _card_targets("222222")
    split = cx.split_corner_by_physical_card(targets, seed=42)

    train = split["splits"]["train"]
    validation = split["splits"]["validation"]
    # Disjoint physical-card IDs across the two splits.
    assert not (set(train["physical_card_ids"]) & set(validation["physical_card_ids"]))
    # Both cards present exactly once across the two splits.
    assert sorted(train["physical_card_ids"] + validation["physical_card_ids"]) == ["111111", "222222"]
    # Every card's four corners stay in the same split (never split across train/val).
    assignments = split["record_assignments"]
    for card, group in (("111111", range(0, 4)), ("222222", range(4, 8))):
        splits_for_card = {assignments[str(i)] for i in group}
        assert len(splits_for_card) == 1, f"card {card} corners split across train/val"
    # Record indices are disjoint and cover all records.
    all_idx = train["record_indices"] + validation["record_indices"]
    assert sorted(all_idx) == list(range(len(targets)))


def test_split_is_deterministic_and_seed_sensitive():
    targets = _card_targets("111111") + _card_targets("222222") + _card_targets("333333")
    a = cx.split_corner_by_physical_card(targets, seed=42)
    b = cx.split_corner_by_physical_card(targets, seed=42)
    # Deterministic across calls with the same input (seed -> stable card ordering).
    assert a == b
    # Card membership is disjoint, complete, and split by the 2-way rule (2 train / 1 val).
    all_cards = set(a["splits"]["train"]["physical_card_ids"]) | set(
        a["splits"]["validation"]["physical_card_ids"])
    assert all_cards == {"111111", "222222", "333333"}
    assert a["splits"]["validation"]["physical_card_count"] == 1
    # A different seed is a valid split too (membership is seed-derived, still disjoint).
    c = cx.split_corner_by_physical_card(targets, seed=7)
    assert set(c["splits"]["train"]["physical_card_ids"]) | set(
        c["splits"]["validation"]["physical_card_ids"]) == all_cards


def test_split_requires_two_or_more_cards():
    with pytest.raises(cx.CornerExportError):
        cx.split_corner_by_physical_card(_card_targets("111111"), seed=42)


# --- build_corner_dataset ---
def test_dataset_shape_and_format():
    targets = _card_targets("111111") + _card_targets("222222")
    ds = cx.build_corner_dataset(targets, seed=42)
    assert ds["export_format"] == "corner_targets_v1"
    assert ds["required_files"] == list(cx.REQUIRED_FILES)
    assert ds["metadata_fields"] == list(cx.METADATA_FIELDS)
    assert len(ds["records"]) == 8
    assert ds["split"]["physical_card_count"] == 2
    assert ds["manifest"]["record_count"] == 8
    assert ds["manifest"]["records_sha256"]
    json.dumps(ds)  # whole dataset is JSON-serializable (no numpy arrays)


# --- export_capabilities registry ---
def test_resolve_export_returns_corner_capability():
    cap = ec.resolve_export({"dataset_type": CORNER["dataset_type"],
                             "pipeline": CORNER["pipeline"]})
    assert isinstance(cap, ec.ExportCapability)
    assert cap.export_format == "corner_targets_v1"
    assert cap.required_files == ("records.json", "split_manifest.json", "dataset_config.json")
    assert cap.metadata_fields
    assert cap.source_reader.endswith("read_corner_targets")
    assert cap.adapter.endswith("publish_corner_export")


def test_supported_exports_includes_corner_pair():
    pairs = {(c.dataset_type, c.pipeline) for c in ec.supported_exports()}
    assert (CORNER["dataset_type"], CORNER["pipeline"]) in pairs


def test_resolve_export_rejects_unknown_pair():
    with pytest.raises(ec.UnsupportedExport):
        ec.resolve_export({"dataset_type": "corner_quality_classification",
                           "pipeline": "Not A Real Pipeline"})


# --- publish_corner_export (atomicity) ---
def test_failed_publish_leaves_no_partial(tmp_path, monkeypatch):
    import modules.annotation_studio.corner_targets as ct

    good = _card_targets("111111")

    def fake_reader(root, image_file):
        if image_file == "000002_a.jpg":
            raise ValueError("Simulated reader failure (unconfirmed card)")
        return good

    monkeypatch.setattr(ct, "read_corner_targets", fake_reader)
    dest = tmp_path / "dest" / "corner_ds"
    with pytest.raises(cx.CornerExportError):
        cx.publish_corner_export(tmp_path / "root",
                                 ["000001_a.jpg", "000002_a.jpg"], dest)
    # No visible partial: destination absent, and no staging leftovers.
    assert not dest.exists()
    assert not list((tmp_path / "dest").glob(".corner_ds.staging-*"))


def test_successful_publish_is_atomic_and_complete(tmp_path, monkeypatch):
    import modules.annotation_studio.corner_targets as ct

    targets = _card_targets("111111") + _card_targets("222222")
    by_card = {"000001_a.jpg": targets[:4], "000002_a.jpg": targets[4:]}

    def fake_reader(root, image_file):
        return [(None, t) for t in by_card[image_file]]

    monkeypatch.setattr(ct, "read_corner_targets", fake_reader)
    dest = tmp_path / "dest" / "corner_ds"
    result = cx.publish_corner_export(tmp_path / "root",
                                      ["000001_a.jpg", "000002_a.jpg"], dest)
    assert result["record_count"] == 8
    assert dest.is_dir()
    for name in ("records.json", "split_manifest.json", "dataset_config.json"):
        assert (dest / name).is_file()
    records = json.loads((dest / "records.json").read_text(encoding="utf-8"))
    assert records["record_count"] == 8
    assert {r["physical_card_id"] for r in records["records"]} == {"111111", "222222"}
    # No staging leftovers after a successful publish.
    assert not list((tmp_path / "dest").glob(".corner_ds.staging-*"))


# --- separation of eligibility: export yes, handoff no ---
def test_corner_pair_is_export_eligible_but_not_a_handoff():
    # Export eligibility: resolvable via the separate export registry.
    assert isinstance(ec.resolve_export(dict(
        dataset_type=CORNER["dataset_type"], pipeline=CORNER["pipeline"])), ec.ExportCapability)
    # Handoff eligibility: still absent from _CAPABILITIES (no tested trainer, 9g2.4).
    handoff_pairs = {(c.dataset_type, c.pipeline) for c in pc.supported_handoffs()}
    assert (CORNER["dataset_type"], CORNER["pipeline"]) not in handoff_pairs
    with pytest.raises(pc.UnsupportedDatasetHandoff):
        pc.resolve_handoff(dict(CORNER))
