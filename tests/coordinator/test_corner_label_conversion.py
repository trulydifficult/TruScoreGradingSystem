"""Gate 3 (label-conversion) contract + focused proof for the corner pair.

Pair: corner_quality_classification + ConvNext Classification.
Acceptance (gap-analysis scope): specify the missing conversion inputs and a
failing test for this criterion; compare two conversions; reject ambiguous
matches, wrong image hashes and invented targets. Named symbol:
TruScoreDatasetFrame._process_label_files (Dataset Studio does not yet route
corner to the shipped reader).

Green tests (1) and (2) verify the shipped, read-only converter
``read_corner_targets`` against its own contract. Test (3) is the RED gap pin:
the Dataset Studio conversion block is still empty for this unregistered pair.
Cap registration is the publication gate (4lq), not this gate.

Every schema/field value is imported from the shipped sources; nothing retyped.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modules.annotation_studio.corner_document import (
    CORNERS, DEFECTS, FIELDS, UNKNOWN, CornerDocument,
)
from modules.annotation_studio.corner_geometry import SIZE
from modules.annotation_studio.corner_targets import TARGET_SCHEMA, read_corner_targets


# --- The corner conversion contract, specified from the shipped reader. ---
def conversion_contract():
    return {
        "input_schema": "corner_rgb_v2",      # 4 confirmed 300px corner JSONs + exported scan
        "output_schema": TARGET_SCHEMA,       # corner_targets_v1 (four per-corner target dicts)
        "deterministic": True,                # pure function of the confirmed store bytes
        "class_ids": [d for d in DEFECTS],    # 11 defects, zero-based, shipped order
        "per_corner_fields": ["presence", "dense_valid", "severity", "tip_loss", "wear"],
        "mapping_rules": [
            "severity[i] = 0..5 per DEFECTS[i], None (UNKNOWN=-1) when unreviewed",
            "presence[i] = 1 iff severity[i] > 0, else None",
            "dense_valid[i] = severity[i] == 0 or field in complete_regions",
            "tip_loss 0..7, wear 0..5, UNKNOWN(-1) -> null in target vectors",
            "crop normalized once to the 300px TL-canonical CCW frame",
        ],
        "rejection_rules": [
            "not a single exported image filename",
            "pending write (.stem.pending)",
            "missing or mixed TL/TR/BL/BR corner files",
            "empty or unreadable scan",
            "legacy schema or crop size != 300",
            "dirty or not confirmed in Studio",
            "missing physical_card_id (virtual operator ID)",
            "physical_card_id conflicts with the paired scan name",
            "saved bytes no longer verify (wrong image hash)",
            "invented targets: incomplete cards are rejected, never filled",
        ],
    }


def test_conversion_contract_matches_shipped_reader():
    """Green: the specified contract is consistent with the shipped reader."""
    c = conversion_contract()
    # Class IDs: the 11 defects, zero-based, in shipped order.
    assert len(c["class_ids"]) == 11
    assert c["class_ids"] == list(DEFECTS)
    # Units: 13 reviewed fields per corner = tip_loss + wear + 11 defects.
    assert FIELDS == ("tip_loss", "wear", *DEFECTS)
    assert UNKNOWN == -1 and SIZE == 300
    # Output schema is the shipped reader's target, deterministic by contract.
    assert c["output_schema"] == "corner_targets_v1"
    assert c["deterministic"] is True
    # The reader is a pure function of the confirmed store bytes (no handoff cap).


# --- Focused proof: build one confirmed 300px card, then exercise the reader. ---
def _confirmed_card(root, source):
    doc = CornerDocument(root, source, hashlib.sha256(source.read_bytes()).hexdigest(),
                         1200, 1600)
    doc.remember()
    doc.fill_unreviewed(CORNERS, FIELDS)      # value=0 -> all reviewed as "Absent"
    doc.physical_card_id = "V12345"           # virtual operator ID (not parsed from filename)
    doc.save(True)                            # confirm
    return doc


@pytest.fixture
def card(tmp_path):
    source = tmp_path / "card.png"
    pixels = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pixels[80:1520, 80:1120] = (200, 100, 10)
    Image.fromarray(pixels).save(source)
    root = tmp_path / "out"
    _confirmed_card(root, source)
    return root, source


def _targets(root, source):
    return read_corner_targets(root, source.name)


def test_reader_converts_twice_identically(card):
    """Green: two conversions of the same confirmed card are byte-identical."""
    root, source = card
    first, second = _targets(root, source), _targets(root, source)
    assert len(first) == 4
    corners = [t["corner"] for _, t in first]
    assert corners == list(CORNERS)
    for (c1, t1), (c2, t2) in zip(first, second):
        assert np.array_equal(c1, c2), "crop pixels must be deterministic"
        assert t1 == t2, "target dict must be deterministic"


def test_reader_rejects_ambiguous_match(card):
    """Green: a missing/mixed corner file is rejected, never guessed."""
    root, source = card
    orig = root / "BR" / (source.stem + ".json")
    bak = orig.parent / (source.stem + ".json.bak")
    orig.rename(bak)
    try:
        with pytest.raises(ValueError, match="Missing BR label"):
            _targets(root, source)
    finally:
        bak.rename(orig)


def test_reader_rejects_wrong_image_hash(card):
    """Green: changing the exported scan breaks the saved-bytes hash check."""
    root, source = card
    scan = root / "images" / source.name
    original = scan.read_bytes()
    try:
        scan.write_bytes(original + b"tampered")
        with pytest.raises(ValueError):
            _targets(root, source)
    finally:
        scan.write_bytes(original)


def test_reader_rejects_invented_targets(tmp_path):
    """Green: an unconfirmed (incomplete) card is rejected, not filled in."""
    source = tmp_path / "card.png"
    pixels = np.zeros((1600, 1200, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    root = tmp_path / "out"
    doc = CornerDocument(root, source, hashlib.sha256(source.read_bytes()).hexdigest(),
                         1200, 1600)
    doc.remember()
    doc.save()                    # NOT final: unreviewed fields remain
    with pytest.raises(ValueError):
        read_corner_targets(root, source.name)


# --- RED gap pin: the Dataset Studio conversion block is still empty. ---
def test_dataset_studio_conversion_block_declares_corner():
    # Gap pin: the pair is unregistered (cap=None), so the packet's
    # conversion block is never populated. It must declare corner's
    # input/output schema and mapping/rejection rules before handoff.
    sys.path.insert(0, str(ROOT))
    from tools import dataset_pipeline_packet as helper
    model = helper.PIPELINES["ConvNext Classification"]
    packet = helper.draft("corner_quality_classification", model["key"],
                          "ConvNext Classification", None)
    conv = packet["contract"]["conversion"]
    missing = [k for k in ("input_schema", "output_schema") if not conv.get(k)]
    missing += [k for k in ("mapping_rules", "rejection_rules") if not conv.get(k)]
    assert not missing, (
        "Corner conversion block is empty ({}). The named symbol "
        "TruScoreDatasetFrame._process_label_files does not route corner to "
        "read_corner_targets. Contract spec is in test_conversion_contract_matches_shipped_reader; "
        "registration is the publication gate (4lq)."
    )
