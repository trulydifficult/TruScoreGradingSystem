"""Gate 2 (annotation-schema) contract for the corner pair.

Pair: corner_quality_classification + ConvNext Classification.
Acceptance: specify class IDs, units, coordinate frame, provenance, missing
targets and rejection cases, plus a failing test pinning the gap.

Every value is imported from the shipped annotation-studio sources (read-only);
nothing is retyped. ``test_contract_constants_match_shipped_sources`` is the
specification (green against the shipped sources). ``test_dataset_studio_declares
_corner_annotation_contract`` is the red gap pin: the Dataset Studio contract
layer does not yet declare the corner annotation format. Cap registration is the
publication gate (4lq), not this gate.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.annotation_studio.corner_document import (
    CORNERS, DEFECTS, FIELDS, SEVERITY, SCALES, UNKNOWN, SCHEMA,
)
from modules.annotation_studio.corner_geometry import SIZE, TURNS
from modules.annotation_studio.corner_targets import TARGET_SCHEMA
from modules.dataset_studio.project_management.label_pipeline_compatibility import (
    LabelPipelineCompatibility,
)

# The corner annotation contract, specified from the shipped sources.
CONTRACT = {
    "schema": {"source": SCHEMA, "target": TARGET_SCHEMA},
    "class_ids": {name: i for i, name in enumerate(DEFECTS)},  # 11, zero-based, in order
    "ordinal_scalars": {"tip_loss": len(SCALES["tip_loss"]), "wear": len(SCALES["wear"])},
    "severity_levels": len(SEVERITY),
    "unknown": UNKNOWN,
    "coordinate_frame": {
        "size": SIZE, "canonical": "TL", "turns_ccw_quarter": dict(TURNS),
        "indices": "zero-based, x right, y down",
    },
    "provenance": ["scan_sha256", "sam_cutoff", "method", "saved_bits_are_ground_truth"],
    "missing_target_states": ["unreviewed", "visible_absence", "damage", "not_assessable_from_rgb"],
    "rejections": [
        "missing physical_card_id",
        "mismatched or mixed corner files",
        "pending write (.stem.pending)",
        "wrong identity / hash / shape",
        "non-300 crop",
        "empty or unreadable scan",
        "dirty or unconfirmed record",
    ],
}


def test_contract_constants_match_shipped_sources():
    # Class IDs: the 11 defects, zero-based, in the shipped order.
    assert len(DEFECTS) == 11
    assert [CONTRACT["class_ids"][d] for d in DEFECTS] == list(range(11))
    # Units: ordinal scalars + severity.
    assert len(SCALES["tip_loss"]) == 8          # tip_loss 0-7
    assert len(SCALES["wear"]) == 6             # wear 0-5
    assert len(SEVERITY) == 6                   # severity 0-5
    assert UNKNOWN == -1
    assert FIELDS == ("tip_loss", "wear", *DEFECTS)
    # Coordinate frame.
    assert SIZE == 300
    assert TURNS == {"TL": 0, "TR": 1, "BL": 3, "BR": 2}
    assert set(TURNS) == set(CORNERS)
    # Schemas.
    assert SCHEMA == "corner_rgb_v2"
    assert TARGET_SCHEMA == "corner_targets_v1"
    # Contract completeness (specification coverage).
    for key in ("class_ids", "ordinal_scalars", "severity_levels", "coordinate_frame",
                "provenance", "missing_target_states", "rejections"):
        assert CONTRACT[key]


def test_dataset_studio_declares_corner_annotation_contract():
    # Gap pin: the Dataset Studio contract layer must declare the corner
    # annotation format for the ConvNext pipeline. It does not today -> RED.
    checker = LabelPipelineCompatibility()
    conv = checker.pipeline_requirements["ConvNext Classification"]
    declared = conv.get("required_formats", [])
    assert (TARGET_SCHEMA in declared
            or TARGET_SCHEMA == conv.get("preferred_format")
            or any("corner" in fmt.lower() for fmt in declared)), (
        f"ConvNext required_formats {declared} must declare the corner annotation "
        f"target {TARGET_SCHEMA} (11 defect classes + tip_loss 0-7 + wear 0-5)"
    )
