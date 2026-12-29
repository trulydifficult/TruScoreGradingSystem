"""Gate 64r (training-execution) for the corner pair — RESOLVED by 9g2.4.

Pair: corner_quality_classification + ConvNext Classification (epic 9g2).

Original gap (now fixed by Beads 9g2.4):
- Part A: the ConvNext pair was blocked by the ``"convnext"`` unsupported
  marker before any corner branch could fire.
- Part B: even the reachable fallback was ``ViTTrainer(num_classes=4)`` —
  a per-image one-class label incompatible with the corner annotation
  format (11 defects × ordinal severity 0-5 + tip_loss + wear).

Resolution (9g2.4, 2026-12-27):
- ``TrainerKind.CORNER_ORDINAL`` added; early branch in
  ``resolve_trainer_kind`` routes ALL ``corner_quality_classification``
  dataset types to it BEFORE the unsupported-marker loop.
- ``CornerOrdinalTrainer`` implements a genuine masked cumulative-ordinal
  (CORAL-style) objective: 11 defects (55 cum) + tip_loss (7 cum) + wear
  (5 cum) = 67 cumulative outputs, ``None`` masked, never coerced to 0.
- ``create_trainer`` returns ``CornerOrdinalTrainer`` (NOT ViTTrainer).
- ``corner_ordinal`` capability registered in ``training_configuration.py``.

Green tests (1)-(2) verify the routing mechanism: the two registered border
pairs resolve to their dedicated trainers via early branches BEFORE the
marker loop, and the corner pair resolves to CORNER_ORDINAL (not VIT).
Pins (3) and (4) now PASS: the corner pair resolves to a real multi-defect
ordinal trainer, and ``create_trainer`` no longer returns the 4-class
per-image ViT fallback.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.phoenix_trainer.trainer_registry import (
    TrainerKind,
    _descriptor,
    create_trainer,
    resolve_trainer_kind,
)


# The exact corner pair, as chosen in the picker (display name + picker key;
# catalog.py:47,53,648-659).
CORNER_PAIR = {
    "dataset_type": "corner_quality_classification",
    "pipeline": "ConvNext Classification",
    "model_key": "convnext_classification",
}


# --- GREEN (1): the EARLY branches route the 2 registered border pairs to
#     their trainers BEFORE the marker loop (trainer_registry.py:136-141). ---
def test_registered_border_pairs_route_to_their_trainers_before_the_marker_loop():
    """Green: the early branches (trainer_registry.py:111-129) fire first.

    The YOLO11s pair's descriptor CONTAINS the "yolo" marker
    (trainer_registry.py:51), so it can only resolve to YOLO11S if the
    exact-option branch (trainer_registry.py:111-114) returns before the
    marker loop would raise. The dual-contour pair resolves via its own
    early branch (trainer_registry.py:118-129). Configs are the exact
    options verified in tests/phoenix/test_dual_contour_handoff.py.
    """
    yolo_config = {
        "dataset_type": "border_detection_2class",
        "pipeline": "YOLO11s Optimized",
        "model_architecture": "YOLO11s + C3k2 Blocks + Efficient Architecture",
    }
    # Mechanism proof: the descriptor carries the "yolo" marker, so only an
    # early return (line 114) can explain a successful resolution.
    assert "yolo" in _descriptor("YOLO11s Optimized", yolo_config)
    assert resolve_trainer_kind("YOLO11s Optimized", yolo_config) is TrainerKind.YOLO11S

    dual_config = {
        "dataset_type": "border_detection_2class",
        "pipeline": "High-Resolution RGB Dual-Contour Segmentation",
        "model_architecture": "3-channel RGB high-resolution dual-boundary U-Net-style baseline",
    }
    assert (
        resolve_trainer_kind("Dual-Contour U-Net", dual_config)
        is TrainerKind.DUAL_CONTOUR_UNET
    )


# --- GREEN (2): the corner pair resolves to CORNER_ORDINAL (not VIT) ---
def test_corner_pair_resolves_to_corner_ordinal():
    """RESOLVED (9g2.4): the corner pair now resolves to CORNER_ORDINAL via
    an early branch BEFORE the unsupported-marker loop. The objective is
    format-determined (corner_targets_v1 multi-defect ordinal), not
    backbone-determined — so the convnext marker does not shadow it.
    """
    config = {
        "dataset_type": "corner_quality_classification",
        "pipeline": "Corner Quality Classification",
    }
    assert (
        resolve_trainer_kind("Corner Quality Classifier", config)
        is TrainerKind.CORNER_ORDINAL
    )


# --- PIN (3, core, Part A): the ConvNext pair resolves to the ordinal
#     trainer (RESOLVED by 9g2.4). ---
def test_corner_pair_resolves_to_a_real_convnext_multidefect_ordinal_trainer():
    """RESOLVED GAP 64r (Part A): the ConvNext pair now resolves to
    CORNER_ORDINAL via an early branch in ``resolve_trainer_kind`` that
    fires BEFORE the unsupported-marker loop. The ``"convnext"`` marker no
    longer shadows the corner objective because the objective is
    format-determined (corner_targets_v1 multi-defect ordinal), not
    backbone-determined.

    Written in the positive direction: asserts the pair resolves to a
    TrainerKind (specifically CORNER_ORDINAL).
    """
    kind = resolve_trainer_kind("ConvNeXt", dict(CORNER_PAIR))
    assert kind is TrainerKind.CORNER_ORDINAL, (
        f"Expected CORNER_ORDINAL but got {kind!r}. The corner pair must "
        "resolve to the multi-defect ordinal trainer (9g2.4)."
    )


# --- PIN (4, Part B): create_trainer returns the ordinal trainer, NOT the
#     4-class per-image ViT fallback (RESOLVED by 9g2.4). ---
def test_corner_fallback_objective_is_multidefect_ordinal_not_per_image_4class(tmp_path):
    """RESOLVED GAP 64r (Part B): ``create_trainer`` now returns
    ``CornerOrdinalTrainer`` (a multi-defect ordinal objective matching the
    corner_targets_v1 format: 11 defects × ordinal severity 0-5 + tip_loss
    + wear), NOT the old ``ViTTrainer(num_classes=4)`` per-image fallback.

    The assertion verifies the trainer is NOT the 4-class ViT fallback.
    """
    config = {
        "dataset_path": str(tmp_path / "corner_dataset"),
        "output_dir": str(tmp_path / "output"),
        "learning_rate": 1e-4,
        "batch_size": 4,
        "epochs": 1,
        "optimizer": "adamw",
        "dataset_type": "corner_quality_classification",
        # Marker-free descriptor so the fallback path is reachable at all:
        "pipeline": "Corner Quality Classification",
    }
    trainer = create_trainer("Corner Quality Classifier", config)
    from modules.phoenix_trainer.trainers.vit_trainer import ViTTrainer
    from modules.phoenix_trainer.trainers.corner_ordinal_trainer import CornerOrdinalTrainer

    assert not (type(trainer) is ViTTrainer and trainer.num_classes == 4), (
        f"Expected CornerOrdinalTrainer but got {type(trainer).__name__} "
        "with num_classes=4 — the 4-class per-image ViT fallback must not "
        "be used for the corner pair (9g2.4)."
    )
    assert type(trainer) is CornerOrdinalTrainer, (
        f"Expected CornerOrdinalTrainer but got {type(trainer).__name__}"
    )
