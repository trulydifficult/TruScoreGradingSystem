"""Focused tests for dit.1 — dual-contour handoff/configuration contract.

Verifies that the (border_detection_2class, High-Resolution RGB Dual-Contour
Segmentation) pair resolves to the dedicated Dual-Contour U-Net trainer via
both the phoenix_contract and trainer_registry paths, while preserving all
existing verified behavior (YOLO11s, dual_contour_segmentation, DETECTRON2).
"""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.phoenix_contract import (
    UnsupportedDatasetHandoff,
    resolve_handoff,
    supported_handoffs,
)
from modules.phoenix_trainer.trainer_registry import (
    TrainerKind,
    UnsupportedTrainingConfiguration,
    resolve_trainer_kind,
)


DUAL_CONTOUR_PIPELINE = "High-Resolution RGB Dual-Contour Segmentation"


def _dual_contour_config(**overrides):
    config = {
        "dataset_type": "border_detection_2class",
        "pipeline": DUAL_CONTOUR_PIPELINE,
        "model_architecture": "3-channel RGB high-resolution dual-boundary U-Net-style baseline",
    }
    config.update(overrides)
    return config


# ---------------------------------------------------------------------------
# resolve_handoff tests
# ---------------------------------------------------------------------------


def test_resolve_handoff_dual_contour_pair():
    """The dual-contour pair resolves to the dedicated segmentation capability."""
    cap = resolve_handoff(_dual_contour_config())
    assert cap.dataset_type == "border_detection_2class"
    assert cap.pipeline == DUAL_CONTOUR_PIPELINE
    assert cap.trainer == "dual_contour_unet"
    assert cap.model_key == "dual_contour_unet"
    assert cap.annotation_geometry == "dual_contour"
    assert cap.annotation_type == "dual_contour_v1"
    assert cap.class_names == ("outer_border", "graphic_border")


def test_resolve_handoff_yolo11s_pair_unchanged():
    """The existing YOLO11s pair still resolves correctly."""
    config = {
        "dataset_type": "border_detection_2class",
        "pipeline": "YOLO11s Optimized",
        "model_architecture": "YOLO11s + C3k2 Blocks + Efficient Architecture",
    }
    cap = resolve_handoff(config)
    assert cap.trainer == "yolo11s"
    assert cap.model_key == "yolo11s"
    assert cap.annotation_geometry == "axis_aligned_bbox"
    assert cap.class_names == ("outer_border", "graphic_border")


def test_resolve_handoff_unknown_pair_raises():
    """Unknown dataset/pipeline pairs raise UnsupportedDatasetHandoff."""
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff({
            "dataset_type": "border_detection_2class",
            "pipeline": "Detectron2 PointRend + Mask R-CNN",
        })
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff({
            "dataset_type": "unknown_type",
            "pipeline": "YOLO11s Optimized",
        })
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff({})


def test_resolve_handoff_dual_contour_rejects_conflicting_architecture():
    """A non-dual-contour architecture conflicts with the dual-contour pipeline."""
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff(_dual_contour_config(
            model_architecture="Mask R-CNN + ResNet-101",
        ))


def test_supported_handoffs_includes_both_pairs():
    """Both verified pairs are advertised in the supported handoffs inventory."""
    supported = {(c.dataset_type, c.pipeline) for c in supported_handoffs()}
    assert ("border_detection_2class", "YOLO11s Optimized") in supported
    assert ("border_detection_2class", DUAL_CONTOUR_PIPELINE) in supported


# ---------------------------------------------------------------------------
# trainer_registry routing tests
# ---------------------------------------------------------------------------


def test_trainer_routing_dual_contour_pipeline():
    """border_detection_2class + dual-contour pipeline routes to DUAL_CONTOUR_UNET."""
    config = _dual_contour_config()
    kind = resolve_trainer_kind("Dual-Contour U-Net", config)
    assert kind is TrainerKind.DUAL_CONTOUR_UNET


def test_trainer_routing_dual_contour_segmentation_preserved():
    """The existing dual_contour_segmentation path still routes to DUAL_CONTOUR_UNET."""
    config = {
        "dataset_type": "dual_contour_segmentation",
        "model_key": "dual_contour_unet",
    }
    kind = resolve_trainer_kind("Dual-Contour U-Net", config)
    assert kind is TrainerKind.DUAL_CONTOUR_UNET


def test_trainer_routing_border_2class_non_dual_contour_still_detectron2():
    """border_detection_2class + non-dual-contour pipeline still routes to DETECTRON2."""
    config = {
        "dataset_type": "border_detection_2class",
        "pipeline": "detectron2_professional",
        "model_architecture": "Mask R-CNN + ResNet-101 + Feature Pyramid Network (FPN)",
    }
    kind = resolve_trainer_kind("Detectron2 (Mask R-CNN)", config)
    assert kind is TrainerKind.DETECTRON2


def test_trainer_routing_yolo11s_preserved():
    """The existing YOLO11s routing is preserved."""
    config = {
        "dataset_type": "border_detection_2class",
        "pipeline": "YOLO11s Optimized",
        "model_architecture": "YOLO11s + C3k2 Blocks + Efficient Architecture",
    }
    kind = resolve_trainer_kind("YOLO11s Optimized", config)
    assert kind is TrainerKind.YOLO11S


def test_trainer_routing_rejects_generic_unet_for_dual_contour_pipeline():
    """A generic U-Net model type cannot substitute for the dual-contour pipeline."""
    config = _dual_contour_config()
    with pytest.raises(UnsupportedTrainingConfiguration):
        resolve_trainer_kind("U-Net", config)


# ---------------------------------------------------------------------------
# Contract fix regression tests
# ---------------------------------------------------------------------------


def test_architecture_validation_uses_explicit_alias_not_substring():
    """A near-miss architecture that contains 'dual' and 'unet' as substrings
    but is not a registered alias must be rejected."""
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff(_dual_contour_config(
            model_architecture="dual unet variant",
        ))


def test_architecture_validation_accepts_all_registered_aliases():
    """Every registered dual-contour architecture alias resolves successfully."""
    from shared.dataset_tools.phoenix_contract import _DUAL_CONTOUR_ARCHITECTURE_ALIASES
    for alias in _DUAL_CONTOUR_ARCHITECTURE_ALIASES:
        cap = resolve_handoff(_dual_contour_config(model_architecture=alias))
        assert cap.trainer == "dual_contour_unet"


def test_model_type_alias_dual_contour_unet_accepted():
    """The model_key form 'dual_contour_unet' is accepted as a model type alias."""
    config = _dual_contour_config()
    kind = resolve_trainer_kind("dual_contour_unet", config)
    assert kind is TrainerKind.DUAL_CONTOUR_UNET


def test_model_type_alias_canonical_form_accepted():
    """The canonical display name 'Dual-Contour U-Net' is still accepted."""
    config = _dual_contour_config()
    kind = resolve_trainer_kind("Dual-Contour U-Net", config)
    assert kind is TrainerKind.DUAL_CONTOUR_UNET


def test_annotation_type_matches_ground_truth_schema():
    """annotation_type must equal dual_contour_ground_truth.SCHEMA."""
    from shared.dataset_tools.dual_contour_ground_truth import SCHEMA
    cap = resolve_handoff(_dual_contour_config())
    assert cap.annotation_type == SCHEMA
    assert cap.annotation_geometry == "dual_contour"
