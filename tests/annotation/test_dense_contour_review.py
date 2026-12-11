from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.annotation_review import (  # noqa: E402
    AnnotationReviewError,
    inspect_candidate,
    save_attestation,
    validate_attestation,
)


def _contour(name, class_id, x0, y0, x1, y1):
    vertices = [
        [x0, y0], [(x0 + x1) / 2, y0 - 1], [x1, y0],
        [x1 + 1, (y0 + y1) / 2], [x1, y1],
        [(x0 + x1) / 2, y1 + 1], [x0, y1],
        [x0 - 1, (y0 + y1) / 2],
    ]
    return {
        "name": name, "class_id": class_id, "status": "complete",
        "closed": True, "vertices": vertices,
        "corners": {
            "top_left": 0, "top_right": 2,
            "bottom_right": 4, "bottom_left": 6,
        },
        "side_arcs": {
            "top": [0, 2], "right": [2, 4],
            "bottom": [4, 6], "left": [6, 0],
        },
        "initialization_source": "manual_trace", "human_reviewed": False,
    }


def _candidate(tmp_path):
    image = tmp_path / "card-front.jpg"
    Image.new("RGB", (120, 120), "white").save(image, quality=95)
    record = {
        "schema": "dual_contour_v1",
        "image_file": image.name,
        "image_width": 120,
        "image_height": 120,
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "source_image_sha256": "a" * 64,
        "coordinate_frame": "exported_rotated_image_pixels",
        "rotation_degrees": 0.0,
        "face": "front",
        "physical_card_id": "card-000001",
        "contours": [
            _contour("outer_border", 0, 10, 10, 110, 110),
            _contour("graphic_border", 1, 35, 35, 85, 85),
        ],
        "segmentation_ground_truth": False,
        "training_ready": False,
    }
    annotation = tmp_path / "dual_contour_ground_truth" / "card-front.json"
    annotation.parent.mkdir()
    annotation.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return {
        "kind": "dual_contour_v1",
        "annotation_path": str(annotation),
        "image_path": str(image),
    }, annotation, image, record


def test_dense_review_receipt_binds_complete_sidecar_and_exported_image(tmp_path):
    candidate, annotation, image, _ = _candidate(tmp_path)
    spec = inspect_candidate(candidate)
    assert spec["components"] == ("outer_border", "graphic_border")

    receipt_path = save_attestation(
        candidate, "operator", ("outer_border", "graphic_border"),
        notes="Both independent contours visually checked.",
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    validated = validate_attestation(receipt, candidate)

    assert validated["annotation_sha256"] == hashlib.sha256(annotation.read_bytes()).hexdigest()
    assert validated["image_sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
    assert receipt["source_kind"] == "dual_contour_v1"
    assert receipt["segmentation_ground_truth"] is False
    assert receipt["training_ready"] is False


def test_dense_review_rejects_partial_or_unavailable_contours(tmp_path):
    candidate, annotation, _, record = _candidate(tmp_path)
    record["contours"][1] = {
        "name": "graphic_border", "class_id": 1,
        "status": "partial", "closed": False,
        "vertices": [[40, 40], [60, 40], [80, 45]],
        "initialization_source": "manual_trace", "human_reviewed": False,
    }
    annotation.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(AnnotationReviewError, match="complete outer and graphic"):
        inspect_candidate(candidate)


def test_dense_review_receipt_rejects_changed_sidecar_bytes(tmp_path):
    candidate, annotation, _, _ = _candidate(tmp_path)
    receipt_path = save_attestation(
        candidate, "operator", ("outer_border", "graphic_border")
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    annotation.write_text(annotation.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(AnnotationReviewError, match="changed since inspection|mismatch/stale"):
        validate_attestation(receipt, candidate)


def test_dense_review_receipt_rejects_changed_exported_image(tmp_path):
    candidate, _, image, _ = _candidate(tmp_path)
    receipt_path = save_attestation(
        candidate, "operator", ("outer_border", "graphic_border")
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    Image.new("RGB", (120, 120), "black").save(image, quality=95)
    with pytest.raises(AnnotationReviewError, match="SHA-256"):
        validate_attestation(receipt, candidate)


def test_dense_review_requires_explicit_confirmation_of_both_contours(tmp_path):
    candidate, _, _, _ = _candidate(tmp_path)
    with pytest.raises(AnnotationReviewError, match="every component"):
        save_attestation(candidate, "operator", ("outer_border",))
