from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.dual_contour_ground_truth import (  # noqa: E402
    DualContourError, load_dual_contour_record, validate_dual_contour_record,
)


def _contour(name, class_id, x0, y0, x1, y1, reviewed=False):
    # Eight ordered points: corners plus one editable intermediate point per side.
    vertices = [
        [x0, y0], [(x0 + x1) / 2, y0 - 1], [x1, y0],
        [x1 + 1, (y0 + y1) / 2], [x1, y1],
        [(x0 + x1) / 2, y1 + 1], [x0, y1],
        [x0 - 1, (y0 + y1) / 2],
    ]
    return {
        "name": name,
        "class_id": class_id,
        "status": "complete",
        "closed": True,
        "vertices": vertices,
        "corners": {
            "top_left": 0, "top_right": 2,
            "bottom_right": 4, "bottom_left": 6,
        },
        "side_arcs": {
            "top": [0, 2], "right": [2, 4],
            "bottom": [4, 6], "left": [6, 0],
        },
        "initialization_source": "manual_trace",
        "human_reviewed": reviewed,
    }


def _fixture(tmp_path):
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
    return record, image


def test_valid_dense_contours_preserve_independent_native_pixel_paths(tmp_path):
    record, image = _fixture(tmp_path)
    result = validate_dual_contour_record(record, image)
    assert result["geometry_complete"] is True
    assert result["human_reviewed"] is False
    assert result["segmentation_ground_truth"] is False
    assert result["training_ready"] is False
    assert len(result["contours"][0]["vertices"]) == 8
    assert len(result["contours"][1]["vertices"]) == 8


def test_loader_reads_json_and_checks_exact_image_pair(tmp_path):
    record, image = _fixture(tmp_path)
    label = tmp_path / "card-front.json"
    label.write_text(json.dumps(record), encoding="utf-8")
    assert load_dual_contour_record(label, image)["face"] == "front"


def test_reviewed_geometry_still_needs_separate_review_attestation(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][0]["human_reviewed"] = True
    record["contours"][1]["human_reviewed"] = True
    result = validate_dual_contour_record(record, image)
    assert result["human_reviewed"] is True
    assert result["training_ready"] is False
    assert result["segmentation_ground_truth"] is False


def test_partial_and_unavailable_components_are_preserved_but_not_complete(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][1] = {
        "name": "graphic_border", "class_id": 1,
        "status": "partial", "closed": False,
        "vertices": [[40, 40], [60, 40], [80, 45]],
        "initialization_source": "manual_trace",
        "human_reviewed": False,
    }
    result = validate_dual_contour_record(record, image)
    assert result["geometry_complete"] is False
    assert result["contours"][1]["status"] == "partial"

    record["contours"][1] = {
        "name": "graphic_border", "class_id": 1,
        "status": "unavailable", "closed": False, "vertices": [],
        "initialization_source": "manual_trace", "human_reviewed": False,
    }
    result = validate_dual_contour_record(record, image)
    assert result["geometry_complete"] is False
    assert result["contours"][1]["vertices"] == ()


def test_rejects_incorrect_component_class_order(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][0]["class_id"] = 1
    with pytest.raises(DualContourError, match="outer=0 and graphic=1"):
        validate_dual_contour_record(record, image)


def test_rejects_out_of_bounds_and_non_finite_points(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][0]["vertices"][1][0] = 121
    with pytest.raises(DualContourError, match="outside"):
        validate_dual_contour_record(record, image)

    record, image = _fixture(tmp_path)
    record["contours"][0]["vertices"][1][0] = float("nan")
    with pytest.raises(DualContourError, match="finite"):
        validate_dual_contour_record(record, image)


def test_rejects_bad_corner_and_side_arc_mapping(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][0]["corners"]["top_right"] = 3
    with pytest.raises(DualContourError, match="Side arc"):
        validate_dual_contour_record(record, image)


def test_rejects_crossing_or_wrong_winding_closed_paths(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][0]["vertices"] = [
        [10, 10], [90, 90], [90, 10], [10, 90],
    ]
    record["contours"][0]["corners"] = {
        "top_left": 0, "top_right": 1, "bottom_right": 2, "bottom_left": 3,
    }
    record["contours"][0]["side_arcs"] = {
        "top": [0, 1], "right": [1, 2], "bottom": [2, 3], "left": [3, 0],
    }
    with pytest.raises(DualContourError):
        validate_dual_contour_record(record, image)


def test_rejects_graphic_contour_outside_physical_contour(tmp_path):
    record, image = _fixture(tmp_path)
    record["contours"][1] = _contour("graphic_border", 1, 95, 35, 115, 85)
    validate = lambda: validate_dual_contour_record(record, image)
    with pytest.raises(DualContourError, match="strictly inside"):
        validate()


def test_rejects_image_hash_dimension_and_filename_mismatch(tmp_path):
    record, image = _fixture(tmp_path)
    record["image_sha256"] = "0" * 64
    with pytest.raises(DualContourError, match="SHA-256"):
        validate_dual_contour_record(record, image)

    record, image = _fixture(tmp_path)
    record["image_width"] = 119
    with pytest.raises(DualContourError, match="dimensions"):
        validate_dual_contour_record(record, image)

    record, image = _fixture(tmp_path)
    record["image_file"] = "different.jpg"
    with pytest.raises(DualContourError, match="filename"):
        validate_dual_contour_record(record, image)


def test_source_record_cannot_self_certify_training_or_masks(tmp_path):
    record, image = _fixture(tmp_path)
    record["segmentation_ground_truth"] = True
    with pytest.raises(DualContourError, match="self-certify"):
        validate_dual_contour_record(record, image)

    record, image = _fixture(tmp_path)
    record["training_ready"] = True
    with pytest.raises(DualContourError, match="self-certify"):
        validate_dual_contour_record(record, image)


def test_rejects_graphic_edges_that_cross_a_concave_outer_boundary(tmp_path):
    record, image = _fixture(tmp_path)
    outer = record["contours"][0]
    outer["vertices"] = [
        [10, 10], [40, 10], [40, 70], [80, 70], [80, 10],
        [110, 10], [110, 60], [110, 110], [60, 110],
        [10, 110], [10, 60],
    ]
    outer["corners"] = {
        "top_left": 0, "top_right": 5, "bottom_right": 7, "bottom_left": 9,
    }
    outer["side_arcs"] = {
        "top": [0, 5], "right": [5, 7],
        "bottom": [7, 9], "left": [9, 0],
    }
    record["contours"][1] = {
        "name": "graphic_border", "class_id": 1,
        "status": "complete", "closed": True,
        "vertices": [[20, 30], [100, 30], [100, 60], [20, 60]],
        "corners": {
            "top_left": 0, "top_right": 1,
            "bottom_right": 2, "bottom_left": 3,
        },
        "side_arcs": {
            "top": [0, 1], "right": [1, 2],
            "bottom": [2, 3], "left": [3, 0],
        },
        "initialization_source": "manual_trace", "human_reviewed": False,
    }
    with pytest.raises(DualContourError, match="strictly inside"):
        validate_dual_contour_record(record, image)


def test_rejects_unrecognized_face_value(tmp_path):
    record, image = _fixture(tmp_path)
    record["face"] = []
    with pytest.raises(DualContourError, match="face must be"):
        validate_dual_contour_record(record, image)
