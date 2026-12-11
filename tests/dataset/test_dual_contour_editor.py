from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.dual_contour_editor import EditableContourPath  # noqa: E402
from shared.dataset_tools.dual_contour_ground_truth import DualContourError  # noqa: E402


def _path():
    return EditableContourPath.from_quad(
        [(10, 10), (90, 10), (90, 90), (10, 90)],
        width=100, height=100, name="outer_border", class_id=0,
    )


def test_quad_initialization_preserves_semantic_corners_and_side_arcs():
    path = _path()
    assert path.corners == {
        "top_left": 0, "top_right": 1,
        "bottom_right": 2, "bottom_left": 3,
    }
    assert path.side_arcs == {
        "top": [0, 1], "right": [1, 2],
        "bottom": [2, 3], "left": [3, 0],
    }


def test_insert_and_remove_intermediate_vertex_preserves_corner_identity():
    path = _path()
    inserted = path.insert_vertex(0, (50, 10))
    assert inserted == 1
    assert len(path.vertices) == 5
    assert path.corners["top_left"] == 0
    assert path.corners["top_right"] == 2
    assert path.side_arcs["top"] == [0, 2]

    path.remove_vertex(inserted)
    assert len(path.vertices) == 4
    assert path.corners["top_right"] == 1
    assert path.side_arcs["top"] == [0, 1]


def test_move_vertex_accepts_valid_refinement_and_rejects_invalid_edit_atomically():
    path = _path()
    path.insert_vertex(0, (50, 10))
    path.move_vertex(1, (50, 8))
    assert path.vertices[1] == (50.0, 8.0)

    before = list(path.vertices)
    with pytest.raises(DualContourError):
        path.move_vertex(1, (95, 95))
    assert path.vertices == before


def test_semantic_corners_and_minimum_path_size_cannot_be_removed():
    path = _path()
    with pytest.raises(DualContourError, match="corners"):
        path.remove_vertex(0)

    path.insert_vertex(0, (50, 10))
    path.remove_vertex(1)
    with pytest.raises(DualContourError, match="at least four"):
        path.remove_vertex(1)


def test_nearest_segment_includes_closing_left_edge():
    path = _path()
    index, distance, projection = path.nearest_segment((10, 45))
    assert index == 3
    assert distance == pytest.approx(0)
    assert projection == pytest.approx((10, 45))


def test_insert_rejects_far_or_out_of_bounds_points_without_mutation():
    path = _path()
    before = list(path.vertices)
    with pytest.raises(DualContourError, match="too far"):
        path.insert_vertex(0, (50, 50), max_distance=2)
    with pytest.raises(DualContourError, match="outside"):
        path.insert_vertex(0, (50, -1))
    assert path.vertices == before


def test_component_record_is_dense_and_never_self_approves():
    path = _path()
    path.insert_vertex(0, (50, 10))
    record = path.to_component_record()
    assert record["status"] == "complete"
    assert len(record["vertices"]) == 5
    assert record["human_reviewed"] is False
    assert record["side_arcs"]["top"] == [0, 2]


def test_any_successful_geometry_edit_invalidates_prior_human_review():
    path = _path()
    path.human_reviewed = True
    path.insert_vertex(0, (50, 10))
    assert path.human_reviewed is False
