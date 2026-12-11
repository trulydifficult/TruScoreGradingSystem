"""Editable dense contour path operations, independent of Qt and model formats.

The existing quad editor remains the coarse initializer. This class adds
safe intermediate-vertex editing while preserving semantic corners and
the four side-arc boundaries.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from .border_quad import validate_quad
from .dual_contour_ground_truth import (
    CORNER_NAMES, SIDE_NAMES, DualContourError,
    _point, _validate_side_arcs, _validate_simple_closed_path,
    INITIALIZATION_SOURCES,
)


@dataclass
class EditableContourPath:
    width: int
    height: int
    vertices: list[tuple[float, float]]
    corners: dict[str, int]
    name: str
    class_id: int
    initialization_source: str = "quad_refinement"
    human_reviewed: bool = False

    def __post_init__(self):
        if type(self.width) is not int or type(self.height) is not int or min(self.width, self.height) <= 0:
            raise DualContourError("Positive integer image dimensions are required")
        if self.name not in ("outer_border", "graphic_border"):
            raise DualContourError("Unknown contour component")
        expected = 0 if self.name == "outer_border" else 1
        if type(self.class_id) is not int or self.class_id != expected:
            raise DualContourError("Contour component/class mapping must remain outer=0, graphic=1")
        if type(self.human_reviewed) is not bool:
            raise DualContourError("human_reviewed must be an explicit boolean")
        if self.initialization_source not in INITIALIZATION_SOURCES:
            raise DualContourError("Unsupported contour initialization provenance")
        self.vertices = [tuple(point) for point in self.vertices]
        self.corners = dict(self.corners)
        self._validate()

    @classmethod
    def from_quad(cls, vertices, width: int, height: int, name: str, class_id: int):
        quad = validate_quad(vertices)
        return cls(
            width=width, height=height, vertices=list(quad),
            corners={"top_left": 0, "top_right": 1,
                     "bottom_right": 2, "bottom_left": 3},
            name=name, class_id=class_id,
        )

    @property
    def side_arcs(self) -> dict[str, list[int]]:
        return {
            "top": [self.corners["top_left"], self.corners["top_right"]],
            "right": [self.corners["top_right"], self.corners["bottom_right"]],
            "bottom": [self.corners["bottom_right"], self.corners["bottom_left"]],
            "left": [self.corners["bottom_left"], self.corners["top_left"]],
        }

    def _validate(self) -> None:
        points = tuple(_point(point, self.width, self.height) for point in self.vertices)
        if len(points) < 4:
            raise DualContourError("A complete editable contour requires at least four vertices")
        if any(points[i] == points[i + 1] for i in range(len(points) - 1)):
            raise DualContourError("Contour contains consecutive duplicate vertices")
        _validate_simple_closed_path(points)
        _validate_side_arcs({
            "corners": self.corners,
            "side_arcs": self.side_arcs,
        }, len(points))
        self.vertices = list(points)

    def nearest_vertex(self, point: Any) -> tuple[int, float]:
        x, y = _point(point, self.width, self.height)
        index, distance = min(
            ((i, math.hypot(x - px, y - py)) for i, (px, py) in enumerate(self.vertices)),
            key=lambda item: item[1],
        )
        return index, distance

    def _segment_projection(self, segment_index: int, point: tuple[float, float]):
        start = self.vertices[segment_index]
        end = self.vertices[(segment_index + 1) % len(self.vertices)]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length_sq = dx * dx + dy * dy
        t = 0.0 if length_sq == 0 else (
            (point[0] - start[0]) * dx + (point[1] - start[1]) * dy
        ) / length_sq
        t = min(1.0, max(0.0, t))
        projection = (start[0] + t * dx, start[1] + t * dy)
        distance = math.hypot(point[0] - projection[0], point[1] - projection[1])
        return distance, projection

    def nearest_segment(self, point: Any) -> tuple[int, float, tuple[float, float]]:
        """Return segment start index, point-to-segment distance and projection."""
        candidate = _point(point, self.width, self.height)
        choices = [
            (index, *self._segment_projection(index, candidate))
            for index in range(len(self.vertices))
        ]
        return min(choices, key=lambda item: item[1])

    def _mark_edited(self) -> None:
        self.human_reviewed = False

    def insert_vertex(self, segment_index: int, point: Any,
                      max_distance: float = 12.0) -> int:
        """Insert an editable point after segment_index, retaining corner identity."""
        if type(segment_index) is not int or not 0 <= segment_index < len(self.vertices):
            raise DualContourError("Invalid contour segment index")
        if not isinstance(max_distance, (int, float)) or not math.isfinite(max_distance) or max_distance < 0:
            raise DualContourError("max_distance must be a finite nonnegative number")
        candidate = _point(point, self.width, self.height)
        distance, _ = self._segment_projection(segment_index, candidate)
        if distance > max_distance:
            raise DualContourError("Insertion point is too far from the selected contour edge")
        new_vertices = list(self.vertices)
        new_vertices.insert(segment_index + 1, candidate)
        new_corners = {
            name: index + 1 if index > segment_index else index
            for name, index in self.corners.items()
        }
        old_vertices, old_corners = self.vertices, self.corners
        self.vertices, self.corners = new_vertices, new_corners
        try:
            self._validate()
        except Exception:
            self.vertices, self.corners = old_vertices, old_corners
            raise
        self._mark_edited()
        return segment_index + 1

    def move_vertex(self, vertex_index: int, point: Any) -> None:
        if type(vertex_index) is not int or not 0 <= vertex_index < len(self.vertices):
            raise DualContourError("Invalid contour vertex index")
        candidate = _point(point, self.width, self.height)
        new_vertices = list(self.vertices)
        new_vertices[vertex_index] = candidate
        old_vertices = self.vertices
        self.vertices = new_vertices
        try:
            self._validate()
        except Exception:
            self.vertices = old_vertices
            raise
        self._mark_edited()

    def remove_vertex(self, vertex_index: int) -> None:
        if type(vertex_index) is not int or not 0 <= vertex_index < len(self.vertices):
            raise DualContourError("Invalid contour vertex index")
        if len(self.vertices) <= 4:
            raise DualContourError("A contour must retain at least four vertices")
        if vertex_index in self.corners.values():
            raise DualContourError("Semantic card corners cannot be removed")
        new_vertices = list(self.vertices)
        new_vertices.pop(vertex_index)
        new_corners = {
            name: index - 1 if index > vertex_index else index
            for name, index in self.corners.items()
        }
        old_vertices, old_corners = self.vertices, self.corners
        self.vertices, self.corners = new_vertices, new_corners
        try:
            self._validate()
        except Exception:
            self.vertices, self.corners = old_vertices, old_corners
            raise
        self._mark_edited()

    def to_component_record(self) -> dict:
        self._validate()
        return {
            "name": self.name,
            "class_id": self.class_id,
            "status": "complete",
            "closed": True,
            "vertices": [[float(x), float(y)] for x, y in self.vertices],
            "corners": dict(self.corners),
            "side_arcs": self.side_arcs,
            "initialization_source": self.initialization_source,
            "human_reviewed": self.human_reviewed,
        }
