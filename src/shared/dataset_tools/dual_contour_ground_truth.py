"""Canonical native-pixel dual-contour source contract.

This is a model-independent editable geometry record, not a model export.
A structurally complete contour is not automatically human-approved or
training-ready; adapters must additionally validate a current review receipt.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

from PIL import Image


SCHEMA = "dual_contour_v1"
COORDINATE_FRAME = "exported_rotated_image_pixels"
COMPONENTS = (("outer_border", 0), ("graphic_border", 1))
CORNER_NAMES = ("top_left", "top_right", "bottom_right", "bottom_left")
SIDE_NAMES = ("top", "right", "bottom", "left")
STATUSES = frozenset({"complete", "partial", "unavailable", "ambiguous"})
INITIALIZATION_SOURCES = frozenset({
    "quad_refinement", "manual_trace", "assisted_proposal", "imported_contour",
})


class DualContourError(ValueError):
    """Invalid provenance, geometry, topology or source-image pairing."""


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _point(value: Any, width: int, height: int) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise DualContourError("Each contour vertex must be an [x, y] pair")
    x, y = value
    if not _finite_number(x) or not _finite_number(y):
        raise DualContourError("Contour vertices must contain finite numeric coordinates")
    x, y = float(x), float(y)
    if not (0.0 <= x <= width and 0.0 <= y <= height):
        raise DualContourError("Contour vertex lies outside the exported image")
    return x, y


def _cross(a, b, c) -> float:
    return ((b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0]))


def _on_segment(a, b, p, eps=1e-8) -> bool:
    return (abs(_cross(a, b, p)) <= eps
            and min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps)


def _segments_intersect(a, b, c, d) -> bool:
    ab_c, ab_d = _cross(a, b, c), _cross(a, b, d)
    cd_a, cd_b = _cross(c, d, a), _cross(c, d, b)
    if ((ab_c > 1e-8 and ab_d < -1e-8) or (ab_c < -1e-8 and ab_d > 1e-8)) and (
        (cd_a > 1e-8 and cd_b < -1e-8) or (cd_a < -1e-8 and cd_b > 1e-8)
    ):
        return True
    return (_on_segment(a, b, c) or _on_segment(a, b, d)
            or _on_segment(c, d, a) or _on_segment(c, d, b))


def _signed_area(points) -> float:
    return 0.5 * sum(
        points[i][0] * points[(i + 1) % len(points)][1]
        - points[(i + 1) % len(points)][0] * points[i][1]
        for i in range(len(points))
    )


def _validate_simple_open_path(points) -> None:
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        if a == b:
            raise DualContourError("Contour contains a zero-length segment")
        for j in range(i + 2, len(points) - 1):
            if _segments_intersect(a, b, points[j], points[j + 1]):
                raise DualContourError("Open contour self-intersects")


def _validate_simple_closed_path(points) -> None:
    count = len(points)
    if count < 3 or abs(_signed_area(points)) <= 1e-6:
        raise DualContourError("Closed contour must enclose a nonzero area")
    # In image coordinates, TL -> TR -> BR -> BL is clockwise and positive.
    if _signed_area(points) <= 0:
        raise DualContourError("Closed contour must follow clockwise image-coordinate order")
    for i in range(count):
        a, b = points[i], points[(i + 1) % count]
        if a == b:
            raise DualContourError("Contour contains a zero-length segment")
        for j in range(i + 1, count):
            # Adjacent edges share an endpoint by design.
            if j == i or j == (i + 1) % count or (j + 1) % count == i:
                continue
            c, d = points[j], points[(j + 1) % count]
            if _segments_intersect(a, b, c, d):
                raise DualContourError("Closed contour self-intersects or touches itself")


def _point_in_polygon(point, polygon) -> bool:
    """Strict ray-cast containment; touching the outer edge is not inside."""
    for i, a in enumerate(polygon):
        b = polygon[(i + 1) % len(polygon)]
        if _on_segment(a, b, point):
            return False
    x, y = point
    inside = False
    j = len(polygon) - 1
    for i, (xi, yi) in enumerate(polygon):
        xj, yj = polygon[j]
        if (yi > y) != (yj > y):
            crossing_x = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < crossing_x:
                inside = not inside
        j = i
    return inside

def _closed_paths_intersect(first, second) -> bool:
    for i, a in enumerate(first):
        b = first[(i + 1) % len(first)]
        for j, c in enumerate(second):
            d = second[(j + 1) % len(second)]
            if _segments_intersect(a, b, c, d):
                return True
    return False


def _validate_side_arcs(contour: dict, count: int) -> None:
    corners = contour.get("corners")
    arcs = contour.get("side_arcs")
    if not isinstance(corners, dict) or set(corners) != set(CORNER_NAMES):
        raise DualContourError("Complete contour requires four named semantic corners")
    if any(type(corners[name]) is not int for name in CORNER_NAMES):
        raise DualContourError("Corner references must be integer vertex indices")
    tl, tr, br, bl = (corners[name] for name in CORNER_NAMES)
    if tl != 0 or not (0 < tr < br < bl < count):
        raise DualContourError("Vertices must start at TL and follow TL, TR, BR, BL order")
    if not isinstance(arcs, dict) or set(arcs) != set(SIDE_NAMES):
        raise DualContourError("Complete contour requires four ordered side arc ranges")
    expected = {
        "top": [tl, tr], "right": [tr, br],
        "bottom": [br, bl], "left": [bl, tl],
    }
    if arcs != expected:
        raise DualContourError("Side arc ranges must join the named corners in perimeter order")


def _validate_contour(contour: Any, expected_name: str, expected_class: int,
                      width: int, height: int) -> dict:
    if not isinstance(contour, dict):
        raise DualContourError(f"{expected_name} contour must be an object")
    if contour.get("name") != expected_name or contour.get("class_id") != expected_class:
        raise DualContourError("Contour identity/class mapping must be outer=0 and graphic=1")
    status = contour.get("status")
    if not isinstance(status, str) or status not in STATUSES:
        raise DualContourError(f"Unsupported {expected_name} status: {status!r}")
    source = contour.get("initialization_source")
    if not isinstance(source, str) or source not in INITIALIZATION_SOURCES:
        raise DualContourError(f"Unsupported {expected_name} initialization provenance")
    reviewed = contour.get("human_reviewed")
    if type(reviewed) is not bool:
        raise DualContourError("human_reviewed must be an explicit boolean")
    raw_points = contour.get("vertices")
    if not isinstance(raw_points, list):
        raise DualContourError("Contour vertices must be an ordered list")
    points = tuple(_point(item, width, height) for item in raw_points)
    if any(points[i] == points[i + 1] for i in range(len(points) - 1)):
        raise DualContourError("Contour contains consecutive duplicate vertices")

    closed = contour.get("closed")
    if type(closed) is not bool:
        raise DualContourError("Contour closed state must be explicit")
    if status == "complete":
        if not closed or len(points) < 4:
            raise DualContourError("Complete contour requires a closed path with at least four vertices")
        _validate_simple_closed_path(points)
        _validate_side_arcs(contour, len(points))
    elif status == "partial":
        if closed or len(points) < 2:
            raise DualContourError("Partial contour must be an open path with at least two vertices")
        _validate_simple_open_path(points)
        if contour.get("side_arcs") not in (None, {}):
            raise DualContourError("Partial contours cannot claim complete side arc ranges")
    elif status == "unavailable":
        if closed or points or contour.get("corners") not in (None, {}) or contour.get("side_arcs") not in (None, {}):
            raise DualContourError("Unavailable contour must not contain invented geometry")
    elif status == "ambiguous":
        if len(points) < 2:
            raise DualContourError("Ambiguous contour must preserve its candidate path for review")
        if closed:
            _validate_simple_closed_path(points)
        else:
            _validate_simple_open_path(points)

    return {
        "name": expected_name, "class_id": expected_class, "status": status,
        "vertices": points, "closed": closed, "human_reviewed": reviewed,
        "initialization_source": source,
    }


def validate_dual_contour_record(record: Any, image_path: str | Path) -> dict:
    """Validate a dual_contour_v1 record against the exact exported image.

    This is structural/provenance validation only. It never turns geometry
    into a mask and never returns training_ready=True; a separate current,
    source-hash-bound human review receipt is required by future adapters.
    """
    if not isinstance(record, dict) or record.get("schema") != SCHEMA:
        raise DualContourError(f"Expected {SCHEMA} source record")
    image = Path(image_path)
    if record.get("coordinate_frame") != COORDINATE_FRAME:
        raise DualContourError("Contours must use exported rotated image pixel coordinates")
    if record.get("image_file") != image.name:
        raise DualContourError("Contour record belongs to a different exported image filename")
    width, height = record.get("image_width"), record.get("image_height")
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise DualContourError("Missing or invalid exported image dimensions")
    digest = record.get("image_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise DualContourError("A lowercase SHA-256 digest of the exported image is required")
    if not image.is_file():
        raise DualContourError(f"Missing exported image: {image}")
    if hashlib.sha256(image.read_bytes()).hexdigest() != digest:
        raise DualContourError("Exported image SHA-256 does not match contour source")
    try:
        with Image.open(image) as opened:
            actual_size = opened.size
            opened.verify()
    except (OSError, ValueError) as exc:
        raise DualContourError(f"Invalid exported image: {image}") from exc
    if actual_size != (width, height):
        raise DualContourError("Recorded dimensions disagree with exported image")

    face = record.get("face")
    if not isinstance(face, str) or face not in {"front", "back", "unknown"}:
        raise DualContourError("face must be front, back or unknown")
    rotation = record.get("rotation_degrees")
    if not _finite_number(rotation):
        raise DualContourError("rotation_degrees must be a finite number")
    physical_card_id = record.get("physical_card_id")
    if physical_card_id is not None and (
        not isinstance(physical_card_id, str) or not physical_card_id.strip()
    ):
        raise DualContourError("physical_card_id must be a nonempty string when supplied")
    source_digest = record.get("source_image_sha256")
    if source_digest is not None and (
        not isinstance(source_digest, str) or len(source_digest) != 64
        or any(c not in "0123456789abcdef" for c in source_digest)
    ):
        raise DualContourError("source_image_sha256 must be a lowercase SHA-256 digest")

    contours = record.get("contours")
    if not isinstance(contours, list) or len(contours) != 2:
        raise DualContourError("Exactly two independent semantic contours are required")
    validated = [
        _validate_contour(contours[0], "outer_border", 0, width, height),
        _validate_contour(contours[1], "graphic_border", 1, width, height),
    ]
    outer, graphic = validated
    if outer["status"] == "complete" and graphic["status"] == "complete":
        if (_closed_paths_intersect(outer["vertices"], graphic["vertices"])
                or not all(_point_in_polygon(point, outer["vertices"])
                           for point in graphic["vertices"])):
            raise DualContourError("Graphic contour must lie strictly inside the physical card contour")

    if record.get("segmentation_ground_truth") is not False:
        raise DualContourError("Source record cannot self-certify segmentation ground truth")
    if record.get("training_ready") is not False:
        raise DualContourError("Source record cannot self-certify training readiness")

    return {
        "image_path": image, "width": width, "height": height,
        "face": face, "rotation_degrees": float(rotation),
        "physical_card_id": physical_card_id,
        "contours": tuple(validated),
        "geometry_complete": all(item["status"] == "complete" for item in validated),
        "human_reviewed": all(item["human_reviewed"] for item in validated),
        "segmentation_ground_truth": False,
        "training_ready": False,
        "source_schema": SCHEMA,
    }


def load_dual_contour_record(label_path: str | Path, image_path: str | Path) -> dict:
    """Load and validate a dual_contour_v1 JSON file without mutating it."""
    import json

    label = Path(label_path)
    try:
        record = json.loads(label.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DualContourError(f"Cannot read dual-contour JSON: {label}") from exc
    return validate_dual_contour_record(record, image_path)
