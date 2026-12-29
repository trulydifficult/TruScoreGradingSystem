"""Model-independent import/verification contract for saved Annotation Studio quads.

A dual_contour_proposal_v1 is a reviewable four-vertex *proposal*, not a
segmentation-ground-truth mask. This module never synthesizes mask labels.
The source image is the JPEG exported with the quad, NOT necessarily the
input scan that produced the original YOLO detection box.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from PIL import Image

from .border_quad import validate_quad, quad_inside_image, quad_contains


class DualQuadDatasetError(ValueError):
    """Bad provenance or geometry: never silently fall back to YOLO boxes."""


CONTOUR_PIPELINES = frozenset({
    "High-Resolution RGB Dual-Contour Segmentation",
    "Detectron2 PointRend + Mask R-CNN",
})


def json_label_kind(path):
    """Recognize the actual JSON schema, not merely the .json extension."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DualQuadDatasetError(f"Unreadable JSON annotation: {path}") from exc
    if not isinstance(data, dict):
        return "other_json"
    if data.get("schema") == "dual_contour_proposal_v1":
        return "dual_quad_proposal"
    if {"images", "annotations", "categories"} <= data.keys():
        if (isinstance(data["annotations"], list)
                and data["annotations"]
                and all(isinstance(a, dict) and a.get("segmentation")
                        for a in data["annotations"])):
            return "coco_instance_segmentation"
        return "coco_detection"
    return "other_json"


def find_quad_for_image(image_path, imported_labels):
    """Find a unique case-insensitive-stem match without guessing between files."""
    image = Path(image_path)
    candidates = []
    for item in imported_labels:
        label = Path(item["path"]) if isinstance(item, dict) else Path(item)
        if (label.suffix.lower() == ".json"
                and label.stem.casefold() == image.stem.casefold()):
            if json_label_kind(label) == "dual_quad_proposal":
                candidates.append(label)
    if len(candidates) > 1:
        raise DualQuadDatasetError(
            f"Ambiguous duplicate quad labels for {image.name}: "
            + ", ".join(str(candidate) for candidate in candidates)
        )
    return candidates[0] if candidates else None


def load_dual_quad_label(label_path, image_path):
    """Return actual pixel-coordinate polygons, or reject inconsistent input.

    Does not mark the polygons training-ready or claim their human accuracy.
    """
    label = Path(label_path)
    image = Path(image_path)
    try:
        record = json.loads(label.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DualQuadDatasetError(f"Cannot read saved quad JSON: {label}") from exc
    if not isinstance(record, dict) or record.get("schema") != "dual_contour_proposal_v1":
        raise DualQuadDatasetError(
            f"{label.name} is not TruScore dual_contour_proposal_v1; "
            "COCO JSON and other annotations require different import contracts"
        )
    if record.get("coordinate_frame") != "exported_rotated_image_pixels":
        raise DualQuadDatasetError("Quad coordinates are not in exported-image pixels")
    if record.get("image_file") != image.name:
        raise DualQuadDatasetError(
            f"Quad {label.name} belongs to {record.get('image_file')!r}, "
            f"not {image.name!r}. Import its matching exported JPEG."
        )
    width, height = record.get("image_width"), record.get("image_height")
    if (type(width) is not int or type(height) is not int
            or width <= 0 or height <= 0):
        raise DualQuadDatasetError("Missing/invalid recorded JPEG dimensions")
    if (record.get("segmentation_ground_truth") is not False
            or not isinstance(record.get("image_sha256"), str)
            or len(record["image_sha256"]) != 64):
        raise DualQuadDatasetError(
            "Quad proposal must declare unreviewed segmentation provenance and image SHA-256"
        )
    if not image.is_file():
        raise DualQuadDatasetError(f"Missing matching exported image: {image}")
    if hashlib.sha256(image.read_bytes()).hexdigest() != record["image_sha256"]:
        raise DualQuadDatasetError(
            f"JPEG hash mismatch: {image.name}. Select the exact exported JPEG, "
            "not the earlier source scan or a differently encoded copy."
        )
    try:
        with Image.open(image) as opened:
            if opened.size != (width, height):
                raise DualQuadDatasetError(
                    f"Quad dimensions {width}x{height} disagree with {image.name}"
                )
            opened.verify()
    except (OSError, ValueError) as exc:
        raise DualQuadDatasetError(f"Invalid exported JPEG: {image}") from exc

    annotations = record.get("annotations")
    if (not isinstance(annotations, list) or len(annotations) != 2
            or any(not isinstance(a, dict) for a in annotations)
            or [a.get("class_id") for a in annotations] != [0, 1]):
        raise DualQuadDatasetError(
            "Expected exactly two distinct ordered classes: 0=outer, 1=graphic"
        )
    quads = []
    for ann in annotations:
        if (ann.get("geometry_format") != "quad_v1"
                or ann.get("segmentation_ground_truth") is not False):
            raise DualQuadDatasetError("Unsupported or falsely approved quad geometry")
        try:
            quad = validate_quad(ann["vertices"])
        except (KeyError, TypeError, ValueError) as exc:
            raise DualQuadDatasetError(f"Invalid border quad: {exc}") from exc
        if not quad_inside_image(quad, width, height):
            raise DualQuadDatasetError("Border quad extends outside the exported image")
        quads.append(quad)
    if not all(quad_contains(quads[0], *pt) for pt in quads[1]):
        raise DualQuadDatasetError("Graphic-border vertices are outside physical card")
    return {
        "image_path": image, "label_path": label, "width": width, "height": height,
        "outer": quads[0], "graphic": quads[1],
        "human_reviewed": all(a.get("human_reviewed") is True for a in annotations),
        "segmentation_ground_truth": False,
        "training_ready": False,
        "source_schema": "dual_contour_proposal_v1",
    }



def convert_dual_quad_to_contour_v1(label_path, image_path, output_dir):
    """Create a native-pixel dual_contour_v1 sidecar from a validated quad proposal.

    The four source vertices are preserved exactly; no edge detail is invented.
    Existing valid dense sidecars are reused, and immutable output is created
    atomically. This preparation step never creates a review receipt or marks
    segmentation ground truth/training readiness.
    """
    from .dual_contour_ground_truth import (
        validate_dual_contour_record, load_dual_contour_record,
    )
    from .physical_card_identity import parse_physical_card_filename

    source = Path(label_path).resolve(strict=True)
    image = Path(image_path).resolve(strict=True)
    pair = load_dual_quad_label(source, image)
    source_record = json.loads(source.read_text(encoding="utf-8"))
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    image_digest = hashlib.sha256(image.read_bytes()).hexdigest()
    identity = parse_physical_card_filename(image.name)
    output_root = Path(output_dir).expanduser()
    output_root.mkdir(parents=True, exist_ok=True)

    # A previously prepared/manual dense sidecar is authoritative. Never
    # replace it merely because a source quad was imported again.
    existing_sidecar = find_dual_contour_for_image(image, output_root)
    if existing_sidecar is not None:
        return {"status": "existing", "path": existing_sidecar, "image": image}

    def component(name, class_id, vertices, reviewed):
        points = [[float(x), float(y)] for x, y in vertices]
        return {
            "name": name,
            "class_id": class_id,
            "status": "complete",
            "closed": True,
            "vertices": points,
            "corners": {
                "top_left": 0, "top_right": 1,
                "bottom_right": 2, "bottom_left": 3,
            },
            "side_arcs": {
                "top": [0, 1], "right": [1, 2],
                "bottom": [2, 3], "left": [3, 0],
            },
            "initialization_source": "quad_refinement",
            "human_reviewed": bool(reviewed),
        }

    annotations = source_record["annotations"]
    record = {
        "schema": "dual_contour_v1",
        "image_file": image.name,
        "image_width": pair["width"],
        "image_height": pair["height"],
        "image_sha256": image_digest,
        "source_image_sha256": source_record.get("source_image_sha256"),
        "source_annotation_sha256": source_digest,
        "coordinate_frame": "exported_rotated_image_pixels",
        "rotation_degrees": float(source_record.get("rotation_degrees", 0.0)),
        "face": identity["face"] if identity else "unknown",
        "physical_card_id": identity["physical_card_id"] if identity else None,
        "contours": [
            component("outer_border", 0, pair["outer"], annotations[0].get("human_reviewed") is True),
            component("graphic_border", 1, pair["graphic"], annotations[1].get("human_reviewed") is True),
        ],
        "segmentation_ground_truth": False,
        "training_ready": False,
    }
    validate_dual_contour_record(record, image)
    payload = (json.dumps(record, indent=2, sort_keys=True) + "\n").encode("utf-8")
    revision = hashlib.sha256(payload).hexdigest()[:16]
    output = output_root / f"{image.stem}.{revision}.json"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=output_root, prefix=".quad-conversion-", suffix=".tmp",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, output)
            status = "generated"
        except FileExistsError:
            # Same deterministic bytes already exist; validate before reuse.
            load_dual_contour_record(output, image)
            status = "existing"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    _remember_dual_contour_sidecar(image.name, output, output_root)
    return {"status": status, "path": output, "image": image}



_DUAL_CONTOUR_INDEX_CACHE = {}


def _dual_contour_index(root):
    """Cache sidecar filename indexing; validation remains image-specific."""
    directory = Path(root)
    if not directory.is_dir():
        return {}
    modified = directory.stat().st_mtime_ns
    key = str(directory.resolve())
    cached = _DUAL_CONTOUR_INDEX_CACHE.get(key)
    if cached is not None and cached["modified"] == modified:
        return cached["items"]
    items = {}
    for candidate in sorted(directory.glob("*.json")):
        try:
            record = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if (isinstance(record, dict)
                and record.get("schema") == "dual_contour_v1"
                and isinstance(record.get("image_file"), str)):
            items.setdefault(record["image_file"], []).append(candidate)
    _DUAL_CONTOUR_INDEX_CACHE[key] = {"modified": modified, "items": items}
    return items


def find_dual_contour_for_image(image_path, sidecar_dir, *, require_complete=False):
    """Find one valid dense sidecar for an exact exported image filename."""
    from .dual_contour_ground_truth import load_dual_contour_record
    from .physical_card_identity import parse_physical_card_filename

    image = Path(image_path)
    identity = parse_physical_card_filename(image.name)
    candidates = _dual_contour_index(sidecar_dir).get(image.name, [])
    matches = []
    for candidate in candidates:
        try:
            validated = load_dual_contour_record(candidate, image)
            if identity is not None:
                if (validated["physical_card_id"] not in (None, identity["physical_card_id"])
                        or validated["face"] not in ("unknown", identity["face"])):
                    continue
        except (OSError, ValueError, TypeError):
            continue
        matches.append((candidate, validated["geometry_complete"]))
    if len(matches) > 1:
        raise DualQuadDatasetError(
            f"Multiple valid dual_contour_v1 sidecars match {image.name}"
        )
    if not matches:
        return None
    path, complete = matches[0]
    return path if complete or not require_complete else None


def _remember_dual_contour_sidecar(image_name, sidecar, sidecar_dir):
    """Keep the in-process index current after this module atomically writes."""
    directory = Path(sidecar_dir)
    if not directory.is_dir():
        return
    key = str(directory.resolve())
    cached = _DUAL_CONTOUR_INDEX_CACHE.get(key)
    if cached is None:
        return
    items = cached["items"]
    items.setdefault(image_name, []).append(Path(sidecar))
    cached["modified"] = directory.stat().st_mtime_ns
