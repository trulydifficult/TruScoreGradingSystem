"""Create true full-resolution dual-contour masks from reviewed source sidecars.

This module deliberately accepts neither YOLO boxes nor quad proposals. A
current annotation_review_v1 receipt must attest to the exact dual_contour_v1
sidecar and exported image before either independent mask is generated.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .annotation_review import AnnotationReviewError, validate_attestation
from .dual_contour_ground_truth import DualContourError, load_dual_contour_record


class DualContourMaskExportError(ValueError):
    """Reviewed dual-contour source cannot be safely converted to masks."""


def _receipt_digest(record: dict) -> str:
    canonical = json.dumps(
        record, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _render_mask(width: int, height: int, vertices) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(
        [(round(x), round(y)) for x, y in vertices], fill=255
    )
    if mask.getbbox() is None:
        raise DualContourMaskExportError("A reviewed contour rasterized to an empty mask")
    return mask


def build_reviewed_dual_contour_instances(
    candidate: dict,
    review_record: dict,
    *,
    image_id: int = 1,
    annotation_id_start: int = 1,
) -> dict:
    """Build two independent binary masks and COCO polygon instances.

    The returned PIL masks are full native resolution. COCO polygon geometry
    retains the validated source vertices; area and bbox describe the actual
    rasterized mask. This function performs no file writes or data mutation.
    """
    if type(image_id) is not int or image_id <= 0:
        raise DualContourMaskExportError("image_id must be a positive integer")
    if type(annotation_id_start) is not int or annotation_id_start <= 0:
        raise DualContourMaskExportError("annotation_id_start must be a positive integer")
    if not isinstance(candidate, dict) or candidate.get("kind") != "dual_contour_v1":
        raise DualContourMaskExportError(
            "Only dual_contour_v1 source sidecars can produce segmentation masks"
        )

    try:
        spec = validate_attestation(review_record, candidate)
        validated = load_dual_contour_record(
            spec["annotation_path"], spec["image_path"]
        )
    except (AnnotationReviewError, DualContourError, OSError, ValueError) as exc:
        raise DualContourMaskExportError(
            f"Reviewed dense-contour preflight failed: {exc}"
        ) from exc

    if not validated["geometry_complete"]:
        raise DualContourMaskExportError(
            "Both outer and graphic contours must be complete before mask generation"
        )
    expected_components = ("outer_border", "graphic_border")
    if tuple(item["name"] for item in validated["contours"]) != expected_components:
        raise DualContourMaskExportError("Both independent semantic contours are required")

    annotation_digest = spec["annotation_sha256"]
    image_digest = spec["image_sha256"]
    receipt_digest = _receipt_digest(review_record)
    masks = {}
    annotations = []

    for offset, contour in enumerate(validated["contours"]):
        name = contour["name"]
        mask = _render_mask(
            validated["width"], validated["height"], contour["vertices"]
        )
        bounds = mask.getbbox()
        if bounds is None:
            raise DualContourMaskExportError(f"{name} mask has no foreground pixels")
        left, top, right, bottom = bounds
        area = mask.histogram()[255]
        if area <= 0:
            raise DualContourMaskExportError(f"{name} mask has zero pixel area")

        segmentation = [
            coordinate
            for point in contour["vertices"]
            for coordinate in (float(point[0]), float(point[1]))
        ]
        if len(segmentation) < 6:
            raise DualContourMaskExportError(f"{name} polygon has fewer than three vertices")

        masks[name] = mask
        annotations.append({
            "id": annotation_id_start + offset,
            "image_id": image_id,
            "category_id": contour["class_id"] + 1,
            "segmentation": [segmentation],
            "area": int(area),
            "bbox": [
                int(left), int(top), int(right - left), int(bottom - top)
            ],
            "iscrowd": 0,
            "attributes": {
                "semantic_component": name,
                "contour_vertex_count": len(contour["vertices"]),
                "geometry_source": "dual_contour_v1",
                "annotation_sha256": annotation_digest,
                "image_sha256": image_digest,
                "review_record_sha256": receipt_digest,
                "reviewer": review_record["reviewer"],
                "reviewed_at_utc": review_record["reviewed_at_utc"],
                "review_receipt_validated": True,
                "segmentation_ground_truth": True,
            },
        })

    # A structural polygon nesting check is not enough: verify the exact
    # rasterization used for training preserves graphic-inside-card pixels.
    outside = ImageChops.difference(masks["graphic_border"], masks["outer_border"])
    if outside.getbbox() is not None:
        raise DualContourMaskExportError(
            "Rasterized graphic mask extends outside the physical-card mask"
        )

    image_record = {
        "id": image_id,
        "file_name": spec["image_path"].name,
        "width": validated["width"],
        "height": validated["height"],
        "sha256": image_digest,
        "physical_card_id": validated["physical_card_id"],
        "face": validated["face"],
    }
    return {
        "image": image_record,
        "annotations": annotations,
        "masks": masks,
        "categories": [
            {"id": 1, "name": "outer_border", "supercategory": "card_border"},
            {"id": 2, "name": "graphic_border", "supercategory": "card_border"},
        ],
        "provenance": {
            "source_schema": "dual_contour_v1",
            "annotation_sha256": annotation_digest,
            "image_sha256": image_digest,
            "review_record_sha256": receipt_digest,
            "reviewer": review_record["reviewer"],
            "reviewed_at_utc": review_record["reviewed_at_utc"],
            "segmentation_ground_truth": True,
        },
    }
