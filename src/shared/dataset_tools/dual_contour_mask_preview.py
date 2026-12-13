"""Unreviewed native-resolution mask previews for Dataset Studio Verification.

Preview masks are visual inspection artifacts only. They do not create review
receipts, certify segmentation ground truth, or make a dataset trainable.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

from .dual_contour_ground_truth import load_dual_contour_record
from .dual_quad_dataset import find_dual_contour_for_image


class DualContourMaskPreviewError(ValueError):
    """A source contour cannot safely produce a preview mask."""


def _render_preview(width: int, height: int, vertices) -> Image.Image:
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).polygon(
        [(round(float(x)), round(float(y))) for x, y in vertices], fill=255
    )
    if mask.getbbox() is None:
        raise DualContourMaskPreviewError("Contour rasterized to an empty mask")
    return mask


def _save_create_if_absent(mask: Image.Image, destination: Path) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix="." + destination.name + ".",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        mask.save(temporary, format="PNG", optimize=False)
        try:
            # A hard link publishes atomically and never replaces an existing
            # preview created by another operation.
            os.link(temporary, destination)
            return True
        except FileExistsError:
            return False
    finally:
        temporary.unlink(missing_ok=True)


def generate_dual_contour_preview_masks(
    image_paths, annotation_root: str | Path
) -> dict:
    """Generate two preview masks per valid sidecar without review gating.

    Files are stored separately from final dataset exports and are never
    overwritten. Existing masks are reused only when their native dimensions
    match the validated source image.
    """
    root = Path(annotation_root)
    sidecar_root = root / "dual_contour_ground_truth"
    preview_root = root / "dual_contour_mask_previews"
    summary = {
        "generated": 0, "existing": 0, "skipped": 0, "invalid": 0,
        "masks_generated": 0, "masks_existing": 0, "items": [],
    }
    for raw_path in image_paths:
        image_path = Path(raw_path)
        try:
            sidecar = find_dual_contour_for_image(image_path, sidecar_root)
            if sidecar is None:
                summary["skipped"] += 1
                summary["items"].append({
                    "image": image_path.name, "status": "skipped",
                    "reason": "No unique matching dual_contour_v1 sidecar",
                })
                continue
            record = load_dual_contour_record(sidecar, image_path)
            if not record["geometry_complete"]:
                raise DualContourMaskPreviewError(
                    "Both outer and graphic contours must be complete"
                )
            components = (
                ("outer_border", record["contours"][0]),
                ("graphic_border", record["contours"][1]),
            )
            generated = existing = 0
            for name, contour in components:
                destination = preview_root / name / (image_path.name + ".png")
                if destination.exists():
                    try:
                        with Image.open(destination) as saved:
                            if saved.mode != "L" or saved.size != (
                                record["width"], record["height"]
                            ):
                                raise DualContourMaskPreviewError(
                                    f"Existing {name} preview has invalid mode or dimensions: {destination}"
                                )
                            saved.verify()
                    except (OSError, ValueError) as exc:
                        raise DualContourMaskPreviewError(
                            f"Existing {name} preview is invalid and was preserved: {exc}"
                        ) from exc
                    existing += 1
                    continue
                mask = _render_preview(
                    record["width"], record["height"], contour["vertices"]
                )
                if _save_create_if_absent(mask, destination):
                    generated += 1
                else:
                    existing += 1
            summary["masks_generated"] += generated
            summary["masks_existing"] += existing
            if generated:
                summary["generated"] += 1
                status = "generated"
            else:
                summary["existing"] += 1
                status = "existing"
            summary["items"].append({
                "image": image_path.name, "status": status,
                "generated": generated, "existing": existing,
            })
        except Exception as exc:
            summary["invalid"] += 1
            summary["items"].append({
                "image": image_path.name, "status": "invalid",
                "reason": str(exc),
            })
    return summary
