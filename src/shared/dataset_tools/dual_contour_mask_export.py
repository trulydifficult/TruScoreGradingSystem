"""Create true full-resolution dual-contour masks from reviewed source sidecars.

This module deliberately accepts neither YOLO boxes nor quad proposals. A
current annotation_review_v1 receipt must attest to the exact dual_contour_v1
sidecar and exported image before either independent mask is generated.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageDraw

from .annotation_review import AnnotationReviewError, validate_attestation
from .dual_contour_ground_truth import DualContourError, load_dual_contour_record
from .physical_card_identity import parse_physical_card_filename
from .dual_contour_split import DualContourSplitError, build_physical_card_split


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

    identity = parse_physical_card_filename(spec["image_path"].name)
    if identity is not None:
        if (validated["physical_card_id"] is not None
                and validated["physical_card_id"] != identity["physical_card_id"]):
            raise DualContourMaskExportError(
                "Sidecar physical_card_id conflicts with the validated image filename"
            )
        if validated["face"] not in {"unknown", identity["face"]}:
            raise DualContourMaskExportError(
                "Sidecar face conflicts with the validated image filename side"
            )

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
    outside = ImageChops.subtract(masks["graphic_border"], masks["outer_border"])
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
        "physical_card_id": (
            identity["physical_card_id"] if identity is not None
            else validated["physical_card_id"]
        ),
        "face": identity["face"] if identity is not None else validated["face"],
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


def export_reviewed_dual_contour_dataset(items, output_dir: str | Path, *, studio_project=None) -> dict:
    """Publish a self-contained immutable COCO dataset from reviewed sidecars.

    Each item is a mapping with candidate and review_record. Images are copied
    byte-for-byte; two binary PNG masks are written per image and the COCO JSON
    contains the corresponding independent polygon instances. Existing
    destination directories are never overwritten. Work is staged in a hidden
    sibling directory and published by one directory rename.
    """
    if not isinstance(items, (list, tuple)) or not items:
        raise DualContourMaskExportError("At least one reviewed image is required")
    destination = Path(output_dir).expanduser().resolve()
    if not destination.name or destination == destination.parent:
        raise DualContourMaskExportError("A dedicated dataset output directory is required")

    # Preflight every receipt and reject ambiguous filenames before creating
    # output. This pass holds no full-resolution masks in memory.
    seen_names = set()
    for index, item in enumerate(items):
        if not isinstance(item, dict) or set(item) != {"candidate", "review_record"}:
            raise DualContourMaskExportError(
                f"Dataset item {index} must contain candidate and review_record"
            )
        candidate = item["candidate"]
        if not isinstance(candidate, dict) or candidate.get("kind") != "dual_contour_v1":
            raise DualContourMaskExportError(
                f"Dataset item {index} is not a dual_contour_v1 sidecar"
            )
        try:
            spec = validate_attestation(item["review_record"], candidate)
            record = load_dual_contour_record(spec["annotation_path"], spec["image_path"])
        except (AnnotationReviewError, DualContourError, OSError, ValueError) as exc:
            raise DualContourMaskExportError(
                f"Dataset item {index} failed reviewed-source preflight: {exc}"
            ) from exc
        if not record["geometry_complete"]:
            raise DualContourMaskExportError(
                f"Dataset item {index} does not contain both complete contours"
            )
        name_key = spec["image_path"].name.casefold()
        if name_key in seen_names:
            raise DualContourMaskExportError(
                f"Duplicate exported image filename in dataset: {spec['image_path'].name}"
            )
        seen_names.add(name_key)

    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / ("." + destination.name + ".publish.lock")
    try:
        lock_stream = lock_path.open("x", encoding="utf-8")
    except FileExistsError as exc:
        raise DualContourMaskExportError(
            f"Another dataset publication is active or a stale lock exists: {lock_path}"
        ) from exc

    staging = None
    try:
        if destination.exists():
            raise DualContourMaskExportError(
                f"Refusing to overwrite an existing dataset: {destination}"
            )
        staging = Path(tempfile.mkdtemp(
            prefix="." + destination.name + ".staging-",
            dir=str(destination.parent),
        ))
        images_dir = staging / "images"
        outer_masks_dir = staging / "masks" / "outer_border"
        graphic_masks_dir = staging / "masks" / "graphic_border"
        images_dir.mkdir(parents=True)
        outer_masks_dir.mkdir(parents=True)
        graphic_masks_dir.mkdir(parents=True)

        coco_images = []
        coco_annotations = []
        mask_manifest = []
        categories = [
            {"id": 1, "name": "outer_border", "supercategory": "card_border"},
            {"id": 2, "name": "graphic_border", "supercategory": "card_border"},
        ]

        for index, item in enumerate(items, start=1):
            fragment = build_reviewed_dual_contour_instances(
                item["candidate"], item["review_record"],
                image_id=index, annotation_id_start=(index - 1) * 2 + 1,
            )
            image_name = fragment["image"]["file_name"]
            source_image = Path(item["candidate"]["image_path"]).resolve(strict=True)
            copied_image = images_dir / image_name
            shutil.copy2(source_image, copied_image)
            copied_digest = hashlib.sha256(copied_image.read_bytes()).hexdigest()
            if copied_digest != fragment["image"]["sha256"]:
                raise DualContourMaskExportError(
                    f"Exported image changed during publication: {image_name}"
                )

            mask_paths = {}
            for component, mask, target_dir in (
                ("outer_border", fragment["masks"]["outer_border"], outer_masks_dir),
                ("graphic_border", fragment["masks"]["graphic_border"], graphic_masks_dir),
            ):
                mask_name = image_name + ".png"
                mask_path = target_dir / mask_name
                mask.save(mask_path, format="PNG", optimize=False)
                mask_paths[component] = str(mask_path.relative_to(staging))

            image_record = dict(fragment["image"])
            image_record["file_name"] = str(Path("images") / image_name)
            coco_images.append(image_record)
            coco_annotations.extend(fragment["annotations"])
            mask_manifest.append({
                "image_id": index,
                "image_file": image_record["file_name"],
                "masks": mask_paths,
                "annotation_sha256": fragment["provenance"]["annotation_sha256"],
                "review_record_sha256": fragment["provenance"]["review_record_sha256"],
            })

        coco = {
            "info": {
                "description": "TruScore reviewed dual-contour segmentation dataset",
                "version": "1.0",
                "source_schema": "dual_contour_v1",
                "annotation_geometry": "reviewed_native_pixel_contours",
                "mask_rasterization": "Pillow polygon fill at native resolution with rounded source vertices",
                "segmentation_ground_truth": True,
                "training_ready": False,
            },
            "licenses": [],
            "images": coco_images,
            "annotations": coco_annotations,
            "categories": categories,
        }
        annotation_path = staging / "annotations.json"
        annotation_path.write_text(
            json.dumps(coco, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "mask_manifest.json").write_text(
            json.dumps(mask_manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        annotation_digest = hashlib.sha256(annotation_path.read_bytes()).hexdigest()

        # Persist the leakage-safe split alongside the immutable labels. A
        # draft export may still be useful before enough correctly identified
        # physical cards exist, but it cannot enter Phoenix until this succeeds.
        split_manifest = None
        split_block_reason = None
        try:
            split_manifest = build_physical_card_split(coco_images)
            split_path = staging / "split_manifest.json"
            split_path.write_text(
                json.dumps(split_manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        except DualContourSplitError as exc:
            split_block_reason = str(exc)

        # Keep the COCO summary aligned with the authoritative dataset contract.
        coco["info"]["training_ready"] = split_manifest is not None
        annotation_path.write_text(
            json.dumps(coco, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        annotation_digest = hashlib.sha256(annotation_path.read_bytes()).hexdigest()

        dataset_contract = {
            "schema": "truscore_dataset_contract_v1",
            "task": "semantic_segmentation",
            "dataset_type": "dual_contour_segmentation",
            "input": {
                "modality": "rgb",
                "channels": 3,
                "color_space": "RGB",
                "resolution": "native",
                "image_root": "images",
            },
            "targets": {
                "encoding": "two_independent_binary_masks",
                "channels": 2,
                "components": ["outer_border", "graphic_border"],
                "mask_root": "masks",
                "mask_manifest": "mask_manifest.json",
            },
            "annotations": "annotations.json",
            "split_manifest": "split_manifest.json" if split_manifest else None,
            "split_ready": split_manifest is not None,
            "split_block_reason": split_block_reason,
            "physical_card_grouping": True,
            "photometric_stereo": {
                "available": False,
                "required": False,
                "note": "RGB-only task; multimodal datasets declare additional modalities separately.",
            },
            "segmentation_ground_truth": True,
            "training_ready": split_manifest is not None,
            "training_readiness_reason": (
                "RGB dual-contour Phoenix trainer is registered; dataset can be queued."
                if split_manifest else
                "A valid physical-card-grouped train/validation/test split is not available: "
                + str(split_block_reason)
            ),
        }
        if studio_project is not None:
            from .phoenix_contract import project_snapshot, resolve_handoff
            if resolve_handoff(studio_project).model_key != "dual_contour_unet":
                raise DualContourMaskExportError("Reviewed masks require an RGB dual-contour project")
            dataset_contract["studio_project"] = project_snapshot(studio_project)
        (staging / "dataset_contract.json").write_text(
            json.dumps(dataset_contract, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        if destination.exists():
            raise DualContourMaskExportError(
                f"Refusing to overwrite an existing dataset: {destination}"
            )
        os.rename(staging, destination)
        staging = None
        return {
            "output_dir": destination,
            "annotation_file": destination / "annotations.json",
            "image_count": len(coco_images),
            "annotation_count": len(coco_annotations),
            "mask_count": len(mask_manifest) * 2,
            "annotations_sha256": annotation_digest,
            "split_ready": split_manifest is not None,
            "split_block_reason": split_block_reason,
            "split_manifest": destination / "split_manifest.json" if split_manifest else None,
            "dataset_contract": destination / "dataset_contract.json",
            "segmentation_ground_truth": True,
            "training_ready": split_manifest is not None,
        }
    except DualContourMaskExportError:
        raise
    except Exception as exc:
        raise DualContourMaskExportError(
            f"Could not publish reviewed dual-contour dataset: {exc}"
        ) from exc
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
        lock_stream.close()
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def discover_reviewed_dual_contour_items(
    images, annotation_root: str | Path
) -> list[dict]:
    """Resolve one unambiguous current reviewed sidecar for every input image.

    Sidecars are indexed by their recorded exact exported image filename.
    The matching receipt name is derived from the sidecar's full content hash,
    matching Annotation Studio's immutable review-receipt storage convention.
    If more than one valid reviewed revision exists for an image, selection is
    deliberately refused rather than guessing which geometry the operator
    intended to train on.
    """
    image_paths = [Path(value).resolve(strict=True) for value in images]
    if not image_paths:
        raise DualContourMaskExportError("No images were supplied for review discovery")
    root = Path(annotation_root).expanduser().resolve()
    sidecar_dir = root / "dual_contour_ground_truth"
    review_dir = root / "annotation_reviews" / "dual_contour_v1"
    if not sidecar_dir.is_dir():
        raise DualContourMaskExportError(
            f"Dense contour sidecar directory is missing: {sidecar_dir}"
        )

    by_image_name = {}
    for sidecar in sorted(sidecar_dir.glob("*.json")):
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if (isinstance(record, dict)
                and record.get("schema") == "dual_contour_v1"
                and isinstance(record.get("image_file"), str)):
            by_image_name.setdefault(record["image_file"], []).append(sidecar)

    seen_names = set()
    resolved_items = []
    for image in image_paths:
        name_key = image.name.casefold()
        if name_key in seen_names:
            raise DualContourMaskExportError(
                f"Duplicate input image filename: {image.name}"
            )
        seen_names.add(name_key)
        sidecars = by_image_name.get(image.name, [])
        if not sidecars:
            raise DualContourMaskExportError(
                f"No dual_contour_v1 sidecar matches exact image filename: {image.name}"
            )

        approved = []
        rejected = []
        for sidecar in sidecars:
            annotation_digest = hashlib.sha256(sidecar.read_bytes()).hexdigest()
            receipt_path = review_dir / (
                sidecar.stem + "." + annotation_digest[:16] + ".review.json"
            )
            if not receipt_path.is_file():
                rejected.append(f"{sidecar.name}: no matching review receipt")
                continue
            candidate = {
                "kind": "dual_contour_v1",
                "annotation_path": str(sidecar),
                "image_path": str(image),
            }
            try:
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                validate_attestation(receipt, candidate)
            except (OSError, UnicodeDecodeError, json.JSONDecodeError,
                    AnnotationReviewError, DualContourError, ValueError) as exc:
                rejected.append(f"{sidecar.name}: {exc}")
                continue
            approved.append({
                "candidate": candidate,
                "review_record": receipt,
            })

        if len(approved) != 1:
            if len(approved) > 1:
                raise DualContourMaskExportError(
                    f"Multiple reviewed sidecar revisions match {image.name}; "
                    "select one explicitly before export"
                )
            detail = "; ".join(rejected) if rejected else "no valid review receipt"
            raise DualContourMaskExportError(
                f"No current reviewed dense contour is available for {image.name}: {detail}"
            )
        resolved_items.append(approved[0])

    return resolved_items
