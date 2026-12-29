"""Dual-contour annotation conversion and export adapter for Phoenix.

Bridges reviewed dual_contour_v1 source annotations to the exact dataset
layout the Dual-Contour U-Net trainer consumes (RGB images, two independent
binary masks, physical-card split, dataset contract).  Publishing is atomic:
the queue never observes a partially written dataset.

No training, no dataset mutation of the source project.
"""
from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from PIL import Image

from .phoenix_contract import (
    HandoffCapability,
    project_snapshot,
    resolve_handoff,
)
from .dual_contour_mask_export import (
    DualContourMaskExportError,
    export_reviewed_dual_contour_dataset,
)


class DualContourExportAdapterError(ValueError):
    """Dual-contour export cannot be safely validated or published."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_dual_contour_export(
    root: str | Path,
    capability: HandoffCapability,
) -> dict:
    """Validate a dual-contour export before publishing to Phoenix.

    Checks the dataset contract, split manifest, COCO annotations, mask
    manifest, image/mask presence and dimension agreement, and category
    alignment with the registered capability.  Returns the parsed COCO dict
    on success.
    """
    root = Path(root)

    required = (
        "dataset_contract.json",
        "split_manifest.json",
        "annotations.json",
        "mask_manifest.json",
    )
    for name in required:
        if not (root / name).is_file():
            raise DualContourExportAdapterError(
                f"Required dual-contour dataset file is missing: {name}"
            )

    # -- dataset contract ------------------------------------------------
    contract = json.loads((root / "dataset_contract.json").read_text(encoding="utf-8"))
    if contract.get("schema") != "truscore_dataset_contract_v1":
        raise DualContourExportAdapterError(
            f"Unsupported dataset contract schema: {contract.get('schema')!r}"
        )
    if contract.get("dataset_type") != "dual_contour_segmentation":
        raise DualContourExportAdapterError(
            f"Dataset contract type is {contract.get('dataset_type')!r}, "
            "expected 'dual_contour_segmentation'"
        )
    input_block = contract.get("input", {})
    if input_block.get("modality") != "rgb" or input_block.get("channels") != 3:
        raise DualContourExportAdapterError(
            "Dual-contour trainer requires three-channel RGB input"
        )
    targets = contract.get("targets", {})
    if targets.get("encoding") != "two_independent_binary_masks":
        raise DualContourExportAdapterError(
            "Dual-contour trainer requires two_independent_binary_masks encoding"
        )
    if contract.get("training_ready") is not True:
        raise DualContourExportAdapterError(
            "Dataset contract is not marked training_ready"
        )

    # -- split manifest ---------------------------------------------------
    split = json.loads((root / "split_manifest.json").read_text(encoding="utf-8"))
    if split.get("schema") != "truscore_physical_card_split_v1":
        raise DualContourExportAdapterError(
            f"Unsupported split manifest schema: {split.get('schema')!r}"
        )
    for split_name in ("train", "validation", "test"):
        block = split.get("splits", {}).get(split_name, {})
        if block.get("image_count", 0) < 1:
            raise DualContourExportAdapterError(
                f"Split '{split_name}' must contain at least one image"
            )

    # -- COCO annotations -------------------------------------------------
    coco = json.loads((root / "annotations.json").read_text(encoding="utf-8"))
    images = coco.get("images")
    annotations = coco.get("annotations")
    categories = coco.get("categories")
    if not isinstance(images, list) or not images:
        raise DualContourExportAdapterError("COCO must contain a nonempty images list")
    if not isinstance(annotations, list) or not annotations:
        raise DualContourExportAdapterError("COCO must contain a nonempty annotations list")
    if not isinstance(categories, list) or not categories:
        raise DualContourExportAdapterError("COCO must contain a nonempty categories list")

    expected_cats = list(enumerate(capability.class_names, start=1))
    actual_cats = [(c.get("id"), c.get("name")) for c in categories]
    if actual_cats != expected_cats:
        raise DualContourExportAdapterError(
            f"COCO categories {actual_cats} do not match capability {expected_cats}"
        )

    # -- mask manifest ----------------------------------------------------
    manifest = json.loads((root / "mask_manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise DualContourExportAdapterError("Mask manifest must be a nonempty list")

    images_by_id = {img["id"]: img for img in images}
    if len(images_by_id) != len(images):
        raise DualContourExportAdapterError("Duplicate image IDs in COCO")

    for row in manifest:
        if not isinstance(row, dict):
            raise DualContourExportAdapterError("Mask manifest row must be an object")
        image_id = row.get("image_id")
        if image_id not in images_by_id:
            raise DualContourExportAdapterError(
                f"Mask manifest references unknown image_id {image_id}"
            )
        image = images_by_id[image_id]
        image_path = root / image["file_name"]
        if not image_path.is_file():
            raise DualContourExportAdapterError(
                f"Missing exported image: {image['file_name']}"
            )
        with Image.open(image_path) as opened:
            opened.verify()
        with Image.open(image_path) as opened:
            if opened.size != (image["width"], image["height"]):
                raise DualContourExportAdapterError(
                    f"Image dimensions disagree with COCO: {image['file_name']}"
                )
        masks = row.get("masks")
        if not isinstance(masks, dict):
            raise DualContourExportAdapterError(
                f"Mask manifest row for image {image_id} has no masks mapping"
            )
        for component in capability.class_names:
            rel = masks.get(component)
            if not isinstance(rel, str) or not rel:
                raise DualContourExportAdapterError(
                    f"Missing mask path for {component} on image {image_id}"
                )
            mask_path = root / rel
            if not mask_path.is_file():
                raise DualContourExportAdapterError(
                    f"Missing mask file: {rel}"
                )
            with Image.open(mask_path) as opened:
                if opened.size != (image["width"], image["height"]):
                    raise DualContourExportAdapterError(
                        f"Mask dimensions disagree with image: {rel}"
                    )

    # -- split coverage ---------------------------------------------------
    assignments = split.get("image_assignments", {})
    expected_ids = {str(img_id) for img_id in images_by_id}
    if set(assignments) != expected_ids:
        raise DualContourExportAdapterError(
            "Split manifest must assign every exported image exactly once"
        )

    return coco


# ---------------------------------------------------------------------------
# Publish
# ---------------------------------------------------------------------------


def build_queue_config(project, image_count, job_id, export_name):
    """Map Studio identity to Phoenix's existing reviewed-mask wire format."""
    from modules.phoenix_trainer.training_configuration import validate_training_configuration

    cap = resolve_handoff(project)
    if cap.model_key != "dual_contour_unet":
        raise DualContourExportAdapterError("Reviewed masks require the RGB dual-contour model")
    opts = project.get("training_config", {})
    if not isinstance(opts, dict):
        raise ValueError("Training parameters must be a configuration object")
    hardware = str(project.get("hardware_hint", "gpu")).lower()
    if hardware not in {"gpu", "rocm", "cpu"}:
        raise ValueError(f"Unrecognized Phoenix hardware target: {hardware}")
    training = {
        "image_size": 512, "batch_size": int(project.get("batch_size", 1)),
        "epochs": 50, "learning_rate": 0.0001, "optimizer": "adamw",
        "weight_decay": 0.01, "checkpoint_interval": 5,
        "monitor_metric": "mean_dice", "monitor_mode": "max",
        **opts,
    }
    # Phoenix chooses hardware-dependent defaults in its configuration editor.
    # Validate only the supplied values here without injecting generic defaults.
    validated = validate_training_configuration(cap.model_key, training)
    return {
        "schema": "truscore_phoenix_dataset_config_v1",
        "dataset_name": project.get("name") or export_name,
        "unique_name": export_name, "queue_job_id": job_id,
        "studio_project": project_snapshot(project),
        "model_type": "Dual-Contour U-Net",
        "model_architecture": "Dual-Contour U-Net (RGB, two independent binary outputs)",
        "model_key": cap.model_key, "dataset_type": "dual_contour_segmentation",
        "pipeline": "Dual-Contour U-Net", "annotation_geometry": cap.annotation_geometry,
        "annotation_type": cap.annotation_type, "export_format": "dual_contour_masks",
        "input_channels": 3, "target_channels": 2, "input_modality": "rgb",
        "target_encoding": "two_independent_binary_masks",
        "split_manifest": "split_manifest.json", "image_count": image_count,
        "priority": 1, "hardware_hint": hardware,
        "export_source": "Dataset Studio reviewed dual-contour segmentation",
        "export_time": datetime.now().isoformat(),
        "training_config": {key: validated[key] for key in training},
    }


def publish_dual_contour_dataset(
    items: list[dict],
    project_config: dict,
    destination_root: str | Path,
) -> Path:
    """Publish a reviewed dual-contour dataset to the Phoenix training queue.

    Parameters
    ----------
    items : list of dicts, each with ``candidate`` and ``review_record``
        keys (the shape consumed by ``export_reviewed_dual_contour_dataset``).
    project_config : Dataset Studio project configuration dict.
    destination_root : root directory under which the queue's ``pending``
        sub-directory lives (or the direct target parent).

    Returns the path to the published dataset directory.
    """
    cap = resolve_handoff(project_config)
    if cap.trainer != "dual_contour_unet":
        raise DualContourExportAdapterError(
            "publish_dual_contour_dataset requires the dual_contour_unet "
            f"capability, got trainer={cap.trainer!r}"
        )

    if not isinstance(items, (list, tuple)) or not items:
        raise DualContourExportAdapterError(
            "At least one reviewed dual-contour item is required"
        )

    destination_root = Path(destination_root)
    destination_root.mkdir(parents=True, exist_ok=True)
    staging = destination_root.parent / "staging"
    staging.mkdir(parents=True, exist_ok=True)

    clean_name = re.sub(
        r"[^A-Za-z0-9_-]+", "_",
        str(project_config.get("name") or "Dataset"),
    ).strip("_")[:55] or "Dataset"
    identifier = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:10]
    name = f"{clean_name}_{identifier}"
    target = destination_root / name
    scratch = staging / name

    if target.exists() or scratch.exists():
        raise FileExistsError(f"Training dataset already exists: {name}")

    try:
        # 1. Export the reviewed dual-contour dataset (atomic internally).
        export_result = export_reviewed_dual_contour_dataset(items, scratch, studio_project=project_config)

        # 2. Validate the produced dataset against the capability contract.
        validate_dual_contour_export(scratch, cap)

        # 3. Build the Phoenix queue configuration.
        config = build_queue_config(project_config, export_result["image_count"], uuid4().hex, name)
        config["label_count"] = export_result["annotation_count"]
        config["mask_count"] = export_result["mask_count"]
        config_path = scratch / "dataset_config.json"
        with config_path.open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())

        # 4. Atomic move into the queue.
        os.replace(scratch, target)
        return target

    except BaseException:
        if scratch.exists():
            shutil.rmtree(scratch, ignore_errors=True)
        raise
