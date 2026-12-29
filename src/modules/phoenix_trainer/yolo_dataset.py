"""Deterministic, source-faithful COCO detection -> YOLO train/val adapter.

The source dataset is never altered. Every YOLO label comes from a verified
real COCO bbox; no aspect-ratio assumptions or fabricated card margins.
"""
import hashlib
import json
import random
import shutil
from pathlib import Path

from shared.dataset_tools.phoenix_contract import (
    validate_coco_detection_export,
)
from shared.dataset_tools.physical_card_identity import (
    parse_physical_card_filename,
)


def assign_yolo_card_splits(images, *, seed=42, validation_fraction=0.25):
    """Deterministic, leakage-safe train/val assignment for YOLO11s images.

    When every filename uses the strict ``NNNNNN_a/b`` physical-card scheme,
    all views of one physical card are assigned to the same split, so a front
    and its back can never fall on opposite sides of the cut. Fronts-only
    datasets (no strict scheme in play) keep the per-image assignment, where no
    shared card exists to leak. Mixed, missing, or duplicated card identity
    fails closed with an actionable recovery path.
    """
    if type(seed) is not int:
        raise ValueError("Split seed must be an integer")
    if not 0 < validation_fraction < 0.5:
        raise ValueError("Validation fraction must be between 0 and 0.5")
    if not isinstance(images, list) or not images:
        raise ValueError("A nonempty image list is required")

    parsed = [parse_physical_card_filename(image.get("file_name", ""))
              for image in images]
    strict_count = sum(1 for p in parsed if p is not None)

    if 0 < strict_count < len(images):
        raise ValueError(
            "Mixed physical-card identity: some filenames use the strict "
            "NNNNNN_a/b scheme (e.g. 000001_a.jpg) and others do not. Rename to "
            "one consistent scheme for a leakage-safe train/val split."
        )

    if strict_count == len(images):
        cards: dict = {}
        for image, p in zip(images, parsed):
            card = cards.setdefault(p["physical_card_id"], {})
            if p["side"] in card:
                raise ValueError(
                    f"Physical card {p['physical_card_id']} has more than one "
                    f"{p['side']} view ({image['file_name']}); a card may have at "
                    f"most one front and one back view."
                )
            card[p["side"]] = image["id"]
        card_ids = list(cards)
        if len(card_ids) < 2:
            raise ValueError(
                f"Inadequate physical-card groups: {len(card_ids)} distinct "
                "card(s) cannot form nonempty train and validation splits; add "
                "more physical cards."
            )
        # Hash ordering is stable across Python versions and independent of
        # input row order; whole-card assignment keeps every view together.
        ordered = sorted(
            card_ids,
            key=lambda cid: hashlib.sha256(
                f"{seed}:{cid}".encode("ascii")
            ).hexdigest(),
        )
        count_val_cards = max(1, round(len(ordered) * validation_fraction))
        count_val_cards = min(count_val_cards, len(ordered) - 1)
        val_cards = set(ordered[:count_val_cards])
        card_assignments = {
            cid: ("val" if cid in val_cards else "train") for cid in card_ids
        }
        val_ids = {
            image_id for cid in val_cards for image_id in cards[cid].values()
        }
        physical_card_count = len(card_ids)
    else:
        # No strict scheme in play (fronts-only / arbitrary names): each image
        # is its own group, so there is no shared card to leak. Byte-identical
        # to the historical per-image split for such datasets.
        order = list(range(len(images)))
        random.Random(seed).shuffle(order)
        count_val = max(1, round(len(images) * validation_fraction))
        val_ids = {images[i]["id"] for i in order[:count_val]}
        card_assignments = None
        physical_card_count = None

    image_assignments = {
        str(image["id"]): ("val" if image["id"] in val_ids else "train")
        for image in images
    }
    return {
        "val_ids": val_ids,
        "card_assignments": card_assignments,
        "image_assignments": image_assignments,
        "scheme": "strict_physical_card" if card_assignments is not None
                  else "per_image",
        "physical_card_count": physical_card_count,
    }


def prepare_yolo_detection_data(dataset_root, run_dir, *, seed=42,
                                validation_fraction=0.25):
    dataset_root, run_dir = Path(dataset_root), Path(run_dir)
    config = json.loads((dataset_root / "dataset_config.json").read_text(encoding="utf-8"))
    from shared.dataset_tools.phoenix_contract import resolve_handoff
    capability = resolve_handoff(config)
    if capability.trainer != "yolo11s":
        raise ValueError("Only explicit YOLO11s detection datasets are supported")
    data = validate_coco_detection_export(dataset_root, capability)
    images = sorted(data["images"], key=lambda item: item["file_name"])
    split_assignment = assign_yolo_card_splits(
        images, seed=seed, validation_fraction=validation_fraction)
    val_ids = split_assignment["val_ids"]

    destination = run_dir / "yolo_detection_data"
    if destination.exists():
        raise FileExistsError(f"Dataset preparation would overwrite {destination}")
    by_image = {}
    for ann in data["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    for image in images:
        split = "val" if image["id"] in val_ids else "train"
        name = image["file_name"]
        image_dir = destination / "images" / split
        label_dir = destination / "labels" / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dataset_root / "images" / name, image_dir / name)
        width, height = image["width"], image["height"]
        rows = []
        for ann in sorted(by_image[image["id"]], key=lambda x: x["category_id"]):
            x, y, w, h = ann["bbox"]
            coords = [(x+w/2)/width, (y+h/2)/height, w/width, h/height]
            rows.append(str(ann["category_id"]-1) + " " +
                        " ".join(f"{v:.12f}" for v in coords))
        (label_dir / f"{Path(name).stem}.txt").write_text(
            "\n".join(rows) + "\n", encoding="utf-8"
        )

    # JSON is a YAML 1.2 subset, so no extra parser dependency is needed.
    yaml_file = destination / "dataset.yaml"
    yaml_file.write_text(json.dumps({
        "path": str(destination.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(capability.class_names),
        "names": list(capability.class_names),
    }, indent=2), encoding="utf-8")

    # Persist the leakage-safe split boundary so the train/val assignment is
    # auditable and reproducible (bead m2u: disjoint groups + manifest).
    manifest_file = destination / "split_manifest.json"
    manifest_file.write_text(json.dumps({
        "schema": "truscore_yolo_physical_card_split_v1",
        "seed": int(seed),
        "validation_fraction": validation_fraction,
        "scheme": split_assignment["scheme"],
        "physical_card_count": split_assignment["physical_card_count"],
        "image_count": len(images),
        "train_images": len(images) - len(val_ids),
        "val_images": len(val_ids),
        "card_assignments": (
            {cid: sp for cid, sp in sorted(split_assignment["card_assignments"].items())}
            if split_assignment["card_assignments"] is not None else None
        ),
        "image_assignments": {
            key: value for key, value in sorted(split_assignment["image_assignments"].items())
        },
    }, indent=2), encoding="utf-8")
    return yaml_file, {
        "train_images": len(images)-len(val_ids),
        "val_images": len(val_ids),
        "class_names": list(capability.class_names),
        "seed": int(seed),
        "split_scheme": split_assignment["scheme"],
        "physical_card_count": split_assignment["physical_card_count"],
        "split_manifest": str(manifest_file),
    }
