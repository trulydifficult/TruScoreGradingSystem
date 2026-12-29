"""Bead m2u: YOLO11s physical-card split leakage guard.

A physical card with more than one view (front + back) must never be split
across train/validation. The strict NNNNNN_a/b identity scheme is enforced
where it is in play; fronts-only datasets keep the historical per-image split
(no shared card can leak). Synthetic fixtures only — no operator data.
"""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.phoenix_trainer.yolo_dataset import (
    assign_yolo_card_splits,
    prepare_yolo_detection_data,
)

MULTI_VIEW = ["000001_a.jpg", "000001_b.jpg", "000002_a.jpg", "000002_b.jpg"]
FRONTS_ONLY = ["image001F.jpg", "image002F.jpg", "image003F.jpg", "image004F.jpg",
               "image092F.jpg", "image093F.jpg", "image094F.jpg"]


def _images(names, start=1):
    return [{"id": i, "file_name": name} for i, name in enumerate(names, start=start)]


def test_strict_split_groups_disjoint_cards():
    images = _images(MULTI_VIEW)
    split = assign_yolo_card_splits(images, seed=42)
    assert split["scheme"] == "strict_physical_card"
    assert split["physical_card_count"] == 2
    cards = split["card_assignments"]
    assert set(cards) == {"000001", "000002"}
    # Every view of a card lands in the same split (disjoint groups).
    id_to_name = {str(img["id"]): img["file_name"] for img in images}
    for card in cards:
        views = [split["image_assignments"][iid]
                 for iid, name in id_to_name.items() if name.startswith(card)]
        assert len(views) == 2 and len(set(views)) == 1, f"card {card} views: {views}"


def test_strict_split_deterministic_and_input_order_independent():
    # Fixed id->filename mapping; only the list order differs between calls.
    name_to_id = {name: i for i, name in enumerate(MULTI_VIEW, start=1)}
    forward = assign_yolo_card_splits(
        [{"id": name_to_id[n], "file_name": n} for n in MULTI_VIEW], seed=42)
    backward = assign_yolo_card_splits(
        [{"id": name_to_id[n], "file_name": n} for n in reversed(MULTI_VIEW)], seed=42)
    assert forward["card_assignments"] == backward["card_assignments"]
    assert forward["image_assignments"] == backward["image_assignments"]


def test_strict_split_rejects_inadequate_groups():
    # One physical card (two views) cannot form nonempty train and val splits.
    with pytest.raises(ValueError, match="[Ii]nadequate"):
        assign_yolo_card_splits(_images(["000001_a.jpg", "000001_b.jpg"]), seed=42)


def test_strict_split_rejects_mixed_identity_scheme():
    with pytest.raises(ValueError, match="[Mm]ixed"):
        assign_yolo_card_splits(_images(["000001_a.jpg", "image001F.jpg"]), seed=42)


def test_strict_split_rejects_duplicate_side_for_one_card():
    with pytest.raises(ValueError, match="more than one"):
        assign_yolo_card_splits(_images(["000001_a.jpg", "000001_a.jpg"]), seed=42)


def test_fronts_only_keeps_historical_per_image_split():
    # Seven distinct fronts-only cards -> 5 train / 2 val, exactly as before.
    split = assign_yolo_card_splits(_images(FRONTS_ONLY), seed=42)
    assert split["scheme"] == "per_image"
    assert split["physical_card_count"] is None
    assert len(split["val_ids"]) == 2
    assert sum(v == "train" for v in split["image_assignments"].values()) == 5


def _write_coco(root, names, size=(100, 100)):
    """Build a minimal, valid box-only COCO export with the given filenames."""
    images_dir = root / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    categories = [{"id": 1, "name": "outer_border"}, {"id": 2, "name": "graphic_border"}]
    images, annotations = [], []
    ann_id = 1
    for image_id, name in enumerate(names, start=1):
        width, height = size
        Image.new("RGB", (width, height), (30, 60, 120)).save(images_dir / name)
        images.append({"id": image_id, "file_name": name,
                       "width": width, "height": height})
        for category_id in (1, 2):
            x, y, w, h = 10, 10, 20, 20
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": category_id,
                "bbox": [x, y, w, h], "area": w * h,
                "attributes": {"segmentation_ground_truth": False},
            })
            ann_id += 1
    (root / "annotations.json").write_text(json.dumps({
        "info": {"annotation_geometry": "axis_aligned_bbox",
                 "segmentation_ground_truth": False},
        "images": images,
        "annotations": annotations,
        "categories": categories,
    }))
    (root / "dataset_config.json").write_text(json.dumps({
        "dataset_type": "border_detection_2class",
        "pipeline": "YOLO11s Optimized",
        "model_key": "yolo11s",
        "model_architecture": "YOLO11s + C3k2 Blocks + Efficient Architecture",
    }))


def test_multi_view_card_stays_in_one_split_on_disk(tmp_path):
    source = tmp_path / "src"
    _write_coco(source, MULTI_VIEW)
    yaml, counts = prepare_yolo_detection_data(source, tmp_path / "run", seed=42)
    data_dir = yaml.parent

    train = {p.name for p in (data_dir / "images/train").glob("*.jpg")}
    val = {p.name for p in (data_dir / "images/val").glob("*.jpg")}
    assert train | val == set(MULTI_VIEW)
    assert not (train & val)
    for card in ("000001", "000002"):
        front, back = f"{card}_a.jpg", f"{card}_b.jpg"
        assert (front in train) == (back in train), f"card {card} leaked across train"
        assert (front in val) == (back in val), f"card {card} leaked across val"

    manifest = json.loads((data_dir / "split_manifest.json").read_text(encoding="utf-8"))
    assert manifest["scheme"] == "strict_physical_card"
    assert manifest["physical_card_count"] == 2
    assert set(manifest["card_assignments"].values()) == {"train", "val"}
    assert counts["split_scheme"] == "strict_physical_card"


def test_fronts_only_publish_still_splits(tmp_path):
    source = tmp_path / "src"
    _write_coco(source, FRONTS_ONLY)
    _, counts = prepare_yolo_detection_data(source, tmp_path / "run", seed=42)
    assert counts["split_scheme"] == "per_image"
    assert counts["train_images"] == 5
    assert counts["val_images"] == 2
