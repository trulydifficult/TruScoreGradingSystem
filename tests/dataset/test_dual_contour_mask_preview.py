from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.dual_contour_mask_preview import (  # noqa: E402
    generate_dual_contour_preview_masks,
)


def _source(tmp_path):
    image = tmp_path / "sample-card.jpg"
    Image.new("RGB", (100, 120), "white").save(image, quality=95)
    annotations = tmp_path / "annotations"
    sidecars = annotations / "dual_contour_ground_truth"
    sidecars.mkdir(parents=True)
    digest = hashlib.sha256(image.read_bytes()).hexdigest()

    def contour(name, class_id, left, top, right, bottom):
        return {
            "name": name,
            "class_id": class_id,
            "status": "complete",
            "closed": True,
            "vertices": [[left, top], [right, top], [right, bottom], [left, bottom]],
            "corners": {
                "top_left": 0, "top_right": 1,
                "bottom_right": 2, "bottom_left": 3,
            },
            "side_arcs": {
                "top": [0, 1], "right": [1, 2],
                "bottom": [2, 3], "left": [3, 0],
            },
            "initialization_source": "manual_trace",
            "human_reviewed": False,
        }

    record = {
        "schema": "dual_contour_v1",
        "image_file": image.name,
        "image_width": 100,
        "image_height": 120,
        "image_sha256": digest,
        "source_image_sha256": None,
        "coordinate_frame": "exported_rotated_image_pixels",
        "rotation_degrees": 0.0,
        "face": "unknown",
        "physical_card_id": None,
        "contours": [
            contour("outer_border", 0, 10, 10, 90, 110),
            contour("graphic_border", 1, 30, 30, 70, 90),
        ],
        "segmentation_ground_truth": False,
        "training_ready": False,
    }
    (sidecars / "sample-card.json").write_text(
        json.dumps(record), encoding="utf-8"
    )
    return image, annotations


def test_preview_masks_are_native_resolution_and_do_not_create_review_receipts(tmp_path):
    image, annotations = _source(tmp_path)
    result = generate_dual_contour_preview_masks([image], annotations)

    assert result["generated"] == 1
    assert result["masks_generated"] == 2
    preview_root = annotations / "dual_contour_mask_previews"
    for component in ("outer_border", "graphic_border"):
        path = preview_root / component / (image.name + ".png")
        with Image.open(path) as mask:
            assert mask.mode == "L"
            assert mask.size == (100, 120)
            assert set(mask.getdata()) == {0, 255}
    assert not (annotations / "annotation_reviews").exists()


def test_preview_generation_is_idempotent_and_preserves_existing_masks(tmp_path):
    image, annotations = _source(tmp_path)
    first = generate_dual_contour_preview_masks([image], annotations)
    path = (
        annotations / "dual_contour_mask_previews"
        / "outer_border" / (image.name + ".png")
    )
    original = path.read_bytes()

    second = generate_dual_contour_preview_masks([image], annotations)

    assert first["masks_generated"] == 2
    assert second["masks_generated"] == 0
    assert second["masks_existing"] == 2
    assert path.read_bytes() == original


def test_partial_contours_are_inspectable_but_cannot_unlock_masks(tmp_path):
    from shared.dataset_tools.dual_quad_dataset import find_dual_contour_for_image
    image, root = _source(tmp_path)
    folder = root / "dual_contour_ground_truth"
    file = folder / "sample-card.json"
    record = json.loads(file.read_text())
    record["contours"][1].update(status="partial", closed=False, side_arcs={})
    file.write_text(json.dumps(record))
    assert find_dual_contour_for_image(image, folder) == file
    assert find_dual_contour_for_image(image, folder, require_complete=True) is None
