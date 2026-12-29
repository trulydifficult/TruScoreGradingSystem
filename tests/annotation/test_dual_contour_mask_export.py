from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.annotation_review import save_attestation  # noqa: E402
from shared.dataset_tools.dual_contour_mask_export import (  # noqa: E402
    DualContourMaskExportError,
    build_reviewed_dual_contour_instances,
    discover_reviewed_dual_contour_items,
    export_reviewed_dual_contour_dataset,
)


def _contour(name, class_id, x0, y0, x1, y1):
    return {
        "name": name, "class_id": class_id, "status": "complete",
        "closed": True,
        "vertices": [
            [x0, y0], [(x0 + x1) / 2, y0 - 1], [x1, y0],
            [x1 + 1, (y0 + y1) / 2], [x1, y1],
            [(x0 + x1) / 2, y1 + 1], [x0, y1],
            [x0 - 1, (y0 + y1) / 2],
        ],
        "corners": {
            "top_left": 0, "top_right": 2,
            "bottom_right": 4, "bottom_left": 6,
        },
        "side_arcs": {
            "top": [0, 2], "right": [2, 4],
            "bottom": [4, 6], "left": [6, 0],
        },
        "initialization_source": "manual_trace", "human_reviewed": False,
    }


def _reviewed_candidate(tmp_path, image_name="card-front.jpg", physical_card_id="card-000001"):
    tmp_path.mkdir(parents=True, exist_ok=True)
    image = tmp_path / image_name
    Image.new("RGB", (120, 120), "white").save(image, quality=95)
    record = {
        "schema": "dual_contour_v1",
        "image_file": image.name,
        "image_width": 120,
        "image_height": 120,
        "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "source_image_sha256": "a" * 64,
        "coordinate_frame": "exported_rotated_image_pixels",
        "rotation_degrees": 0.0,
        "face": "front",
        "physical_card_id": physical_card_id,
        "contours": [
            _contour("outer_border", 0, 10, 10, 110, 110),
            _contour("graphic_border", 1, 35, 35, 85, 85),
        ],
        "segmentation_ground_truth": False,
        "training_ready": False,
    }
    annotation = tmp_path / "dual_contour_ground_truth" / "card-front.json"
    annotation.parent.mkdir()
    annotation.write_text(json.dumps(record, indent=2), encoding="utf-8")
    candidate = {
        "kind": "dual_contour_v1",
        "annotation_path": str(annotation),
        "image_path": str(image),
    }
    receipt_path = save_attestation(
        candidate, "operator", ("outer_border", "graphic_border")
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    return candidate, receipt, annotation, image


def test_reviewed_contours_generate_two_independent_native_resolution_masks(tmp_path):
    candidate, receipt, annotation, image = _reviewed_candidate(tmp_path)
    result = build_reviewed_dual_contour_instances(
        candidate, receipt, image_id=7, annotation_id_start=21
    )

    outer = result["masks"]["outer_border"]
    graphic = result["masks"]["graphic_border"]
    assert outer.size == graphic.size == (120, 120)
    assert set(outer.getdata()) == {0, 255}
    assert set(graphic.getdata()) == {0, 255}
    assert outer.getbbox() == (9, 9, 112, 112)
    assert graphic.getbbox() == (34, 34, 87, 87)
    assert sum(graphic.getdata()) < sum(outer.getdata())

    assert result["image"]["id"] == 7
    assert result["image"]["sha256"] == hashlib.sha256(image.read_bytes()).hexdigest()
    assert [item["category_id"] for item in result["annotations"]] == [1, 2]
    assert [item["id"] for item in result["annotations"]] == [21, 22]
    assert all(item["iscrowd"] == 0 for item in result["annotations"])
    assert all(item["attributes"]["segmentation_ground_truth"] is True
               for item in result["annotations"])
    assert all(item["attributes"]["annotation_sha256"] ==
               hashlib.sha256(annotation.read_bytes()).hexdigest()
               for item in result["annotations"])
    assert all(item["attributes"]["review_receipt_validated"] is True
               for item in result["annotations"])
    assert result["provenance"]["segmentation_ground_truth"] is True


def test_mask_export_rejects_stale_sidecar_or_image_review(tmp_path):
    candidate, receipt, _, image = _reviewed_candidate(tmp_path)
    Image.new("RGB", (120, 120), "black").save(image, quality=95)
    with pytest.raises(DualContourMaskExportError, match="preflight failed"):
        build_reviewed_dual_contour_instances(candidate, receipt)


def test_mask_export_rejects_quad_proposals_and_other_annotation_kinds(tmp_path):
    candidate, receipt, _, _ = _reviewed_candidate(tmp_path)
    candidate["kind"] = "dual_contour_proposal_v1"
    with pytest.raises(DualContourMaskExportError, match="Only dual_contour_v1"):
        build_reviewed_dual_contour_instances(candidate, receipt)


def test_mask_export_preserves_independent_coco_polygon_geometry(tmp_path):
    candidate, receipt, _, _ = _reviewed_candidate(tmp_path)
    result = build_reviewed_dual_contour_instances(candidate, receipt)
    outer, graphic = result["annotations"]
    assert outer["segmentation"] != graphic["segmentation"]
    assert len(outer["segmentation"][0]) == 16
    assert len(graphic["segmentation"][0]) == 16
    assert outer["bbox"][2] > graphic["bbox"][2]
    assert outer["area"] > graphic["area"]
    assert result["categories"] == [
        {"id": 1, "name": "outer_border", "supercategory": "card_border"},
        {"id": 2, "name": "graphic_border", "supercategory": "card_border"},
    ]


def test_dataset_export_publishes_images_coco_instances_and_two_png_masks(tmp_path):
    candidate, receipt, _, source_image = _reviewed_candidate(tmp_path)
    output = tmp_path / "published-dual-contour-dataset"
    result = export_reviewed_dual_contour_dataset(
        [{"candidate": candidate, "review_record": receipt}], output
    )

    assert result["image_count"] == 1
    assert result["annotation_count"] == 2
    assert result["mask_count"] == 2
    assert result["segmentation_ground_truth"] is True
    assert result["training_ready"] is False
    assert result["split_ready"] is False
    assert (output / "dataset_contract.json").is_file()
    contract = json.loads((output / "dataset_contract.json").read_text(encoding="utf-8"))
    assert contract["task"] == "semantic_segmentation"
    assert contract["input"]["channels"] == 3
    assert contract["targets"]["channels"] == 2
    assert contract["split_ready"] is False
    assert (output / "images" / source_image.name).read_bytes() == source_image.read_bytes()

    coco = json.loads((output / "annotations.json").read_text(encoding="utf-8"))
    assert coco["info"]["segmentation_ground_truth"] is True
    assert coco["info"]["training_ready"] is False
    assert coco["images"][0]["file_name"] == "images/card-front.jpg"
    assert [item["category_id"] for item in coco["annotations"]] == [1, 2]
    assert all(item["segmentation"] for item in coco["annotations"])

    manifest = json.loads((output / "mask_manifest.json").read_text(encoding="utf-8"))
    masks = manifest[0]["masks"]
    assert set(masks) == {"outer_border", "graphic_border"}
    for relative_path in masks.values():
        with Image.open(output / relative_path) as mask:
            assert mask.mode == "L"
            assert mask.size == (120, 120)
            assert set(mask.getdata()) == {0, 255}


def test_dataset_export_refuses_to_overwrite_existing_output(tmp_path):
    candidate, receipt, _, _ = _reviewed_candidate(tmp_path)
    output = tmp_path / "existing-dataset"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")

    with pytest.raises(DualContourMaskExportError, match="Refusing to overwrite"):
        export_reviewed_dual_contour_dataset(
            [{"candidate": candidate, "review_record": receipt}], output
        )
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_dataset_export_rejects_duplicate_image_filenames_before_publication(tmp_path):
    first, first_receipt, _, _ = _reviewed_candidate(tmp_path / "first")
    second, second_receipt, _, _ = _reviewed_candidate(tmp_path / "second")
    output = tmp_path / "duplicate-dataset"

    with pytest.raises(DualContourMaskExportError, match="Duplicate exported image filename"):
        export_reviewed_dual_contour_dataset([
            {"candidate": first, "review_record": first_receipt},
            {"candidate": second, "review_record": second_receipt},
        ], output)
    assert not output.exists()
    assert not list(tmp_path.glob(".duplicate-dataset.staging-*"))


def test_review_discovery_resolves_exact_sidecar_and_receipt_storage_names(tmp_path):
    candidate, receipt, annotation, image = _reviewed_candidate(tmp_path)
    items = discover_reviewed_dual_contour_items([image], tmp_path)
    assert len(items) == 1
    assert Path(items[0]["candidate"]["annotation_path"]) == annotation
    assert items[0]["review_record"] == receipt


def test_review_discovery_rejects_missing_receipt(tmp_path):
    _, _, _, image = _reviewed_candidate(tmp_path)
    receipt_path = next((tmp_path / "annotation_reviews" / "dual_contour_v1").glob("*.json"))
    receipt_path.unlink()

    with pytest.raises(DualContourMaskExportError, match="no matching review receipt"):
        discover_reviewed_dual_contour_items([image], tmp_path)


def test_review_discovery_refuses_multiple_valid_reviewed_revisions(tmp_path):
    candidate, _, annotation, image = _reviewed_candidate(tmp_path)
    second_annotation = annotation.with_name("card-front.second-revision.json")
    second_annotation.write_bytes(annotation.read_bytes())
    second_candidate = dict(candidate)
    second_candidate["annotation_path"] = str(second_annotation)
    second_receipt_path = save_attestation(
        second_candidate, "operator", ("outer_border", "graphic_border")
    )
    assert second_receipt_path.is_file()

    with pytest.raises(DualContourMaskExportError, match="Multiple reviewed sidecar revisions"):
        discover_reviewed_dual_contour_items([image], tmp_path)


def test_export_derives_physical_card_identity_from_strict_filename(tmp_path):
    candidate, receipt, _, _ = _reviewed_candidate(
        tmp_path, image_name="000123_a.jpg", physical_card_id=None
    )
    result = build_reviewed_dual_contour_instances(candidate, receipt)
    assert result["image"]["physical_card_id"] == "000123"
    assert result["image"]["face"] == "front"


def test_export_rejects_filename_identity_conflicting_with_sidecar(tmp_path):
    candidate, receipt, _, _ = _reviewed_candidate(
        tmp_path, image_name="000123_b.jpg", physical_card_id="000999"
    )
    with pytest.raises(DualContourMaskExportError, match="physical_card_id conflicts"):
        build_reviewed_dual_contour_instances(candidate, receipt)



def test_dataset_export_persists_grouped_split_for_three_physical_cards(tmp_path):
    items = []
    for card_id in ("000001", "000002", "000003"):
        candidate, receipt, _, _ = _reviewed_candidate(
            tmp_path / card_id,
            image_name=f"{card_id}_a.jpg",
            physical_card_id=None,
        )
        items.append({"candidate": candidate, "review_record": receipt})

    output = tmp_path / "split-ready-dataset"
    result = export_reviewed_dual_contour_dataset(items, output)

    assert result["split_ready"] is True
    assert result["split_block_reason"] is None
    split = json.loads((output / "split_manifest.json").read_text(encoding="utf-8"))
    assert split["physical_card_count"] == 3
    assert split["image_count"] == 3
    assert {split["image_assignments"][str(i)] for i in (1, 2, 3)} == {
        "train", "validation", "test"
    }
    contract = json.loads((output / "dataset_contract.json").read_text(encoding="utf-8"))
    assert contract["split_manifest"] == "split_manifest.json"
    assert contract["split_ready"] is True
    assert contract["training_ready"] is True


def test_studio_reviewed_export_to_phoenix_queue_preserves_configuration(tmp_path, monkeypatch):
    """Real staged-copy preflight on three temporary reviewed cards. No training."""
    import logging
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    pytest.importorskip("torch")
    from modules.dataset_studio import dataset_studio as workspace
    from modules.phoenix_trainer.trainer_registry import resolve_trainer_kind, TrainerKind
    from modules.phoenix_trainer.phoenix_training_queue_standalone import PhoenixTrainingQueueApp
    from shared.dataset_tools.dual_contour_export_adapter import publish_dual_contour_dataset

    items = []
    for number in range(3):
        candidate, receipt, _, _ = _reviewed_candidate(
            tmp_path / str(number), image_name=f"{number+1:06d}_a.jpg", physical_card_id=None
        )
        items.append({"candidate": candidate, "review_record": receipt})
    config = {
        "name": "Reference cards", "dataset_type": "border_detection_2class",
        "pipeline": "High-Resolution RGB Dual-Contour Segmentation",
        "model_architecture": "Dual-Contour U-Net", "batch_size": 2,
        "requirements": ["Reviewed masks"], "training_config": {"epochs": 17},
        "image_paths": ["private"], "training_configuration_approved": True,
    }
    source = tmp_path / "reviewed"
    export_reviewed_dual_contour_dataset(items, source, studio_project=config)
    contract = (source / "dataset_contract.json").read_bytes()
    monkeypatch.setattr(workspace, "__file__", str(tmp_path / "src/modules/dataset_studio/dataset_studio.py"))
    # Queuing an older export from another workspace must use the export's own provenance.
    worker = workspace.DualContourQueueWorker(source, logging.getLogger(__name__),
                                             dict(config, name="Other project", batch_size=8))
    outputs, errors = [], []
    worker.failed.connect(errors.append)
    worker.succeeded.connect(outputs.append)
    worker.run()
    assert not errors
    assert len(outputs) == 1
    assert (source / "dataset_contract.json").read_bytes() == contract
    assert not (source / "dataset_config.json").exists()
    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    app.datasets = []
    app.load_dataset_info(Path(outputs[0]))
    job = app.datasets[0]
    assert job["name"] == config["name"]
    assert not app._configuration_ready(job)
    assert resolve_trainer_kind(job["model_type"], job["config"]) is TrainerKind.DUAL_CONTOUR_UNET
    saved = job["config"]
    assert saved["training_config"]["batch_size"] == 2
    assert saved["training_config"]["epochs"] == 17
    assert "precision" not in saved["training_config"]
    assert "augmentation" not in saved["training_config"]
    assert saved["studio_project"]["pipeline"] == config["pipeline"]
    assert "image_paths" not in saved["studio_project"]
    assert "training_configuration_approved" not in saved["studio_project"]
    assert saved["image_count"] == 3
    other = publish_dual_contour_dataset(items, config, tmp_path / "pending")
    direct = json.loads((other / "dataset_config.json").read_text())
    assert direct["training_config"] == saved["training_config"]
    assert direct["mask_count"] == direct["label_count"] == 6
