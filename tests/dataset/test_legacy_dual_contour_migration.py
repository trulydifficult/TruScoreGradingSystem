import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.legacy_dual_contour_migration import (  # noqa: E402
    LegacyDualContourMigrationError,
    inspect_reviewed_export,
    migrate_reviewed_export,
    propose_identity_mapping,
    validate_identity_mapping,
)


def _make_legacy_export(root: Path) -> Path:
    source = root / "legacy-reviewed"
    (source / "images").mkdir(parents=True)
    (source / "masks" / "outer_border").mkdir(parents=True)
    (source / "masks" / "graphic_border").mkdir(parents=True)
    images = []
    manifest = []
    annotations = []
    for image_id, number in enumerate((41, 42, 43), 1):
        name = f"Test{number:03d}.jpg"
        image_bytes = f"image-{number}".encode()
        (source / "images" / name).write_bytes(image_bytes)
        outer = source / "masks" / "outer_border" / f"{name}.png"
        graphic = source / "masks" / "graphic_border" / f"{name}.png"
        outer.write_bytes(b"outer")
        graphic.write_bytes(b"graphic")
        images.append({
            "id": image_id,
            "file_name": f"images/{name}",
            "width": 10,
            "height": 10,
            "sha256": hashlib.sha256(image_bytes).hexdigest(),
            "physical_card_id": None,
            "face": "unknown",
        })
        annotations.extend([
            {"id": image_id * 2 - 1, "image_id": image_id},
            {"id": image_id * 2, "image_id": image_id},
        ])
        manifest.append({
            "image_id": image_id,
            "image_file": f"images/{name}",
            "masks": {
                "outer_border": f"masks/outer_border/{name}.png",
                "graphic_border": f"masks/graphic_border/{name}.png",
            },
        })
    (source / "annotations.json").write_text(
        json.dumps({"info": {"training_ready": False}, "images": images, "annotations": annotations}),
        encoding="utf-8",
    )
    (source / "mask_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (source / "dataset_contract.json").write_text(json.dumps({
        "schema": "truscore_dataset_contract_v1",
        "dataset_type": "dual_contour_segmentation",
        "input": {"modality": "rgb", "channels": 3},
        "targets": {"encoding": "two_independent_binary_masks", "mask_manifest": "mask_manifest.json"},
        "segmentation_ground_truth": True,
        "training_ready": False,
        "split_ready": False,
        "split_block_reason": "Image 1 has no valid six-digit physical_card_id",
    }), encoding="utf-8")
    return source


def test_test_name_suggestion_is_explicit_and_preserves_front_only_identity(tmp_path):
    source = _make_legacy_export(tmp_path)
    report = inspect_reviewed_export(source)
    assert report["image_count"] == 3
    assert report["unresolved_identity_count"] == 3
    assert report["split_ready"] is False

    proposal = propose_identity_mapping(source, "fronts_only")
    assert [row["proposed_filename"] for row in proposal] == [
        "000041_a.jpg", "000042_a.jpg", "000043_a.jpg"
    ]
    assert all(row["confidence"] == "numeric Test### suggestion" for row in proposal)


def test_migration_writes_separate_training_ready_copy_and_preserves_source(tmp_path):
    source = _make_legacy_export(tmp_path)
    before = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*") if path.is_file()
    }
    mapping = propose_identity_mapping(source, "fronts_only")
    destination = tmp_path / "canonical-training-copy"
    result = migrate_reviewed_export(source, destination, mapping, collection_mode="fronts_only")

    assert result["training_ready"] is True
    assert [path.name for path in sorted((destination / "images").iterdir())] == [
        "000041_a.jpg", "000042_a.jpg", "000043_a.jpg"
    ]
    contract = json.loads((destination / "dataset_contract.json").read_text())
    assert contract["split_ready"] is True
    assert contract["training_ready"] is True
    assert (destination / "split_manifest.json").is_file()
    assert (destination / "identity_manifest.json").is_file()
    annotations = json.loads((destination / "annotations.json").read_text())
    assert [row["physical_card_id"] for row in annotations["images"]] == [
        "000041", "000042", "000043"
    ]
    assert [row["face"] for row in annotations["images"]] == ["front"] * 3
    mask_manifest = json.loads((destination / "mask_manifest.json").read_text())
    assert mask_manifest[0]["masks"]["outer_border"].endswith("000041_a.jpg.png")

    after = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in source.rglob("*") if path.is_file()
    }
    assert after == before
    assert not (source / "split_manifest.json").exists()


def test_mapping_rejects_duplicate_physical_card_faces_and_incomplete_rows(tmp_path):
    source = _make_legacy_export(tmp_path)
    proposal = propose_identity_mapping(source, "fronts_only")
    proposal[1]["proposed_filename"] = "000041_a.jpg"
    with pytest.raises(LegacyDualContourMigrationError, match="Duplicate canonical filename"):
        validate_identity_mapping(source, proposal)

    with pytest.raises(LegacyDualContourMigrationError, match="exactly 3 image rows"):
        validate_identity_mapping(source, proposal[:2])
