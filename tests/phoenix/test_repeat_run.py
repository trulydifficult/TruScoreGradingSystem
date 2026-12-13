import json
import pytest
from modules.phoenix_trainer import repeat_run


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "completed" / "cards"
    root.mkdir(parents=True)
    for name in ("images", "masks"):
        (root / name).mkdir()
        (root / name / "sample").write_text("payload")
    for name in ("annotations.json", "split_manifest.json", "mask_manifest.json"):
        (root / name).write_text("{}")
    (root / "dataset_contract.json").write_text(json.dumps(dict(training_ready=True, split_ready=True, segmentation_ground_truth=True)))
    (root / "dataset_config.json").write_text(json.dumps(dict(model_key="dual_contour_unet", training_config={"epochs": 5}, training_configuration_approved=True, approved_training_config={"epochs": 5})))
    (root / "training_run.json").write_text("{}")
    return root


def test_repeat_jobs_are_independent(source, tmp_path, monkeypatch):
    monkeypatch.setattr(repeat_run, "validate_reviewed_payload", lambda path: 3)
    pending = tmp_path / "pending"
    original = (source / "dataset_config.json").read_bytes()
    a = repeat_run.clone_reviewed_job(source, pending)
    b = repeat_run.clone_reviewed_job(source, pending)
    assert a != b
    config = json.loads((a / "dataset_config.json").read_text())
    assert config["training_config"] == {"epochs": 5}
    assert config["training_configuration_approved"] is False
    assert "approved_training_config" not in config
    assert config["image_count"] == 3
    assert not (a / "training_run.json").exists()
    assert (source / "dataset_config.json").read_bytes() == original


def test_invalid_copy_never_published(source, tmp_path, monkeypatch):
    def reject(path):
        raise ValueError("invalid mask")
    monkeypatch.setattr(repeat_run, "validate_reviewed_payload", reject)
    pending = tmp_path / "pending"
    with pytest.raises(ValueError, match="invalid mask"):
        repeat_run.clone_reviewed_job(source, pending)
    assert list(pending.iterdir()) == []
