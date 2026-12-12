import json
from pathlib import Path

import pytest

from modules.phoenix_trainer import repeat_run, resume_run
from modules.phoenix_trainer.run_artifacts import dataset_structure_fingerprint


@pytest.fixture
def interrupted_parent(tmp_path, monkeypatch):
    source = tmp_path / "interrupted" / "cards"
    (source / "images").mkdir(parents=True)
    (source / "masks").mkdir()
    (source / "images" / "card.jpg").write_bytes(b"rgb-payload")
    (source / "masks" / "outer.png").write_bytes(b"outer-mask")
    (source / "masks" / "graphic.png").write_bytes(b"graphic-mask")
    (source / "dataset_contract.json").write_text(json.dumps({
        "schema": "truscore_dataset_contract_v1",
        "dataset_type": "dual_contour_segmentation",
        "training_ready": True,
        "split_ready": True,
        "segmentation_ground_truth": True,
    }), encoding="utf-8")
    for name in ("annotations.json", "split_manifest.json", "mask_manifest.json"):
        (source / name).write_text("{}", encoding="utf-8")
    dataset_config = {
        "dataset_name": "cards",
        "dataset_type": "dual_contour_segmentation",
        "pipeline": "Dual-Contour U-Net",
        "model_key": "dual_contour_unet",
        "hardware_hint": "gpu",
        "image_count": 1,
        "training_config": {"epochs": 5, "batch_size": 1},
        "training_configuration_approved": True,
        "approved_training_config": {"epochs": 5, "batch_size": 1},
    }
    (source / "dataset_config.json").write_text(
        json.dumps(dataset_config), encoding="utf-8"
    )

    run_dir = tmp_path / "training_runs" / "parent-run"
    run_dir.mkdir(parents=True)
    checkpoint_files = {
        "interrupted_model.pth": b"interruption-state",
        "best_model.pth": b"best-validation-state",
        "best_model_early_stop.pth": b"early-stop-weights",
    }
    for name, payload in checkpoint_files.items():
        (run_dir / name).write_bytes(payload)

    resolved = {
        "run_id": "parent-run",
        "run_dir": str(run_dir),
        "output_dir": str(run_dir),
        "dataset_path": str(source),
        "dataset_name": "cards",
        "model_type": "Dual-Contour U-Net",
        "model_key": "dual_contour_unet",
        "dataset_type": "dual_contour_segmentation",
        "epochs": 5,
        "batch_size": 1,
        "image_size": 512,
        "optimizer": "adamw",
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "precision": "bf16",
        "device": "cuda",
        "num_workers": 2,
        "early_stopping": True,
        "early_stopping_patience": 10,
        "early_stopping_min_delta": 0.001,
        "monitor_metric": "mean_dice",
        "monitor_mode": "max",
    }
    (run_dir / "training_config.json").write_text(
        json.dumps(resolved), encoding="utf-8"
    )
    (run_dir / "dataset_manifest.json").write_text(
        json.dumps({"fingerprint": dataset_structure_fingerprint(source)}),
        encoding="utf-8",
    )
    (run_dir / "environment.json").write_text(
        json.dumps({"source_revision": {"commit": "abc123", "branch": "test"}}),
        encoding="utf-8",
    )
    (run_dir / "run.json").write_text(
        json.dumps({
            "schema_version": 1,
            "run_id": "parent-run",
            "status": "interrupted",
            "checkpoint_schema_version": 2,
            "run_dir": str(run_dir),
            "dataset_fingerprint": dataset_structure_fingerprint(source),
            "resolved_training_config": resolved,
            "artifacts": {"files": [{"path": name} for name in checkpoint_files]},
        }),
        encoding="utf-8",
    )
    (source / "training_run.json").write_text(
        json.dumps({
            "run_id": "parent-run",
            "run_dir": str(run_dir),
            "run_manifest": str(run_dir / "run.json"),
            "training_config": str(run_dir / "training_config.json"),
        }),
        encoding="utf-8",
    )

    monkeypatch.setattr(repeat_run, "validate_reviewed_payload", lambda path: 3)
    return source, run_dir, checkpoint_files


def test_resume_stages_distinct_approved_job_and_preserves_parent(
    interrupted_parent, tmp_path
):
    source, run_dir, checkpoint_files = interrupted_parent
    parent_snapshot = {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in source.rglob("*") if path.is_file()
    }
    checkpoint_snapshot = {
        name: (run_dir / name).read_bytes() for name in checkpoint_files
    }

    pending = tmp_path / "pending"
    first = resume_run.create_resume_job(source, pending)
    second = resume_run.create_resume_job(source, pending)

    assert first != second
    assert first.parent == pending
    assert (first / "images" / "card.jpg").read_bytes() == b"rgb-payload"
    assert not (first / "training_run.json").exists()
    assert (first / "recovery_request.json").is_file()

    config = json.loads((first / "dataset_config.json").read_text())
    training = config["training_config"]
    assert config["training_configuration_approved"] is True
    assert config["approved_training_config"] == training
    assert "training_configuration_draft" not in config
    assert training["epochs"] == 5
    assert training["monitor_metric"] == "mean_dice"
    assert training["monitor_mode"] == "max"
    assert training["output_dir"] == str(run_dir.parent)
    assert training["resume_from"] == str(run_dir / "interrupted_model.pth")
    assert training["resume_checkpoint_sha256"]
    assert training["resume_best_checkpoint_sha256"]

    recovery = resume_run.validate_resume_request(first)
    assert recovery["lineage"]["parent_run_id"] == "parent-run"
    child_run_dir = tmp_path / "new-run"
    child_run_dir.mkdir()
    copied = resume_run.copy_parent_best_checkpoints(recovery, child_run_dir)
    assert set(copied) == {"best_model.pth", "best_model_early_stop.pth"}
    assert copied["best_model.pth"].read_bytes() == checkpoint_snapshot["best_model.pth"]
    assert copied["best_model_early_stop.pth"].read_bytes() == checkpoint_snapshot["best_model_early_stop.pth"]

    after_parent = {
        path.relative_to(source).as_posix(): path.read_bytes()
        for path in source.rglob("*") if path.is_file()
    }
    assert after_parent == parent_snapshot
    assert {
        name: (run_dir / name).read_bytes() for name in checkpoint_files
    } == checkpoint_snapshot


def test_resume_rejects_non_interrupted_parent(interrupted_parent, tmp_path):
    source, run_dir, _ = interrupted_parent
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["status"] = "completed"
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Only interrupted runs"):
        resume_run.create_resume_job(source, tmp_path / "pending")


def test_resume_rejects_changed_parent_dataset(interrupted_parent, tmp_path):
    source, _, _ = interrupted_parent
    (source / "masks" / "outer.png").write_bytes(b"modified-mask")
    with pytest.raises(ValueError, match="fingerprint"):
        resume_run.create_resume_job(source, tmp_path / "pending")


def test_resume_rejects_checkpoint_digest_change_after_staging(
    interrupted_parent, tmp_path
):
    source, run_dir, _ = interrupted_parent
    child = resume_run.create_resume_job(source, tmp_path / "pending")
    (run_dir / "interrupted_model.pth").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        resume_run.validate_resume_request(child)


def test_failed_payload_validation_never_publishes_resume_job(
    interrupted_parent, tmp_path, monkeypatch
):
    source, _, _ = interrupted_parent

    def reject(_):
        raise ValueError("mask contract failed")

    monkeypatch.setattr(repeat_run, "validate_reviewed_payload", reject)
    pending = tmp_path / "pending"
    with pytest.raises(ValueError, match="mask contract failed"):
        resume_run.create_resume_job(source, pending)
    assert not pending.exists() or list(pending.iterdir()) == []


def test_queue_owns_a_distinct_resume_action():
    root = Path(__file__).resolve().parents[2]
    source = (root / "src/modules/phoenix_trainer/phoenix_training_queue_standalone.py").read_text()
    tree = __import__("ast").parse(source)
    app = next(node for node in tree.body
               if isinstance(node, __import__("ast").ClassDef)
               and node.name == "PhoenixTrainingQueueApp")
    methods = {node.name: node for node in app.body if isinstance(node, __import__("ast").FunctionDef)}
    resume_text = __import__("ast").unparse(methods["_resume_interrupted_job"])
    repeat_text = __import__("ast").unparse(methods["_clone_completed_job"])
    assert "create_resume_job" in resume_text
    assert "clone_reviewed_job" not in resume_text
    assert "clone_reviewed_job" in repeat_text
    assert "Resume Interrupted Run" in source


def test_trainer_worker_validates_recovery_before_training_dispatch():
    root = Path(__file__).resolve().parents[2]
    source = (root / "src/modules/phoenix_trainer/phoenix_trainer_dpg.py").read_text()
    tree = __import__("ast").parse(source)
    app = next(node for node in tree.body
               if isinstance(node, __import__("ast").ClassDef)
               and node.name == "PhoenixTrainer")
    method = next(node for node in app.body
                  if isinstance(node, __import__("ast").FunctionDef)
                  and node.name == "_train_job")
    text = __import__("ast").unparse(method)
    assert text.index("validate_resume_request") < text.index("self.create_trainer")
    assert text.index("copy_parent_best_checkpoints") < text.index("self.create_trainer")
    assert "lineage=lineage" in text


def test_resume_rejects_checkpoint_schema_from_older_trainer(interrupted_parent, tmp_path):
    source, run_dir, _ = interrupted_parent
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["checkpoint_schema_version"] = 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported schema"):
        resume_run.create_resume_job(source, tmp_path / "pending")
