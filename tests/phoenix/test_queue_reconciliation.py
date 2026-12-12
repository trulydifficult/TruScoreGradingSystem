import json
from pathlib import Path

from modules.phoenix_trainer.phoenix_training_queue_standalone import (
    PhoenixTrainingQueueApp,
)


def test_load_state_reconciles_preexisting_pending_dataset(tmp_path):
    pending = tmp_path / "pending"
    pending.mkdir()
    state_file = tmp_path / "queue_state.json"

    stale = pending / "stale_dataset"
    new_dataset = pending / "new_dataset"
    new_dataset.mkdir()
    (new_dataset / "dataset_config.json").write_text(
        json.dumps(
            {
                "dataset_name": "new_dataset",
                "dataset_type": "corner_quality_classification",
                "pipeline": "Vision Transformer",
                "priority": 1,
                "hardware_hint": "gpu",
                "image_count": 16,
            }
        ),
        encoding="utf-8",
    )

    completed_path = tmp_path / "completed" / "finished_dataset"
    state_file.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "id": 1,
                        "name": "stale_dataset",
                        "path": str(stale),
                        "status": "pending",
                    },
                    {
                        "id": 2,
                        "name": "finished_dataset",
                        "path": str(completed_path),
                        "status": "completed",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    app.datasets = []
    app.pending_dir = pending
    app.state_file = state_file
    app.update_queue_display = lambda: None

    app.load_queue_state()

    names = {dataset["name"] for dataset in app.datasets}
    assert "new_dataset" in names
    assert "finished_dataset" in names
    assert "stale_dataset" not in names

    discovered = next(
        dataset for dataset in app.datasets if dataset["name"] == "new_dataset"
    )
    assert Path(discovered["path"]).resolve() == new_dataset.resolve()
    assert discovered["status"] == "pending"


def test_dual_contour_dispatch_requires_exact_approved_settings():
    config = {"model_key": "dual_contour_unet", "training_config": {"epochs": 50}}
    job = {"config": config}
    ready = PhoenixTrainingQueueApp._configuration_ready
    assert not ready(job)
    config["training_configuration_approved"] = True
    config["approved_training_config"] = {"epochs": 50}
    assert ready(job)
    config["training_configuration_draft"] = {"epochs": 100}
    assert not ready(job)
    config.pop("training_configuration_draft")
    config["training_config"]["epochs"] = 100
    assert not ready(job)


def test_configuration_edit_persists_draft_without_changing_approved_settings(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    config = {"model_key": "dual_contour_unet", "training_config": {"epochs": 50},
              "approved_training_config": {"epochs": 50}, "training_configuration_approved": True}
    path = tmp_path / "dataset_config.json"
    path.write_text(json.dumps(config), encoding="utf-8")
    job = {"id": 1, "status": "pending", "path": str(tmp_path), "config": config}
    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    app.datasets = [job]
    app.save_queue_state = lambda: None
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)
    app._invalidate_configuration_edit(app_data=100, user_data=(1, "epochs"))
    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["training_config"]["epochs"] == 50
    assert persisted["training_configuration_draft"] == {"epochs": 100}
    assert not app._configuration_ready(job)
    job["status"] = "training"
    app._invalidate_configuration_edit(app_data=200, user_data=(1, "epochs"))
    assert json.loads(path.read_text(encoding="utf-8")) == persisted


def test_precision_choices_follow_verified_accelerator_capabilities():
    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    gpu = {"hardware_hint": "gpu"}
    assert app._supported_precisions(gpu) == []
    app.accelerator_capabilities = {
        "ready": True, "backend": "rocm", "fp32_compute": True,
        "fp16_compute": True, "bf16_compute": False,
    }
    assert app._supported_precisions(gpu) == ["fp32", "fp16"]
    app.accelerator_capabilities["bf16_compute"] = True
    assert app._supported_precisions(gpu) == ["fp32", "fp16", "bf16"]
    app.accelerator_capabilities["ready"] = False
    assert app._supported_precisions(gpu) == []
    assert app._supported_precisions({"hardware_hint": "cpu"}) == ["fp32"]
