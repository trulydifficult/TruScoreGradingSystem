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


def test_yolo11s_dispatch_requires_exact_approved_settings():
    config = {"model_key": "yolo11s", "training_config": {"epochs": 50}}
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


def test_yolo11s_rejects_invalid_training_configuration():
    config = {
        "model_key": "yolo11s",
        "training_config": {"epochs": 50, "optimizer": "adamw", "precision": "bf16"},
        "training_configuration_approved": True,
        "approved_training_config": {"epochs": 50, "optimizer": "adamw", "precision": "bf16"},
    }
    assert not PhoenixTrainingQueueApp._configuration_ready({"config": config})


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


def _queue_app(tmp_path, datasets):
    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    app.datasets = datasets
    app.selected_dataset_id = None
    app.active_dataset_id = None
    app.trainer_process = None
    app.queue_running = False
    app.pending_dir = tmp_path / "pending"
    app.completed_dir = tmp_path / "completed"
    app.failed_dir = tmp_path / "failed"
    app.state_file = tmp_path / "queue_state.json"
    for directory in (app.pending_dir, app.completed_dir, app.failed_dir):
        directory.mkdir(parents=True, exist_ok=True)
    app.events = []
    app._record_monitor_event = lambda event_type, message, **fields: app.events.append(
        {"event_type": event_type, "message": message, **fields}
    )
    app.update_queue_display = lambda: None
    return app


def test_withdrawal_is_persistent_and_does_not_modify_dataset(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job_dir = tmp_path / "pending" / "cards"
    job_dir.mkdir(parents=True)
    config_path = job_dir / "dataset_config.json"
    config_path.write_text(json.dumps({"dataset_name": "cards"}), encoding="utf-8")
    original_bytes = config_path.read_bytes()
    job = {
        "id": 1,
        "name": "cards",
        "path": str(job_dir),
        "status": "pending",
        "config": {"dataset_name": "cards"},
    }
    app = _queue_app(tmp_path, [job])
    app.selected_dataset_id = 1
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    assert app.remove_dataset() is True
    assert job["status"] == "withdrawn"
    assert job_dir.is_dir()
    assert config_path.read_bytes() == original_bytes
    assert app.events[-1]["event_type"] == "dataset_withdrawn"

    restarted = _queue_app(tmp_path, [])
    restarted.load_queue_state()
    assert len(restarted.datasets) == 1
    assert restarted.datasets[0]["status"] == "withdrawn"
    assert Path(restarted.datasets[0]["path"]) == job_dir

    assert restarted.restore_withdrawn_dataset(user_data=1) is True
    assert restarted.datasets[0]["status"] == "pending"
    assert config_path.read_bytes() == original_bytes


def test_active_job_cannot_be_withdrawn(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job = {"id": 7, "name": "active", "path": str(tmp_path / "active"), "status": "training"}
    app = _queue_app(tmp_path, [job])
    app.selected_dataset_id = 7
    app.active_dataset_id = 7
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    assert app.remove_dataset() is False
    assert job["status"] == "training"
    assert app.events[-1]["event_type"] == "withdrawal_blocked"


def test_withdrawal_rolls_back_when_queue_state_cannot_be_persisted(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job = {"id": 9, "name": "pending", "path": str(tmp_path / "pending"), "status": "pending"}
    app = _queue_app(tmp_path, [job])
    app.selected_dataset_id = 9
    app.save_queue_state = lambda: False
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    assert app.remove_dataset() is False
    assert job["status"] == "pending"
    assert "withdrawn_at" not in job
    assert "withdrawn_from_status" not in job
    assert app.events == []


def test_restart_reconciles_saved_training_job_with_completed_directory(tmp_path):
    active_path = tmp_path / "active" / "cards"
    completed_path = tmp_path / "completed" / "cards"
    completed_path.mkdir(parents=True)
    run_dir = tmp_path / "runs" / "run-1"
    run_dir.mkdir(parents=True)
    manifest = run_dir / "run.json"
    manifest.write_text(json.dumps({"ended_at": "2026-12-15T12:00:00+00:00"}), encoding="utf-8")
    (completed_path / "training_run.json").write_text(
        json.dumps({
            "run_id": "run-1",
            "run_dir": str(run_dir),
            "run_manifest": str(manifest),
        }),
        encoding="utf-8",
    )
    state_file = tmp_path / "queue_state.json"
    state_file.write_text(
        json.dumps({"datasets": [{
            "id": 1,
            "name": "cards",
            "path": str(active_path),
            "status": "training",
        }]}),
        encoding="utf-8",
    )

    app = _queue_app(tmp_path, [])
    app.load_queue_state()

    job = app.datasets[0]
    assert job["status"] == "completed"
    assert Path(job["path"]) == completed_path
    assert job["run_id"] == "run-1"
    assert job["run_dir"] == str(run_dir)
    assert job["completed_at"] == "2026-12-15T12:00:00+00:00"
    assert app.events[-1]["event_type"] == "terminal_job_reconciled"


def test_dispatch_skips_withdrawn_job_and_selects_next_approved_job(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    withdrawn = {"id": 1, "status": "withdrawn", "config": {}}
    approved = {"id": 2, "status": "pending", "config": {}}
    app = _queue_app(tmp_path, [withdrawn, approved])
    app.queue_running = True
    selected = []
    app._start_dataset = selected.append
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    app._dispatch_next_if_idle()

    assert selected == [approved]


def test_dispatch_skips_unapproved_dual_contour_job(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job = {
        "id": 1,
        "status": "pending",
        "config": {"model_key": "dual_contour_unet", "training_config": {"epochs": 50}},
    }
    app = _queue_app(tmp_path, [job])
    app.queue_running = True
    selected = []
    app._start_dataset = selected.append
    app.update_status_text = lambda: None
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    app._dispatch_next_if_idle()

    assert selected == []
    assert job["status"] == "pending"
    assert not any(
        event["event_type"] == "queue_idle"
        and event["message"] == "Queue has no remaining pending datasets."
        for event in app.events
    ), "Unapproved pending job must not be reported as 'no remaining pending datasets'"


def test_dispatch_skips_unapproved_yolo11s_job(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job = {
        "id": 1,
        "status": "pending",
        "config": {"model_key": "yolo11s", "training_config": {"epochs": 50}},
    }
    app = _queue_app(tmp_path, [job])
    app.queue_running = True
    selected = []
    app._start_dataset = selected.append
    app.update_status_text = lambda: None
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    app._dispatch_next_if_idle()

    assert selected == []
    assert job["status"] == "pending"
    assert not any(
        event["event_type"] == "queue_idle"
        and event["message"] == "Queue has no remaining pending datasets."
        for event in app.events
    ), "Unapproved pending YOLO11s job must not be reported as 'no remaining pending datasets'"


def test_dispatch_dispatches_approved_yolo11s_job(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    job = {
        "id": 1,
        "status": "pending",
        "config": {
            "model_key": "yolo11s",
            "training_config": {"epochs": 50},
            "training_configuration_approved": True,
            "approved_training_config": {"epochs": 50},
        },
    }
    app = _queue_app(tmp_path, [job])
    app.queue_running = True
    selected = []
    app._start_dataset = selected.append
    app.update_status_text = lambda: None
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    app._dispatch_next_if_idle()

    assert selected == [job]


def test_dispatch_skips_withdrawn_yolo11s_job(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue_module

    withdrawn = {
        "id": 1,
        "status": "withdrawn",
        "config": {"model_key": "yolo11s", "training_config": {"epochs": 50}},
    }
    approved = {
        "id": 2,
        "status": "pending",
        "config": {
            "model_key": "yolo11s",
            "training_config": {"epochs": 50},
            "training_configuration_approved": True,
            "approved_training_config": {"epochs": 50},
        },
    }
    app = _queue_app(tmp_path, [withdrawn, approved])
    app.queue_running = True
    selected = []
    app._start_dataset = selected.append
    app.update_status_text = lambda: None
    monkeypatch.setattr(queue_module.dpg, "does_item_exist", lambda tag: False)

    app._dispatch_next_if_idle()

    assert selected == [approved]
    assert withdrawn["status"] == "withdrawn"


def test_yolo_approval_only_accepts_displayed_valid_settings(tmp_path, monkeypatch):
    from modules.phoenix_trainer import phoenix_training_queue_standalone as queue

    app = PhoenixTrainingQueueApp.__new__(PhoenixTrainingQueueApp)
    path = tmp_path / "dataset_config.json"
    requested = {"batch_size": 8, "precision": "fp32"}
    config = {"model_key": "yolo11s", "dataset_type": "border_detection_2class",
              "pipeline": "YOLO11s Optimized", "training_config": requested}
    dataset = {"id": 1, "path": str(tmp_path), "status": "pending",
               "hardware_hint": "cpu", "config": config}
    app.datasets = [dataset]
    app.save_queue_state = app.update_queue_display = lambda: None
    monkeypatch.setattr(queue.dpg, "set_value", lambda *args: None)
    path.write_text(json.dumps(config))
    app._approve_yolo_configuration(user_data=(1, '{"batch_size": 3}', 42))
    assert not app._configuration_ready(dataset)
    assert json.loads(path.read_text()) == config
    requested["batch_size"] = 0
    path.write_text(json.dumps(config))
    app._approve_yolo_configuration(user_data=(1, json.dumps(requested), 42))
    assert json.loads(path.read_text()) == config
    requested["batch_size"] = 8
    path.write_text(json.dumps(config))
    app._approve_yolo_configuration(user_data=(1, json.dumps(requested), 42))
    assert app._configuration_ready(dataset)
    assert json.loads(path.read_text())["approved_training_config"] == requested
