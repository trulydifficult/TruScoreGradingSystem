import json

from modules.phoenix_trainer.run_results_viewer import read_run_reports


def test_results_reader_preserves_artifacts(tmp_path):
    path = tmp_path / "test_metrics.json"
    path.write_text(json.dumps({"mean_dice": 0.91}))
    (tmp_path / "training_history.json").write_text("invalid")
    before = path.read_bytes()
    reports = read_run_reports(tmp_path)
    assert reports["test_metrics.json"]["mean_dice"] == 0.91
    assert "unavailable" in reports["training_history.json"]
    assert "unavailable" in reports["training_config.json"]
    assert "test_metrics.json" in reports["Artifacts"]
    assert path.read_bytes() == before


def test_hardware_history_handles_missing_and_interrupted_samples(tmp_path):
    import math
    from modules.phoenix_trainer.run_results_viewer import read_hardware_history, hardware_series

    assert read_hardware_history(tmp_path) == []
    samples = [
        {"sampled_at": "2026-12-11T20:00:00+00:00", "gpu_utilization_pct": 90, "vram_used_bytes": 4, "vram_total_bytes": 8, "temperatures_c": {"edge": 55}},
        {"sampled_at": "2026-12-11T20:01:00+00:00", "gpu_utilization_pct": None, "vram_total_bytes": 0},
    ]
    path = tmp_path / "hardware_telemetry.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in samples) + "\n{")
    before = path.read_bytes()
    rows = read_hardware_history(tmp_path)
    assert len(rows) == 2
    x, y = hardware_series(rows, "vram_percent")
    assert x == [0, 1]
    assert y[0] == 50 and math.isnan(y[1])
    assert hardware_series(rows, "temperature:edge")[1][0] == 55
    assert math.isnan(hardware_series(rows, "gpu_utilization_pct")[1][1])
    assert path.read_bytes() == before
