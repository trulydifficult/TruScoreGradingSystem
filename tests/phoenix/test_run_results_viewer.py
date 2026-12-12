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
