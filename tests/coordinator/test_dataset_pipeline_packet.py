"""Check the generator against live registrations without creating a job or a project."""
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import dataset_pipeline_packet as helper


def test_inventory_and_drafts_cover_every_exact_pair():
    rows = helper.inventory()
    expected = {(dataset, name) for dataset, info in helper.DATASETS.items()
                for name in info["pipelines"]}
    assert {(dataset, name) for (dataset, _), (name, _) in rows.items()} == expected
    assert {cap for _, cap in rows.values() if cap} == set(helper.supported_handoffs())
    ids = set()
    for (dataset, key), (name, cap) in rows.items():
        result = helper.draft(dataset, key, name, cap)
        assert result["draft_only"]
        contract = result["contract"]
        assert contract["capability_id"] not in ids
        ids.add(contract["capability_id"])
        assert contract["pipeline"] == name
        assert contract["trainer"]["registry_key"] == (cap.trainer if cap else None)
        assert contract["publication_state"] in (None, "planned")
        assert contract["evidence"]["evaluation"] == "pending"
        assert not contract["evidence"]["source_tests"]
        for path in contract["owner_modules"].values():
            if path:
                assert (ROOT / path).is_file()
        for i, gate in enumerate(helper.GATES):
            brief = helper.packet(result, gate)
            deps = brief["Dependencies already complete"]
            assert not deps["verified_here"]
            assert deps["confirm_in_beads_before_advancing"] == list(helper.GATES)[:i]
            if cap is None:
                assert "Gap analysis only" in brief["Acceptance criteria"]
            for path in brief["Exact verification command"].split("-q ")[1].split():
                assert (ROOT / path).is_file()


def test_gate_order_matches_capability_map():
    lines = (ROOT / "project_brain/DATASET_PIPELINE_CAPABILITY_MAP.md").read_text().splitlines()
    assert list(helper.GATES) == [line.split("`")[1] for line in lines if line.startswith("| `")]


def cli(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "tools/dataset_pipeline_packet.py"), *args],
                          text=True, capture_output=True, cwd=ROOT, timeout=15)


def test_training_pair_cannot_transfer_to_another_dataset():
    result = cli("--pair", "yolo_11s_advanced", "yolo11s_optimized")
    assert result.returncode == 0
    record = yaml.safe_load(result.stdout)
    assert record["handoff"] is None
    assert record["contract"]["trainer"]["registry_key"] is None
    assert record["contract"]["annotation"]["label_types"] == []
    assert cli("--pair", "photometric_depth", "rgb_dual_contour").returncode != 0
    assert cli("--list", "--gate", "dataset-export").returncode != 0


def test_box_and_mask_routes_use_different_targets_and_metrics():
    def route(key):
        result = cli("--pair", "border_detection_2class", key)
        assert result.returncode == 0
        return yaml.safe_load(result.stdout)["contract"]
    box, mask = route("yolo11s_optimized"), route("rgb_dual_contour")
    assert box["annotation"]["label_types"] == ["axis_aligned_bbox"]
    assert mask["annotation"]["label_types"] == ["dual_contour_v1"]
    assert box["trainer"]["metrics"] != mask["trainer"]["metrics"]
    assert "m2u" in str(box["evidence"]["limitations"])
    assert "YOLO TXT" in box["conversion"]["input_schema"]


def test_no_unknown_or_duplicate_picker_identity(monkeypatch):
    monkeypatch.setitem(helper.PIPELINES, "Duplicate", next(iter(helper.PIPELINES.values())))
    with pytest.raises(ValueError, match="Duplicate picker model key"):
        helper.inventory()


def test_cli_prints_one_bounded_review_packet():
    result = cli("--pair", "centering_stations_24", "contour_station_regression", "--gate", "annotation-schema")
    assert result.returncode == 0
    brief = yaml.safe_load(result.stdout)
    assert brief["Capability pair"]["trainer"] is None
    assert "24" in brief["Why this gate matters"]
    assert "Read only" in brief["Allowed files"]
    assert "No registered handoff" in brief["Acceptance criteria"]
