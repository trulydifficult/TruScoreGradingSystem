import ast
import json
import logging
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
PHOENIX = ROOT / "src/modules/phoenix_trainer"


def load_method(path, name, namespace):
    # Exercise the actual method without importing GUI or training dependencies.
    tree = ast.parse(path.read_text())
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


@pytest.mark.parametrize("swap_total,swap_used", [(0, 0), (100, 25)])
def test_host_memory_sampling(monkeypatch, tmp_path, swap_total, swap_used):
    values, overlays = {}, {}
    gui = SimpleNamespace(
        set_value=lambda tag, value: values.update({tag: value}),
        configure_item=lambda tag, **kw: overlays.update({tag: kw["overlay"]}),
        fit_axis_data=lambda tag: None,
    )
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(
        virtual_memory=lambda: SimpleNamespace(total=100, available=60),
        swap_memory=lambda: SimpleNamespace(total=swap_total, used=swap_used),
    ))
    method = load_method(PHOENIX / "phoenix_trainer_dpg.py", "_sample_system_memory",
                         dict(dpg=gui, deque=deque, datetime=datetime, json=json,
                              logger=logging.getLogger(__name__)))
    state = SimpleNamespace(_active_run_recorder=SimpleNamespace(run_dir=tmp_path))
    for _ in range(305):
        method(state)
    assert values["system_ram_bar"] == pytest.approx(0.4)
    assert values["system_swap_bar"] == pytest.approx(0.25 if swap_total else 0)
    assert len(state._system_memory_history) == 300
    assert len(values["system_ram_series"][0]) == 300
    records = (tmp_path / "system_memory_telemetry.jsonl").read_text().splitlines()
    assert len(records) == 305
    assert json.loads(records[-1])["ram_available_bytes"] == 60
    if not swap_total:
        assert overlays["system_swap_bar"] == "No swap configured"


def test_tensorboard_initialization_failure(monkeypatch, tmp_path):
    def fail(**kwargs):
        raise RuntimeError("incompatible protobuf")
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", SimpleNamespace(SummaryWriter=fail))
    method = load_method(PHOENIX / "utils/advanced_monitoring.py", "setup_tensorboard",
                         dict(logger=logging.getLogger(__name__)))
    state = SimpleNamespace(log_dir=tmp_path, experiment_name="test", tensorboard_writer=None)
    method(state)
    assert state.tensorboard_writer is None
