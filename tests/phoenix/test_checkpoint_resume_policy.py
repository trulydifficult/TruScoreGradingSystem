"""Regression guard for CPU RNG tensors when restoring GPU training checkpoints.

The CI foundation environment deliberately does not install PyTorch. This test
guards the torch.load device policy; the full RNG resume path is verified on ROCm.
"""
import ast
from pathlib import Path


SOURCE = (
    Path(__file__).resolve().parents[2]
    / "src/modules/phoenix_trainer/trainers/base_trainer.py"
)


def test_resume_checkpoint_deserializes_on_cpu():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    load_method = next(
        method
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == "BaseTrainer"
        for method in node.body
        if isinstance(method, ast.FunctionDef) and method.name == "load_checkpoint"
    )
    loads = [
        node
        for node in ast.walk(load_method)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "torch"
        and node.func.attr == "load"
    ]
    assert len(loads) == 1
    map_location = next(
        kw.value for kw in loads[0].keywords if kw.arg == "map_location"
    )
    assert isinstance(map_location, ast.Constant)
    assert map_location.value == "cpu"


def test_resume_validates_critical_config_before_restoring_state():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "BaseTrainer")
    methods = {node.name: node for node in trainer.body if isinstance(node, ast.FunctionDef)}
    assert "validate_resume_compatibility" in methods
    validation = methods["validate_resume_compatibility"]
    keys = {
        node.value
        for node in ast.walk(validation)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    }
    assert {
        "optimizer", "learning_rate", "weight_decay", "lr_scheduler",
        "batch_size", "image_size", "precision", "input_channels",
        "target_channels", "model_key", "accumulation_steps", "seed", "epochs",
    } <= keys

    restore = methods["load_checkpoint"]
    calls = [
        node for node in ast.walk(restore)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "validate_resume_compatibility"
    ]
    assert len(calls) == 1
    first_state_restore = min(
        node.lineno for node in ast.walk(restore)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "load_state_dict"
    )
    assert calls[0].lineno < first_state_restore


def test_resume_rejects_checkpoints_without_saved_config():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    trainer = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "BaseTrainer")
    method = next(node for node in trainer.body
                  if isinstance(node, ast.FunctionDef)
                  and node.name == "validate_resume_compatibility")
    messages = [
        node.value for node in ast.walk(method)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    assert any("no saved training configuration" in message for message in messages)
