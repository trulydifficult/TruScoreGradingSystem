from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from modules.phoenix_trainer.training_configuration import (
    TrainingConfigurationError,
    get_trainer_capability,
    validate_training_configuration,
)
from modules.phoenix_trainer.trainers.dual_contour_unet_trainer import (
    DualContourPatchDataset,
)
from modules.phoenix_trainer.trainers.base_trainer import BaseTrainer


def _dual_config(**overrides):
    config = {
        "epochs": 20,
        "batch_size": 1,
        "image_size": 512,
        "learning_rate": 0.0001,
        "weight_decay": 0.01,
        "optimizer": "AdamW",
        "precision": "FP16",
        "lr_scheduler": "Cosine Annealing",
        "warmup_epochs": 2,
        "dropout": 0.0,
        "label_smoothing": 0.1,
        "augmentation": {
            "rotation": True,
            "flip": True,
            "color": True,
            "crop": False,
            "noise": False,
        },
        "early_stopping": True,
        "gradient_clipping": True,
        "grad_clip_norm": 1.0,
        "grad_accumulation": False,
        "accumulation_steps": 1,
        "save_best_only": False,
        "checkpoint_interval": 5,
        "seed": 42,
        "num_workers": 0,
    }
    config.update(overrides)
    return config


def test_dual_contour_contract_normalizes_effective_configuration():
    resolved = validate_training_configuration("dual_contour_unet", _dual_config())

    assert resolved["optimizer"] == "adamw"
    assert resolved["precision"] == "fp16"
    assert resolved["mixed_precision"] is True
    assert resolved["lr_scheduler"] == "cosine_annealing"
    assert resolved["warmup_start_factor"] == 0.1
    assert resolved["augmentation"]["crop"] is False


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"dropout": 0.1}, "dropout is unsupported"),
        ({"augmentation": {"crop": True}}, "random crop is not geometry-safe"),
        ({"warmup_epochs": 20}, "must be less than epochs"),
        ({"lr_scheduler": "One Cycle"}, "lr_scheduler"),
    ],
)
def test_dual_contour_contract_rejects_unimplemented_effects(overrides, message):
    with pytest.raises(TrainingConfigurationError, match=message):
        validate_training_configuration("dual_contour_unet", _dual_config(**overrides))


def test_other_trainer_contracts_fail_closed_on_ignored_advanced_settings():
    with pytest.raises(TrainingConfigurationError, match="warmup_epochs"):
        validate_training_configuration(
            "unet",
            {"optimizer": "adam", "warmup_epochs": 1, "epochs": 5},
        )
    with pytest.raises(TrainingConfigurationError, match="early_stopping"):
        validate_training_configuration(
            "detectron2",
            {"optimizer": "sgd", "early_stopping": True},
        )
    with pytest.raises(TrainingConfigurationError, match="save_best_only"):
        validate_training_configuration(
            "yolo11s",
            {"optimizer": "auto", "save_best_only": True},
        )
    with pytest.raises(TrainingConfigurationError, match="checkpoint_interval"):
        validate_training_configuration(
            "yolo11s",
            {"optimizer": "auto", "checkpoint_interval": 5},
        )


def test_vit_contract_accepts_settings_implemented_by_its_backend():
    resolved = validate_training_configuration(
        "vit",
        {
            "optimizer": "sgd",
            "dropout": 0.2,
            "label_smoothing": 0.1,
            "augmentation": {
                "rotation": True,
                "flip": True,
                "color": True,
                "crop": True,
                "noise": False,
            },
        },
    )
    assert resolved["dropout"] == 0.2
    assert resolved["label_smoothing"] == 0.1
    assert resolved["augmentation"]["crop"] is True


def test_capability_registry_declares_each_concrete_trainer():
    for kind in ("dual_contour_unet", "unet", "vit", "detectron2", "yolo11s"):
        assert get_trainer_capability(kind).kind == kind


def test_dual_contour_geometric_augmentation_keeps_masks_aligned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[8:24, 12:28, 0] = 255
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[8:24, 12:28] = 255
    image_path = tmp_path / "image.png"
    outer_path = tmp_path / "outer.png"
    graphic_path = tmp_path / "graphic.png"
    Image.fromarray(image).save(image_path)
    Image.fromarray(mask).save(outer_path)
    Image.fromarray(mask).save(graphic_path)

    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: torch.tensor(1))
    random_values = iter((torch.tensor(0.0), torch.tensor(0.0)))
    monkeypatch.setattr(torch, "rand", lambda *args, **kwargs: next(random_values))

    dataset = DualContourPatchDataset(
        [{"image": image_path, "masks": [outer_path, graphic_path], "size": (64, 64)}],
        patch_size=64,
        training=True,
        augmentation={"rotation": True, "flip": True},
    )
    image_tensor, target_tensor, valid = dataset[0]

    assert torch.equal(image_tensor[0] > 0.5, target_tensor[0] > 0.5)
    assert torch.equal(target_tensor[0], target_tensor[1])
    assert torch.all(valid == 1)


class _CheckpointPolicyTrainer(BaseTrainer):
    def __init__(self, config):
        self.saved_paths = []
        super().__init__(config)

    def load_dataset(self):
        return None

    def build_model(self):
        self.model = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.1)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda _epoch: 1.0
        )

    def train_epoch(self):
        self.optimizer.step()
        self.scheduler.step()
        return {"train_loss": 1.0, "learning_rate": 0.1}

    def validate(self):
        return {"val_loss": float(10 - self.current_epoch)}

    def save_checkpoint(self, filepath):
        self.saved_paths.append(Path(filepath).name)


@pytest.mark.parametrize(
    ("save_best_only", "expected_periodic"),
    [(True, []), (False, ["checkpoint_epoch_1.pth", "checkpoint_epoch_2.pth"])],
)
def test_save_best_only_controls_periodic_recovery_checkpoints(
    tmp_path: Path, save_best_only: bool, expected_periodic: list[str]
):
    trainer = _CheckpointPolicyTrainer(
        {
            "dataset_path": str(tmp_path),
            "output_dir": str(tmp_path / "output"),
            "epochs": 2,
            "batch_size": 1,
            "learning_rate": 0.1,
            "optimizer": "sgd",
            "advanced_monitoring": False,
            "early_stopping": False,
            "checkpoint_interval": 1,
            "save_best_only": save_best_only,
        }
    )
    trainer.train()

    periodic = [name for name in trainer.saved_paths if name.startswith("checkpoint_epoch_")]
    assert periodic == expected_periodic
    assert "best_model.pth" in trainer.saved_paths
    assert "final_model.pth" in trainer.saved_paths
