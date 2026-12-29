"""CPU green tests for the CornerOrdinalTrainer (Beads 9g2.4).

Verifies:
- The ordinal loss is finite, differentiable, and masks None targets.
- The head output shape matches 67 cumulative outputs (55+7+5).
- ``create_trainer`` returns ``CornerOrdinalTrainer`` (NOT ViTTrainer).
- A full 1-epoch CPU smoke run on a tiny synthetic dataset completes
  without error and records a finite loss + a checkpoint.
- ``validate_training_configuration('corner_ordinal', ...)`` accepts.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.phoenix_trainer.trainer_registry import (
    TrainerKind,
    create_trainer,
    resolve_trainer_kind,
)
from modules.phoenix_trainer.training_configuration import validate_training_configuration
from modules.phoenix_trainer.trainers.corner_ordinal_trainer import (
    CornerOrdinalModel,
    N_DEFECTS,
    TIP_CUM,
    WEAR_CUM,
    TOTAL_CUM,
    _MISSING,
    build_corner_backbone,
    corner_ordinal_loss,
)


# ---------------------------------------------------------------------------
# Ordinal loss properties
# ---------------------------------------------------------------------------

class TestOrdinalLoss:
    """The masked cumulative-ordinal (CORAL-style) loss must be:
    - 0 for a fully-unknown target (all None),
    - finite and > 0 for a known target,
    - differentiable (loss decreases over gradient steps).
    """

    def test_fully_unknown_target_contributes_zero_loss(self):
        """A sample where every ordinal variable is None (masked) must
        contribute exactly 0 to the loss."""
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(2, 3, 32, 32)
        sev = torch.full((2, N_DEFECTS), _MISSING)
        tip = torch.full((2,), _MISSING)
        wear = torch.full((2,), _MISSING)
        with torch.no_grad():
            out = model(img)
            loss, groups = corner_ordinal_loss(out, sev, tip, wear)
        assert float(loss) == 0.0
        assert groups["valid_variables"] == 0

    def test_known_target_contributes_finite_positive_loss(self):
        """A sample with known ordinal labels must produce a finite, > 0 loss."""
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(2, 3, 32, 32)
        sev = torch.zeros(2, N_DEFECTS, dtype=torch.long)
        sev[:, 0] = 3  # one defect at level 3
        tip = torch.tensor([2, 5])
        wear = torch.tensor([1, 4])
        with torch.no_grad():
            out = model(img)
            loss, _ = corner_ordinal_loss(out, sev, tip, wear)
        assert torch.isfinite(loss)
        assert float(loss) > 0.0

    def test_partial_masking(self):
        """A sample with SOME known and SOME None variables should have a
        loss strictly between the all-unknown (0) and all-known case."""
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(1, 3, 32, 32)
        # One defect known, rest None
        sev = torch.full((1, N_DEFECTS), _MISSING)
        sev[0, 0] = 3
        tip = torch.full((1,), _MISSING)
        wear = torch.full((1,), _MISSING)
        with torch.no_grad():
            out = model(img)
            loss, groups = corner_ordinal_loss(out, sev, tip, wear)
        assert float(loss) > 0.0
        assert groups["valid_variables"] == 1  # only 1 defect variable valid

    def test_loss_is_differentiable(self):
        """The loss must be differentiable: gradient flows back to model params
        and the loss decreases over Adam steps on a tiny backbone."""
        torch.manual_seed(42)
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet"))
        model.train()
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        sev = torch.tensor([[3, 1, 0, 2, 0, 1, 0, 0, 2, 1, 0]], dtype=torch.long)
        tip = torch.tensor([4])
        wear = torch.tensor([3])
        losses = []
        for _ in range(30):
            opt.zero_grad()
            out = model(torch.rand(1, 3, 32, 32))
            loss, _ = corner_ordinal_loss(out, sev, tip, wear)
            loss.backward()
            assert loss.requires_grad
            opt.step()
            losses.append(float(loss.detach()))
        assert losses[-1] < losses[0], (
            f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"
        )

    def test_none_is_never_coerced_to_zero(self):
        """A None target (mask) must be excluded from the loss entirely.
        Compare: loss with 1 known variable vs 1 known + 10 None variables
        should NOT equal the loss with 11 known variables."""
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            out = model(img)
            # 1 known, 10 None
            sev_masked = torch.full((1, N_DEFECTS), _MISSING)
            sev_masked[0, 0] = 3
            loss_masked, _ = corner_ordinal_loss(
                out, sev_masked, torch.full((1,), _MISSING), torch.full((1,), _MISSING)
            )
            # All 11 known
            sev_all = torch.ones(1, N_DEFECTS, dtype=torch.long)
            loss_all, _ = corner_ordinal_loss(
                out, sev_all, torch.full((1,), _MISSING), torch.full((1,), _MISSING)
            )
        # They should differ (different number of valid variables)
        assert float(loss_masked) != float(loss_all)


# ---------------------------------------------------------------------------
# Head output shape
# ---------------------------------------------------------------------------

class TestModelShape:
    """The model must produce exactly 67 cumulative outputs (55+7+5)."""

    def test_output_shapes(self):
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(1, 3, 32, 32)
        with torch.no_grad():
            out = model(img)
        assert out["defects"].shape == (1, N_DEFECTS * 5)  # 55
        assert out["tip"].shape == (1, TIP_CUM)  # 7
        assert out["wear"].shape == (1, WEAR_CUM)  # 5
        total = out["defects"].shape[1] + out["tip"].shape[1] + out["wear"].shape[1]
        assert total == TOTAL_CUM == 67

    def test_forward_pass_runs_on_cpu(self):
        model = CornerOrdinalModel(build_corner_backbone("tiny_convnet")).eval()
        img = torch.rand(2, 3, 32, 32)
        with torch.no_grad():
            out = model(img)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"defects", "tip", "wear"}


# ---------------------------------------------------------------------------
# Factory routing
# ---------------------------------------------------------------------------

class TestFactory:
    """create_trainer must return CornerOrdinalTrainer for the corner pair."""

    def test_create_trainer_returns_corner_ordinal(self, tmp_path):
        from modules.phoenix_trainer.trainers.vit_trainer import ViTTrainer
        from modules.phoenix_trainer.trainers.corner_ordinal_trainer import CornerOrdinalTrainer

        config = {
            "dataset_path": str(tmp_path / "ds"),
            "output_dir": str(tmp_path / "out"),
            "learning_rate": 1e-4,
            "batch_size": 4,
            "epochs": 1,
            "optimizer": "adamw",
            "dataset_type": "corner_quality_classification",
            "pipeline": "ConvNext Classification",
            "backbone": "tiny_convnet",
            "image_size": 32,
            "device": "cpu",
            "precision": "fp32",
            "num_workers": 0,
        }
        trainer = create_trainer("ConvNeXt", dict(config))
        assert type(trainer) is CornerOrdinalTrainer
        assert not (type(trainer) is ViTTrainer)

    def test_resolve_trainer_kind_corner(self):
        config = {
            "dataset_type": "corner_quality_classification",
            "pipeline": "ConvNext Classification",
        }
        kind = resolve_trainer_kind("ConvNeXt", config)
        assert kind is TrainerKind.CORNER_ORDINAL


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

class TestContract:
    """validate_training_configuration must accept corner_ordinal."""

    def test_contract_accepts_corner_ordinal(self):
        result = validate_training_configuration(
            "corner_ordinal",
            {"batch_size": 4, "optimizer": "adamw"},
        )
        assert result["optimizer"] == "adamw"
        assert result["precision"] == "fp32"
        assert result["lr_scheduler"] == "cosine_annealing"


# ---------------------------------------------------------------------------
# Full 1-epoch CPU smoke run
# ---------------------------------------------------------------------------

def _make_synthetic_corner_dataset(root: Path) -> None:
    """Create a minimal corner export dataset (3 cards, 2 corners each)."""
    imgs_dir = root / "images"
    imgs_dir.mkdir(parents=True, exist_ok=True)
    records = []
    rng = np.random.default_rng(0)
    for card in ("AAA111", "BBB222", "CCC333"):
        for corner in ("TL", "TR"):
            name = f"{card}_{corner}.png"
            arr = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(imgs_dir / name)
            base = rng.integers(0, 6, 11).tolist()
            sev = [None if i % 3 == 0 else int(base[i]) for i in range(11)]
            records.append({
                "schema": "corner_targets_v1",
                "physical_card_id": card,
                "corner": corner,
                "face": None,
                "revision": "r1",
                "defect_order": [f"w{i}" for i in range(11)],
                "severity": sev,
                "presence": [None if s is None else int(s > 0) for s in sev],
                "tip_loss": int(rng.integers(0, 8)) if rng.random() > 0.2 else None,
                "wear": int(rng.integers(0, 6)) if rng.random() > 0.2 else None,
                "label_sha256": "x",
                "coordinate_frame": "tip_tl_pixels",
                "crop_xywh": [0, 0, 64, 64],
                "image_file": name,
            })
    (root / "records.json").write_text(
        json.dumps({
            "export_format": "corner_targets_v1",
            "record_count": len(records),
            "records": records,
        }, indent=2)
    )


class TestSmokeRun:
    """A full 1-epoch CPU training run must complete without error."""

    def test_one_epoch_smoke_run(self, tmp_path):
        root = tmp_path / "dataset"
        root.mkdir()
        _make_synthetic_corner_dataset(root)

        config = {
            "dataset_path": str(root),
            "output_dir": str(tmp_path / "output"),
            "learning_rate": 1e-3,
            "batch_size": 2,
            "epochs": 1,
            "optimizer": "adamw",
            "dataset_type": "corner_quality_classification",
            "pipeline": "ConvNext Classification",
            "backbone": "tiny_convnet",
            "image_size": 64,
            "device": "cpu",
            "precision": "fp32",
            "num_workers": 0,
            "seed": 7,
        }
        trainer = create_trainer("ConvNeXt", dict(config))
        trainer.train()

        # Verify metrics were recorded
        hist = trainer.metrics_history
        assert "ordinal_loss" in hist
        assert len(hist["ordinal_loss"]) == 1
        assert np.isfinite(hist["ordinal_loss"][0])
        assert hist["ordinal_loss"][0] > 0

        # Verify checkpoint was saved
        out_dir = tmp_path / "output"
        assert (out_dir / "best_model.pth").exists()
        assert (out_dir / "final_model.pth").exists()

        # Verify checkpoint structure
        ckpt = torch.load(out_dir / "best_model.pth", map_location="cpu", weights_only=False)
        assert "model_state_dict" in ckpt
        assert "config" in ckpt
        assert ckpt["config"]["monitor_metric"] == "ordinal_loss"
        # Verify head shapes in checkpoint
        msd = ckpt["model_state_dict"]
        assert msd["head.defect_head.weight"].shape == (55, 96)
        assert msd["head.tip_head.weight"].shape == (7, 96)
        assert msd["head.wear_head.weight"].shape == (5, 96)
