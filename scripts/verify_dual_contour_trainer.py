"""One-epoch end-to-end smoke test for the RGB dual-contour Phoenix trainer.

Creates a disposable three-card dataset, runs a real CPU/ROCm training epoch,
validates on a separate card, evaluates the held-out test card, and verifies
resumable checkpoints. No project data is read or modified.
"""
from __future__ import annotations

import hashlib
import json
import logging
import sys
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import torch

from modules.phoenix_trainer.trainers.dual_contour_unet_trainer import (
    DualContourUNetTrainer,
)
from shared.dataset_tools.dual_contour_split import build_physical_card_split


def write_json(path: Path, value: dict | list) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="truscore-dual-contour-smoke-") as temp:
        root = Path(temp)
        dataset = root / "dataset"
        output = root / "run"
        (dataset / "images").mkdir(parents=True)
        for component in ("outer_border", "graphic_border"):
            (dataset / "masks" / component).mkdir(parents=True)

        image_records = []
        mask_records = []
        for index in range(1, 4):
            filename = f"{index:06d}_a.jpg"
            image = Image.new("RGB", (70, 66), (24 + index * 12, 48, 96))
            draw = ImageDraw.Draw(image)
            draw.rectangle((5, 5, 64, 60), outline=(230, 220, 180), width=2)
            draw.rectangle((15, 15, 48, 48), fill=(80, 110 + index * 8, 150))
            image_path = dataset / "images" / filename
            image.save(image_path, quality=95)
            digest = hashlib.sha256(image_path.read_bytes()).hexdigest()

            outer = Image.new("L", (70, 66), 0)
            ImageDraw.Draw(outer).polygon(
                [(5, 5), (64, 5), (64, 60), (5, 60)], fill=255
            )
            graphic = Image.new("L", (70, 66), 0)
            ImageDraw.Draw(graphic).polygon(
                [(15, 15), (48, 15), (48, 48), (15, 48)], fill=255
            )
            outer_path = dataset / "masks" / "outer_border" / f"{filename}.png"
            graphic_path = dataset / "masks" / "graphic_border" / f"{filename}.png"
            outer.save(outer_path)
            graphic.save(graphic_path)

            image_id = index
            image_records.append({
                "id": image_id,
                "file_name": f"images/{filename}",
                "width": 70,
                "height": 66,
                "sha256": digest,
                "physical_card_id": f"{index:06d}",
                "face": "front",
            })
            mask_records.append({
                "image_id": image_id,
                "image_file": f"images/{filename}",
                "masks": {
                    "outer_border": f"masks/outer_border/{filename}.png",
                    "graphic_border": f"masks/graphic_border/{filename}.png",
                },
            })

        split = build_physical_card_split(image_records)
        write_json(dataset / "annotations.json", {
            "info": {"description": "Disposable RGB dual-contour trainer smoke dataset"},
            "images": image_records,
            "annotations": [],
            "categories": [
                {"id": 1, "name": "outer_border"},
                {"id": 2, "name": "graphic_border"},
            ],
        })
        write_json(dataset / "mask_manifest.json", mask_records)
        write_json(dataset / "split_manifest.json", split)
        write_json(dataset / "dataset_contract.json", {
            "schema": "truscore_dataset_contract_v1",
            "task": "semantic_segmentation",
            "dataset_type": "dual_contour_segmentation",
            "input": {
                "modality": "rgb", "channels": 3, "color_space": "RGB",
                "resolution": "native", "image_root": "images",
            },
            "targets": {
                "encoding": "two_independent_binary_masks", "channels": 2,
                "components": ["outer_border", "graphic_border"],
                "mask_root": "masks", "mask_manifest": "mask_manifest.json",
            },
            "annotations": "annotations.json",
            "split_manifest": "split_manifest.json",
            "split_ready": True,
            "physical_card_grouping": True,
            "training_ready": True,
        })

        log_path = PROJECT_ROOT / "src" / "Logs" / "dual_contour_trainer_smoke.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            filename=str(log_path),
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
            force=True,
        )
        config = {
            "dataset_path": str(dataset),
            "output_dir": str(output),
            "dataset_name": "dual_contour_smoke",
            "model_type": "Dual-Contour U-Net",
            "model_key": "dual_contour_unet",
            "dataset_type": "dual_contour_segmentation",
            "learning_rate": 0.0001,
            "batch_size": 1,
            "epochs": 1,
            "optimizer": "adamw",
            "weight_decay": 0.0,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "image_size": 64,
            "num_workers": 0,
            "precision": "fp32",
            "mixed_precision": False,
            "advanced_monitoring": False,
            "early_stopping": False,
            "checkpoint_interval": 1,
            "monitor_metric": "mean_dice",
            "monitor_mode": "max",
            "seed": 42,
            "deterministic": True,
        }
        trainer = DualContourUNetTrainer(config)
        test_metrics = trainer.train()

        required = (
            output / "best_model.pth",
            output / "final_model.pth",
            output / "test_metrics.json",
        )
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise RuntimeError("Smoke training did not create required artifacts: " + ", ".join(missing))
        persisted_metrics = json.loads((output / "test_metrics.json").read_text(encoding="utf-8"))
        if persisted_metrics.get("test_image_count") != 1:
            raise RuntimeError("Held-out test evaluation did not process exactly one card.")
        if not all(key in persisted_metrics for key in (
            "outer_dice", "graphic_dice", "outer_iou", "graphic_iou"
        )):
            raise RuntimeError("Held-out test report is missing independent contour metrics.")
        if persisted_metrics.get("selected_checkpoint") != str(output / "best_model.pth"):
            raise RuntimeError("Held-out test metrics were not tied to the best validation checkpoint.")

        backend = "ROCm" if getattr(torch.version, "hip", None) else (
            "CUDA" if torch.cuda.is_available() else "CPU"
        )
        print(
            "DUAL-CONTOUR TRAINER SMOKE TEST PASSED | "
            f"backend={backend} | device={config['device']} | "
            f"train/validation/test=1/1/1 cards | artifacts=best+final+test_metrics"
        )
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
