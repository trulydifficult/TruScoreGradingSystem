"""RGB dual-contour segmentation trainer for reviewed TruScore datasets.

This is intentionally separate from the photometric surface-defect U-Net:
three RGB input channels, two independent sigmoid targets, and the persisted
physical-card split. Native-resolution source images and masks are never
resized; training samples are deterministic 512px crops.
"""
from __future__ import annotations

import json
import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .base_trainer import BaseTrainer
from .unet_trainer import UNet
from ..training_runtime import (
    TrainingRuntime,
    make_dataloader_generator,
    seed_dataloader_worker,
)


_COMPONENTS = ("outer_border", "graphic_border")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def _load_mask(path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        mask = np.asarray(image.convert("L"), dtype=np.uint8)
    if (mask.shape[1], mask.shape[0]) != expected_size:
        raise ValueError(f"Mask dimensions do not match source image: {path}")
    return (mask > 0).astype(np.float32)


class DualContourPatchDataset(Dataset):
    """Patch view over native-resolution RGB images and independent masks."""

    def __init__(self, records: list[dict], patch_size: int, training: bool,
                 augmentation: dict[str, bool] | None = None):
        self.records = records
        self.patch_size = patch_size
        self.training = training
        self.augmentation = dict(augmentation or {})
        self.samples: list[tuple[int, int, int]] = []
        for record_index, record in enumerate(records):
            width, height = record["size"]
            padded_width = max(patch_size, math.ceil(width / patch_size) * patch_size)
            padded_height = max(patch_size, math.ceil(height / patch_size) * patch_size)
            for top in range(0, padded_height, patch_size):
                for left in range(0, padded_width, patch_size):
                    self.samples.append((record_index, left, top))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        record_index, left, top = self.samples[index]
        record = self.records[record_index]
        patch = self.patch_size
        with Image.open(record["image"]) as source:
            rgb = source.convert("RGB")
            width, height = rgb.size
            canvas = Image.new("RGB", (max(patch, math.ceil(width / patch) * patch),
                                       max(patch, math.ceil(height / patch) * patch)))
            canvas.paste(rgb, (0, 0))
        image_array = np.asarray(canvas.crop((left, top, left + patch, top + patch)),
                                 dtype=np.float32) / 255.0

        target = np.zeros((patch, patch, 2), dtype=np.float32)
        for channel, mask_path in enumerate(record["masks"]):
            with Image.open(mask_path) as source_mask:
                mask = source_mask.convert("L")
                mask_canvas = Image.new("L", canvas.size, 0)
                mask_canvas.paste(mask, (0, 0))
                target[:, :, channel] = (
                    np.asarray(mask_canvas.crop((left, top, left + patch, top + patch)),
                               dtype=np.uint8) > 0
                ).astype(np.float32)

        valid = np.zeros((patch, patch), dtype=np.float32)
        valid_height = max(0, min(patch, record["size"][1] - top))
        valid_width = max(0, min(patch, record["size"][0] - left))
        valid[:valid_height, :valid_width] = 1.0

        if self.training:
            if self.augmentation.get("rotation"):
                turns = int(torch.randint(0, 4, ()).item())
                if turns:
                    image_array = np.rot90(image_array, turns, axes=(0, 1)).copy()
                    target = np.rot90(target, turns, axes=(0, 1)).copy()
                    valid = np.rot90(valid, turns, axes=(0, 1)).copy()
            if self.augmentation.get("flip") and torch.rand(()) < 0.5:
                image_array = np.flip(image_array, axis=1).copy()
                target = np.flip(target, axis=1).copy()
                valid = np.flip(valid, axis=1).copy()
            if self.augmentation.get("flip") and torch.rand(()) < 0.5:
                image_array = np.flip(image_array, axis=0).copy()
                target = np.flip(target, axis=0).copy()
                valid = np.flip(valid, axis=0).copy()
            if self.augmentation.get("color"):
                contrast = 0.8 + float(torch.rand(())) * 0.4
                brightness = -0.1 + float(torch.rand(())) * 0.2
                image_array = np.clip((image_array - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
            if self.augmentation.get("noise"):
                noise = torch.randn(image_array.shape).numpy().astype(np.float32) * 0.02
                image_array = np.clip(image_array + noise, 0.0, 1.0)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1).contiguous()
        target_tensor = torch.from_numpy(target).permute(2, 0, 1).contiguous()
        valid_tensor = torch.from_numpy(valid).unsqueeze(0)
        return image_tensor, target_tensor, valid_tensor


class DualContourUNetTrainer(BaseTrainer):
    """Train RGB -> [outer_border, graphic_border] independent binary masks."""

    def __init__(self, config: dict[str, Any]):
        config.setdefault("monitor_metric", "mean_dice")
        config.setdefault("monitor_mode", "max")
        config.setdefault("image_size", 512)
        super().__init__(config)
        self.in_channels = 3
        self.num_classes = 2
        self.image_size = int(config["image_size"])
        if self.image_size < 64 or self.image_size % 16:
            raise ValueError("Dual-contour patch size must be >=64 and divisible by 16")
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self.criterion = nn.BCEWithLogitsLoss(reduction="none")
        self.training_runtime = None
        self.train_loader = None
        self.val_records: list[dict] = []
        self.test_records: list[dict] = []

    def _read_contract(self) -> tuple[dict, dict, dict]:
        contract_path = self.dataset_path / "dataset_contract.json"
        split_path = self.dataset_path / "split_manifest.json"
        annotation_path = self.dataset_path / "annotations.json"
        for path in (contract_path, split_path, annotation_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required dual-contour dataset file is missing: {path}")
        contract = json.loads(contract_path.read_text(encoding="utf-8"))
        split = json.loads(split_path.read_text(encoding="utf-8"))
        coco = json.loads(annotation_path.read_text(encoding="utf-8"))
        if contract.get("schema") != "truscore_dataset_contract_v1":
            raise ValueError("Unsupported dataset contract schema")
        if contract.get("dataset_type") != "dual_contour_segmentation":
            raise ValueError("Dataset contract is not dual_contour_segmentation")
        if contract.get("input", {}).get("modality") != "rgb" or contract["input"].get("channels") != 3:
            raise ValueError("Dual-contour trainer requires three-channel RGB input")
        if contract.get("targets", {}).get("encoding") != "two_independent_binary_masks":
            raise ValueError("Dual-contour trainer requires two independent binary targets")
        if split.get("schema") != "truscore_physical_card_split_v1":
            raise ValueError("A physical-card-grouped split manifest is required")
        return contract, split, coco

    def _build_records(self, contract: dict, split: dict, coco: dict) -> tuple[list[dict], list[dict], list[dict]]:
        manifest_path = self.dataset_path / contract["targets"]["mask_manifest"]
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        masks_by_id = {int(row["image_id"]): row["masks"] for row in manifest}
        assignments = split.get("image_assignments", {})
        images = {int(row["id"]): row for row in coco.get("images", [])}
        records_by_split = {"train": [], "validation": [], "test": []}
        card_split: dict[str, str] = {}
        if set(assignments) != {str(image_id) for image_id in images}:
            raise ValueError("Split manifest must assign every exported image exactly once")

        for image_id, image in images.items():
            split_name = assignments[str(image_id)]
            if split_name not in records_by_split:
                raise ValueError(f"Unknown split assignment for image {image_id}")
            mask_row = masks_by_id.get(image_id)
            if not mask_row:
                raise ValueError(f"Missing mask manifest entry for image {image_id}")
            card_id = image.get("physical_card_id")
            if not isinstance(card_id, str) or len(card_id) != 6 or not card_id.isdigit():
                raise ValueError(f"Image {image_id} has no valid physical-card identity")
            previous_split = card_split.setdefault(card_id, split_name)
            if previous_split != split_name:
                raise ValueError(f"Physical card {card_id} leaks across dataset splits")
            image_path = (self.dataset_path / image["file_name"]).resolve()
            mask_paths = [
                (self.dataset_path / mask_row[name]).resolve() for name in _COMPONENTS
            ]
            if not image_path.is_file() or any(not path.is_file() for path in mask_paths):
                raise FileNotFoundError(f"Image or target mask is missing for image {image_id}")
            expected_digest = image.get("sha256")
            actual_digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
            if not expected_digest or actual_digest != expected_digest:
                raise ValueError(f"Source image SHA-256 mismatch: {image_path.name}")
            with Image.open(image_path) as source:
                size = source.size
                if size != (int(image["width"]), int(image["height"])):
                    raise ValueError(f"Source dimensions changed for {image_path.name}")
            for mask_path in mask_paths:
                _load_mask(mask_path, size)
            records_by_split[split_name].append({
                "image": image_path, "masks": mask_paths, "size": size,
                "image_id": image_id, "physical_card_id": image.get("physical_card_id"),
            })

        if not all(records_by_split[name] for name in ("train", "validation", "test")):
            raise ValueError("Train, validation and held-out test splits must all contain images")
        return (
            records_by_split["train"],
            records_by_split["validation"],
            records_by_split["test"],
        )

    def load_dataset(self):
        contract, split, coco = self._read_contract()
        train_records, self.val_records, self.test_records = self._build_records(
            contract, split, coco
        )
        train_dataset = DualContourPatchDataset(
            train_records,
            self.image_size,
            True,
            augmentation=self.config.get("augmentation", {}),
        )
        self.train_loader = DataLoader(
            train_dataset, batch_size=int(self.config["batch_size"]), shuffle=True,
            num_workers=int(self.config.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_dataloader_worker,
            generator=make_dataloader_generator(self.seed),
        )
        self.log(
            f"Dual-contour data: {len(train_records)} train images / "
            f"{len(train_dataset)} patches; {len(self.val_records)} validation images. "
            f"Test images held out: {split['splits']['test']['image_count']}.",
            "INFO",
        )

    def build_model(self):
        self.model = UNet(in_channels=3, num_classes=2)
        requested = self.config.get("device", "cuda")
        self.device = torch.device(
            "cuda" if requested == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)
        optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        if optimizer_name == "adamw":
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=float(self.config["learning_rate"]),
                weight_decay=float(self.config.get("weight_decay", 0.01)),
            )
        elif optimizer_name == "adam":
            self.optimizer = torch.optim.Adam(
                self.model.parameters(), lr=float(self.config["learning_rate"]),
                weight_decay=float(self.config.get("weight_decay", 0.0)),
            )
        else:
            raise ValueError(f"Unsupported dual-contour optimizer: {optimizer_name}")
        scheduler_name = self.config.get("lr_scheduler", "cosine_annealing")
        warmup_epochs = int(self.config.get("warmup_epochs", 0))
        remaining_epochs = max(1, int(self.config["epochs"]) - warmup_epochs)
        if scheduler_name == "cosine_annealing":
            main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=remaining_epochs
            )
        elif scheduler_name == "constant":
            main_scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lr_lambda=lambda _epoch: 1.0
            )
        else:  # The central contract should make this unreachable.
            raise ValueError(f"Unsupported dual-contour scheduler: {scheduler_name}")
        if warmup_epochs:
            warmup = torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=float(self.config.get("warmup_start_factor", 0.1)),
                end_factor=1.0,
                total_iters=warmup_epochs,
            )
            self.scheduler = torch.optim.lr_scheduler.SequentialLR(
                self.optimizer,
                schedulers=[warmup, main_scheduler],
                milestones=[warmup_epochs],
            )
        else:
            self.scheduler = main_scheduler
        self.training_runtime = TrainingRuntime(self.config, self.device, self.optimizer)
        self.log(
            f"RGB dual-contour U-Net: 3 input channels, 2 independent logits, "
            f"{sum(p.numel() for p in self.model.parameters()):,} parameters; "
            f"device={self.device}; scheduler={scheduler_name}; "
            f"warmup_epochs={warmup_epochs}; "
            f"label_smoothing={self.config.get('label_smoothing', 0.0)}; "
            f"augmentation={self.config.get('augmentation', {})}.",
            "INFO",
        )

    def train_epoch(self):
        self.model.train()
        total_loss = 0.0
        total_batches = len(self.train_loader)
        self.training_runtime.begin_epoch()
        import time
        started = time.monotonic()
        last_report = started - 1.0
        samples = 0
        for batch_index, (images, targets, valid) in enumerate(self.train_loader):
            images = images.to(self.device)
            targets = targets.to(self.device)
            valid = valid.to(self.device)
            with self.training_runtime.autocast():
                logits = self.model(images)
                label_smoothing = float(self.config.get("label_smoothing", 0.0))
                loss_targets = (
                    targets * (1.0 - label_smoothing) + 0.5 * label_smoothing
                    if label_smoothing
                    else targets
                )
                per_pixel_loss = self.criterion(logits, loss_targets)
                loss = (per_pixel_loss * valid).sum() / (valid.sum() * 2).clamp_min(1)
            self.training_runtime.backward_and_step(
                loss, self.model, batch_index, total_batches
            )
            batch_loss = float(loss.item())
            total_loss += batch_loss
            samples += images.shape[0]
            now = time.monotonic()
            callback = getattr(self, "live_batch_callback", None)
            if callback and (now - last_report >= 0.5 or batch_index + 1 == total_batches):
                callback(self.current_epoch + 1, batch_index + 1, total_batches, batch_loss, total_loss / (batch_index + 1), samples / max(now - started, 1e-6))
                last_report = now
        self.scheduler.step()
        return {
            "train_loss": total_loss / max(1, total_batches),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def validate(self):
        self.model.eval()
        total_loss = 0.0
        intersections = np.zeros(2, dtype=np.float64)
        unions = np.zeros(2, dtype=np.float64)
        predicted_counts = np.zeros(2, dtype=np.float64)
        target_counts = np.zeros(2, dtype=np.float64)
        patch_dataset = DualContourPatchDataset(self.val_records, self.image_size, False)
        loader = DataLoader(patch_dataset, batch_size=1, shuffle=False, num_workers=0)
        with torch.no_grad():
            for patch_index, (images, targets, valid) in enumerate(loader, 1):
                images = images.to(self.device)
                targets = targets.to(self.device)
                valid = valid.to(self.device)
                with self.training_runtime.autocast():
                    logits = self.model(images)
                    per_pixel_loss = self.criterion(logits, targets)
                    loss = (per_pixel_loss * valid).sum() / (valid.sum() * 2).clamp_min(1)
                total_loss += float(loss.item())
                predicted = torch.sigmoid(logits) >= 0.5
                truth = targets >= 0.5
                valid_pixels = valid[:, 0] >= 0.5
                for channel in range(2):
                    p = predicted[:, channel] & valid_pixels
                    t = truth[:, channel] & valid_pixels
                    intersections[channel] += torch.logical_and(p, t).sum().item()
                    unions[channel] += torch.logical_or(p, t).sum().item()
                    predicted_counts[channel] += p.sum().item()
                    target_counts[channel] += t.sum().item()
                if patch_index == 1 or patch_index % 10 == 0 or patch_index == len(loader):
                    self.report_phase(f"Validation: patch {patch_index}/{len(loader)}")
        dice = (2 * intersections + 1e-7) / (predicted_counts + target_counts + 1e-7)
        iou = (intersections + 1e-7) / (unions + 1e-7)
        return {
            "val_loss": total_loss / max(1, len(loader)),
            "outer_dice": float(dice[0]), "graphic_dice": float(dice[1]),
            "outer_iou": float(iou[0]), "graphic_iou": float(iou[1]),
            "mean_dice": float(dice.mean()), "mean_iou": float(iou.mean()),
        }

    def evaluate_test(self):
        """Evaluate the untouched test cards once, after model selection is over."""
        self.model.eval()
        intersections = np.zeros(2, dtype=np.float64)
        unions = np.zeros(2, dtype=np.float64)
        predicted_counts = np.zeros(2, dtype=np.float64)
        target_counts = np.zeros(2, dtype=np.float64)
        dataset = DualContourPatchDataset(self.test_records, self.image_size, False)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        with torch.no_grad():
            for patch_index, (images, targets, valid) in enumerate(loader, 1):
                images = images.to(self.device)
                targets = targets.to(self.device)
                valid = valid.to(self.device)
                with self.training_runtime.autocast():
                    logits = self.model(images)
                predicted = torch.sigmoid(logits) >= 0.5
                truth = targets >= 0.5
                valid_pixels = valid[:, 0] >= 0.5
                for channel in range(2):
                    p = predicted[:, channel] & valid_pixels
                    t = truth[:, channel] & valid_pixels
                    intersections[channel] += torch.logical_and(p, t).sum().item()
                    unions[channel] += torch.logical_or(p, t).sum().item()
                    predicted_counts[channel] += p.sum().item()
                    target_counts[channel] += t.sum().item()
                if patch_index == 1 or patch_index % 10 == 0 or patch_index == len(loader):
                    self.report_phase(f"Held-out test: patch {patch_index}/{len(loader)}")
        dice = (2 * intersections + 1e-7) / (predicted_counts + target_counts + 1e-7)
        iou = (intersections + 1e-7) / (unions + 1e-7)
        return {
            "outer_dice": float(dice[0]), "graphic_dice": float(dice[1]),
            "outer_iou": float(iou[0]), "graphic_iou": float(iou[1]),
            "mean_dice": float(dice.mean()), "mean_iou": float(iou.mean()),
            "test_image_count": len(self.test_records),
        }

    def train(self):
        """Run validation-based model selection, then evaluate its best checkpoint."""
        super().train()
        best_checkpoint = self.output_dir / "best_model.pth"
        if not best_checkpoint.is_file():
            raise RuntimeError("Phoenix completed without producing a best validation checkpoint.")
        checkpoint = torch.load(
            best_checkpoint, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.report_phase("Evaluating held-out test set")
        metrics = self.evaluate_test()
        metrics["selected_checkpoint"] = str(best_checkpoint)
        report = self.output_dir / "test_metrics.json"
        report.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n",
                          encoding="utf-8")
        self.log(f"Held-out test metrics saved: {report} | {metrics}", "SUCCESS")
        return metrics

    def save_checkpoint(self, filepath: Path):
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        payload = self.build_common_checkpoint_payload()
        fd, temporary_name = tempfile.mkstemp(
            prefix=f".{filepath.name}.", suffix=".tmp", dir=str(filepath.parent)
        )
        os.close(fd)
        temporary = Path(temporary_name)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, filepath)
        finally:
            temporary.unlink(missing_ok=True)
        self.log(f"Atomic resumable checkpoint saved: {filepath}", "SUCCESS")
