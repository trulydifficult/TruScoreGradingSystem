"""ConvNeXt multi-defect ordinal corner trainer (Bead 9g2.4).

Replaces the incompatible 4-class per-image ViT fallback for the corner pair
(``corner_quality_classification`` + ``ConvNext Classification``). The objective
is determined by the blessed ``corner_targets_v1`` annotation format, not by the
backbone:

- 11 corner defects, ordinal severity ``0..5`` (``None`` = unknown -> MASKED,
  never coerced to 0);
- ``tip_loss`` ordinal ``0..7`` (``None`` masked);
- ``wear`` ordinal ``0..5`` (``None`` masked).

The objective is CORAL-style cumulative ordinal regression: each ordinal
variable with ``K`` levels emits ``K-1`` cumulative logits and is trained with
binary cross-entropy against the cumulative indicators (``1`` where the label is
at or above the threshold). A variable whose label is ``None`` is masked out of
the loss entirely. The total loss is the mean over the non-masked ordinal
variables (per sample, then over the batch). The result is monotonic by
construction and fully differentiable.

The backbone is a hyperparameter of this trainer (ConvNeXt for 9g2; the FPN/Swin
epics will add their backbones to this same ordinal objective). ``pretrained``
defaults to ``False`` so CPU/test runs never download weights.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Dataset

from .base_trainer import BaseTrainer
from ..training_runtime import (
    TrainingRuntime,
    make_dataloader_generator,
    seed_dataloader_worker,
)

logger = logging.getLogger(__name__)


# --- Ordinal objective geometry (from corner_targets_v1) ---------------------
N_DEFECTS = 11
DEFECT_LEVELS = 6          # severity 0..5
TIP_LOSS_LEVELS = 8        # tip_loss 0..7
WEAR_LEVELS = 6            # wear 0..5
_MISSING = -1              # sentinel for None (unknown) in target tensors

DEFECT_CUM = N_DEFECTS * (DEFECT_LEVELS - 1)   # 11 * 5 = 55
TIP_CUM = TIP_LOSS_LEVELS - 1                  # 7
WEAR_CUM = WEAR_LEVELS - 1                     # 5
TOTAL_CUM = DEFECT_CUM + TIP_CUM + WEAR_CUM    # 67 cumulative outputs

_IMG_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


def _ordinal_variable_loss(logits: torch.Tensor, labels: torch.Tensor):
    """Masked per-sample ordinal BCE for ONE ordinal variable.

    ``logits``: ``(B, K-1)`` cumulative logits.
    ``labels``: ``(B,)`` ordinal value ``0..K-1``, or ``-1`` to mask (None).

    Returns ``(per_sample_loss (B,), valid (B,) bool)`` where the per-sample
    loss is the mean over that variable's ``K-1`` cumulative terms.
    """
    k = logits.size(-1)
    valid = labels >= 0
    safe = labels.clamp(min=0).float()
    thresholds = torch.arange(
        1, k + 1, device=logits.device, dtype=logits.dtype
    )
    targets = (safe.unsqueeze(-1).float() >= thresholds.view(1, -1).float()).float()
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return bce.mean(dim=-1), valid


def corner_ordinal_loss(outputs, severity, tip, wear):
    """Total masked ordinal loss + per-group losses (for reporting only).

    ``outputs``: mapping with ``defects`` (B, 55), ``tip`` (B, 7), ``wear`` (B, 5).
    ``severity``: (B, 11) with -1 for None; ``tip`` (B,) with -1 for None;
    ``wear`` (B,) with -1 for None.

    The total is the mean over the non-masked ordinal variables (per sample,
    then over the batch). A fully-unknown sample (every variable None)
    contributes 0. The returned loss is a differentiable scalar tensor (or 0.0).
    """
    b = severity.size(0)
    device = severity.device
    logits_ref = outputs["defects"]
    dtype = (
        logits_ref.dtype
        if isinstance(logits_ref, torch.Tensor) and logits_ref.is_floating_point()
        else torch.get_default_dtype()
    )
    zero = torch.zeros((), device=device, dtype=dtype)

    defect_logits = outputs["defects"].reshape(b, N_DEFECTS, DEFECT_LEVELS - 1)
    d_valid = severity >= 0
    d_per = torch.zeros(b, N_DEFECTS, device=device, dtype=dtype)
    for i in range(N_DEFECTS):
        per_var, _ = _ordinal_variable_loss(defect_logits[:, i, :], severity[:, i])
        d_per[:, i] = per_var
    d_per = d_per * d_valid.to(dtype)
    d_sum, d_count = d_per.sum(dim=1), d_valid.to(dtype).sum(dim=1)

    tip_per, tip_valid = _ordinal_variable_loss(outputs["tip"], tip)
    wear_per, wear_valid = _ordinal_variable_loss(outputs["wear"], wear)

    s_sum = d_sum + tip_per * tip_valid.to(dtype) + wear_per * wear_valid.to(dtype)
    s_count = d_count + tip_valid.to(dtype) + wear_valid.to(dtype)
    sample_loss = torch.where(
        s_count > 0, s_sum / s_count.clamp(min=1), zero
    )
    total = sample_loss.mean()

    groups = {
        "defect_loss": float(d_per[d_valid].mean().item()) if d_valid.any() else 0.0,
        "tip_loss": float(tip_per[tip_valid].mean().item()) if tip_valid.any() else 0.0,
        "wear_loss": float(wear_per[wear_valid].mean().item()) if wear_valid.any() else 0.0,
        "valid_variables": int(s_count.sum().item()),
    }
    return total, groups


# --- Backbones ----------------------------------------------------------------
class TinyConvNet(nn.Module):
    """Small CPU-friendly convnet used as a backbone hyperparameter for fast
    tests (``backbone="tiny_convnet"``). Produces a pooled feature vector."""

    def __init__(self, out_features: int = 96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Linear(64, out_features)
        self.out_features = out_features

    def forward(self, x):
        x = self.pool(self.net(x)).flatten(1)
        return self.head(x)


def build_corner_backbone(name: str, pretrained: bool = False) -> nn.Module:
    """Build the feature backbone for the ordinal corner model.

    ``name`` is a backbone hyperparameter. ``"tiny_convnet"`` yields the small
    CPU convnet; any other name is resolved through ``torchvision`` (default
    ``convnext_tiny``) with NO pretrained weights unless ``pretrained`` is set.
    The returned module maps ``(B, 3, H, W) -> (B, F)`` and carries
    ``out_features``.
    """
    key = str(name or "").strip().lower()
    if key in ("tiny_convnet", "tiny", "small_convnet", "convnet_tiny"):
        return TinyConvNet()

    import torchvision.models as tvm

    weights = None
    if pretrained:
        weights_enum = _weights_enum_for(key)
        if weights_enum is None:
            raise ValueError(
                f"Cannot resolve pretrained weights for backbone '{key}'; "
                "set pretrained=False to build from scratch"
            )
        weights = weights_enum.DEFAULT

    base = tvm.get_model(key, weights=weights)
    feat = getattr(base, "features", None)
    if feat is None:
        if isinstance(base, nn.Sequential):
            feat = nn.Sequential(*list(base)[:-1])
        else:
            raise ValueError(
                f"Backbone '{key}' does not expose a .features module"
            )
    backbone = nn.Sequential(feat, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    with torch.no_grad():
        probe = backbone(torch.zeros(1, 3, 32, 32))
    backbone.out_features = int(probe.size(1))
    return backbone


_PRETRAINED_WEIGHTS = {
    "convnext_tiny": "ConvNeXt_Tiny_Weights",
    "convnext_small": "ConvNeXt_Small_Weights",
    "convnext_base": "ConvNeXt_Base_Weights",
    "convnext_large": "ConvNeXt_Large_Weights",
}


def _weights_enum_for(name: str):
    """Resolve a torchvision weights enum for a known backbone, or None.

    ``pretrained`` is opt-in and only supported for backbones whose weights
    enum is known; anything else must be built from scratch (weights=None).
    """
    import torchvision.models as tvm

    attr = _PRETRAINED_WEIGHTS.get(str(name).lower())
    if attr is None:
        return None
    return getattr(tvm, attr, None)


class CornerOrdinalHead(nn.Module):
    """Separate linear heads per ordinal variable group over a pooled feature.

    Produces ``defects`` (11 * 5 cumulative), ``tip`` (7 cumulative) and
    ``wear`` (5 cumulative) logits -- 67 cumulative outputs in total.
    """

    def __init__(self, in_features: int):
        super().__init__()
        self.defect_head = nn.Linear(in_features, DEFECT_CUM)
        self.tip_head = nn.Linear(in_features, TIP_CUM)
        self.wear_head = nn.Linear(in_features, WEAR_CUM)

    def forward(self, feat):
        return {
            "defects": self.defect_head(feat),
            "tip": self.tip_head(feat),
            "wear": self.wear_head(feat),
        }


class CornerOrdinalModel(nn.Module):
    """Pooled backbone feature -> per-group ordinal cumulative logits."""

    def __init__(self, backbone: nn.Module, dropout: float = 0.0):
        super().__init__()
        self.backbone = backbone
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.head = CornerOrdinalHead(int(getattr(backbone, "out_features", 0)))

    def forward(self, x):
        feat = self.backbone(x)
        return self.head(self.dropout(feat))


# --- Dataset ------------------------------------------------------------------
def _ordinal_targets(record: Dict[str, Any]):
    """Extract the three ordinal target groups from a corner record, preserving
    ``None`` (unknown) as the ``-1`` sentinel (never coerced to 0)."""
    severity = record.get("severity")
    if not isinstance(severity, (list, tuple)) or len(severity) != N_DEFECTS:
        raise ValueError(
            f"A corner record must carry {N_DEFECTS} severity values "
            f"(got {severity!r})"
        )
    out_severity = [
        _MISSING if v is None else _validate_ordinal(v, DEFECT_LEVELS, "severity")
        for v in severity
    ]
    tip = record.get("tip_loss")
    out_tip = _MISSING if tip is None else _validate_ordinal(tip, TIP_LOSS_LEVELS, "tip_loss")
    wear = record.get("wear")
    out_wear = _MISSING if wear is None else _validate_ordinal(wear, WEAR_LEVELS, "wear")
    return out_severity, out_tip, out_wear


def _validate_ordinal(value, levels: int, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not (0 <= value < levels):
        raise ValueError(
            f"{name} must be an int in 0..{levels - 1} or None (unknown); got {value!r}"
        )
    return value


class CornerOrdinalDataset(Dataset):
    """Corner ordinal samples. Each item yields an RGB image tensor and the raw
    ordinal target groups (severity list, tip scalar, wear scalar) with ``-1``
    marking unknown (None) values."""

    def __init__(self, samples: List[Dict[str, Any]], transform, training: bool):
        self.samples = samples
        self.transform = transform
        self.training = training

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        if "rgb" in sample:
            rgb = sample["rgb"]  # (H, W, 3) uint8 numpy, from the blessed reader
            if rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"Unexpected RGB shape for sample {index}: {rgb.shape}")
            image = Image.fromarray(rgb.astype("uint8")).convert("RGB")
        else:
            image = Image.open(sample["image"]).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        severity, tip, wear = _ordinal_targets(sample["record"])
        return image, {
            "severity": torch.tensor(severity, dtype=torch.long),
            "tip": torch.tensor(int(tip), dtype=torch.long),
            "wear": torch.tensor(int(wear), dtype=torch.long),
        }


def _make_train_transform(image_size: int, augmentation: Dict[str, bool]):
    ops = []
    if augmentation.get("crop"):
        ops.append(transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)))
    else:
        ops.append(transforms.Resize((image_size, image_size)))
    if augmentation.get("flip"):
        ops.append(transforms.RandomHorizontalFlip())
    if augmentation.get("rotation"):
        ops.append(transforms.RandomRotation(10))
    if augmentation.get("color"):
        ops.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])
    return transforms.Compose(ops)


def _make_val_transform(image_size: int):
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
    ])


class CornerOrdinalTrainer(BaseTrainer):
    """Genuine ConvNeXt multi-defect ordinal trainer for the corner pair.

    Consumes the ``corner_targets_v1`` format (export ``records.json`` + images,
    or the blessed ``read_corner_targets`` reader) and trains the masked
    cumulative-ordinal objective over 11 defects + ``tip_loss`` + ``wear``.
    The dataset is loaded lazily (``load_dataset``), so constructing the
    trainer with an as-yet-missing ``dataset_path`` is valid.
    """

    def __init__(self, config: Dict[str, Any]):
        config.setdefault("monitor_metric", "ordinal_loss")
        config.setdefault("monitor_mode", "min")
        super().__init__(config)

        # torchvision is required to build the ConvNeXt backbone.
        try:
            import torchvision  # noqa: F401
        except ImportError as exc:  # pragma: no cover - environment guard
            raise ImportError(
                "torchvision is required for the corner ordinal (ConvNeXt) trainer"
            ) from exc

        self.backbone_name = str(config.get("backbone", "convnext_tiny"))
        self.pretrained = bool(config.get("pretrained", False))
        self.image_size = int(config.get("image_size", 224))
        self.in_channels = 3

        # Lazy state: nothing dataset/model related is built in __init__.
        self.model: nn.Module | None = None
        self.optimizer: optim.Optimizer | None = None
        self.scheduler: optim.lr_scheduler._LRScheduler | None = None
        self.training_runtime: TrainingRuntime | None = None
        self.train_loader: DataLoader | None = None
        self.val_loader: DataLoader | None = None
        self.train_samples: List[Dict[str, Any]] = []
        self.val_samples: List[Dict[str, Any]] = []

    # --- Dataset --------------------------------------------------------------
    def _read_records(self) -> List[Dict[str, Any]]:
        root = self.dataset_path
        records_file = root / "records.json"
        if not records_file.is_file():
            raise FileNotFoundError(
                f"No records.json found in {root}; the corner ordinal trainer "
                "expects an export directory (records.json + images) or an "
                "annotation root consumable by read_corner_targets."
            )
        payload = json.loads(records_file.read_text(encoding="utf-8"))
        records = payload.get("records", payload) if isinstance(payload, dict) else payload
        if not isinstance(records, (list, tuple)) or not records:
            raise ValueError(f"records.json in {root} carried no corner records")
        return list(records)

    def _resolve_image(self, name: str) -> Path:
        candidates = [
            self.dataset_path / "images" / Path(name).name,
            self.dataset_path / Path(name).name,
            self.dataset_path / name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        raise FileNotFoundError(f"Missing corner image referenced by a record: {name}")

    def _samples_from_records(self) -> List[Dict[str, Any]]:
        records = self._read_records()
        samples = []
        for record in records:
            name = record.get("image_file") or record.get("image") or record.get("filename")
            if not name:
                raise ValueError(
                    "Each corner record must reference its image via 'image_file'"
                )
            samples.append({"image": self._resolve_image(str(name)), "record": record})
        return samples

    def _samples_from_reader(self) -> List[Dict[str, Any]]:
        from modules.annotation_studio.corner_targets import read_corner_targets

        images_dir = self.dataset_path / "images"
        if not images_dir.is_dir():
            raise FileNotFoundError(
                f"No images/ directory under {self.dataset_path} for the "
                "blessed-reader path"
            )
        samples = []
        for image_path in sorted(images_dir.iterdir()):
            if image_path.suffix.lower() not in _IMG_SUFFIXES:
                continue
            for rgb, target in read_corner_targets(self.dataset_path, image_path.name):
                samples.append({"rgb": rgb, "record": target})
        return samples

    def _split_by_physical_card(self, samples: List[Dict[str, Any]]):
        """Deterministic, leakage-safe split: whole physical cards land in a
        single split (mirrors the export adapter's split rule)."""
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for sample in samples:
            card = str(sample["record"].get("physical_card_id") or "").strip()
            if not card:
                raise ValueError("A corner sample is missing its physical_card_id")
            groups.setdefault(card, []).append(sample)

        import hashlib

        ordered = sorted(
            groups,
            key=lambda card: hashlib.sha256(
                f"{self.seed}:{card}".encode("ascii")
            ).hexdigest(),
        )
        if len(ordered) < 2:
            raise ValueError(
                "At least two distinct physical cards are required for a disjoint "
                "train/validation split"
            )
        train_cards = ordered[:-1]
        validation_cards = ordered[-1:]
        train = [s for card in train_cards for s in groups[card]]
        validation = [s for card in validation_cards for s in groups[card]]
        if not train or not validation:
            raise ValueError("Train and validation splits must both contain samples")
        return train, validation

    def load_dataset(self):
        self.log("Loading corner ordinal dataset...", "INFO")
        try:
            samples = self._samples_from_records()
        except FileNotFoundError:
            samples = self._samples_from_reader()
        if not samples:
            raise ValueError("No corner ordinal samples found in the dataset")

        train, validation = self._split_by_physical_card(samples)
        self.train_samples = train
        self.val_samples = validation

        augmentation = dict(self.config.get("augmentation", {}))
        train_transform = _make_train_transform(self.image_size, augmentation)
        val_transform = _make_val_transform(self.image_size)

        self.train_loader = DataLoader(
            CornerOrdinalDataset(train, train_transform, True),
            batch_size=int(self.config["batch_size"]),
            shuffle=True,
            num_workers=int(self.config.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_dataloader_worker,
            generator=make_dataloader_generator(self.seed),
        )
        self.val_loader = DataLoader(
            CornerOrdinalDataset(validation, val_transform, False),
            batch_size=int(self.config["batch_size"]),
            shuffle=False,
            num_workers=int(self.config.get("num_workers", 0)),
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=seed_dataloader_worker,
            generator=make_dataloader_generator(self.seed + 1),
        )
        self.log(
            f"Corner ordinal data: {len(train)} train / {len(validation)} val "
            f"samples; objective = {N_DEFECTS} defects + tip_loss + wear "
            f"({TOTAL_CUM} cumulative outputs).",
            "INFO",
        )

    # --- Model ----------------------------------------------------------------
    def build_model(self):
        self.log("Building corner ordinal model...", "INFO")
        backbone = build_corner_backbone(self.backbone_name, self.pretrained)
        dropout = float(self.config.get("dropout", 0.0))
        self.model = CornerOrdinalModel(backbone, dropout)

        requested = self.config.get("device", "cuda")
        self.device = torch.device(
            "cuda" if requested == "cuda" and torch.cuda.is_available() else "cpu"
        )
        self.model.to(self.device)

        optimizer_name = str(self.config.get("optimizer", "adamw")).lower()
        lr = float(self.config["learning_rate"])
        weight_decay = float(self.config.get("weight_decay", 0.01))
        if optimizer_name == "adamw":
            self.optimizer = optim.AdamW(
                self.model.parameters(), lr=lr, weight_decay=weight_decay
            )
        elif optimizer_name == "adam":
            self.optimizer = optim.Adam(
                self.model.parameters(), lr=lr,
                weight_decay=float(self.config.get("weight_decay", 0.0)),
            )
        else:
            raise ValueError(
                f"Unsupported corner ordinal optimizer: {optimizer_name} "
                "(choose adamw or adam)"
            )

        scheduler_name = str(self.config.get("lr_scheduler", "cosine_annealing")).lower()
        warmup_epochs = int(self.config.get("warmup_epochs", 0))
        epochs = max(1, int(self.config["epochs"]))
        remaining = max(1, epochs - warmup_epochs)
        if scheduler_name in ("cosine_annealing", "cosine"):
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=remaining
            )
        elif scheduler_name in ("constant", "none"):
            self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lambda _: 1.0)
        else:
            raise ValueError(
                f"Unsupported corner ordinal scheduler: {scheduler_name} "
                "(choose cosine_annealing or constant)"
            )

        self.training_runtime = TrainingRuntime(
            self.config, self.device, self.optimizer
        )
        runtime_state = self.training_runtime.describe()
        self.log(
            "Runtime: "
            f"backbone={self.backbone_name}, pretrained={self.pretrained}, "
            f"precision={runtime_state.precision}, "
            f"accumulation={runtime_state.accumulation_steps}, "
            f"clip={runtime_state.gradient_clipping}",
            "INFO",
        )
        params = sum(p.numel() for p in self.model.parameters())
        self.log(f"Model parameters: {params / 1e6:.2f}M", "INFO")

    # --- Epochs ---------------------------------------------------------------
    def _unpack_targets(self, targets):
        """The DataLoader collates the per-sample target dicts into one dict of
        batched tensors: severity (B, 11), tip (B,), wear (B,)."""
        return (
            targets["severity"].to(self.device),
            targets["tip"].to(self.device),
            targets["wear"].to(self.device),
        )

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
        running_loss = 0.0
        total_batches = len(self.train_loader)
        self.training_runtime.begin_epoch()
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device)
            severity, tip, wear = self._unpack_targets(targets)
            with self.training_runtime.autocast():
                outputs = self.model(images)
                loss, groups = corner_ordinal_loss(outputs, severity, tip, wear)
            self.training_runtime.backward_and_step(
                loss, self.model, batch_idx, total_batches
            )
            running_loss += float(loss.detach().item())
        if self.scheduler is not None:
            self.scheduler.step()

        avg_loss = running_loss / max(1, total_batches)
        return {
            "train_loss": avg_loss,
            "ordinal_loss": avg_loss,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        running_loss = 0.0
        groups = {"defect_loss": 0.0, "tip_loss": 0.0, "wear_loss": 0.0}
        batch_count = 0
        for images, targets in self.val_loader:
            images = images.to(self.device)
            severity, tip, wear = self._unpack_targets(targets)
            with self.training_runtime.autocast():
                outputs = self.model(images)
                loss, g = corner_ordinal_loss(outputs, severity, tip, wear)
            running_loss += float(loss.detach().item())
            groups["defect_loss"] += g["defect_loss"]
            groups["tip_loss"] += g["tip_loss"]
            groups["wear_loss"] += g["wear_loss"]
            batch_count += 1
        if batch_count == 0:
            raise ValueError("Validation produced no batches")
        mean = lambda key: groups[key] / batch_count
        return {
            "val_loss": running_loss / batch_count,
            "ordinal_loss": running_loss / batch_count,
            "defect_loss": mean("defect_loss"),
            "tip_loss": mean("tip_loss"),
            "wear_loss": mean("wear_loss"),
        }

    # --- Checkpoint -----------------------------------------------------------
    def save_checkpoint(self, filepath: Path):
        self.log(f"Saving corner ordinal checkpoint: {filepath}", "INFO")
        checkpoint = self.build_common_checkpoint_payload()
        torch.save(checkpoint, filepath)
        self.log(f"Checkpoint saved to {filepath}", "SUCCESS")
