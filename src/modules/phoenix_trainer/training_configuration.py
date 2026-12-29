"""Executable Phoenix trainer configuration contracts.

The Queue, worker, and concrete trainer factory all use this module so a
setting cannot be approved in one process and silently ignored in another.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping


class TrainingConfigurationError(ValueError):
    """A requested setting is invalid or unsupported by the selected trainer."""


@dataclass(frozen=True)
class TrainerCapability:
    kind: str
    optimizers: tuple[str, ...]
    precisions: tuple[str, ...]
    schedulers: tuple[str, ...]
    configurable_augmentations: tuple[str, ...] = ()
    supports_warmup: bool = False
    supports_dropout: bool = False
    supports_label_smoothing: bool = False
    supports_save_best_only: bool = False
    supports_checkpoint_interval: bool = False
    supports_accumulation: bool = False
    supports_gradient_clipping: bool = False
    supports_early_stopping: bool = False
    supports_resume: bool = False


_CAPABILITIES = {
    "dual_contour_unet": TrainerCapability(
        kind="dual_contour_unet",
        optimizers=("adamw", "adam"),
        precisions=("fp32", "fp16", "bf16"),
        schedulers=("cosine_annealing", "constant"),
        configurable_augmentations=("rotation", "flip", "color", "noise"),
        supports_warmup=True,
        supports_label_smoothing=True,
        supports_save_best_only=True,
        supports_checkpoint_interval=True,
        supports_accumulation=True,
        supports_gradient_clipping=True,
        supports_early_stopping=True,
        supports_resume=True,
    ),
    "unet": TrainerCapability(
        kind="unet",
        optimizers=("adamw", "adam"),
        precisions=("fp32", "fp16", "bf16"),
        schedulers=("cosine_annealing",),
        supports_label_smoothing=True,
        supports_save_best_only=True,
        supports_checkpoint_interval=True,
        supports_accumulation=True,
        supports_gradient_clipping=True,
        supports_early_stopping=True,
        supports_resume=True,
    ),
    "vit": TrainerCapability(
        kind="vit",
        optimizers=("adamw", "adam", "sgd"),
        precisions=("fp32", "fp16", "bf16"),
        schedulers=("cosine_annealing",),
        configurable_augmentations=("rotation", "flip", "color", "crop"),
        supports_dropout=True,
        supports_label_smoothing=True,
        supports_save_best_only=True,
        supports_checkpoint_interval=True,
        supports_accumulation=True,
        supports_gradient_clipping=True,
        supports_early_stopping=True,
        supports_resume=True,
    ),
    "detectron2": TrainerCapability(
        kind="detectron2",
        optimizers=("sgd",),
        precisions=("fp32", "fp16"),
        schedulers=("constant",),
    ),
    "yolo11s": TrainerCapability(
        kind="yolo11s",
        optimizers=("sgd", "adam", "adamw", "nadam", "radam", "rmsprop", "auto"),
        precisions=("fp32", "fp16"),
        schedulers=("ultralytics_default",),
        supports_early_stopping=True,
    ),
    # corner_quality_classification multi-defect ordinal objective (9g2.4).
    # Flags reflect exactly what CornerOrdinalTrainer implements: adamw/adam,
    # all three precisions (fp16/bf16 on GPU), cosine/constant schedulers, the
    # four geometry-safe augmentations, dropout, the shared checkpoint/accumu-
    # lation/clip/early-stopping/resume mechanics, and best-only saving. It
    # does NOT implement label smoothing or an LR warmup phase, so those are
    # left unsupported (rejected, not silently ignored).
    "corner_ordinal": TrainerCapability(
        kind="corner_ordinal",
        optimizers=("adamw", "adam"),
        precisions=("fp32", "fp16", "bf16"),
        schedulers=("cosine_annealing", "constant"),
        configurable_augmentations=("rotation", "flip", "color", "crop"),
        supports_dropout=True,
        supports_save_best_only=True,
        supports_checkpoint_interval=True,
        supports_accumulation=True,
        supports_gradient_clipping=True,
        supports_early_stopping=True,
        supports_resume=True,
    ),
}

_SCHEDULER_ALIASES = {
    "cosine": "cosine_annealing",
    "cosine annealing": "cosine_annealing",
    "cosine_annealing": "cosine_annealing",
    "none": "constant",
    "constant": "constant",
    "ultralytics default": "ultralytics_default",
    "ultralytics_default": "ultralytics_default",
}


def get_trainer_capability(kind: Any) -> TrainerCapability:
    """Return the immutable capability declaration for a trainer kind."""
    key = str(getattr(kind, "value", kind)).strip().lower()
    try:
        return _CAPABILITIES[key]
    except KeyError as exc:
        raise TrainingConfigurationError(
            f"No configuration contract is registered for trainer '{key}'."
        ) from exc


def _finite_number(config: dict[str, Any], name: str, *, minimum: float = 0.0,
                   strict_minimum: bool = False) -> None:
    if name not in config:
        return
    value = config[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TrainingConfigurationError(f"{name} must be numeric.")
    if not math.isfinite(float(value)):
        raise TrainingConfigurationError(f"{name} must be finite.")
    invalid = value <= minimum if strict_minimum else value < minimum
    if invalid:
        comparison = "greater than" if strict_minimum else "at least"
        raise TrainingConfigurationError(f"{name} must be {comparison} {minimum}.")


def _integer(config: dict[str, Any], name: str, *, minimum: int = 0) -> None:
    if name not in config:
        return
    value = config[name]
    if type(value) is not int or value < minimum:
        raise TrainingConfigurationError(f"{name} must be an integer >= {minimum}.")


def _reject_enabled(config: Mapping[str, Any], name: str, supported: bool,
                    explanation: str) -> None:
    if not supported and bool(config.get(name, False)):
        raise TrainingConfigurationError(f"{name} is unsupported: {explanation}")


def validate_training_configuration(kind: Any, requested: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize settings without mutating ``requested``.

    Neutral values for unsupported features are accepted. A request for an
    effect the trainer cannot produce is rejected rather than ignored.
    """
    capability = get_trainer_capability(kind)
    config = dict(requested)

    for name in ("epochs", "batch_size"):
        _integer(config, name, minimum=1)
    for name in ("checkpoint_interval", "num_workers", "warmup_epochs"):
        _integer(config, name, minimum=0)
    _integer(config, "early_stopping_patience", minimum=1)
    _integer(config, "accumulation_steps", minimum=1)
    _integer(config, "seed", minimum=0)
    if int(config.get("seed", 0)) >= 2**32:
        raise TrainingConfigurationError("seed must be an unsigned 32-bit integer.")
    for name in ("weight_decay", "early_stopping_min_delta"):
        _finite_number(config, name)
    for name in ("learning_rate", "grad_clip_norm"):
        _finite_number(config, name, strict_minimum=True)

    optimizer = str(config.get("optimizer", capability.optimizers[0])).strip().lower()
    if optimizer not in capability.optimizers:
        raise TrainingConfigurationError(
            f"optimizer={optimizer!r} is unsupported by {capability.kind}; "
            f"choose one of {', '.join(capability.optimizers)}."
        )
    config["optimizer"] = optimizer

    precision = str(config.get("precision", "fp32")).strip().lower()
    if precision not in capability.precisions:
        raise TrainingConfigurationError(
            f"precision={precision!r} is unsupported by {capability.kind}; "
            f"choose one of {', '.join(capability.precisions)}."
        )
    config["precision"] = precision
    config["mixed_precision"] = precision != "fp32"

    default_scheduler = capability.schedulers[0]
    scheduler_text = str(config.get("lr_scheduler", default_scheduler)).strip().lower()
    scheduler = _SCHEDULER_ALIASES.get(scheduler_text, scheduler_text.replace(" ", "_"))
    if scheduler not in capability.schedulers:
        raise TrainingConfigurationError(
            f"lr_scheduler={scheduler_text!r} is unsupported by {capability.kind}; "
            f"choose one of {', '.join(capability.schedulers)}."
        )
    config["lr_scheduler"] = scheduler

    warmup_epochs = int(config.get("warmup_epochs", 0))
    if warmup_epochs and not capability.supports_warmup:
        raise TrainingConfigurationError(
            f"warmup_epochs is unsupported by {capability.kind}; set it to 0."
        )
    if "epochs" in config and warmup_epochs >= int(config["epochs"]):
        raise TrainingConfigurationError("warmup_epochs must be less than epochs.")
    config["warmup_epochs"] = warmup_epochs
    if warmup_epochs:
        config["warmup_start_factor"] = 0.1

    try:
        dropout = float(config.get("dropout", 0.0))
    except (TypeError, ValueError) as exc:
        raise TrainingConfigurationError("dropout must be numeric.") from exc
    if not math.isfinite(dropout) or not 0.0 <= dropout < 1.0:
        raise TrainingConfigurationError("dropout must be in [0, 1).")
    if dropout and not capability.supports_dropout:
        raise TrainingConfigurationError(
            f"dropout is unsupported by {capability.kind}; "
            "set it to 0 to preserve checkpoint-compatible architectures."
        )
    config["dropout"] = dropout

    try:
        smoothing = float(config.get("label_smoothing", 0.0))
    except (TypeError, ValueError) as exc:
        raise TrainingConfigurationError("label_smoothing must be numeric.") from exc
    if not math.isfinite(smoothing) or not 0.0 <= smoothing < 1.0:
        raise TrainingConfigurationError("label_smoothing must be in [0, 1).")
    if smoothing and not capability.supports_label_smoothing:
        raise TrainingConfigurationError(
            f"label_smoothing is unsupported by {capability.kind}; set it to 0."
        )
    config["label_smoothing"] = smoothing

    raw_augmentation = config.get("augmentation") or {}
    if not isinstance(raw_augmentation, Mapping):
        raise TrainingConfigurationError("augmentation must be an object of boolean flags.")
    unknown_augmentation = set(raw_augmentation) - {"rotation", "flip", "color", "crop", "noise"}
    if unknown_augmentation:
        raise TrainingConfigurationError(
            "Unknown augmentation setting(s): " + ", ".join(sorted(unknown_augmentation))
        )
    augmentation = {}
    for name in ("rotation", "flip", "color", "crop", "noise"):
        value = raw_augmentation.get(name, False)
        if type(value) is not bool:
            raise TrainingConfigurationError(f"augmentation.{name} must be boolean.")
        augmentation[name] = value
    enabled_unsupported = [
        name for name, enabled in augmentation.items()
        if enabled and name not in capability.configurable_augmentations
    ]
    if enabled_unsupported:
        detail = (
            "random crop is not geometry-safe for the native patch contract"
            if enabled_unsupported == ["crop"] and capability.kind == "dual_contour_unet"
            else "the selected trainer does not expose these transforms as configurable behavior"
        )
        raise TrainingConfigurationError(
            f"Unsupported augmentation for {capability.kind}: "
            f"{', '.join(enabled_unsupported)} ({detail})."
        )
    config["augmentation"] = augmentation

    _reject_enabled(config, "save_best_only", capability.supports_save_best_only,
                    f"{capability.kind} owns its native checkpoint policy")
    if int(config.get("checkpoint_interval", 0)) > 0 and not capability.supports_checkpoint_interval:
        raise TrainingConfigurationError(
            f"checkpoint_interval is unsupported by {capability.kind}; set it to 0."
        )
    _reject_enabled(config, "gradient_clipping", capability.supports_gradient_clipping,
                    f"{capability.kind} does not expose clipping hooks")
    _reject_enabled(config, "early_stopping", capability.supports_early_stopping,
                    f"{capability.kind} does not expose Phoenix early-stopping hooks")
    if config.get("grad_accumulation") and int(config.get("accumulation_steps", 1)) > 1:
        if not capability.supports_accumulation:
            raise TrainingConfigurationError(
                f"gradient accumulation is unsupported by {capability.kind}."
            )
    if config.get("resume_from") and not capability.supports_resume:
        raise TrainingConfigurationError(
            f"checkpoint resume is unsupported by {capability.kind}."
        )

    if capability.kind == "dual_contour_unet" and "image_size" in config:
        image_size = config["image_size"]
        if type(image_size) is not int or image_size < 64 or image_size % 16:
            raise TrainingConfigurationError(
                "image_size must be at least 64 and divisible by 16 for dual-contour U-Net."
            )

    return config
