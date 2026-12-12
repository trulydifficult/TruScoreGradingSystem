"""
Base Trainer - Abstract class for all training implementations

NO PLACEHOLDERS. REAL TRAINING LOOP.
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Callable
from pathlib import Path
import logging
import time
import json
import sys
import os
import hashlib

# Add parent directory to path for imports

# Import enterprise features
try:
    from ..utils.advanced_monitoring import AdvancedMonitor
    from ..utils.advanced_training_features import EarlyStopping
    ENTERPRISE_FEATURES_AVAILABLE = True
except ImportError as exc:
    ENTERPRISE_FEATURES_AVAILABLE = False
    logging.warning("Enterprise features not available: %s", exc)

# Import Guru integration
try:
    from shared.guru_system.guru_integration_helper import get_guru_integration
    guru = get_guru_integration()
    GURU_AVAILABLE = True
except ImportError:
    GURU_AVAILABLE = False
    logging.warning("Guru integration not available")

from ..training_runtime import (
    CHECKPOINT_SCHEMA_VERSION,
    capture_rng_state,
    metric_improved,
    restore_rng_state,
    validate_rng_state,
    seed_everything,
    select_monitor_metric,
)

logger = logging.getLogger(__name__)


class BaseTrainer(ABC):
    """
    Abstract base class for all trainer implementations
    Defines the training loop structure and callbacks
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize trainer with configuration
        
        Args:
            config: Training configuration dictionary containing:
                - dataset_path: Path to dataset
                - output_dir: Where to save trained models
                - learning_rate: Learning rate
                - batch_size: Batch size
                - epochs: Number of epochs
                - optimizer: Optimizer name
                - device: 'cuda' or 'cpu'
                - mixed_precision: bool
        """
        self.config = config
        self.dataset_path = Path(config['dataset_path'])
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state
        self.current_epoch = 0
        self.start_epoch = 0
        self.current_iteration = 0
        self.best_metric: Optional[float] = None
        self.monitor_metric_name: Optional[str] = None
        self.monitor_mode: Optional[str] = None
        self.is_training = False
        self.is_paused = False

        # Reproducibility is owned by the shared runtime contract.
        self.seed = int(config.get("seed", 42))
        self.deterministic = bool(config.get("deterministic", True))
        seed_everything(self.seed, self.deterministic)
        
        # Callbacks for UI updates
        self.callbacks = {
            'on_epoch_start': None,
            'on_epoch_end': None,
            'on_batch_end': None,
            'on_metrics_update': None,
            'on_log_message': None,
            'on_progress_update': None
        }
        
        # Metrics history
        self.metrics_history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rate': []
        }
        
        # Enterprise features
        self.advanced_monitor = None
        self.early_stopping = None
        self.early_stopping_enabled = bool(config.get("early_stopping", True))
        
        # Initialize enterprise features if available
        if ENTERPRISE_FEATURES_AVAILABLE:
            self._setup_enterprise_features()
        
        logger.info(f"Initialized {self.__class__.__name__}")
        logger.info(f"Dataset: {self.dataset_path}")
        logger.info(f"Output: {self.output_dir}")
    
    def _setup_enterprise_features(self):
        """Initialize monitoring; runtime precision and early stopping are separate."""
        try:
            if self.config.get("advanced_monitoring", True):
                experiment_name = f"{self.__class__.__name__}_{self.dataset_path.name}"
                self.advanced_monitor = AdvancedMonitor(
                    log_dir=self.output_dir / "logs",
                    experiment_name=experiment_name,
                    config=self.config,
                )
                logger.info("Advanced monitoring enabled")
            else:
                self.advanced_monitor = None
                logger.info("Advanced monitoring disabled")

            # Early stopping is initialized lazily after validation establishes
            # the monitored metric and its min/max direction.
            self.early_stopping = None

        except Exception as e:
            logger.warning(f"Failed to initialize enterprise monitoring: {e}")
            self.advanced_monitor = None
            self.early_stopping = None

    def _ensure_early_stopping(self, mode: str):
        """Create early stopping once the monitored metric direction is known."""
        if (
            not ENTERPRISE_FEATURES_AVAILABLE
            or not self.early_stopping_enabled
            or self.early_stopping is not None
        ):
            return

        patience = int(self.config.get("early_stopping_patience", 10))
        self.early_stopping = EarlyStopping(
            patience=patience,
            min_delta=float(self.config.get("early_stopping_min_delta", 0.001)),
            mode=mode,
            save_path=self.output_dir / "best_model_early_stop.pth",
        )
        logger.info(
            "Early stopping enabled (patience=%s, mode=%s)",
            patience,
            mode,
        )

    def get_profile_input_size(self):
        """Return a model-appropriate profiling tensor shape."""
        channels = int(getattr(self, "in_channels", 3))
        size = int(getattr(self, "image_size", 224))
        return (channels, size, size)

    def build_trainer_checkpoint_state(self) -> Dict[str, Any]:
        """Return trainer-specific deterministic state for a safe continuation."""
        return {}

    def validate_trainer_checkpoint_state(
        self, state: Dict[str, Any], checkpoint: Dict[str, Any]
    ) -> None:
        """Validate trainer-specific state before any live state is restored."""
        if not isinstance(state, dict):
            raise ValueError("Checkpoint trainer-specific state must be a mapping")

    def restore_trainer_checkpoint_state(self, state: Dict[str, Any]) -> None:
        """Restore trainer-specific state after the checkpoint passes preflight."""

    def build_common_checkpoint_payload(self) -> Dict[str, Any]:
        """Build the shared checkpoint state used by ordinary PyTorch trainers."""
        runtime = getattr(self, "training_runtime", None)
        scheduler = getattr(self, "scheduler", None)
        return {
            "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
            "epoch": self.current_epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scheduler_class": (
                f"{type(scheduler).__module__}.{type(scheduler).__qualname__}"
                if scheduler is not None else None
            ),
            "runtime_state_dict": runtime.state_dict() if runtime is not None else None,
            "trainer_state": self.build_trainer_checkpoint_state(),
            "rng_state": capture_rng_state(),
            "best_metric": self.best_metric,
            "monitor_metric": self.monitor_metric_name,
            "monitor_mode": self.monitor_mode,
            "metrics_history": self.metrics_history,
            "early_stopping_state": (
                {
                    "counter": self.early_stopping.counter,
                    "best_score": self.early_stopping.best_score,
                    "early_stop": self.early_stopping.early_stop,
                }
                if self.early_stopping is not None
                else None
            ),
            "config": self.config,
        }

    def validate_resume_compatibility(self, checkpoint: Dict[str, Any]) -> None:
        """Validate the complete saved contract before restoring mutable state."""
        from collections.abc import Mapping
        import torch

        saved = checkpoint.get("config")
        if not isinstance(saved, dict):
            raise ValueError("Checkpoint has no saved training configuration; safe resume is unavailable.")
        critical = (
            "optimizer", "learning_rate", "weight_decay", "lr_scheduler",
            "scheduler", "batch_size", "image_size", "precision",
            "mixed_precision", "input_channels", "target_channels",
            "model_key", "model_architecture", "model_type", "dataset_type",
            "accumulation_steps", "grad_accumulation", "gradient_clipping",
            "grad_clip_norm", "deterministic", "seed", "epochs", "device",
            "num_workers", "early_stopping", "early_stopping_patience",
            "early_stopping_min_delta", "monitor_metric", "monitor_mode",
        )
        mismatches = []
        for key in critical:
            if key in saved or key in self.config:
                old, new = saved.get(key), self.config.get(key)
                if old != new:
                    mismatches.append(f"{key}: checkpoint={old!r}, requested={new!r}")
        if mismatches:
            raise ValueError(
                "Resume configuration is incompatible with the saved optimizer/scheduler state: "
                + "; ".join(mismatches)
            )

        if checkpoint.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
            raise ValueError("Unsupported checkpoint schema; a complete version-2 recovery checkpoint is required")

        required = {
            "checkpoint_schema_version", "epoch", "model_state_dict",
            "optimizer_state_dict", "rng_state", "trainer_state", "metrics_history",
        }
        missing = required - set(checkpoint)
        if missing:
            raise ValueError(f"Checkpoint is missing required continuation state: {sorted(missing)}")
        if type(checkpoint["epoch"]) is not int or checkpoint["epoch"] < 0:
            raise ValueError("Checkpoint epoch must be a nonnegative completed epoch index")

        saved_model = checkpoint["model_state_dict"]
        current_model = self.model.state_dict()
        if not isinstance(saved_model, Mapping) or set(saved_model) != set(current_model):
            raise ValueError("Checkpoint model parameters do not match the constructed model")
        for key, current_value in current_model.items():
            saved_value = saved_model[key]
            if not torch.is_tensor(saved_value) or tuple(saved_value.shape) != tuple(current_value.shape):
                raise ValueError(f"Checkpoint model tensor is incompatible: {key}")

        saved_optimizer = checkpoint["optimizer_state_dict"]
        current_optimizer = self.optimizer.state_dict()
        if not isinstance(saved_optimizer, Mapping) or not isinstance(saved_optimizer.get("param_groups"), list):
            raise ValueError("Checkpoint optimizer state is invalid")
        saved_groups = saved_optimizer["param_groups"]
        current_groups = current_optimizer["param_groups"]
        if len(saved_groups) != len(current_groups) or any(
            len(saved.get("params", [])) != len(current.get("params", []))
            for saved, current in zip(saved_groups, current_groups)
        ):
            raise ValueError("Checkpoint optimizer parameter groups do not match the current model")
        if not isinstance(saved_optimizer.get("state"), Mapping):
            raise ValueError("Checkpoint optimizer state table is invalid")
        parameter_ids = []
        for group_index, (saved_group, live_group) in enumerate(
            zip(saved_groups, self.optimizer.param_groups)
        ):
            ids = saved_group.get("params", [])
            live_parameters = live_group.get("params", [])
            if len(ids) != len(live_parameters) or len(set(ids)) != len(ids):
                raise ValueError(f"Checkpoint optimizer parameter identities are invalid in group {group_index}")
            parameter_ids.extend(ids)
            for parameter_id, parameter in zip(ids, live_parameters):
                state = saved_optimizer["state"].get(parameter_id, {})
                if not isinstance(state, Mapping):
                    raise ValueError(f"Checkpoint optimizer state is invalid for parameter {parameter_id}")
                for state_name, value in state.items():
                    if torch.is_tensor(value) and value.numel() > 1 and tuple(value.shape) != tuple(parameter.shape):
                        raise ValueError(
                            f"Checkpoint optimizer tensor shape mismatch for {state_name} "
                            f"on parameter {parameter_id}"
                        )
        if set(saved_optimizer["state"]) - set(parameter_ids):
            raise ValueError("Checkpoint optimizer state references unknown parameter identities")

        scheduler = getattr(self, "scheduler", None)
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler is None:
            if scheduler_state is not None:
                raise ValueError("Checkpoint has scheduler state but this trainer has no scheduler")
        else:
            expected_class = f"{type(scheduler).__module__}.{type(scheduler).__qualname__}"
            if checkpoint.get("scheduler_class") != expected_class or not isinstance(scheduler_state, Mapping):
                raise ValueError("Checkpoint scheduler type/state is incompatible")
            from copy import copy
            try:
                # Scheduler state is small; shallow-copy avoids duplicating the
                # optimizer's potentially large accelerator-resident parameters.
                copy(scheduler).load_state_dict(scheduler_state)
            except Exception as exc:
                raise ValueError(f"Checkpoint scheduler state is invalid: {exc}") from exc

        runtime_state = checkpoint.get("runtime_state_dict")
        runtime = getattr(self, "training_runtime", None)
        if runtime is None:
            if runtime_state is not None:
                raise ValueError("Checkpoint has runtime state but this trainer has no runtime")
        else:
            runtime.validate_state_dict(runtime_state)

        history = checkpoint["metrics_history"]
        if not isinstance(history, dict) or any(not isinstance(values, list) for values in history.values()):
            raise ValueError("Checkpoint metrics history is invalid")

        early_state = checkpoint.get("early_stopping_state")
        if early_state is not None:
            if not self.early_stopping_enabled or not ENTERPRISE_FEATURES_AVAILABLE:
                raise ValueError("Checkpoint requires early-stopping support that is unavailable in this runtime")
            if not checkpoint.get("monitor_mode"):
                raise ValueError("Checkpoint early-stopping state has no monitor mode")
            if not isinstance(early_state, dict) or not {
                "counter", "best_score", "early_stop"
            } <= set(early_state):
                raise ValueError("Checkpoint early-stopping state is incomplete")
            if type(early_state["counter"]) is not int or early_state["counter"] < 0:
                raise ValueError("Checkpoint early-stopping patience counter is invalid")
            if type(early_state["early_stop"]) is not bool:
                raise ValueError("Checkpoint early-stopping stop flag is invalid")
            if early_state["best_score"] is not None and not isinstance(early_state["best_score"], (int, float)):
                raise ValueError("Checkpoint early-stopping best score is invalid")
            if not (self.output_dir / "best_model_early_stop.pth").is_file():
                raise ValueError(
                    "Checkpoint has early-stopping state but the continuation is missing "
                    "best_model_early_stop.pth"
                )
        elif (
            self.early_stopping_enabled
            and ENTERPRISE_FEATURES_AVAILABLE
            and checkpoint.get("monitor_mode")
        ):
            raise ValueError("Checkpoint is missing required early-stopping state")

        validate_rng_state(
            checkpoint["rng_state"],
            require_cuda=str(self.config.get("device", "cpu")).lower().startswith("cuda"),
        )
        trainer_state = checkpoint["trainer_state"]
        self.validate_trainer_checkpoint_state(trainer_state, checkpoint)

    def load_checkpoint(self, filepath: Path) -> None:
        """Resume only after the complete checkpoint has passed non-mutating preflight."""
        import torch

        filepath = Path(filepath)
        if not filepath.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {filepath}")
        expected_digest = self.config.get("resume_checkpoint_sha256")
        if expected_digest:
            digest = hashlib.sha256(filepath.read_bytes()).hexdigest()
            if digest != expected_digest:
                raise ValueError("Resume checkpoint SHA-256 does not match the approved recovery request")

        self.log(f"Loading checkpoint: {filepath}", "INFO")
        checkpoint = torch.load(
            filepath,
            # CPU RNG snapshots must remain ByteTensors on CPU; model and optimizer
            # load_state_dict() restore parameters/state to their configured devices.
            map_location="cpu",
            weights_only=False,
        )

        self.validate_resume_compatibility(checkpoint)

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

        scheduler_state = checkpoint.get("scheduler_state_dict")
        if scheduler_state is not None:
            self.scheduler.load_state_dict(scheduler_state)

        runtime_state = checkpoint.get("runtime_state_dict")
        runtime = getattr(self, "training_runtime", None)
        if runtime_state is not None:
            runtime.load_state_dict(runtime_state)

        self.best_metric = checkpoint.get("best_metric")
        self.monitor_metric_name = checkpoint.get("monitor_metric")
        self.monitor_mode = checkpoint.get("monitor_mode")
        self.metrics_history = checkpoint["metrics_history"]

        early_state = checkpoint.get("early_stopping_state")
        if early_state and self.monitor_mode:
            self._ensure_early_stopping(self.monitor_mode)
            if self.early_stopping is not None:
                self.early_stopping.counter = int(early_state["counter"])
                self.early_stopping.best_score = early_state["best_score"]
                self.early_stopping.early_stop = bool(early_state["early_stop"])
                # The matching persisted best weights are carried into the child run.
                self.early_stopping.best_model_state = None

        self.restore_trainer_checkpoint_state(checkpoint["trainer_state"])
        restore_rng_state(checkpoint["rng_state"])

        saved_epoch = int(checkpoint["epoch"])
        self.current_epoch = saved_epoch
        self.start_epoch = saved_epoch + 1

        self.log(
            f"Checkpoint restored; resuming at epoch {self.start_epoch + 1}",
            "SUCCESS",
        )

    def register_callback(self, event: str, callback: Callable):
        """Register callback for training events"""
        if event in self.callbacks:
            self.callbacks[event] = callback
            logger.debug(f"Registered callback for: {event}")
    
    def log(self, message: str, level: str = "INFO"):
        """Log a trainer message and preserve Phoenix's UI-level labels."""
        normalized_level = str(level).upper()
        log_levels = {
            "DEBUG": logging.DEBUG,
            "INFO": logging.INFO,
            "SUCCESS": logging.INFO,
            "WARNING": logging.WARNING,
            "ERROR": logging.ERROR,
            "CRITICAL": logging.CRITICAL,
        }
        if normalized_level not in log_levels:
            raise ValueError(f"Unsupported Phoenix log level: {level}")

        logger.log(log_levels[normalized_level], message)
        if self.callbacks['on_log_message']:
            self.callbacks['on_log_message'](message, normalized_level)
    
    def update_progress(self, epoch: int, total_epochs: int, progress: float):
        """Update progress and call progress callback"""
        if self.callbacks['on_progress_update']:
            self.callbacks['on_progress_update'](epoch, total_epochs, progress)
    
    def update_metrics(self, metrics: Dict[str, float]):
        """Update metrics and call metrics callback"""
        # Store in history
        for key, value in metrics.items():
            if key not in self.metrics_history:
                self.metrics_history[key] = []
            self.metrics_history[key].append(value)
        
        if self.callbacks['on_metrics_update']:
            self.callbacks['on_metrics_update'](metrics)
    
    @abstractmethod
    def load_dataset(self):
        """Load and prepare dataset - MUST BE IMPLEMENTED"""
        pass
    
    @abstractmethod
    def build_model(self):
        """Build and initialize model - MUST BE IMPLEMENTED"""
        pass
    
    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """
        Train one epoch - MUST BE IMPLEMENTED
        
        Returns:
            Dictionary of metrics for this epoch
        """
        pass
    
    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """
        Run validation - MUST BE IMPLEMENTED
        
        Returns:
            Dictionary of validation metrics
        """
        pass
    
    @abstractmethod
    def save_checkpoint(self, filepath: Path):
        """Save model checkpoint - MUST BE IMPLEMENTED"""
        pass
    
    def wait_at_epoch_boundary(self):
        """Wait cooperatively without advancing the epoch or optimizer state."""
        if self.is_paused and self.is_training:
            self.report_phase("Paused at epoch boundary")
        while self.is_paused and self.is_training:
            time.sleep(0.1)
        return self.is_training

    def report_phase(self, phase):
        """Optional observer; phase notifications do not change training state."""
        callback = getattr(self, "live_phase_callback", None)
        if callback:
            callback(phase)

    def train(self):
        """
        Main training loop - REAL TRAINING
        This is NOT a simulation!
        """
        self.is_training = True
        self.training_interrupted = False
        start_time = time.time()
        
        try:
            # Load dataset
            self.log("Loading dataset...", "INFO")
            self.report_phase("Loading dataset")
            self.load_dataset()
            self.log("Dataset loaded successfully", "SUCCESS")
            
            # Build model
            self.log("Building model...", "INFO")
            self.report_phase("Building model")
            self.build_model()
            self.log("Model built successfully", "SUCCESS")

            resume_from = self.config.get("resume_from")
            if resume_from:
                self.load_checkpoint(Path(resume_from))
            
            # Profile model with advanced monitoring
            if self.advanced_monitor:
                self.report_phase("Profiling model")
                self.log("Profiling model...", "INFO")
                profile_results = self.advanced_monitor.profile_model(
                    self.model if hasattr(self, 'model') else None,
                    input_size=self.get_profile_input_size()
                )
                self.log(f"Model parameters: {profile_results.get('total_parameters', 'N/A')}", "INFO")
                self.log(f"Model FLOPs: {profile_results.get('gflops', 'N/A')} GFLOPs", "INFO")
            
            # Training loop
            total_epochs = self.config['epochs']
            self.log(f"Starting training for {total_epochs} epochs", "INFO")
            
            # GURU EVENT #1: Training Started
            if GURU_AVAILABLE:
                guru.send_training_started(
                    model_architecture=self.config.get('model_type', 'unknown'),
                    dataset_name=self.config.get('dataset_name', str(self.config.get('dataset_path', 'unknown'))),
                    batch_size=self.config.get('batch_size', 0),
                    learning_rate=self.config.get('learning_rate', 0.0),
                    metadata={
                        'optimizer': self.config.get('optimizer', 'unknown'),
                        'device': self.config.get('device', 'unknown'),
                        'total_epochs': total_epochs
                    }
                )
            
            last_completed_epoch = self.start_epoch - 1
            for epoch in range(self.start_epoch, total_epochs):
                if not self.wait_at_epoch_boundary():
                    self.log("Training stopped by user", "WARNING")
                    break

                self.current_epoch = epoch
                
                # Epoch start callback
                if self.callbacks['on_epoch_start']:
                    self.callbacks['on_epoch_start'](epoch)
                
                self.log(f"Epoch {epoch + 1}/{total_epochs}", "INFO")
                epoch_started_at = time.time()
                
                # Train one epoch - REAL TRAINING HAPPENS HERE
                self.report_phase(f"Training epoch {epoch + 1}/{total_epochs}")
                train_metrics = self.train_epoch()
                
                # Validate - REAL VALIDATION
                self.report_phase(f"Validating epoch {epoch + 1}/{total_epochs}")
                val_metrics = self.validate()
                
                # Combine metrics
                all_metrics = {**train_metrics, **val_metrics}
                all_metrics["epoch_time"] = time.time() - epoch_started_at
                self.update_metrics(all_metrics)
                
                # Log to advanced monitoring
                if self.advanced_monitor:
                    self.advanced_monitor.log_metrics(train_metrics, epoch, phase='train')
                    self.advanced_monitor.log_metrics(val_metrics, epoch, phase='val')
                    if 'learning_rate' in train_metrics:
                        self.advanced_monitor.log_learning_rate(train_metrics['learning_rate'], epoch)
                
                # Log metrics
                self.log(f"Epoch {epoch + 1} - " + 
                        ", ".join([f"{k}: {v:.4f}" for k, v in all_metrics.items()]))
                
                # GURU EVENT #2: Epoch Completed
                if GURU_AVAILABLE:
                    epoch_time = all_metrics.get('epoch_time', 0.0)
                    guru.send_epoch_completed(
                        epoch=epoch + 1,
                        training_loss=train_metrics.get('loss', train_metrics.get('train_loss', 0.0)),
                        validation_loss=val_metrics.get('loss', val_metrics.get('val_loss', 0.0)),
                        training_accuracy=train_metrics.get(
                            'train_accuracy',
                            train_metrics.get(
                                'train_pixel_accuracy',
                                train_metrics.get('accuracy', 0.0),
                            ),
                        ),
                        validation_accuracy=val_metrics.get('accuracy', 0.0),
                        time_per_epoch=epoch_time,
                        metadata={'all_metrics': all_metrics}
                    )
                
                # Resolve the monitored validation metric and its direction.
                metric_name, metric_value, metric_mode = select_monitor_metric(
                    val_metrics,
                    self.config,
                )
                self.monitor_metric_name = metric_name
                self.monitor_mode = metric_mode
                self._ensure_early_stopping(metric_mode)

                is_best = metric_improved(
                    metric_value,
                    self.best_metric,
                    metric_mode,
                )

                # Update early-stopping state before writing a checkpoint so a
                # resumed run preserves patience/counter state exactly.
                early_stopped = False
                if self.early_stopping:
                    early_stopped = self.early_stopping(
                        metric_value,
                        self.model if hasattr(self, 'model') else None,
                    )

                if is_best:
                    self.best_metric = metric_value
                    best_path = self.output_dir / "best_model.pth"
                    self.report_phase("Saving best checkpoint")
                    self.save_checkpoint(best_path)
                    self.log(
                        f"Saved best model: {metric_name}={metric_value:.4f} "
                        f"({metric_mode})",
                        "SUCCESS",
                    )

                    # GURU EVENT #3: Checkpoint Saved
                    if GURU_AVAILABLE:
                        guru.send_checkpoint_saved(
                            checkpoint_path=str(best_path),
                            validation_accuracy=val_metrics.get('accuracy', 0.0),
                            is_best=True,
                            epoch=epoch + 1,
                            metadata={
                                'checkpoint_type': 'best_model',
                                'monitor_metric': metric_name,
                                'monitor_mode': metric_mode,
                                'monitor_value': metric_value,
                            }
                        )

                last_completed_epoch = epoch

                if early_stopped:
                    self.log(
                        "Early stopping triggered - restoring best model",
                        "WARNING",
                    )
                    if hasattr(self, 'model'):
                        self.early_stopping.restore_best_model(self.model)
                    break

                checkpoint_interval = int(
                    self.config.get("checkpoint_interval", 10)
                )
                if checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
                    checkpoint_path = (
                        self.output_dir / f"checkpoint_epoch_{epoch + 1}.pth"
                    )
                    self.report_phase("Saving periodic checkpoint")
                    self.save_checkpoint(checkpoint_path)
                
                # Update progress
                progress = (epoch + 1) / total_epochs
                self.update_progress(epoch + 1, total_epochs, progress)
                
                # Epoch end callback
                if self.callbacks['on_epoch_end']:
                    self.callbacks['on_epoch_end'](epoch, all_metrics)
            
            if not self.is_training:
                self.report_phase("Interrupted at epoch boundary")
                self.training_interrupted = True
                if last_completed_epoch >= 0:
                    self.current_epoch = last_completed_epoch
                    self.report_phase("Saving interruption checkpoint")
                    self.save_checkpoint(self.output_dir / "interrupted_model.pth")
                self.report_phase("Saving interrupted training history")
                with (self.output_dir / "training_history.json").open("w", encoding="utf-8") as stream:
                    json.dump(self.metrics_history, stream, indent=2)
                if self.advanced_monitor:
                    self.advanced_monitor.close()
                return

            # Training complete
            elapsed = time.time() - start_time
            self.log(f"Training completed in {elapsed / 3600:.2f} hours", "SUCCESS")
            
            # GURU EVENT #4: Training Completed
            if GURU_AVAILABLE:
                converged = self.early_stopping.early_stop if self.early_stopping else (self.current_epoch >= total_epochs - 1)
                final_accuracy_history = self.metrics_history.get("accuracy", [])
                guru.send_training_completed(
                    final_accuracy=(
                        final_accuracy_history[-1]
                        if final_accuracy_history
                        else 0.0
                    ),
                    total_epochs=self.current_epoch + 1,
                    total_time=elapsed,
                    final_model_path=str(self.output_dir / "best_model.pth"),
                    converged=converged,
                    metadata={
                        'final_metrics': self.metrics_history,
                        'best_metric': self.best_metric,
                        'monitor_metric': self.monitor_metric_name,
                        'monitor_mode': self.monitor_mode,
                    }
                )
            
            # Save final model
            final_path = self.output_dir / "final_model.pth"
            self.report_phase("Saving final checkpoint")
            self.save_checkpoint(final_path)
            
            # Save training history
            self.report_phase("Saving training history")
            history_path = self.output_dir / "training_history.json"
            with open(history_path, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)
            
            self.log(f"Training history saved to {history_path}", "INFO")
            
            # Close advanced monitoring
            if self.advanced_monitor:
                self.advanced_monitor.close()
                self.log("TensorBoard/WandB logging closed", "INFO")
                self.log(f"View TensorBoard: tensorboard --logdir {self.output_dir / 'logs'}", "INFO")
            
        except Exception as e:
            self.log(f"Training failed: {str(e)}", "ERROR")
            logger.exception("Training error:")
            
            # GURU EVENT #5: Training Failed
            if GURU_AVAILABLE:
                last_metrics = self.metrics_history if hasattr(self, 'metrics_history') else {}
                guru.send_training_failed(
                    error_message=str(e),
                    failed_at_epoch=self.current_epoch + 1 if hasattr(self, 'current_epoch') else 0,
                    last_metrics=last_metrics,
                    metadata={'error_type': type(e).__name__}
                )
            
            raise
        
        finally:
            self.is_training = False
    
    def pause(self):
        """Pause training"""
        self.is_paused = True
        self.log("Training paused", "WARNING")
    
    def resume(self):
        """Resume training"""
        self.is_paused = False
        self.log("Training resumed", "INFO")
    
    def stop(self):
        """Stop training"""
        self.is_training = False
        self.log("Training stopped", "WARNING")
    
    def get_config(self) -> Dict[str, Any]:
        """Get training configuration"""
        return self.config.copy()
    
    def get_metrics_history(self) -> Dict[str, list]:
        """Get complete metrics history"""
        return self.metrics_history.copy()
    
    def log_hyperparameter_change(self, parameter_name: str, old_value: Any, 
                                  new_value: Any, reason: str = ""):
        """
        Log hyperparameter tuning event to Guru
        Call this method whenever hyperparameters are adjusted
        
        Args:
            parameter_name: Name of parameter (e.g., 'learning_rate', 'batch_size')
            old_value: Previous value
            new_value: New value
            reason: Reason for change
        """
        # GURU EVENT #6: Hyperparameter Tuning
        if GURU_AVAILABLE:
            guru.send_hyperparameter_tuned(
                parameter_name=parameter_name,
                old_value=old_value,
                new_value=new_value,
                reason=reason,
                metadata={
                    'epoch': self.current_epoch if hasattr(self, 'current_epoch') else None,
                    'model_type': self.config.get('model_type', 'unknown')
                }
            )
        self.log(f"Hyperparameter changed: {parameter_name} {old_value} -> {new_value} ({reason})", "INFO")
