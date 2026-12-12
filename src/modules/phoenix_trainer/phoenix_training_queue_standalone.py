"""
Phoenix Training Queue - Standalone Application
Professional training queue that runs independently

Features:
- DearPyGUI standalone interface
- File watcher for new datasets
- Priority management (drag-and-drop reordering)
- Status tracking (pending/active/completed/failed)
- Launch trainer for selected dataset
- Minimize to system tray
- Persistent state (remembers queue between sessions)
"""

import dearpygui.dearpygui as dpg
from pathlib import Path
import json
import time
import threading
import queue as thread_queue
import subprocess
import logging
from typing import Dict, List, Optional
from datetime import datetime

# Ensure src on sys.path
import sys, os
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    Observer = None  # type: ignore
    FileSystemEventHandler = object  # lightweight fallback base

try:
    from . import phoenix_logger as logger
except ImportError:  # Fallback for direct execution
    from shared.essentials.truscore_logging import setup_truscore_logging
    logger = setup_truscore_logging(
        "PhoenixTrainingQueue",
        "phoenix_training_queue.log",
    )

# System tray support
try:
    import os
    # Set DISPLAY environment variable if not set
    if 'DISPLAY' not in os.environ:
        os.environ['DISPLAY'] = ':0'
    
    import pystray
    from PIL import Image, ImageDraw
    TRAY_AVAILABLE = True
except ImportError:
    TRAY_AVAILABLE = False
    logger.warning("Install 'pystray' and 'Pillow' for system tray support: pip install pystray Pillow")
except Exception as e:
    TRAY_AVAILABLE = False
    # Silently disable tray if X11 connection fails

try:
    from .hardware_backend import build_torch_runtime_environment
    from .queue_monitor import QueueMonitorStore, RunLogTailer
    from .atomic_io import atomic_write_json
    from .operator_logging import (
        cli_error,
        cli_info,
        cli_warning,
        configure_operator_console,
        logger_file_path,
    )
except ImportError:
    from modules.phoenix_trainer.hardware_backend import build_torch_runtime_environment
    from modules.phoenix_trainer.queue_monitor import QueueMonitorStore, RunLogTailer
    from modules.phoenix_trainer.atomic_io import atomic_write_json
    from modules.phoenix_trainer.operator_logging import (
        cli_error,
        cli_info,
        cli_warning,
        configure_operator_console,
        logger_file_path,
    )

configure_operator_console(logger)
logging.getLogger('watchdog').setLevel(logging.WARNING)


class DatasetWatcher(FileSystemEventHandler):
    """Watches for new datasets in the pending directory"""
    
    def __init__(self, callback):
        self.callback = callback
        super().__init__()
    
    def on_created(self, event):
        """Called when a file or directory is created"""
        if event.is_directory:
            # New dataset folder created
            dataset_path = Path(event.src_path)
            # Wait a moment for all files to be copied
            time.sleep(0.5)
            logger.info(f"New dataset detected: {dataset_path}")
            self.callback(dataset_path)

    def on_moved(self, event):
        """Recognize atomic staging -> pending publication on Linux/inotify.

        The publisher writes an entire dataset outside pending and moves
        the completed directory into place; on_created alone can miss it.
        Never notify for individual files.
        """
        if event.is_directory:
            dataset_path = Path(event.dest_path)
            logger.info("Atomically published dataset detected: %s", dataset_path)
            self.callback(dataset_path)


class PhoenixTrainingQueueApp:
    """
    Standalone Training Queue Application
    Manages datasets waiting for training
    """
    
    def __init__(self):
        self.datasets: List[Dict] = []
        self.selected_dataset_id = None

        # The queue is the control plane. Actual training always runs in a
        # separate Phoenix Trainer process.
        self.queue_running = False
        self.trainer_process = None
        self.active_dataset_id = None
        self._ui_events = thread_queue.Queue()
        self.accelerator_capabilities = None
        self._recovery_in_progress = set()
        
        # Paths
        self.project_root = Path(__file__).parents[3]
        self.queue_dir = self.project_root / "exports" / "training_queue"
        self.pending_dir = self.queue_dir / "pending"
        self.active_dir = self.queue_dir / "active"
        self.completed_dir = self.queue_dir / "completed"
        self.failed_dir = self.queue_dir / "failed"
        self.interrupted_dir = self.queue_dir / "interrupted"
        self.state_file = self.queue_dir / "queue_state.json"
        self.monitor_dir = self.queue_dir / "monitor"
        self.monitor_event_file = self.monitor_dir / "queue_events.jsonl"
        self.monitor_session_id = (
            f"queue_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{os.getpid()}"
        )
        self.monitor_store = QueueMonitorStore(
            self.monitor_event_file,
            self.monitor_session_id,
            memory_limit=1000,
        )
        self.run_log_tailer = RunLogTailer()
        self._last_status_signature = None
        self._monitor_text_cache = ""
        self._show_monitor_history = False
        
        # Ensure directories exist
        for dir_path in [
            self.pending_dir,
            self.active_dir,
            self.completed_dir,
            self.failed_dir,
            self.interrupted_dir,
            self.monitor_dir,
        ]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # File watcher
        self.observer = None
        
        # Window state
        self.window_visible = True
        
        # Theme colors matching TruScore
        self.colors = {
            'background': (30, 30, 35),
            'panel': (40, 40, 45),
            'header': (45, 45, 50),
            'accent': (0, 191, 255),  # Cyan
            'success': (76, 175, 80),
            'warning': (255, 152, 0),
            'error': (244, 67, 54),
            'text': (240, 240, 240),
            'text_dim': (160, 160, 160)
        }
    
    def setup_dpg(self):
        """Initialize DearPyGUI and create main window"""
        dpg.create_context()
        dpg.configure_app(manual_callback_management=True)

        # Setup viewport
        dpg.create_viewport(
            title="TruScore Phoenix Training Queue",
            width=1450,
            height=900,
            resizable=True,
            min_width=1200,
            min_height=700
        )
        
        # Apply theme
        self.apply_theme()
        
        # Create main window
        with dpg.window(label="Phoenix Training Queue", tag="primary_window", no_close=True):
            
            # Header
            self.create_header()
            
            dpg.add_separator()
            
            # Main layout: queue list + persistent operations console.
            with dpg.group(horizontal=True):
                with dpg.child_window(width=500, height=-1, tag="queue_panel"):
                    self.create_queue_panel()

                with dpg.child_window(width=-1, height=-1, tag="right_panel"):
                    with dpg.tab_bar():
                        with dpg.tab(label="Dataset Configuration"):
                            self.create_details_panel()
                        with dpg.tab(label="Queue Diagnostics"):
                            self.create_monitor_panel()
        
        # Load saved queue state
        self.load_queue_state()
        self._record_monitor_event(
            "queue_opened",
            f"Queue monitor session started: {self.monitor_session_id}",
            status="ready",
        )
        self._refresh_monitor_view()
        
        # Start file watcher
        self.start_file_watcher()
        
        # Setup DearPyGUI
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window("primary_window", True)
        threading.Thread(target=self._probe_accelerator, daemon=True, name="phoenix-gpu-probe").start()
    
    def _probe_accelerator(self):
        """Probe in an isolated process; never allocate a GPU context in the queue."""
        try:
            result = subprocess.run(
                [sys.executable, "-c", "import json; from modules.phoenix_trainer.hardware_backend import probe_torch_accelerator; print(json.dumps(probe_torch_accelerator().to_dict()))"],
                cwd=str(SRC_PATH), env=build_torch_runtime_environment(),
                capture_output=True, text=True, timeout=120, check=True,
            )
            capabilities = json.loads(result.stdout.strip().splitlines()[-1])
        except Exception as exc:
            logger.exception("Accelerator capability probe failed")
            capabilities = {"ready": False, "error": str(exc)}
        self._ui_events.put(("accelerator_capabilities", capabilities))

    def _supported_precisions(self, dataset):
        if str(dataset.get("hardware_hint", "gpu")).lower() == "cpu":
            return ["fp32"]
        caps = getattr(self, "accelerator_capabilities", None) or {}
        if not caps.get("ready"):
            return []
        return [mode for mode in ("fp32", "fp16", "bf16") if caps.get(mode + "_compute")]

    def apply_theme(self):
        """Apply TruScore theme"""
        with dpg.theme() as global_theme:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, self.colors['background'])
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, self.colors['panel'])
                dpg.add_theme_color(dpg.mvThemeCol_Button, self.colors['accent'])
                dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (0, 150, 200))
                dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (0, 120, 170))
                dpg.add_theme_color(dpg.mvThemeCol_Text, self.colors['text'])
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 5)
                dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 7)
        
        dpg.bind_theme(global_theme)
    
    def create_header(self):
        """Create queue controls and runtime status."""
        with dpg.group(horizontal=False):
            dpg.add_text("Phoenix Training Queue", color=self.colors["accent"])
            dpg.add_text(
                "Queue datasets now; Phoenix Trainer workers run one at a time.",
                color=self.colors["text_dim"],
            )

            with dpg.group(horizontal=True):
                dpg.add_button(label="Refresh Queue", callback=self.refresh_queue)
                dpg.add_button(
                    label="Start Queue",
                    tag="start_queue_btn",
                    callback=self.start_queue,
                )
                dpg.add_button(
                    label="Stop After Current",
                    tag="stop_queue_btn",
                    callback=self.stop_queue,
                    enabled=False,
                )
                dpg.add_button(label="Clear Completed", callback=self.clear_completed)
                dpg.add_button(label="Save State", callback=self.save_queue_state)
                dpg.add_button(label="Minimize", callback=self.minimize_window)

                dpg.add_spacer(width=20)
                dpg.add_text(
                    "",
                    tag="queue_status_text",
                    color=self.colors["text_dim"],
                )
    def create_queue_panel(self):
        """Create the dataset queue list panel"""
        dpg.add_text("Training Queue", color=self.colors['success'])
        dpg.add_separator()
        
        # Queue list
        with dpg.child_window(height=-50, tag="queue_list_container"):
            dpg.add_text("No datasets in queue", tag="empty_queue_message", 
                        color=self.colors['text_dim'])
        
        dpg.add_separator()
        
        # Queue controls
        with dpg.group(horizontal=True):
            dpg.add_button(label="▲ Move Up", callback=self.move_dataset_up)
            dpg.add_button(label="▼ Move Down", callback=self.move_dataset_down)
            dpg.add_button(label="Remove", callback=self.remove_dataset)
    
    def create_details_panel(self):
        """Create dataset details and actions panel"""
        dpg.add_text("Dataset Details", color=self.colors['success'])
        dpg.add_separator()
        
        with dpg.child_window(height=-65, tag="details_container", border=False):
            dpg.add_text("Select a dataset to view details", tag="no_selection_message",
                        color=self.colors['text_dim'])
        
        dpg.add_separator()
        
        # Action buttons
        with dpg.group(horizontal=True):
            dpg.add_button(label="🚀 Train Now", callback=self.train_selected, width=150, height=40)
            dpg.add_button(label="📊 View Dataset", callback=self.view_dataset, width=150, height=40)
            dpg.add_button(label="Copy Dataset Details", callback=self._copy_selected_details, width=180, height=40)
    
    def create_monitor_panel(self):
        """Create the persistent queue operations monitor."""
        dpg.add_text("Operations Monitor", color=self.colors["success"])
        dpg.add_text(
            "Current session by default. Previous sessions are retained on disk.",
            color=self.colors["text_dim"],
        )
        dpg.add_separator()

        with dpg.group(horizontal=True):
            dpg.add_text("State:")
            dpg.add_text("Idle", tag="monitor_state_text", color=self.colors["accent"])
            dpg.add_spacer(width=20)
            dpg.add_text("Job:")
            dpg.add_text("None", tag="monitor_job_text", color=self.colors["text_dim"])

        dpg.add_progress_bar(
            tag="monitor_progress_bar",
            default_value=0.0,
            width=-1,
            height=20,
        )
        dpg.add_text(
            "No active training",
            tag="monitor_progress_text",
            color=self.colors["text_dim"],
        )
        dpg.add_text(
            "Metrics: --",
            tag="monitor_metrics_text",
            color=self.colors["text_dim"],
            wrap=800,
        )

        with dpg.group(horizontal=True):
            dpg.add_button(
                label="Copy Timeline",
                callback=self._copy_monitor_timeline,
            )
            dpg.add_button(
                label="Open Monitor Log",
                callback=self._open_external_path,
                user_data=str(self.monitor_event_file),
            )
            dpg.add_button(
                label="Refresh Monitor",
                callback=lambda: self._refresh_monitor_view(),
            )

        dpg.add_checkbox(label="Show recent session history", default_value=False, callback=self._toggle_monitor_history)
        dpg.add_input_text(
            tag="operations_monitor_text",
            default_value="",
            multiline=True,
            readonly=True,
            width=-1,
            height=-1,
        )

    def _copy_monitor_timeline(self, sender=None, app_data=None, user_data=None):
        """Copy the visible persistent operations timeline."""
        del sender, app_data, user_data
        dpg.set_clipboard_text(self._monitor_text_cache)

    def _record_monitor_event(
        self,
        event_type: str,
        message: str,
        *,
        dataset: Optional[str] = None,
        run_id: Optional[str] = None,
        status: Optional[str] = None,
        details: Optional[Dict] = None,
        refresh: bool = True,
    ):
        """Append one durable operator event and optionally refresh the UI."""
        event = self.monitor_store.append(
            event_type,
            message,
            dataset=dataset,
            run_id=run_id,
            status=status,
            details=details,
        )

        cli_events = {
            "queue_started",
            "queue_stop_requested",
            "dataset_dispatched",
            "dataset_completed",
            "dataset_failed",
            "worker_launch_failed",
            "worker_exit_unresolved",
        }
        if event_type in cli_events:
            if status == "failed" or "failed" in event_type or "unresolved" in event_type:
                cli_error(logger, "Phoenix | %s", message)
                detail_path = None
                if details:
                    detail_path = (
                        details.get("log")
                        or details.get("run_log")
                        or details.get("error_log")
                    )
                detail_path = detail_path or logger_file_path(logger)
                if detail_path:
                    cli_error(logger, "Phoenix | Details: %s", detail_path)
            elif event_type == "queue_stop_requested":
                cli_warning(logger, "Phoenix | %s", message)
            else:
                cli_info(logger, "Phoenix | %s", message)
        else:
            logger.info("MONITOR | %s", message)

        if refresh and dpg.does_item_exist("operations_monitor_text"):
            self._refresh_monitor_view()
        return event

    def _toggle_monitor_history(self, sender, app_data):
        self._show_monitor_history = bool(app_data)
        self._refresh_monitor_view()

    def _refresh_monitor_view(self):
        """Render the recent durable event timeline into the Queue UI."""
        lines = [
            self.monitor_store.format_event(event)
            for event in (self.monitor_store.recent(350) if self._show_monitor_history else self.monitor_store.current_session(350))
        ]
        self._monitor_text_cache = "\n".join(lines)

        if dpg.does_item_exist("operations_monitor_text"):
            dpg.set_value("operations_monitor_text", self._monitor_text_cache)

    @staticmethod
    def _read_json_file(path: Path) -> Optional[Dict]:
        """Read monitor IPC JSON without treating transient absence as failure."""
        try:
            if not path.exists():
                return None
            text = path.read_text(encoding="utf-8")
            if not text.strip():
                return None
            return json.loads(text)
        except json.JSONDecodeError:
            # Cross-process IPC is published atomically by Phoenix. If an older
            # pre-atomic file is encountered, skip this frame and retry next poll.
            logger.debug("Monitor JSON not yet readable: %s", path)
            return None
        except OSError:
            logger.debug("Monitor JSON temporarily unavailable: %s", path)
            return None

    def _set_monitor_runtime_display(
        self,
        *,
        state: str,
        dataset_name: Optional[str],
        progress: float = 0.0,
        epoch: int = 0,
        total_epochs: int = 0,
        metrics: Optional[Dict] = None,
    ):
        """Update persistent current-job monitor widgets."""
        if dpg.does_item_exist("monitor_state_text"):
            dpg.set_value("monitor_state_text", state)
        if dpg.does_item_exist("monitor_job_text"):
            dpg.set_value("monitor_job_text", dataset_name or "None")
        if dpg.does_item_exist("monitor_progress_bar"):
            dpg.set_value(
                "monitor_progress_bar",
                min(max(float(progress), 0.0), 1.0),
            )
        if dpg.does_item_exist("monitor_progress_text"):
            if dataset_name:
                epoch_text = (
                    f" | epoch {epoch}/{total_epochs}"
                    if total_epochs
                    else ""
                )
                dpg.set_value(
                    "monitor_progress_text",
                    f"{float(progress) * 100:.1f}%{epoch_text}",
                )
            else:
                dpg.set_value("monitor_progress_text", "No active training")
        if dpg.does_item_exist("monitor_metrics_text"):
            if metrics:
                metric_text = ", ".join(
                    f"{key}={value:.4f}" if isinstance(value, (int, float))
                    else f"{key}={value}"
                    for key, value in metrics.items()
                )
                dpg.set_value("monitor_metrics_text", f"Metrics: {metric_text}")
            else:
                dpg.set_value("monitor_metrics_text", "Metrics: --")

    def _poll_active_training(self):
        """Mirror active worker status and run.log into the persistent monitor."""
        if self.active_dataset_id is None:
            return

        dataset = next(
            (d for d in self.datasets if d["id"] == self.active_dataset_id),
            None,
        )
        if not dataset:
            return

        dataset_path = Path(dataset["path"])
        dataset_name = dataset.get("name", dataset_path.name)

        status_data = self._read_json_file(dataset_path / "training_status.json")
        if status_data:
            progress = float(status_data.get("progress", 0.0) or 0.0)
            epoch = int(status_data.get("current_epoch", 0) or 0)
            total_epochs = int(status_data.get("total_epochs", 0) or 0)
            metrics = status_data.get("metrics") or {}
            status = str(status_data.get("status", "training"))

            self._set_monitor_runtime_display(
                state=status,
                dataset_name=dataset_name,
                progress=progress,
                epoch=epoch,
                total_epochs=total_epochs,
                metrics=metrics,
            )

            signature = (
                status,
                epoch,
                total_epochs,
                round(progress, 6),
                json.dumps(metrics, sort_keys=True, default=str),
                status_data.get("error"),
            )
            if signature != self._last_status_signature:
                self._last_status_signature = signature
                message = (
                    f"{status.upper()} | epoch {epoch}/{total_epochs} | "
                    f"{progress * 100:.1f}%"
                )
                if metrics:
                    message += " | " + ", ".join(
                        f"{key}={value:.4f}" if isinstance(value, (int, float))
                        else f"{key}={value}"
                        for key, value in metrics.items()
                    )
                if status_data.get("error"):
                    message += f" | error={status_data['error']}"

                self._record_monitor_event(
                    "training_status",
                    message,
                    dataset=dataset_name,
                    status=status,
                    details=status_data,
                )

        run_reference = self._read_json_file(dataset_path / "training_run.json")
        if not run_reference:
            return

        run_id = run_reference.get("run_id")
        run_dir = run_reference.get("run_dir")
        if run_id:
            dataset["run_id"] = run_id
        if run_dir:
            dataset["run_dir"] = run_dir

        run_log = run_reference.get("log")
        if not run_log:
            return

        new_lines = self.run_log_tailer.read_new(Path(run_log))
        if not new_lines:
            return

        for line in new_lines:
            self.monitor_store.append(
                "worker_log",
                line,
                dataset=dataset_name,
                run_id=run_id,
                status="training",
            )
        self._refresh_monitor_view()

    def refresh_queue(self):
        """Reconcile pending jobs without discarding historical records."""
        self._reconcile_pending_directory()

    def load_dataset_info(self, dataset_path: Path):
        """Load dataset configuration from directory"""
        if dataset_path.name.startswith(".") or not dataset_path.is_dir():
            return
        config_file = dataset_path / "dataset_config.json"
        
        if config_file.exists():
            try:
                with open(config_file, 'r') as f:
                    config = json.load(f)
                
                # 🚨 FIX: Use 'pipeline' field (not 'model_type')
                dataset_info = {
                    'id': max((d['id'] for d in self.datasets), default=0) + 1,
                    'name': config.get('dataset_name', dataset_path.name),
                    'path': str(dataset_path),
                    'model_type': config.get('pipeline', config.get('model_type', 'Unknown')),  # Try 'pipeline' first
                    'priority': config.get('priority', 1),
                    'hardware_hint': config.get('hardware_hint', 'cpu'),
                    'image_count': config.get('image_count', 0),
                    'status': 'pending',
                    'added': config.get('export_time', datetime.now().isoformat()),
                    'config': config
                }
                
                self.datasets.append(dataset_info)
                # Logging suppressed for clean CLI
                
            except Exception as e:
                pass  # Errors logged to file, not console
        else:
            # No config file, create basic info
            dataset_info = {
                'id': max((d['id'] for d in self.datasets), default=0) + 1,
                'name': dataset_path.name,
                'path': str(dataset_path),
                'model_type': 'Unknown',
                'image_count': 0,
                'status': 'pending',
                'added': datetime.now().isoformat(),
                'config': {}
            }
            self.datasets.append(dataset_info)
    
    def _display_job_status(self, dataset):
        if dataset.get("status") in {"pending", "queued"}:
            return "ready" if self._configuration_ready(dataset) else "unconfigured"
        return dataset.get("status", "unknown")

    def update_queue_display(self):
        """Update the queue list display"""
        # Clear existing list
        if dpg.does_item_exist("queue_list_container"):
            dpg.delete_item("queue_list_container", children_only=True)
        
        if not self.datasets:
            dpg.add_text("No datasets in queue", tag="empty_queue_message",
                        color=self.colors['text_dim'], parent="queue_list_container")
        else:
            for dataset in self.datasets:
                with dpg.group(horizontal=False, parent="queue_list_container"):
                    # Dataset card
                    with dpg.child_window(height=110, border=True):
                        dpg.add_text(f"📦 {dataset['name']}", color=self.colors['accent'])
                        dpg.add_text(f"Model: {dataset['model_type']} | Priority: {dataset.get('priority',1)} | HW: {dataset.get('hardware_hint','cpu')}", color=self.colors['text_dim'])
                        dpg.add_text(f"Images: {dataset.get('image_count',0)} | Status: {self._display_job_status(dataset)}", 
                                   color=self.colors['text_dim'])
                        
                        # Selection button
                        dpg.add_button(label="Select", 
                                     callback=lambda s, a, u: self.select_dataset(u),
                                     user_data=dataset['id'],
                                     width=-1)
                    
                    dpg.add_spacer(height=5)
        
        # Update status text
        self.update_status_text()

        # Keep the selected dataset details synchronized with status/path changes.
        if self.selected_dataset_id is not None and any(
            d["id"] == self.selected_dataset_id for d in self.datasets
        ):
            self.select_dataset(self.selected_dataset_id)
    
    def update_status_text(self):
        """Update queue and trainer-process status."""
        pending = sum(1 for d in self.datasets if d.get("status") == "pending")
        running_name = None
        if self.active_dataset_id is not None:
            active = next(
                (d for d in self.datasets if d["id"] == self.active_dataset_id),
                None,
            )
            running_name = active["name"] if active else None

        if running_name:
            status = f"Running: {running_name} | Pending: {pending}"
        elif self.queue_running:
            status = f"Queue running | Pending: {pending}"
        else:
            status = f"Queue stopped | Pending: {pending}"

        if dpg.does_item_exist("queue_status_text"):
            dpg.set_value("queue_status_text", status)
    def _copy_selected_details(self, sender=None, app_data=None, user_data=None):
        """Copy current dataset metadata, draft settings and hardware capabilities."""
        dataset = next((d for d in self.datasets if d["id"] == self.selected_dataset_id), None)
        if dataset is None:
            return
        payload = {
            "dataset": dataset,
            "accelerator": getattr(self, "accelerator_capabilities", None),
            "supported_precisions": self._supported_precisions(dataset),
        }
        dpg.set_clipboard_text(json.dumps(payload, indent=2, sort_keys=True, default=str))

    def _copy_text_to_clipboard(self, sender=None, app_data=None, user_data=None):
        """Copy queue/run details as plain text for diagnostics and reporting."""
        del sender, app_data
        if user_data is not None:
            dpg.set_clipboard_text(str(user_data))

    def _open_external_path(self, sender=None, app_data=None, user_data=None):
        """Open a dataset or run directory in the platform file manager."""
        del sender, app_data
        if not user_data:
            return

        path = str(user_data)
        import platform

        if platform.system() == "Linux":
            subprocess.Popen(["xdg-open", path])
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", path])
        elif platform.system() == "Windows":
            subprocess.Popen(["explorer", path])

    def select_dataset(self, dataset_id: int):
        """Select a dataset and show copyable requested/resolved run details."""
        self.selected_dataset_id = dataset_id

        dataset = next((d for d in self.datasets if d["id"] == dataset_id), None)
        if not dataset:
            return

        if dpg.does_item_exist("details_container"):
            dpg.delete_item("details_container", children_only=True)

        config = dataset.get("config", {})
        dataset_path = Path(dataset["path"])
        requested_training = config.get("training_config", {})
        draft = config.get("training_configuration_draft", {})
        editor_training = dict(requested_training, **draft)
        requested_json = json.dumps(
            requested_training,
            indent=2,
            sort_keys=True,
        )

        run_reference = None
        resolved_training = None
        run_manifest = None
        run_ref_path = dataset_path / "training_run.json"
        if run_ref_path.exists():
            try:
                run_reference = json.loads(
                    run_ref_path.read_text(encoding="utf-8")
                )
                resolved_path = Path(run_reference["training_config"])
                if resolved_path.exists():
                    resolved_training = json.loads(
                        resolved_path.read_text(encoding="utf-8")
                    )

                manifest_path = Path(run_reference["run_manifest"])
                if manifest_path.exists():
                    run_manifest = json.loads(
                        manifest_path.read_text(encoding="utf-8")
                    )
            except Exception:
                logger.exception(
                    "Could not load training run reference for %s",
                    dataset_path,
                )

        with dpg.group(parent="details_container"):
            dpg.add_text(dataset["name"], color=self.colors["accent"])
            dpg.add_separator()

            dpg.add_text(
                f"Dataset Type: {config.get('dataset_type', 'Unknown')}"
            )
            dpg.add_text(
                f"Model Architecture: {config.get('model_architecture', 'Unknown')}"
            )
            dpg.add_text(f"Pipeline: {dataset['model_type']}")
            dpg.add_text(f"Images: {dataset['image_count']}")
            dpg.add_text(f"Status: {dataset['status']}")
            if dataset.get("status") in {"completed", "failed", "interrupted"}:
                if config.get("model_key") == "dual_contour_unet":
                    dpg.add_button(label="Create New Training Run", callback=self._clone_completed_job, user_data=dataset_id)
                if dataset.get("status") == "interrupted" and config.get("model_key") == "dual_contour_unet":
                    try:
                        from modules.phoenix_trainer.resume_run import inspect_interrupted_run
                        recovery_info = inspect_interrupted_run(dataset_path, validate_payload=False)
                        status_info = self._read_json_file(dataset_path / "training_status.json") or {}
                        completed = int(status_info.get("current_epoch", 0))
                        total = int(status_info.get("total_epochs", recovery_info["resolved_config"].get("epochs", 0)))
                        dpg.add_text(
                            f"Safe continuation available — completed epoch {completed}/{total}. "
                            "The interrupted run and its checkpoints will remain unchanged.",
                            color=self.colors["success"],
                            wrap=420,
                        )
                        dpg.add_button(
                            label="Resume Interrupted Run",
                            callback=self._resume_interrupted_job,
                            user_data=dataset_id,
                        )
                    except Exception as exc:
                        dpg.add_text(
                            f"Resume unavailable: {exc}",
                            color=self.colors["warning"],
                            wrap=420,
                        )
                if run_reference and run_reference.get("run_dir"):
                    dpg.add_button(label="Open Training Results", callback=self._open_run_results, user_data=run_reference["run_dir"])
            dpg.add_text(
                f"Priority: {dataset.get('priority', 1)} | "
                f"HW: {dataset.get('hardware_hint', 'cpu')}"
            )
            dpg.add_text(f"Added: {dataset['added'][:16]}")

            dpg.add_separator()
            dpg.add_text("Dataset Path:", color=self.colors["accent"])
            dpg.add_input_text(
                default_value=str(dataset_path),
                readonly=True,
                width=-1,
            )
            dpg.add_button(
                label="Copy Dataset Path",
                callback=self._copy_text_to_clipboard,
                user_data=str(dataset_path),
            )

            dpg.add_separator()
            dpg.add_text(
                "Requested Training Config:",
                color=self.colors["accent"],
            )
            if (
                config.get("model_key") == "dual_contour_unet"
                and dataset.get("status") in {"pending", "queued"}
                and config.get("recovery_schema") == "truscore_phoenix_recovery_request_v1"
            ):
                inherited_json = json.dumps(requested_training, indent=2, sort_keys=True)
                dpg.add_text(
                    "Checkpoint continuation: inherited settings are locked to the parent run. "
                    "Changing them would invalidate optimizer/scheduler compatibility.",
                    color=self.colors["warning"],
                    wrap=420,
                )
                dpg.add_input_text(
                    default_value=inherited_json,
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=220,
                )
                dpg.add_button(
                    label="Copy Inherited Continuation Config",
                    callback=self._copy_text_to_clipboard,
                    user_data=inherited_json,
                )
                dpg.add_text(
                    "Configuration inherited and approved from the interrupted run.",
                    color=self.colors["success"],
                )
            elif config.get("model_key") == "dual_contour_unet" and dataset.get("status") in {"pending", "queued"}:
                dpg.add_text("Edit settings, then save and approve before dispatch.")
                fields = {}
                with dpg.tab_bar():
                    with dpg.tab(label="Training & Optimizer"):
                        for key, label, default in (
                            ("epochs", "Epochs", 50),
                            ("batch_size", "Batch size", 1),
                            ("image_size", "Patch size (px)", 512),
                            ("checkpoint_interval", "Checkpoint interval", 5),
                        ):
                            fields[key] = dpg.add_input_int(label=label, default_value=int(editor_training.get(key, default)), width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, key))
                        for key, label, default in (
                            ("learning_rate", "Learning rate", 0.0001),
                            ("weight_decay", "Weight decay (AdamW)", 0.01),
                        ):
                            fields[key] = dpg.add_input_double(label=label, default_value=float(editor_training.get(key, default)), format="%.8f", width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, key))
                        fields["optimizer"] = dpg.add_combo(["adamw", "adam"], label="Optimizer", default_value=editor_training.get("optimizer", "adamw"), width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, "optimizer"))
                        supported = self._supported_precisions(dataset)
                        caps = getattr(self, "accelerator_capabilities", None) or {}
                        dpg.add_text(f"GPU: {caps.get('name', 'Checking accelerator...')} | {caps.get('backend', 'pending')}")
                        for mode in ("fp32", "fp16", "bf16"):
                            if mode not in supported:
                                dpg.add_text(f"{mode.upper()} unavailable: {caps.get('precision_errors', {}).get(mode, caps.get('error', 'Not verified for this device'))}", wrap=350)
                        fields["precision"] = dpg.add_combo(supported, label="Precision", default_value=editor_training.get("precision", "fp16" if dataset.get("hardware_hint") != "cpu" else "fp32"), width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, "precision"))
                    with dpg.tab(label="Stability & Reproducibility"):
                        for key, label, default in (
                            ("early_stopping", "Early stopping", True),
                            ("grad_accumulation", "Gradient accumulation", False),
                            ("gradient_clipping", "Gradient clipping", True),
                            ("deterministic", "Deterministic training", True),
                        ):
                            fields[key] = dpg.add_checkbox(label=label, default_value=bool(editor_training.get(key, default)), callback=self._invalidate_configuration_edit, user_data=(dataset_id, key))
                        for key, label, default in (
                            ("early_stopping_patience", "Early stopping patience", 10),
                            ("accumulation_steps", "Accumulation steps", 1),
                            ("seed", "Random seed", 42),
                            ("num_workers", "Data loader workers", 2),
                        ):
                            fields[key] = dpg.add_input_int(label=label, default_value=int(editor_training.get(key, default)), width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, key))
                        for key, label, default in (
                            ("grad_clip_norm", "Gradient clip norm", 1.0),
                            ("early_stopping_min_delta", "Early stopping minimum improvement", 0.001),
                        ):
                            fields[key] = dpg.add_input_double(label=label, default_value=float(editor_training.get(key, default)), format="%.8f", width=140, callback=self._invalidate_configuration_edit, user_data=(dataset_id, key))
                        dpg.add_text("FP16/BF16 require GPU support. Scheduler: cosine annealing (backend fixed)", wrap=350)
                status_item = dpg.add_text("Ready" if self._configuration_ready(dataset) else "Configuration approval required", tag="configuration_status")
                dpg.add_button(label="Save and Approve Configuration", callback=self._save_dual_contour_configuration, user_data=(dataset_id, fields, status_item))
            elif requested_training:
                dpg.add_input_text(
                    default_value=requested_json,
                    multiline=True,
                    readonly=True,
                    width=-1,
                    height=180,
                )
                dpg.add_button(
                    label="Copy Requested Config",
                    callback=self._copy_text_to_clipboard,
                    user_data=requested_json,
                )
            else:
                dpg.add_text(
                    "No training_config was stored in dataset_config.json",
                    color=self.colors["text_dim"],
                )

            if run_reference:
                dpg.add_separator()
                dpg.add_text(
                    "Interrupted Training Run:" if dataset.get("status") == "interrupted" else "Training Run:",
                    color=self.colors["warning"] if dataset.get("status") == "interrupted" else self.colors["success"],
                )
                dpg.add_text(
                    f"Run ID: {run_reference.get('run_id', 'Unknown')}"
                )
                run_dir = run_reference.get("run_dir", "")
                dpg.add_input_text(
                    default_value=run_dir,
                    readonly=True,
                    width=-1,
                )
                with dpg.group(horizontal=True):
                    dpg.add_button(
                        label="Copy Run Path",
                        callback=self._copy_text_to_clipboard,
                        user_data=run_dir,
                    )
                    dpg.add_button(
                        label="Open Run Folder",
                        callback=self._open_external_path,
                        user_data=run_dir,
                    )

                if run_manifest is not None:
                    final_metrics = run_manifest.get("final_metrics", {})
                    summary_payload = {
                        "run_id": run_manifest.get("run_id"),
                        "status": run_manifest.get("status"),
                        "started_at": run_manifest.get("started_at"),
                        "ended_at": run_manifest.get("ended_at"),
                        "final_metrics": final_metrics,
                        "error": run_manifest.get("error"),
                    }
                    summary_json = json.dumps(
                        summary_payload,
                        indent=2,
                        sort_keys=True,
                    )
                    dpg.add_text(
                        "Run Summary:",
                        color=self.colors["accent"],
                    )
                    dpg.add_input_text(
                        default_value=summary_json,
                        multiline=True,
                        readonly=True,
                        width=-1,
                        height=150,
                    )
                    dpg.add_button(
                        label="Copy Run Summary",
                        callback=self._copy_text_to_clipboard,
                        user_data=summary_json,
                    )

                if resolved_training is not None:
                    resolved_json = json.dumps(
                        resolved_training,
                        indent=2,
                        sort_keys=True,
                    )
                    dpg.add_text(
                        "Resolved Training Config:",
                        color=self.colors["accent"],
                    )
                    dpg.add_input_text(
                        default_value=resolved_json,
                        multiline=True,
                        readonly=True,
                        width=-1,
                        height=220,
                    )
                    dpg.add_button(
                        label="Copy Resolved Config",
                        callback=self._copy_text_to_clipboard,
                        user_data=resolved_json,
                    )

    def move_dataset_up(self):
        """Move selected dataset up in priority"""
        if not self.selected_dataset_id or len(self.datasets) < 2:
            return
        
        # Find dataset index
        idx = next((i for i, d in enumerate(self.datasets) if d['id'] == self.selected_dataset_id), None)
        if idx is not None and idx > 0:
            # Swap with previous
            self.datasets[idx], self.datasets[idx - 1] = self.datasets[idx - 1], self.datasets[idx]
            self.update_queue_display()
    
    def move_dataset_down(self):
        """Move selected dataset down in priority"""
        if not self.selected_dataset_id or len(self.datasets) < 2:
            return
        
        # Find dataset index
        idx = next((i for i, d in enumerate(self.datasets) if d['id'] == self.selected_dataset_id), None)
        if idx is not None and idx < len(self.datasets) - 1:
            # Swap with next
            self.datasets[idx], self.datasets[idx + 1] = self.datasets[idx + 1], self.datasets[idx]
            self.update_queue_display()
    
    def remove_dataset(self):
        """Remove selected dataset from queue"""
        if not self.selected_dataset_id:
            return
        
        # Remove dataset
        self.datasets = [d for d in self.datasets if d['id'] != self.selected_dataset_id]
        self.selected_dataset_id = None
        self.update_queue_display()
        
        # Clear details panel
        if dpg.does_item_exist("details_container"):
            dpg.delete_item("details_container", children_only=True)
            dpg.add_text("Select a dataset to view details", tag="no_selection_message",
                        color=self.colors['text_dim'], parent="details_container")
    
    @staticmethod
    def _configuration_ready(dataset):
        config = dataset.get("config", {})
        return config.get("model_key") != "dual_contour_unet" or (config.get("training_configuration_approved") is True and not config.get("training_configuration_draft") and config.get("approved_training_config") == config.get("training_config"))

    def _invalidate_configuration_edit(self, sender=None, app_data=None, user_data=None):
        dataset_id, key = user_data
        dataset = next((d for d in self.datasets if d["id"] == dataset_id), None)
        if not dataset or dataset.get("status") not in {"pending", "queued"}:
            return
        config = dict(dataset.get("config", {}))
        config["training_configuration_approved"] = False
        config["training_configuration_draft"] = dict(config.get("training_configuration_draft", {}), **{key: app_data})
        dataset["config"] = config
        try:
            atomic_write_json(Path(dataset["path"]) / "dataset_config.json", config)
            self.save_queue_state()
        except Exception:
            logger.exception("Could not persist configuration invalidation")
        if dpg.does_item_exist("configuration_status"):
            dpg.set_value("configuration_status", "Unsaved edits — save and approve before training.")

    def _save_dual_contour_configuration(self, sender=None, app_data=None, user_data=None):
        import math
        import tempfile

        dataset_id, fields, status_item = user_data
        dataset = next((d for d in self.datasets if d["id"] == dataset_id), None)
        if not dataset or dataset.get("status") not in {"pending", "queued"}:
            return
        path = Path(dataset["path"]) / "dataset_config.json"
        temporary = None
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            if config.get("model_key") != "dual_contour_unet":
                raise ValueError("Unexpected model key")
            values = {key: dpg.get_value(item) for key, item in fields.items()}
            for key in ("epochs", "batch_size", "image_size", "checkpoint_interval", "early_stopping_patience", "accumulation_steps"):
                if type(values[key]) is not int or values[key] < 1:
                    raise ValueError(f"{key} must be a positive integer")
            if values["image_size"] < 32 or values["image_size"] % 16:
                raise ValueError("Patch size must be at least 32 and divisible by 16")
            for key in ("learning_rate", "weight_decay", "grad_clip_norm", "early_stopping_min_delta"):
                if not math.isfinite(values[key]) or values[key] < 0:
                    raise ValueError(f"Invalid {key}")
            if values["learning_rate"] <= 0 or values["optimizer"] not in {"adam", "adamw"}:
                raise ValueError("Invalid learning rate or optimizer")
            if not 0 <= values["seed"] < 2**32 or values["num_workers"] < 0:
                raise ValueError("Seed must be unsigned 32-bit; workers must be nonnegative")
            if values["gradient_clipping"] and values["grad_clip_norm"] <= 0:
                raise ValueError("Gradient clip norm must be positive")
            if values["precision"] not in self._supported_precisions(dataset):
                raise ValueError("Unsupported precision")
            if config.get("hardware_hint", "cpu").lower() == "cpu" and values["precision"] != "fp32":
                raise ValueError("CPU training requires FP32")
            values["mixed_precision"] = values["precision"] != "fp32"
            config["training_config"] = dict(config.get("training_config", {}), **values)
            config.pop("training_configuration_draft", None)
            config["training_configuration_approved"] = True
            config["approved_training_config"] = dict(config["training_config"])
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                json.dump(config, handle, indent=2, sort_keys=True)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            dataset["config"] = config
            self.save_queue_state()
            dpg.set_value(status_item, "Configuration saved and approved. Ready to train.")
            self.update_queue_display()
        except Exception as exc:
            logger.exception("Could not save training configuration")
            dpg.set_value(status_item, f"Configuration blocked: {exc}")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def train_selected(self):
        """Start the selected dataset immediately in a separate trainer process."""
        if not self.selected_dataset_id:
            return

        dataset = next(
            (d for d in self.datasets if d["id"] == self.selected_dataset_id),
            None,
        )
        if not dataset:
            return

        if self.trainer_process and self.trainer_process.poll() is None:
            logger.warning("A Phoenix Trainer worker is already running")
            return

        self.queue_running = False
        self._start_dataset(dataset)
    def launch_trainer(self, dataset_path: Path):
        """Launch one Phoenix Trainer worker for a queued dataset."""
        trainer_script = (
            self.project_root
            / "src"
            / "modules"
            / "phoenix_trainer"
            / "phoenix_trainer_dpg.py"
        )

        if not trainer_script.exists():
            raise FileNotFoundError(f"Trainer script not found: {trainer_script}")

        logger.info(f"Launching Phoenix Trainer worker: {dataset_path}")
        trainer_env = build_torch_runtime_environment(os.environ)

        return subprocess.Popen(
            [
                sys.executable,
                str(trainer_script),
                "--dataset",
                str(dataset_path),
                "--auto-start",
                "--auto-exit",
            ],
            cwd=str(trainer_script.parent),
            env=trainer_env,
        )
    def start_queue(self):
        """Begin unattended sequential processing of pending datasets."""
        self.queue_running = True
        self._record_monitor_event(
            "queue_started",
            "Unattended queue processing started.",
            status="running",
        )
        if dpg.does_item_exist("start_queue_btn"):
            dpg.configure_item("start_queue_btn", enabled=False)
        if dpg.does_item_exist("stop_queue_btn"):
            dpg.configure_item("stop_queue_btn", enabled=True)
        self.update_status_text()
        self._dispatch_next_if_idle()

    def stop_queue(self):
        """Stop automatic dispatch after the current trainer process finishes."""
        self.queue_running = False
        self._record_monitor_event(
            "queue_stop_requested",
            "Queue will stop after the current training job.",
            status="stopping",
        )
        if dpg.does_item_exist("start_queue_btn"):
            dpg.configure_item("start_queue_btn", enabled=True)
        if dpg.does_item_exist("stop_queue_btn"):
            dpg.configure_item("stop_queue_btn", enabled=False)
        self.update_status_text()

    def _start_dataset(self, dataset: Dict):
        """Move one pending dataset to active and launch its trainer worker."""
        if not self._configuration_ready(dataset):
            logger.warning("Configure and approve the dataset before training")
            self._record_monitor_event("configuration_required", "Configure and approve the dataset before training.", dataset=dataset.get("name"), status="pending")
            return
        if dataset.get("status") not in {"pending", "queued"}:
            logger.warning(
                "Dataset %s is not pending (status=%s)",
                dataset.get("name"),
                dataset.get("status"),
            )
            return

        if dataset.get("config", {}).get("model_key") == "dual_contour_unet":
            precision = dataset["config"].get("training_config", {}).get("precision", "fp16")
            if precision not in self._supported_precisions(dataset):
                self._record_monitor_event("accelerator_blocked", f"Precision {precision} is not verified for the selected accelerator.", dataset=dataset.get("name"), status="pending")
                self.queue_running = False
                return
        dataset_path = Path(dataset["path"])
        if dataset_path.name.startswith(".") or not dataset_path.is_dir():
            self._record_monitor_event("invalid_job_path", "Temporary or missing dataset cannot be dispatched.", dataset=dataset.get("name"), status="pending")
            self.queue_running = False
            return
        active_path = self.active_dir / dataset_path.name
        # Legacy jobs may reuse a basename; never let an old terminal directory
        # masquerade as the result of a new worker.
        if any((root / dataset_path.name).exists() for root in (self.completed_dir, self.failed_dir, self.interrupted_dir)):
            self._record_monitor_event("job_identity_collision", "Existing terminal job directory; submit a new uniquely identified job.", dataset=dataset.get("name"), status="pending")
            self.queue_running = False
            return

        if dataset_path.parent == self.pending_dir:
            import shutil

            if active_path.exists():
                raise FileExistsError(
                    f"Active dataset directory already exists: {active_path}"
                )
            shutil.move(str(dataset_path), str(active_path))
            dataset["path"] = str(active_path)
        else:
            active_path = dataset_path

        dataset["status"] = "training"
        dataset["started_at"] = datetime.now().isoformat()
        self.active_dataset_id = dataset["id"]
        self._last_status_signature = None
        self._set_monitor_runtime_display(
            state="launching",
            dataset_name=dataset.get("name"),
            progress=0.0,
        )
        self._record_monitor_event(
            "dataset_dispatched",
            f"Training started on dataset {dataset.get('name')}.",
            dataset=dataset.get("name"),
            status="launching",
            details={
                "dataset_path": str(active_path),
                "pipeline": dataset.get("model_type"),
                "hardware_hint": dataset.get("hardware_hint"),
            },
        )

        try:
            self.trainer_process = self.launch_trainer(active_path)
            self._record_monitor_event(
                "worker_launched",
                f"Phoenix Trainer worker launched for {dataset.get('name')}.",
                dataset=dataset.get("name"),
                status="training",
                details={"pid": self.trainer_process.pid},
            )
        except Exception:
            dataset["status"] = "failed"
            self.active_dataset_id = None
            self.trainer_process = None
            logger.exception("Could not launch Phoenix Trainer worker")
            self._record_monitor_event(
                "worker_launch_failed",
                f"Could not launch trainer for {dataset.get('name')}.",
                dataset=dataset.get("name"),
                status="failed",
            )
            raise

        self.save_queue_state()
        self.update_queue_display()

    def _dispatch_next_if_idle(self):
        """Launch the next pending job when unattended queue processing is active."""
        if not self.queue_running:
            return
        if self.trainer_process and self.trainer_process.poll() is None:
            return

        next_dataset = next(
            (d for d in self.datasets if d.get("status") == "pending" and self._configuration_ready(d)),
            None,
        )
        if next_dataset is None:
            self.queue_running = False
            self._record_monitor_event(
                "queue_idle",
                "Queue has no remaining pending datasets.",
                status="idle",
            )
            if dpg.does_item_exist("start_queue_btn"):
                dpg.configure_item("start_queue_btn", enabled=True)
            if dpg.does_item_exist("stop_queue_btn"):
                dpg.configure_item("stop_queue_btn", enabled=False)
            self.update_status_text()
            return

        self._start_dataset(next_dataset)

    def _poll_trainer_process(self):
        """Observe the active trainer without blocking the queue UI."""
        if not self.trainer_process:
            return

        return_code = self.trainer_process.poll()
        if return_code is None:
            return

        dataset = next(
            (d for d in self.datasets if d["id"] == self.active_dataset_id),
            None,
        )
        self.trainer_process = None
        self.active_dataset_id = None

        if dataset:
            name = Path(dataset["path"]).name
            completed_path = self.completed_dir / name
            failed_path = self.failed_dir / name

            interrupted_path = self.interrupted_dir / name
            if interrupted_path.exists():
                dataset["status"] = "interrupted"
                dataset["path"] = str(interrupted_path)
                dataset["completed_at"] = datetime.now().isoformat()
                run_reference = self._read_json_file(interrupted_path / "training_run.json") or {}
                self._record_monitor_event(
                    "dataset_interrupted",
                    f"Training interrupted on dataset {dataset.get('name')}; artifacts preserved.",
                    dataset=dataset.get("name"),
                    run_id=run_reference.get("run_id"),
                    status="interrupted",
                    details={"return_code": return_code, "run_dir": run_reference.get("run_dir")},
                )
                self._set_monitor_runtime_display(state="interrupted", dataset_name=dataset.get("name"))
            elif completed_path.exists():
                dataset["status"] = "completed"
                dataset["path"] = str(completed_path)
                dataset["completed_at"] = datetime.now().isoformat()

                run_reference = self._read_json_file(
                    completed_path / "training_run.json"
                ) or {}
                run_manifest = self._read_json_file(
                    Path(run_reference["run_manifest"])
                ) if run_reference.get("run_manifest") else None

                final_metrics = (
                    run_manifest.get("final_metrics", {})
                    if run_manifest
                    else {}
                )
                self._record_monitor_event(
                    "dataset_completed",
                    f"Training complete on dataset {dataset.get('name')}.",
                    dataset=dataset.get("name"),
                    run_id=run_reference.get("run_id"),
                    status="completed",
                    details={
                        "return_code": return_code,
                        "run_dir": run_reference.get("run_dir"),
                        "started_at": run_manifest.get("started_at") if run_manifest else dataset.get("started_at"),
                        "ended_at": run_manifest.get("ended_at") if run_manifest else dataset.get("completed_at"),
                        "final_metrics": final_metrics,
                    },
                )
                self._set_monitor_runtime_display(
                    state="completed",
                    dataset_name=dataset.get("name"),
                    progress=1.0,
                    epoch=int((run_manifest or {}).get("resolved_training_config", {}).get("epochs", 0) or 0),
                    total_epochs=int((run_manifest or {}).get("resolved_training_config", {}).get("epochs", 0) or 0),
                    metrics=final_metrics,
                )
            elif failed_path.exists():
                dataset["status"] = "failed"
                dataset["path"] = str(failed_path)
                dataset["completed_at"] = datetime.now().isoformat()

                run_reference = self._read_json_file(
                    failed_path / "training_run.json"
                ) or {}
                self._record_monitor_event(
                    "dataset_failed",
                    f"Training failed on dataset {dataset.get('name')}.",
                    dataset=dataset.get("name"),
                    run_id=run_reference.get("run_id"),
                    status="failed",
                    details={
                        "return_code": return_code,
                        "run_log": run_reference.get("log"),
                        "run_dir": run_reference.get("run_dir"),
                    },
                )
                self._set_monitor_runtime_display(
                    state="failed",
                    dataset_name=dataset.get("name"),
                    progress=0.0,
                )
            else:
                dataset["status"] = "failed"
                active_path = Path(dataset["path"])
                if active_path.exists() and active_path.parent == self.active_dir:
                    import shutil

                    failed_path = self.failed_dir / active_path.name
                    if not failed_path.exists():
                        shutil.move(str(active_path), str(failed_path))
                        dataset["path"] = str(failed_path)
                        error_file = failed_path / "queue_worker_error.txt"
                        error_file.write_text(
                            "Phoenix Trainer worker exited before recording a "
                            f"completed/failed result. Exit code: {return_code}\n",
                            encoding="utf-8",
                        )

                logger.error(
                    "Phoenix Trainer exited with code %s before recording a "
                    "completed/failed result for %s",
                    return_code,
                    dataset["name"],
                )
                self._record_monitor_event(
                    "worker_exit_unresolved",
                    f"Trainer worker exited unexpectedly for {dataset.get('name')} "
                    f"(exit code {return_code}).",
                    dataset=dataset.get("name"),
                    status="failed",
                    details={
                        "return_code": return_code,
                        "error_log": str(
                            (Path(dataset["path"]) / "queue_worker_error.txt")
                        ),
                    },
                )
                self._set_monitor_runtime_display(
                    state="failed",
                    dataset_name=dataset.get("name"),
                    progress=0.0,
                )

        self.save_queue_state()
        self.update_queue_display()

    def _drain_ui_events(self):
        """Apply watcher events on the Dear PyGui main thread."""
        while True:
            try:
                event = self._ui_events.get_nowait()
            except thread_queue.Empty:
                break

            kind = event[0]
            if kind == "accelerator_capabilities":
                self.accelerator_capabilities = event[1]
                self.update_queue_display()
            elif kind == "repeat_status":
                _, state, name, detail = event
                self._record_monitor_event("repeat_" + state, detail, dataset=name, status=state)
            elif kind == "new_dataset":
                dataset_path = Path(event[1])
                if not dataset_path.name.startswith(".") and dataset_path.is_dir() and not any(
                    Path(d["path"]) == dataset_path for d in self.datasets
                ):
                    self.load_dataset_info(dataset_path)
                    self.save_queue_state()
                    self.update_queue_display()

    def _open_run_results(self, sender, app_data, user_data):
        try:
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("run_results_viewer.py")), str(user_data)],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        except Exception:
            logger.exception("Could not open historical results")

    def _resume_interrupted_job(self, sender, app_data, user_data):
        """Stage a safe continuation without modifying the interrupted parent."""
        dataset = next((d for d in self.datasets if d["id"] == user_data), None)
        if not dataset or dataset.get("status") != "interrupted":
            return
        if dataset.get("id") in self._recovery_in_progress:
            return
        self._recovery_in_progress.add(dataset["id"])
        source = Path(dataset["path"])
        name = dataset["name"]
        self._record_monitor_event(
            "resume_preparing",
            "Validating interrupted checkpoint and staging an immutable continuation.",
            dataset=name,
            status="preparing",
        )

        def prepare_resume():
            try:
                from modules.phoenix_trainer.resume_run import create_resume_job
                destination = create_resume_job(source, self.pending_dir)
                logger.info("Created Phoenix continuation job: %s", destination)
                self._ui_events.put(("new_dataset", str(destination)))
                self._ui_events.put((
                    "repeat_status",
                    "ready",
                    name,
                    "Continuation staged with inherited approved settings. The original interrupted run is unchanged.",
                ))
            except Exception as exc:
                logger.exception("Could not prepare Phoenix continuation")
                self._ui_events.put((
                    "repeat_status",
                    "failed",
                    name,
                    f"Continuation preparation failed: {exc}",
                ))
            finally:
                self._recovery_in_progress.discard(dataset["id"])

        threading.Thread(
            target=prepare_resume,
            name="phoenix-resume-prepare",
            daemon=False,
        ).start()

    def _clone_completed_job(self, sender, app_data, user_data):
        dataset = next((d for d in self.datasets if d["id"] == user_data), None)
        if not dataset or dataset.get("status") not in {"completed", "failed", "interrupted"}:
            return
        source = Path(dataset["path"])
        pending = self.pending_dir
        name = dataset["name"]
        self._record_monitor_event("repeat_copying", "Copying and validating reviewed dataset for a new run.", dataset=name, status="copying")
        def copy_job():
            try:
                from modules.phoenix_trainer.repeat_run import clone_reviewed_job
                destination = clone_reviewed_job(source, pending)
                logger.info("Created new pending training job: %s", destination)
                self._ui_events.put(("new_dataset", str(destination)))
                self._ui_events.put(("repeat_status", "ready", name, "New training job ready for configuration and approval."))
            except Exception as exc:
                logger.exception("Could not create repeat training job")
                self._ui_events.put(("repeat_status", "failed", name, f"Repeat job preparation failed: {exc}"))
        threading.Thread(target=copy_job, name="phoenix-repeat-run", daemon=False).start()

    def view_dataset(self):
        """View dataset in file manager"""
        if not self.selected_dataset_id:
            return
        
        dataset = next((d for d in self.datasets if d['id'] == self.selected_dataset_id), None)
        if dataset:
            import subprocess
            import platform
            
            dataset_path = Path(dataset['path'])
            
            if platform.system() == 'Linux':
                subprocess.Popen(['xdg-open', str(dataset_path)])
            elif platform.system() == 'Darwin':  # macOS
                subprocess.Popen(['open', str(dataset_path)])
            elif platform.system() == 'Windows':
                subprocess.Popen(['explorer', str(dataset_path)])
    
    def clear_completed(self):
        """Clear completed datasets from display"""
        self.datasets = [d for d in self.datasets if d['status'] != 'completed']
        self.update_queue_display()
    
    def save_queue_state(self):
        """Save queue state to file for persistence"""
        state = {
            'timestamp': datetime.now().isoformat(),
            'datasets': self.datasets
        }
        
        try:
            atomic_write_json(self.state_file, state, indent=2)
        except Exception:
            logger.exception("Could not save Phoenix queue state")
    
    def _reconcile_pending_directory(self):
        """Reconcile saved queue state with the authoritative pending directory."""
        pending_dirs = sorted(
            (path for path in self.pending_dir.iterdir() if path.is_dir() and not path.name.startswith(".")),
            key=lambda path: path.name,
        )
        pending_paths = {str(path.resolve()) for path in pending_dirs}

        # Recover terminal interruption even if the queue exited before polling.
        interrupted_root = getattr(self, "interrupted_dir", self.pending_dir.parent / "interrupted")
        interrupted_dirs = sorted(interrupted_root.iterdir()) if interrupted_root.is_dir() else []
        for terminal in interrupted_dirs:
            if not terminal.is_dir() or terminal.name.startswith("."):
                continue
            if not (terminal / "training_run.json").is_file():
                continue
            existing = next((d for d in self.datasets
                             if Path(d.get("path", "")).name == terminal.name), None)
            if existing is None:
                count = len(self.datasets)
                self.load_dataset_info(terminal)
                if len(self.datasets) == count:
                    continue
                existing = self.datasets[-1]
            existing["path"] = str(terminal)
            existing["status"] = "interrupted"

        # Remove stale pending/queued records whose directories no longer exist.
        reconciled = []
        for dataset in self.datasets:
            status = str(dataset.get("status", "")).lower()
            path_value = dataset.get("path")
            if status in {"pending", "queued"} and path_value:
                dataset_path = Path(path_value)
                try:
                    resolved = str(dataset_path.resolve())
                except OSError:
                    resolved = str(dataset_path)

                if dataset_path.parent == self.pending_dir and resolved not in pending_paths:
                    logger.info(
                        "Dropping stale pending queue record: %s",
                        dataset.get("name", dataset_path.name),
                    )
                    continue
            if status in {"pending", "queued"} and path_value:
                config = self._read_json_file(Path(path_value) / "dataset_config.json")
                if config is not None:
                    dataset["config"] = config
            reconciled.append(dataset)

        self.datasets = reconciled

        known_paths = set()
        for dataset in self.datasets:
            path_value = dataset.get("path")
            if not path_value:
                continue
            try:
                known_paths.add(str(Path(path_value).resolve()))
            except OSError:
                known_paths.add(str(Path(path_value)))

        # Add datasets that were exported while the queue process was not running.
        for dataset_dir in pending_dirs:
            resolved = str(dataset_dir.resolve())
            if resolved not in known_paths:
                self.load_dataset_info(dataset_dir)
                known_paths.add(resolved)

        self.update_queue_display()
        self.save_queue_state()

    def load_queue_state(self):
        """Load persisted state and reconcile it with pending datasets on disk."""
        self.datasets = []

        if self.state_file.exists():
            try:
                with open(self.state_file, "r", encoding="utf-8") as f:
                    state = json.load(f)
                self.datasets = state.get("datasets", [])
            except Exception:
                logger.exception("Could not load queue state; rebuilding pending queue")
                self.datasets = []

        self._reconcile_pending_directory()
    def start_file_watcher(self):
        """Start watching pending directory for new datasets"""
        if not WATCHDOG_AVAILABLE:
            logger.warning("watchdog not installed; file watcher disabled")
            return
        
        event_handler = DatasetWatcher(callback=self.on_new_dataset)
        self.observer = Observer()
        self.observer.schedule(event_handler, str(self.pending_dir), recursive=False)
        self.observer.start()
        logger.info(f"Started watching for new datasets in: {self.pending_dir}")
    
    def on_new_dataset(self, dataset_path: Path):
        """Queue a filesystem event for the Dear PyGui main thread."""
        if not dataset_path.name.startswith("."):
            self._ui_events.put(("new_dataset", str(dataset_path)))
    def on_viewport_resize(self):
        """Handle viewport resize events"""
        pass  # Placeholder for future resize logic
    
    def create_tray_icon(self):
        """Create system tray icon"""
        if not TRAY_AVAILABLE:
            return None
        
        # Create icon image (simple colored square with Q)
        def create_icon_image():
            width = 64
            height = 64
            # Create cyan background
            image = Image.new('RGB', (width, height), color=(0, 191, 255))
            dc = ImageDraw.Draw(image)
            # Draw border
            dc.rectangle([0, 0, width-1, height-1], outline=(255, 255, 255), width=2)
            # Draw a simple "Q" for Queue (larger font)
            try:
                from PIL import ImageFont
                font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
                dc.text((12, 5), "Q", fill=(255, 255, 255), font=font)
            except:
                # Fallback to default font
                dc.text((20, 20), "Q", fill=(255, 255, 255))
            return image
        
        # Create menu
        menu = pystray.Menu(
            pystray.MenuItem("Show Queue", self.show_from_tray, default=True),
            pystray.MenuItem("Refresh Queue", self.refresh_queue),
            pystray.MenuItem("Exit", self.exit_from_tray)
        )
        
        icon = pystray.Icon(
            "TruScore_Queue",
            create_icon_image(),
            "TruScore Training Queue",
            menu
        )
        
        return icon
    
    def minimize_to_tray(self):
        """Minimize application to system tray"""
        if not TRAY_AVAILABLE:
            # Fallback to regular minimize
            self.minimize_window()
            return
        
        try:
            # Create and run tray icon first
            if not self.tray_icon:
                self.tray_icon = self.create_tray_icon()
                tray_thread = threading.Thread(target=self.tray_icon.run, daemon=True)
                tray_thread.start()
                # Give the tray icon a moment to appear
                time.sleep(0.5)
            
            # DearPyGUI doesn't support true hiding - just minimize
            # The tray icon will let you restore it
            dpg.minimize_viewport()
            self.window_visible = False
        except Exception as e:
            logger.exception(f"Tray minimization failed: {e}")
            # Fallback to regular minimize
            self.minimize_window()
    
    def minimize_window(self):
        """Minimize application to taskbar (fallback)"""
        dpg.minimize_viewport()
        self.window_visible = False
    
    def show_from_tray(self, icon=None, item=None):
        """Show window from system tray"""
        dpg.maximize_viewport()
        dpg.configure_viewport("mvViewport", bring_to_front=True)
        self.window_visible = True
    
    def exit_from_tray(self, icon=None, item=None):
        """Exit application from tray"""
        if self.tray_icon:
            self.tray_icon.stop()
        dpg.stop_dearpygui()
    
    def run(self):
        """Run the queue control process."""
        self.setup_dpg()

        while dpg.is_dearpygui_running():
            callback_jobs = dpg.get_callback_queue()
            if callback_jobs:
                dpg.run_callbacks(callback_jobs)

            self._drain_ui_events()
            self._poll_active_training()
            self._poll_trainer_process()
            self._dispatch_next_if_idle()
            dpg.render_dearpygui_frame()

        if self.observer:
            self.observer.stop()
            self.observer.join()

        self._record_monitor_event(
            "queue_closed",
            f"Queue monitor session ended: {self.monitor_session_id}",
            status="closed",
            refresh=False,
        )
        self.save_queue_state()
        dpg.destroy_context()


def main():
    """Launch the standalone Phoenix Training Queue."""
    app = PhoenixTrainingQueueApp()
    cli_info(
        logger,
        "Phoenix Queue | Ready | monitor=%s",
        app.monitor_event_file,
    )
    app.run()


if __name__ == "__main__":
    main()
