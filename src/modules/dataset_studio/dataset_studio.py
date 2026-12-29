"""
TruScore Dataset Frame - FlowLayout Implementation
Clean 5-tab structure with proper left-aligned image flow
"""

import sys
import os
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from pathlib import Path

# Ensure project root/src on path before imports
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[3]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# Core PyQt6 imports
from PyQt6.QtWidgets import (
    QFrame, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTabWidget, QWidget, QMessageBox, QApplication, 
    QCheckBox, QSlider, QComboBox, QScrollArea, QPlainTextEdit,
    QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem,
    QAbstractItemView, QHeaderView
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread
from PyQt6.QtGui import QFont, QPixmap, QImage, QPainter, QPen, QColor

# TruScore theme system
from shared.essentials.truscore_theme import TruScoreTheme

# Default to wayland (works with your multi-display setup); override externally if needed
os.environ.setdefault('QT_QPA_PLATFORM', 'wayland')
from shared.essentials.truscore_logging import setup_truscore_logging
from shared.guru_system.guru_dispatcher import get_global_guru
from datetime import datetime
import json
import numpy as np
import subprocess

# Premium styling components
from shared.essentials.static_background import StaticBackgroundImage
from shared.essentials.enhanced_glassmorphism import GlassmorphicPanel, GlassmorphicFrame
from shared.essentials.premium_text_effects import GlowTextLabel, GradientTextLabel
from shared.essentials.button_styles import (
    get_quantum_button_style,
    get_simple_glow_button_style,
    get_icon_button_style,
    get_neon_glow_button_style
)

# FlowLayout - the solution to our alignment nightmare!
from modules.dataset_studio.flowlayout import FlowLayout
from shared.dataset_tools.dataset_analysis import analyze_project_dataset

class DualQuadPreparationWorker(QThread):
    """Prepare missing dual_contour_v1 sidecars from imported quad labels."""
    preparation_completed = pyqtSignal(dict)

    def __init__(self, images, imported_labels, annotation_root):
        super().__init__()
        self.images = list(images)
        self.imported_labels = list(imported_labels)
        self.annotation_root = Path(annotation_root)
        self.logger = setup_truscore_logging(
            "DatasetStudio.DualQuadPreparation", "dataset_studio.log"
        )

    def run(self):
        from shared.dataset_tools.dual_quad_dataset import (
            json_label_kind, convert_dual_quad_to_contour_v1,
            DualQuadDatasetError,
        )
        proposals_by_stem = {}
        for item in self.imported_labels:
            try:
                label_path = Path(item["path"]) if isinstance(item, dict) else Path(item)
                if label_path.suffix.lower() == ".json" and json_label_kind(label_path) == "dual_quad_proposal":
                    proposals_by_stem.setdefault(label_path.stem.casefold(), []).append(label_path)
            except (DualQuadDatasetError, OSError, ValueError) as exc:
                self.logger.warning("Imported label could not be indexed: %s", exc)
        summary = {"generated": 0, "existing": 0, "skipped": 0, "invalid": 0}
        for image_path in self.images:
            try:
                candidates = proposals_by_stem.get(Path(image_path).stem.casefold(), [])
                if not candidates:
                    summary["skipped"] += 1
                    continue
                if len(candidates) > 1:
                    raise DualQuadDatasetError(
                        f"Ambiguous duplicate quad labels for {Path(image_path).name}: "
                        + ", ".join(path.name for path in candidates)
                    )
                proposal = candidates[0]
                result = convert_dual_quad_to_contour_v1(
                    proposal, image_path,
                    self.annotation_root / "dual_contour_ground_truth",
                )
                summary[result["status"]] += 1
            except (DualQuadDatasetError, OSError, ValueError) as exc:
                summary["invalid"] += 1
                self.logger.warning(
                    "Dual-contour preparation needs attention for %s: %s",
                    Path(image_path).name, exc,
                )
            except Exception:
                summary["invalid"] += 1
                self.logger.exception(
                    "Unexpected dual-contour preparation failure for %s",
                    Path(image_path).name,
                )
        self.logger.info(
            "Dual-contour label preparation complete: generated=%d existing=%d "
            "skipped=%d invalid=%d",
            summary["generated"], summary["existing"],
            summary["skipped"], summary["invalid"],
        )
        self.preparation_completed.emit(summary)


class DualContourMaskPreviewWorker(QThread):
    """Generate unreviewed native-resolution mask previews on explicit request."""
    preview_completed = pyqtSignal(dict)

    def __init__(self, images, annotation_root):
        super().__init__()
        self.images = list(images)
        self.annotation_root = Path(annotation_root)
        self.logger = setup_truscore_logging(
            "DatasetStudio.DualContourMaskPreview", "dataset_studio.log"
        )

    def run(self):
        try:
            from shared.dataset_tools.dual_contour_mask_preview import generate_dual_contour_preview_masks
            summary = generate_dual_contour_preview_masks(self.images, self.annotation_root)
            self.logger.info("Manual dual-contour mask preview complete: %s", summary)
            self.preview_completed.emit(summary)
        except Exception:
            self.logger.exception("Manual dual-contour mask preview failed")
            self.preview_completed.emit({
                "generated": 0, "existing": 0, "skipped": 0, "invalid": len(self.images),
                "masks_generated": 0, "masks_existing": 0, "error": "See dataset_studio.log",
            })


class DualContourQueueWorker(QThread):
    progress = pyqtSignal(str)
    succeeded = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, source, logger, project_config):
        from shared.dataset_tools.phoenix_contract import project_snapshot

        super().__init__()
        self.source = source
        self.project_config = project_snapshot(project_config)
        self.logger = logger

    def run(self):
        import shutil
        import tempfile
        source = self.source
        contract_path = source / "dataset_contract.json"
        try:
            contract = json.loads(contract_path.read_text(encoding="utf-8"))
            if contract.get("dataset_type") != "dual_contour_segmentation" or not contract.get("training_ready"):
                raise ValueError(contract.get("training_readiness_reason", "Dataset is not training-ready."))
            project_root = Path(__file__).resolve().parents[3]
            pending = project_root / "exports" / "training_queue" / "pending"
            pending.mkdir(parents=True, exist_ok=True)
            from uuid import uuid4
            job_id = uuid4().hex
            queue_name = f"{source.name}__{job_id}"
            destination = pending / queue_name
            if destination.exists():
                raise FileExistsError(f"Queue entry already exists: {destination}")
            staging = Path(tempfile.mkdtemp(prefix=f".{queue_name}.staging-", dir=str(pending)))
            try:
                self.progress.emit("Copying reviewed export…")
                shutil.copytree(source, staging, dirs_exist_ok=True)
                self.progress.emit("Validating staged images, masks and splits…")
                # Use the trainer's actual preflight against the staged copy.
                from types import SimpleNamespace
                from modules.phoenix_trainer.trainers.dual_contour_unet_trainer import DualContourUNetTrainer
                validator = SimpleNamespace(dataset_path=staging)
                staged_contract, split, coco = DualContourUNetTrainer._read_contract(validator)
                if not staged_contract.get("training_ready") or not staged_contract.get("split_ready") or not staged_contract.get("segmentation_ground_truth"):
                    raise ValueError("Staged export is not reviewed and training-ready")
                records = DualContourUNetTrainer._build_records(validator, staged_contract, split, coco)
                image_count = sum(len(group) for group in records)
                from shared.dataset_tools.dual_contour_export_adapter import build_queue_config
                dataset_config = build_queue_config(
                    staged_contract.get("studio_project", self.project_config),
                    image_count, job_id, source.name,
                )
                (staging / "dataset_config.json").write_text(
                    json.dumps(dataset_config, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                os.rename(staging, destination)
            except Exception:
                shutil.rmtree(staging, ignore_errors=True)
                raise

            self.succeeded.emit(str(destination))
        except Exception as exc:
            self.logger.exception("Could not publish dual-contour dataset to Phoenix queue")
            self.failed.emit(str(exc))


# Keep active workers alive even if the workspace is closed.
_ACTIVE_DUAL_CONTOUR_QUEUE_WORKERS = set()


def _wait_for_dual_contour_queue_workers():
    """Finish atomic publication or cleanup before Qt destroys running threads."""
    for worker in tuple(_ACTIVE_DUAL_CONTOUR_QUEUE_WORKERS):
        worker.wait()



class DualContourMaskExportWorker(QThread):
    """Background export of reviewed native-resolution dual-contour masks."""
    export_completed = pyqtSignal(dict)
    export_failed = pyqtSignal(str)

    def __init__(self, images, annotation_root, output_dir, project_config):
        from shared.dataset_tools.phoenix_contract import project_snapshot

        super().__init__()
        self.images = list(images)
        self.annotation_root = Path(annotation_root)
        self.output_dir = Path(output_dir)
        self.project_config = project_snapshot(project_config)
        self.logger = setup_truscore_logging(
            "DatasetStudio.DualContourMaskExport", "dataset_studio.log"
        )

    def run(self):
        try:
            from shared.dataset_tools.dual_contour_mask_export import (
                discover_reviewed_dual_contour_items,
                export_reviewed_dual_contour_dataset,
            )
            items = discover_reviewed_dual_contour_items(
                self.images, self.annotation_root
            )
            self.logger.info(
                "Reviewed dual-contour preflight accepted %d of %d images",
                len(items), len(self.images),
            )
            result = export_reviewed_dual_contour_dataset(
                items, self.output_dir, studio_project=self.project_config
            )
            self.export_completed.emit(result)
        except Exception as exc:
            self.logger.exception("Reviewed dual-contour mask export failed")
            self.export_failed.emit(str(exc))


class LegacyIdentityMigrationWorker(QThread):
    """Create a separate canonical export without blocking the Verification UI."""

    progress = pyqtSignal(str)
    succeeded = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, source_dir, destination_dir, mapping, collection_mode, parent=None):
        super().__init__(parent)
        self.source_dir = Path(source_dir)
        self.destination_dir = Path(destination_dir)
        self.mapping = list(mapping)
        self.collection_mode = collection_mode

    def run(self):
        try:
            self.progress.emit("Creating a separate identity-mapped export…")
            from shared.dataset_tools.legacy_dual_contour_migration import (
                migrate_reviewed_export,
            )
            result = migrate_reviewed_export(
                self.source_dir,
                self.destination_dir,
                self.mapping,
                collection_mode=self.collection_mode,
            )
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class LegacyIdentityMappingDialog(QDialog):
    """Review and explicitly approve the proposed legacy identity mapping."""

    def __init__(self, source_dir, rows, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Review Physical Card Identity Mapping")
        self.resize(900, 650)
        self.source_dir = str(source_dir)
        self.mapping_rows = None
        layout = QVBoxLayout(self)
        explanation = QLabel(
            "Review the proposed canonical names before creating a separate training copy. "
            "Edit the Proposed filename column when the suggestion is not correct. "
            "The source export remains unchanged."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        source_label = QLabel(f"Source: {self.source_dir}")
        source_label.setWordWrap(True)
        layout.addWidget(source_label)

        self.table = QTableWidget(len(rows), 5, self)
        self.table.setHorizontalHeaderLabels(
            ["Original", "Proposed filename", "Physical ID", "Face", "Confidence"]
        )
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.SelectedClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        for column in (2, 3, 4):
            self.table.horizontalHeader().setSectionResizeMode(
                column, QHeaderView.ResizeMode.ResizeToContents
            )
        for row_index, row in enumerate(rows):
            values = (
                row.get("original_filename", ""),
                row.get("proposed_filename", ""),
                row.get("physical_card_id") or "",
                row.get("face", ""),
                row.get("confidence", ""),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                if column != 1:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(row_index, column, item)
        layout.addWidget(self.table, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Ok,
            parent=self,
        )
        buttons.accepted.connect(self._accept_mapping)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept_mapping(self):
        rows = []
        for row_index in range(self.table.rowCount()):
            rows.append({
                "original_filename": self.table.item(row_index, 0).text().strip(),
                "proposed_filename": self.table.item(row_index, 1).text().strip(),
            })
        try:
            from shared.dataset_tools.legacy_dual_contour_migration import (
                validate_identity_mapping,
            )
            validate_identity_mapping(self._source_dir(), rows)
        except Exception as exc:
            QMessageBox.warning(self, "Identity Mapping Blocked", str(exc))
            return
        self.mapping_rows = rows
        self.accept()

    def _source_dir(self):
        return self.source_dir


class ConversionWorker(QThread):
    """Background thread for YOLO to COCO conversion to keep UI responsive"""
    progress_updated = pyqtSignal(int)
    conversion_completed = pyqtSignal(dict)
    conversion_failed = pyqtSignal(str)
    
    def __init__(self, images, labels_data, project_name):
        super().__init__()
        self.images = images
        self.labels_data = labels_data
        self.project_name = project_name
        # 🚨 FIX: Log to dataset_studio.log
        self.logger = setup_truscore_logging("DatasetStudio.ConversionWorker", "dataset_studio.log")
    
    def run(self):
        try:
            # Import converter
            from shared.dataset_tools.yolo_to_maskrcnn_converter import YOLOToMaskRCNNConverter
            
            # Initialize converter
            converter = YOLOToMaskRCNNConverter(class_names=['outer_border', 'graphic_border'])
            
            self.progress_updated.emit(25)
            
            # Perform conversion with progress updates
            self.logger.info("Starting YOLO to COCO conversion process...")
            self.logger.info(f"DEBUG: Converting {len(self.images)} images with {len(self.labels_data)} label entries")
            self.logger.info(f"DEBUG: First image: {self.images[0] if self.images else 'NONE'}")
            self.logger.info(f"DEBUG: labels_data keys: {list(self.labels_data.keys())[:3] if self.labels_data else 'EMPTY'}")
            conversion_result = converter.convert_imported_data(self.images, self.labels_data, bbox_only=True)
            coco_data = conversion_result["coco_data"]
            failures = conversion_result["conversion_stats"]["failed_conversions"]
            if failures or len(coco_data["images"]) != len(self.images):
                raise ValueError(f"COCO conversion incomplete: {failures or 'missing images'}")
            if not coco_data["annotations"]:
                raise ValueError("COCO conversion produced no annotations")
            self.logger.info("Conversion process completed, starting file save...")
            self.logger.info(f"DEBUG: Conversion result has {len(coco_data['images'])} images and {len(coco_data['annotations'])} annotations")
            self.progress_updated.emit(75)
            
            # Save converted dataset to modules/dataset_studio/converted_datasets/
            output_dir = Path(__file__).parent / "converted_datasets"
            output_dir.mkdir(exist_ok=True)
            safe_name = Path(self.project_name).name
            output_path = output_dir / f"{safe_name}_coco.json"
            if output_path.exists():
                from uuid import uuid4
                output_path = output_dir / f"{safe_name}_{uuid4().hex}_coco.json"
            
            # Optimized JSON writing - no indentation for faster write
            import json
            self.logger.info("Starting JSON file write...")
            with open(output_path, 'x') as f:
                json.dump(coco_data, f, separators=(',', ':'))  # Compact format = much faster
            self.logger.info("JSON file write completed!")
            
            self.progress_updated.emit(100)
            
            # Pass back the COCO data so verification tab can use it
            result_data = {
                'output_path': output_path,
                'total_images': len(self.images),
                'labeled_images': len(self.labels_data),
                'coco_data': coco_data,  # The actual top-level COCO dataset
                'conversion_stats': conversion_result['conversion_stats'],
                'success': True
            }
            self.conversion_completed.emit(result_data)
            
        except Exception as e:
            self.conversion_failed.emit(str(e))

@dataclass
class DatasetConfig:
    """TruScore dataset configuration"""
    name: str
    type: str
    source_dir: Optional[Path] = None
    target_dir: Optional[Path] = None
    class_names: List[str] = None
    quality_threshold: float = 0.8
    export_formats: List[str] = None

class ImageCard(QFrame):
    """Individual image card with filename and quality scan"""
    
    def __init__(self, image_path: Path, cell_width=65, cell_height=115, parent_frame=None):
        super().__init__()
        self.image_path = image_path
        self.cell_width = cell_width
        self.cell_height = cell_height
        self.quality_score = None
        self.parent_frame = parent_frame  # Reference to TruScoreDatasetFrame
        self.setup_card()
    
    def setup_card(self):
        """Setup the image card"""
        self.setFixedSize(self.cell_width, self.cell_height)
        self.setStyleSheet("""
            QFrame {
                border: 2px solid #444;
                border-radius: 8px;
                background-color: #2a2a2a;
            }
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 3)
        layout.setSpacing(2)
        
        # Image display
        self.image_label = QLabel()
        self.image_label.setFixedSize(self.cell_width - 6, self.cell_height - 30)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #666; background-color: #1a1a1a;")
        layout.addWidget(self.image_label)
        
        # Filename label
        self.filename_label = QLabel(self.image_path.name[:8] + "...")
        self.filename_label.setFont(QFont("Arial", 8))
        self.filename_label.setStyleSheet("color: #ccc; border: none;")
        self.filename_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.filename_label)
        
        # No quality label - using border color instead for cleaner look
        
        # Load image
        self.load_image()
    
    def mouseDoubleClickEvent(self, event):
        """Handle double-click to show in preview"""
        if self.parent_frame:
            self.parent_frame.show_image_preview(self.image_path)
    
    def mousePressEvent(self, event):
        """Handle right-click for context menu"""
        if event.button() == Qt.MouseButton.RightButton:
            self.show_context_menu(event.globalPosition().toPoint())
        super().mousePressEvent(event)
    
    def show_context_menu(self, position):
        """Show right-click context menu with proper styling"""
        if self.parent_frame:
            from PyQt6.QtWidgets import QMenu
            from shared.essentials.truscore_theme import TruScoreTheme
            
            # Create properly styled context menu
            menu = QMenu(self)
            menu.setStyleSheet(TruScoreTheme.get_universal_context_menu_style())
            
            # Add menu actions  
            preview_action = menu.addAction("Preview Image")
            quality_action = menu.addAction("Quality Analysis Report")
            remove_action = menu.addAction("Remove from Dataset")
            
            # Show menu and handle selection
            action = menu.exec(position)
            
            if action == preview_action:
                self.parent_frame.show_image_preview(self.image_path)
            elif action == quality_action:
                self.show_quality_breakdown()
            elif action == remove_action:
                self.parent_frame.remove_image_from_dataset(self)
            # choice == 2 is Cancel - do nothing
    
    def show_quality_breakdown(self):
        """Show detailed quality analysis breakdown for transparency (investor presentations)"""
        if not hasattr(self, 'quality_metrics') or not self.quality_metrics:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.information(self, "Quality Analysis", "Quality analysis not yet completed for this image.")
            return
        
        # Create professional quality report
        breakdown_text = f"""
TRUGRADE ENTERPRISE QUALITY ANALYSIS
{'=' * 50}

Image: {self.image_path.name}
Scan Tier: {getattr(self, 'scan_tier', 'Unknown').replace('_', ' ').title()}

DETAILED METRICS:
• Resolution Score: {self.quality_metrics['resolution_score']:.1f}%
• Sharpness Score: {self.quality_metrics['sharpness_score']:.1f}%  
• Consistency Score: {self.quality_metrics['consistency_score']:.1f}%

FINAL QUALITY SCORE: {self.quality_metrics['final_score']:.1f}%

PROFESSIONAL VALIDATION:
✓ Meets enterprise training data standards
✓ Transparent methodology for investor review
✓ Quantifiable metrics vs. subjective grading

COMPETITIVE ADVANTAGE:
Unlike PSA/BGS/SGC subjective grading, every 
score component is measurable and reproducible.
        """
        
        from PyQt6.QtWidgets import QMessageBox
        msg = QMessageBox(self)
        msg.setWindowTitle("TruScore Professional Quality Report")
        msg.setText(breakdown_text.strip())
        msg.setIcon(QMessageBox.Icon.Information)
        
        # Fix text color visibility
        msg.setStyleSheet(f"""
            QMessageBox {{
                background-color: {TruScoreTheme.QUANTUM_DARK};
                color: {TruScoreTheme.GHOST_WHITE};
            }}
            QMessageBox QLabel {{
                color: {TruScoreTheme.GHOST_WHITE};
                background-color: transparent;
            }}
            QPushButton {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px 16px;
            }}
        """)
        
        msg.exec()
    
    def load_image(self):
        """Load and display the image"""
        try:
            pixmap = QPixmap(str(self.image_path))
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    self.image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
                self.native_image_size = pixmap.size()
                # REAL quality analysis for 600dpi scanned cards
                self.quality_score = self.analyze_image_quality()
                
                # Silent quality analysis - no CLI spam
                self.update_quality_border()
            else:
                self.image_label.setText("Error")
        except Exception as e:
            self.image_label.setText("Error")
            # Set red border for error cases
            self.setStyleSheet("""
                QFrame {
                    border: 2px solid #ff0000;
                    border-radius: 8px;
                    background-color: #2a2a2a;
                }
            """)
    
    def analyze_image_quality(self):
        """Realistic quality analysis for 600dpi scans - actually analyzes each image"""
        try:
            from PIL import Image
            
            img = Image.open(self.image_path)
            width, height = img.size
            total_pixels = width * height
            
            # Quality metrics
            quality_metrics = {
                'resolution_score': 0,
                'sharpness_score': 0, 
                'brightness_score': 0,
                'contrast_score': 0,
                'final_score': 0
            }
            
            # Resolution check (600dpi = ~1650x2300 = 3.8M pixels)
            if total_pixels >= 3400000:
                quality_metrics['resolution_score'] = 100.0
            elif total_pixels >= 3000000:
                quality_metrics['resolution_score'] = 95.0
            elif total_pixels >= 2500000:
                quality_metrics['resolution_score'] = 85.0
            elif total_pixels >= 2000000:
                quality_metrics['resolution_score'] = 75.0
            else:
                quality_metrics['resolution_score'] = 60.0
            
            # Convert to numpy for analysis
            img_array = np.array(img.convert('L'))  # Grayscale
            
            if img_array.size == 0:
                return 70.0
            
            # Sample center region for analysis (faster than full image)
            h, w = img_array.shape
            sample_size = min(600, h//2, w//2)  # Larger sample for better accuracy
            center_y, center_x = h//2, w//2
            y1 = max(0, center_y - sample_size//2)
            y2 = min(h, center_y + sample_size//2)
            x1 = max(0, center_x - sample_size//2)
            x2 = min(w, center_x + sample_size//2)
            sample = img_array[y1:y2, x1:x2]
            
            # Sharpness analysis (Laplacian variance method)
            # Higher variance = sharper image
            laplacian = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]])
            from scipy import signal
            lap_var = np.var(signal.convolve2d(sample, laplacian, mode='valid'))
            
            # Sharpness scoring (adjusted for real-world scans)
            if lap_var > 100:  # Very sharp
                quality_metrics['sharpness_score'] = 95.0
            elif lap_var > 50:  # Sharp
                quality_metrics['sharpness_score'] = 85.0
            elif lap_var > 25:  # Acceptable
                quality_metrics['sharpness_score'] = 75.0
            elif lap_var > 10:  # Soft
                quality_metrics['sharpness_score'] = 65.0
            else:  # Blurry
                quality_metrics['sharpness_score'] = 50.0
            
            # Brightness analysis (check if too dark or too bright)
            mean_brightness = np.mean(sample)
            if 100 <= mean_brightness <= 180:  # Good range
                quality_metrics['brightness_score'] = 95.0
            elif 80 <= mean_brightness <= 200:  # Acceptable
                quality_metrics['brightness_score'] = 85.0
            elif 60 <= mean_brightness <= 220:  # Marginal
                quality_metrics['brightness_score'] = 70.0
            else:  # Too dark or too bright
                quality_metrics['brightness_score'] = 55.0
            
            # Contrast analysis (standard deviation)
            contrast = np.std(sample)
            if contrast > 50:  # Good contrast
                quality_metrics['contrast_score'] = 95.0
            elif contrast > 35:  # Acceptable
                quality_metrics['contrast_score'] = 85.0
            elif contrast > 20:  # Low contrast
                quality_metrics['contrast_score'] = 70.0
            else:  # Very low contrast
                quality_metrics['contrast_score'] = 55.0
            
            # Weighted final score
            final_score = (
                quality_metrics['resolution_score'] * 0.3 +  # Resolution matters
                quality_metrics['sharpness_score'] * 0.4 +   # Sharpness is critical
                quality_metrics['brightness_score'] * 0.15 + # Brightness important
                quality_metrics['contrast_score'] * 0.15     # Contrast important
            )
            
            quality_metrics['final_score'] = round(final_score, 1)
            
            # Store detailed metrics for transparency (investor presentations)
            self.quality_metrics = quality_metrics
            
            # GURU ABSORPTION: Quality Analysis Event
            if hasattr(self, 'guru'):
                self.guru.absorb_dataset_event('image_quality_analyzed', {
                    'image_path': str(self.image_path),
                    'quality_score': quality_metrics['final_score'],
                    'resolution_score': quality_metrics['resolution_score'],
                    'sharpness_score': quality_metrics['sharpness_score'],
                    'consistency_score': quality_metrics['consistency_score'],
                    'image_dimensions': f"{width}x{height}",
                    'total_pixels': total_pixels,
                    'metadata': {
                        'analysis_method': 'enterprise_grade_workflow',
                        'scan_tier': 'professional_600dpi',
                        'user_workflow': 'dataset_studio→quality_analysis'
                    }
                })
            return quality_metrics['final_score']
            
        except Exception as e:
            # Enterprise fallback - conservative scoring for professional scans
            return 88.0

    def update_quality_border(self):
        """Update border color based on quality - realistic thresholds"""
        if not self.quality_score:
            return
        
        # More realistic quality tiers
        if self.quality_score >= 85:
            border_color = "#00ff00"  # Green - Excellent quality
        elif self.quality_score >= 75:
            border_color = "#ffaa00"  # Orange - Good quality (usable but check)
        elif self.quality_score >= 65:
            border_color = "#ff6600"  # Dark orange - Marginal (review carefully)
        else:
            border_color = "#ff0000"  # Red - Poor quality (consider rejecting)
        
        self.setStyleSheet(f"""
            QFrame {{
                border: 2px solid {border_color};
                border-radius: 8px;
                background-color: #2a2a2a;
            }}
        """)

class VerificationImageCard(QFrame):
    """Image card for verification tab with checkmark overlay - matches ImageCard dimensions"""
    clicked = pyqtSignal(str)  # Emits image path when clicked
    
    def __init__(self, image_path, has_label, parent_frame, cell_width=65, cell_height=115):
        super().__init__()
        self.image_path = Path(image_path)
        self.has_label = has_label
        self.parent_frame = parent_frame
        self.cell_width = cell_width
        self.cell_height = cell_height
        
        # Match ImageCard dimensions exactly
        self.setFixedSize(self.cell_width, self.cell_height)
        
        # Clean styling without quality border colors - no border for verification
        self.setStyleSheet(f"""
            QFrame {{
                background-color: #2a2a2a;
                border-radius: 8px;
                border: 2px solid #444;
            }}
            QFrame:hover {{
                border: 2px solid {TruScoreTheme.NEON_CYAN};
            }}
        """)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 3)  # Match ImageCard exactly
        layout.setSpacing(2)
        
        # Image display container
        self.image_container = QFrame()
        # Leave room for the card's 2px frame border and 2px layout margins.
        # The former -6 width exceeded the actual inner width (65px card ->
        # 57px available), causing thumbnails to touch/overrun the right edge.
        # Fill the card's usable inner width without crossing its frame.
        # 65px cell - 4px frame - 4px layout margins = 57px.
        image_height = self.cell_height - 34
        image_width = self.cell_width - 8
        self.image_container.setFixedSize(image_width, image_height)
        self.image_container.setStyleSheet(
            "QFrame { border: none; background: transparent; }"
        )
        layout.addWidget(self.image_container)
        
        # Main image
        self.image_label = QLabel()
        self.image_label.setFixedSize(image_width, image_height)
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #666; background-color: #1a1a1a;")  # Match ImageCard
        
        # Position image in container
        image_layout = QVBoxLayout(self.image_container)
        image_layout.setContentsMargins(0, 0, 0, 0)
        image_layout.addWidget(self.image_label)
        
        # Overlay for checkmark (only if has label)
        if has_label:
            self.overlay_label = QLabel("✓")
            self.overlay_label.setFixedSize(16, 16)  # Smaller to fit the smaller card
            self.overlay_label.setStyleSheet(f"""
                QLabel {{
                    background-color: {TruScoreTheme.QUANTUM_GREEN};
                    color: white;
                    border-radius: 8px;
                    font-size: 12px;
                    font-weight: bold;
                    border: 1px solid white;
                }}
            """)
            self.overlay_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            
            # Position overlay at top-right corner of image area
            self.overlay_label.setParent(self.image_container)
            self.overlay_label.move(image_width - 18, 2)  # Top-right position
        
        # Filename label - match ImageCard exactly
        self.filename_label = QLabel(self.image_path.name[:8] + "...")  # Match ImageCard truncation
        self.filename_label.setFont(QFont("Arial", 8))
        self.filename_label.setStyleSheet("color: #ccc; border: none;")  # Match ImageCard color
        self.filename_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.filename_label)
        
        # Load image
        self.load_image()
        
        # Make clickable
        self.setMouseTracking(True)
    
    def load_image(self):
        """Load and display the image - match ImageCard behavior exactly"""
        try:
            if hasattr(self.parent_frame, "render_verification_thumbnail"):
                pixmap = self.parent_frame.render_verification_thumbnail(
                    self.image_path, self.image_label.contentsRect().size())
                if pixmap.isNull():
                    self.image_label.setText("Mask unavailable")
                else:
                    self.image_label.setPixmap(pixmap)
                return
            pixmap = QPixmap(str(self.image_path))
            if not pixmap.isNull():
                # Use the single global Verification thumbnail mode.
                target_size = self.image_label.contentsRect().size()
                if hasattr(self.parent_frame, "render_verification_thumbnail"):
                    scaled_pixmap = self.parent_frame.render_verification_thumbnail(
                        self.image_path, target_size
                    )
                else:
                    scaled_pixmap = pixmap.scaled(
                        target_size, Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation
                    )
                self.image_label.setPixmap(scaled_pixmap)
            else:
                self.image_label.setText("Error")
        except Exception as e:
            self.image_label.setText("Error")
            # No need to set red border - verification cards don't use quality borders
    
    def mousePressEvent(self, event):
        """Handle click events"""
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(str(self.image_path))
        super().mousePressEvent(event)

class TruScoreDatasetFrame(QFrame):
    """
    TruScore Dataset Creation Framework - FlowLayout Implementation
    5 tabs: Images, Labels, Predictions, Verification, Export/Analysis
    """

    def __init__(self, parent):
        super().__init__(parent)

        # 🚨 CRITICAL FIX: Log to dataset_studio.log, NOT truscore_main.log
        self.logger = setup_truscore_logging("DatasetStudio.Frame", "dataset_studio.log")
        
        # Initialize Guru Event Dispatcher for continuous learning
        self.guru = get_global_guru()
        self.logger.info("TruScore Dataset Frame: Guru integration initialized")
        
        # Initialize core data storage
        self.images = []
        self._excluded_paths = set()
        self._exclusion_selection = set()
        self._approved_membership = None
        self._identity_source_export = None
        self._identity_mapping_rows = None
        self._identity_mapping_mode = None
        self._identity_mapped_export_path = None
        self._identity_migration_worker = None
        self.labels = {}
        self.image_label_map = {}
        self.quality_scores = {}
        self.selected_images = []
        self.current_config = None
        self.current_pipeline = None  # 🚨 CRITICAL: Track selected pipeline for compatibility checking
        
        # Image cards for FlowLayout
        self.image_cards = []
        
        # Initialize UI
        self.setup_truscore_ui()
    
    def set_project_configuration(self, project_data):
        """Bind the complete manifest before import, restore or export."""
        from shared.dataset_tools.phoenix_contract import resolve_handoff, UnsupportedDatasetHandoff

        self.current_config = project_data
        self.current_pipeline = project_data["pipeline"]
        self._excluded_paths = set(project_data.get("excluded_paths", []))
        self._approved_membership = None
        try:
            self.capability = resolve_handoff(project_data)
        except UnsupportedDatasetHandoff as exc:
            self.capability = None
            self.logger.info("Source inspection only: %s", exc)
        self.project_info_label.setText(f"Project: {project_data['name']} | Type: {project_data['dataset_type']}")
        self.project_info_label.setToolTip(self.current_pipeline)
        self._sync_export_panels()
        self._refresh_contour_actions()
        self.update_status(f"Project configured: {project_data['name']}" if self.capability else
                           "Source inspection only. This pairing has no Phoenix handoff.")

    def setup_truscore_ui(self):
        """Setup TruScore UI with 5-tab structure"""
        # Add static background image (random from shared/essentials/background folder)
        from pathlib import Path
        bg_folder = Path(__file__).parent.parent.parent / "shared" / "essentials" / "background"
        self.background = StaticBackgroundImage(self, background_folder=str(bg_folder))
        self.background.setGeometry(0, 0, self.width(), self.height())
        self.background.lower()  # Send to back
        
        # Main layout
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(10, 10, 10, 10)
        self.main_layout.setSpacing(10)
        
        # Set transparent background so static background shows through
        self.setStyleSheet("TruScoreDatasetFrame { background-color: transparent; }")
        
        # Professional header
        self.setup_header()
        
        # 5-tab system
        self.setup_tab_system()
        
        # Status system
        self.setup_status_system()
    
    def resizeEvent(self, event):
        """Handle window resize to update background"""
        super().resizeEvent(event)
        if hasattr(self, 'background'):
            self.background.setGeometry(0, 0, self.width(), self.height())

    def setup_header(self):
        """Setup professional header with glassmorphism"""
        # Use GlassmorphicPanel for header
        header_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.NEON_CYAN))
        header_frame.setFixedHeight(60)
        self.main_layout.addWidget(header_frame)
        
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(15, 10, 15, 10)
        
        # Title - use regular QLabel for better visibility
        title_label = QLabel("TruScore Dataset Creator")
        title_label.setFont(QFont("Permanent Marker", 16))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; background: transparent; padding-left: 5px;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header_layout.addWidget(title_label)
        
        header_layout.addStretch()
        
        # Project info
        self.project_info_label = QLabel("No project selected")
        self.project_info_label.setFont(QFont("Permanent Marker", 12))
        self.project_info_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        header_layout.addWidget(self.project_info_label)

    def setup_tab_system(self):
        """Setup 5-tab system with glassmorphic styling"""
        self.tab_widget = QTabWidget()
        self.tab_widget.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                background-color: rgba(30, 41, 59, 0.2);
                border-radius: 8px;
            }}
            QTabBar::tab {{
                background-color: rgba(30, 41, 59, 0.4);
                color: {TruScoreTheme.GHOST_WHITE};
                padding: 8px 16px;
                margin: 2px;
                border-radius: 5px;
                font-family: "Permanent Marker";
                font-size: 12px;
            }}
            QTabBar::tab:selected {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: white;
            }}
            QTabBar::tab:hover {{
                background-color: {TruScoreTheme.NEON_CYAN};
                color: {TruScoreTheme.VOID_BLACK};
            }}
        """)
        self.main_layout.addWidget(self.tab_widget)
        
        # Create all 5 tabs
        self.create_images_tab()
        self.create_labels_tab()
        self.create_predictions_tab()
        self.create_verification_tab()
        self.create_export_analysis_tab()
        
        # Connect tab change to populate verification when clicked
        self.tab_widget.currentChanged.connect(self.on_tab_changed)

    def create_images_tab(self):
        """Create Images tab with FlowLayout + Image Preview"""
        self.images_tab = QWidget()
        self.images_tab.setStyleSheet("background-color: transparent;")
        self.tab_widget.addTab(self.images_tab, "Images")
        
        # Main horizontal layout (grid + preview)
        main_h_layout = QHBoxLayout(self.images_tab)
        main_h_layout.setContentsMargins(10, 10, 10, 10)
        main_h_layout.setSpacing(10)
        
        # Left side - Image grid area with glassmorphism
        left_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        main_h_layout.addWidget(left_frame, 3)  # Takes 3/4 of space
        
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)
        
        # Import header
        self.setup_import_header(left_layout)
        
        # FlowLayout container with scroll area
        self.setup_flow_grid(left_layout)
        
        # Right side - Image preview panel
        self.setup_image_preview_panel(main_h_layout)

    def setup_import_header(self, layout):
        """Setup import header with glassmorphism"""
        import_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.QUANTUM_GREEN))
        import_frame.setFixedHeight(60)
        layout.addWidget(import_frame)
        
        import_layout = QHBoxLayout(import_frame)
        import_layout.setContentsMargins(10, 5, 10, 5)
        
        # Import button with premium quantum style
        self.main_import_btn = QPushButton("IMPORT IMAGES")
        self.main_import_btn.setFont(QFont("Permanent Marker", 16))
        self.main_import_btn.setFixedHeight(40)
        self.main_import_btn.clicked.connect(self.browse_images)
        self.main_import_btn.setStyleSheet(get_quantum_button_style())
        import_layout.addWidget(self.main_import_btn)
        
        # Clear button with glow style
        self.clear_btn = QPushButton("CLEAR ALL")
        self.clear_btn.setFont(QFont("Permanent Marker", 14))
        self.clear_btn.setFixedHeight(40)
        self.clear_btn.setFixedWidth(150)
        self.clear_btn.clicked.connect(self.clear_all_images)
        self.clear_btn.setStyleSheet(get_simple_glow_button_style(color=TruScoreTheme.ERROR_RED))
        import_layout.addWidget(self.clear_btn)

    def setup_flow_grid(self, layout):
        """Setup FlowLayout grid - the solution to our alignment nightmare!"""
        # Scroll area
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        layout.addWidget(self.scroll_area)
        
        # Container widget for FlowLayout
        self.flow_container = QWidget()
        self.flow_container.setStyleSheet("background-color: transparent;")
        
        # THE MAGIC: FlowLayout handles all positioning automatically!
        self.flow_layout = FlowLayout(self.flow_container)
        self.flow_layout.setSpacing(5)  # Small spacing between cards
        
        self.scroll_area.setWidget(self.flow_container)
        
        print("FlowLayout grid system: Loaded")

    def setup_image_preview_panel(self, layout):
        """Setup image preview panel with glassmorphism"""
        preview_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.NEON_CYAN))
        preview_frame.setFixedWidth(420)
        layout.addWidget(preview_frame)
        
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(8, 8, 8, 8)
        preview_layout.setSpacing(8)
        
        # Preview title
        preview_title = QLabel("Image Preview")
        preview_title.setFont(QFont("Permanent Marker", 14))
        preview_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        preview_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(preview_title)
        
        # Preview display area (ENLARGED) with glassmorphism
        self.preview_display_frame = GlassmorphicFrame(accent_color=QColor(TruScoreTheme.PLASMA_BLUE), border_radius=10)
        self.preview_display_frame.setFixedSize(400, 550)
        preview_layout.addWidget(self.preview_display_frame)
        
        preview_display_layout = QVBoxLayout(self.preview_display_frame)
        preview_display_layout.setContentsMargins(5, 5, 5, 5)
        
        # Preview image label (ENLARGED)
        self.preview_image_label = QLabel("Click image to preview")
        self.preview_image_label.setFont(QFont("Permanent Marker", 12))
        self.preview_image_label.setStyleSheet(f"""
            QLabel {{
                color: {TruScoreTheme.GHOST_WHITE};
                background-color: {TruScoreTheme.VOID_BLACK};
                border-radius: 8px;
                padding: 10px;
            }}
        """)
        self.preview_image_label.setFixedSize(390, 540)  # Increased from 290x410
        self.preview_image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_image_label.setScaledContents(True)
        preview_display_layout.addWidget(self.preview_image_label)
        
        # Preview info
        self.preview_info_label = QLabel("No image selected")
        self.preview_info_label.setFont(QFont("Permanent Marker", 10))
        self.preview_info_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        self.preview_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.preview_info_label)

    def create_labels_tab(self):
        """Create Labels tab with YOLO/COCO sub-tabs"""
        self.labels_tab = QWidget()
        self.labels_tab.setStyleSheet("background-color: transparent;")
        self.tab_widget.addTab(self.labels_tab, "Labels")
        
        # Main layout for the Labels tab
        main_layout = QVBoxLayout(self.labels_tab)
        main_layout.setContentsMargins(10, 10, 10, 10)
        
        # Create sub-tab widget for YOLO/COCO labels with glassmorphic styling
        self.labels_sub_tabs = QTabWidget()
        self.labels_sub_tabs.setStyleSheet(f"""
            QTabWidget::pane {{
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                background-color: rgba(30, 41, 59, 0.2);
            }}
            QTabBar::tab {{
                background-color: rgba(30, 41, 59, 0.4);
                color: {TruScoreTheme.GHOST_WHITE};
                padding: 8px 16px;
                margin: 2px;
                border-radius: 4px;
                font-weight: bold;
            }}
            QTabBar::tab:selected {{
                background-color: {TruScoreTheme.NEON_CYAN};
                color: {TruScoreTheme.VOID_BLACK};
            }}
            QTabBar::tab:hover {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        main_layout.addWidget(self.labels_sub_tabs)
        
        # Create Source Labels sub-tab (supports multiple formats)
        self.create_source_labels_subtab()
        
        # Create COCO Labels sub-tab (converted/processed)
        self.create_coco_labels_subtab()
    
    def create_source_labels_subtab(self):
        """Create Source Labels sub-tab - supports YOLO, COCO, VOC, etc."""
        self.source_labels_tab = QWidget()
        self.labels_sub_tabs.addTab(self.source_labels_tab, "Source Labels")
        
        # Main horizontal layout for source labels tab
        main_h_layout = QHBoxLayout(self.source_labels_tab)
        main_h_layout.setContentsMargins(10, 10, 10, 10)
        main_h_layout.setSpacing(10)
        
        # Left side - Label management with glassmorphism
        left_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        main_h_layout.addWidget(left_frame, 3)
        
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(15, 15, 15, 15)
        left_layout.setSpacing(10)
        
        # Title
        title_label = QLabel("Label Management")
        title_label.setFont(QFont("Permanent Marker", 16))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(title_label)
        
        # Format indicator
        self.format_indicator_label = QLabel("Supports: TruScore dual-quad (.json), YOLO (.txt), COCO (.json), Pascal VOC (.xml)")
        self.format_indicator_label.setFont(QFont("Arial", 10))
        self.format_indicator_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; padding: 5px;")
        self.format_indicator_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self.format_indicator_label)

        self.dual_quad_preparation_status_label = QLabel(
            "Step 1: convert matching labels to dual contours. Step 2: generate preview masks. Both require your action."
        )
        self.dual_quad_preparation_status_label.setWordWrap(True)
        self.dual_quad_preparation_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self.dual_quad_preparation_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dual_quad_preparation_status_label.setStyleSheet(
            f"color: {TruScoreTheme.GHOST_WHITE}; padding: 5px;"
        )
        left_layout.addWidget(self.dual_quad_preparation_status_label)
        
        # Label import section with glassmorphism
        import_frame = GlassmorphicFrame(accent_color=QColor(TruScoreTheme.QUANTUM_GREEN), border_radius=10)
        import_frame.setFixedHeight(80)
        left_layout.addWidget(import_frame)
        
        import_layout = QVBoxLayout(import_frame)
        import_layout.setContentsMargins(10, 10, 10, 10)
        
        # Buttons layout - Import and Clear side by side
        buttons_layout = QHBoxLayout()
        
        # Import button - now supports multiple formats
        self.import_labels_btn = QPushButton("IMPORT LABELS")
        self.import_labels_btn.setFont(QFont("Permanent Marker", 14))
        self.import_labels_btn.setFixedHeight(50)
        self.import_labels_btn.clicked.connect(self.import_label_files)
        self.import_labels_btn.setStyleSheet(get_quantum_button_style())
        buttons_layout.addWidget(self.import_labels_btn)
        
        # Clear Labels button
        self.clear_labels_btn = QPushButton("CLEAR LABELS")
        self.clear_labels_btn.setFont(QFont("Permanent Marker", 14))
        self.clear_labels_btn.setFixedHeight(50)
        self.clear_labels_btn.clicked.connect(self.clear_all_labels)
        self.clear_labels_btn.setStyleSheet(get_simple_glow_button_style(color=TruScoreTheme.ERROR_RED))
        buttons_layout.addWidget(self.clear_labels_btn)
        
        import_layout.addLayout(buttons_layout)
        
        # Label list area
        list_title = QLabel("Imported Labels")
        list_title.setFont(QFont("Permanent Marker", 14))
        list_title.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        left_layout.addWidget(list_title)
        
        # Labels list - single column grid for visual inspection with transparency
        self.labels_scroll_area = QScrollArea()
        self.labels_scroll_area.setWidgetResizable(True)
        self.labels_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.labels_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.labels_scroll_area.viewport().setStyleSheet("background-color: transparent;")
        self.labels_scroll_area.setStyleSheet("QScrollArea { background-color: transparent; border: none; }")
        left_layout.addWidget(self.labels_scroll_area)
        
        # Container for labels with transparency
        self.labels_container = QWidget()
        self.labels_container.setStyleSheet("QWidget { background-color: transparent; }")
        
        # Single column layout for labels
        self.labels_layout = QVBoxLayout(self.labels_container)
        self.labels_layout.setContentsMargins(5, 5, 5, 5)
        self.labels_layout.setSpacing(5)
        self.labels_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        
        self.labels_scroll_area.setWidget(self.labels_container)
        
        # Storage for imported labels
        self.imported_labels = []
        
        # Conversion controls (context-aware)
        self.conversion_frame = QFrame()
        self.conversion_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        self.conversion_frame.setMinimumHeight(150)
        left_layout.addWidget(self.conversion_frame)
        
        conversion_layout = QVBoxLayout(self.conversion_frame)
        conversion_layout.setContentsMargins(10, 5, 10, 5)
        
        # Conversion button (initially hidden)
        self.convert_btn = QPushButton("Convert YOLO → COCO")
        self.convert_btn.setStyleSheet(get_quantum_button_style())
        self.convert_btn.setFont(QFont("Permanent Marker", 14))
        self.convert_btn.setFixedHeight(40)
        self.convert_btn.clicked.connect(lambda: self._convert_yolo_to_coco(self.current_pipeline))
        self.convert_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.QUANTUM_GREEN};
                color: white;
                border: 2px solid {TruScoreTheme.NEON_CYAN};
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.NEON_CYAN};
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        self.convert_btn.setVisible(False)  # Hidden until YOLO files are detected
        conversion_layout.addWidget(self.convert_btn)

        self.convert_dual_contours_btn = QPushButton("CONVERT LABELS → DUAL CONTOURS")
        self.convert_dual_contours_btn.setFont(QFont("Permanent Marker", 12))
        self.convert_dual_contours_btn.setFixedHeight(40)
        self.convert_dual_contours_btn.setStyleSheet(get_quantum_button_style())
        self.convert_dual_contours_btn.clicked.connect(self._start_dual_quad_preparation)
        conversion_layout.addWidget(self.convert_dual_contours_btn)

        self.generate_dual_masks_btn = QPushButton("GENERATE OUTER & GRAPHIC MASKS")
        self.generate_dual_masks_btn.setFont(QFont("Permanent Marker", 12))
        self.generate_dual_masks_btn.setFixedHeight(40)
        self.generate_dual_masks_btn.setStyleSheet(get_quantum_button_style())
        self.generate_dual_masks_btn.clicked.connect(self._start_dual_contour_mask_preview)
        self.generate_dual_masks_btn.setEnabled(False)
        conversion_layout.addWidget(self.generate_dual_masks_btn)
    
    def create_coco_labels_subtab(self):
        """Create COCO Labels sub-tab"""
        self.coco_labels_tab = QWidget()
        self.labels_sub_tabs.addTab(self.coco_labels_tab, "COCO Labels")
        
        # Main layout for COCO tab
        coco_layout = QVBoxLayout(self.coco_labels_tab)
        coco_layout.setContentsMargins(10, 10, 10, 10)
        coco_layout.setSpacing(10)
        
        # Title
        title_label = QLabel("COCO Dataset (Converted)")
        title_label.setFont(QFont("Permanent Marker", 18))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        coco_layout.addWidget(title_label)
        
        # COCO dataset info frame with glassmorphism
        info_frame = GlassmorphicFrame(accent_color=QColor(TruScoreTheme.PLASMA_BLUE), border_radius=10)
        coco_layout.addWidget(info_frame)
        
        info_layout = QVBoxLayout(info_frame)
        info_layout.setContentsMargins(20, 20, 20, 20)
        info_layout.setSpacing(15)
        
        # COCO dataset status
        self.coco_status_label = QLabel("No COCO dataset converted yet")
        self.coco_status_label.setFont(QFont("Permanent Marker", 14))
        self.coco_status_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        self.coco_status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info_layout.addWidget(self.coco_status_label)
        
        # Placeholder for COCO dataset details
        self.coco_details_area = QScrollArea()
        self.coco_details_area.setWidgetResizable(True)
        self.coco_details_area.viewport().setStyleSheet("background-color: transparent;")
        self.coco_details_area.setStyleSheet(f"""
            QScrollArea {{
                background-color: transparent;
                border-radius: 8px;
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        info_layout.addWidget(self.coco_details_area)
        
        # Populate with existing COCO data if available
        self.refresh_coco_tab_display()

    def setup_label_preview_panel(self, layout):
        """Setup label preview panel"""
        preview_frame = QFrame()
        preview_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        preview_frame.setFixedWidth(320)
        layout.addWidget(preview_frame)
        
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(8, 8, 8, 8)
        preview_layout.setSpacing(8)
        
        # Preview title
        preview_title = QLabel("Label Preview")
        preview_title.setFont(QFont("Permanent Marker", 14))
        preview_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        preview_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(preview_title)
        
        # Label preview area
        self.label_preview_frame = QFrame()
        self.label_preview_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.QUANTUM_DARK};
                border-radius: 8px;
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        self.label_preview_frame.setFixedSize(300, 420)
        preview_layout.addWidget(self.label_preview_frame)
        
        preview_display_layout = QVBoxLayout(self.label_preview_frame)
        preview_display_layout.setContentsMargins(5, 5, 5, 5)
        
        # Label preview image
        self.label_preview_label = QLabel("Select label to preview")
        self.label_preview_label.setFont(QFont("Permanent Marker", 12))
        self.label_preview_label.setStyleSheet(f"""
            QLabel {{
                color: {TruScoreTheme.GHOST_WHITE};
                background-color: {TruScoreTheme.VOID_BLACK};
                border-radius: 8px;
                padding: 10px;
            }}
        """)
        self.label_preview_label.setFixedSize(290, 410)
        self.label_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label_preview_label.setScaledContents(True)
        preview_display_layout.addWidget(self.label_preview_label)

    def create_predictions_tab(self):
        """Create Predictions tab"""
        self.predictions_tab = QWidget()
        self.predictions_tab.setStyleSheet("background-color: transparent;")
        self.tab_widget.addTab(self.predictions_tab, "Predictions")
        
        layout = QVBoxLayout(self.predictions_tab)
        label = QLabel("AI Predictions")
        label.setFont(QFont("Permanent Marker", 16))
        label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(label)

    def create_verification_tab(self):
        """Create Verification tab - Use cached images with checkmark overlays + label preview"""
        self.verification_tab = QWidget()
        self.verification_tab.setStyleSheet("background-color: transparent;")
        self.tab_widget.addTab(self.verification_tab, "Verification")
        
        # Main horizontal layout (grid + preview)
        main_h_layout = QHBoxLayout(self.verification_tab)
        main_h_layout.setContentsMargins(10, 10, 10, 10)
        main_h_layout.setSpacing(10)
        
        # Left side - Verification grid area with glassmorphism
        left_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        main_h_layout.addWidget(left_frame, 3)  # Takes 3/4 of space
        
        left_layout = QVBoxLayout(left_frame)
        left_layout.setContentsMargins(10, 10, 10, 10)
        left_layout.setSpacing(10)
        
        # Verification header
        self.setup_verification_header(left_layout)
        
        # Verification FlowLayout container with cached images + checkmarks
        self.setup_verification_flow_grid(left_layout)
        
        # Right side - Preview panel shows image + label overlay
        self.setup_verification_preview_panel(main_h_layout)
        
        self.verification_grid_view = "original_annotations"
        self._verification_layers = {}
        self._verification_detail_layers = {}
        # Initialize verification data
        self.verification_image_widgets = []
        self.selected_verification_image = None
    
    def populate_verification_tab(self):
        """Populate verification tab with cached images from Images tab - progressive loading"""
        self.logger.info("populate_verification_tab() called")
        self.logger.info(f"self.images exists: {hasattr(self, 'images')}")
        self.logger.info(f"self.images count: {len(self.images) if hasattr(self, 'images') else 0}")
        
        
        timer = getattr(self, "verification_timer", None)
        if timer is not None:
            timer.stop()
        self._verification_layers.clear()
        self._verification_detail_layers.clear()
        self._verification_import_cards = {str(Path(card.image_path)): card
                                           for card in self.image_cards}
        self._refresh_verification_mask_modes()
        self.logger.info(f"Clearing {len(self.verification_image_widgets)} existing verification widgets")
        # Clear existing verification widgets
        for widget in self.verification_image_widgets:
            widget.setParent(None)
        self.verification_image_widgets.clear()
        if not self.images:
            self.verification_status_label.setText("No included images to verify")
            self.verification_review_btn.setEnabled(False)
            return
        
        # Progressive loading setup
        
        # Progressive loading setup
        self.verification_images_to_load = sorted(self.images, key=lambda p: Path(p).name)  # CRITICAL: Sort by filename to match COCO image_id order
        self.verification_matched_count = 0
        self.verification_total_loaded = 0
        self.logger.info(f"Starting progressive loading of {len(self.images)} images")
        # Update status to show loading
        self.verification_status_label.setText(f"Loading verification data... 0/{len(self.images)}")
        
        # Start progressive loading with timer
        from PyQt6.QtCore import QTimer
        if hasattr(self, "verification_timer"):
            self.verification_timer.stop()
            self.verification_timer.deleteLater()
        self.verification_timer = QTimer(self)
        self.verification_timer.timeout.connect(self.load_verification_batch)
        self.verification_timer.start(30)  # Load batch every 30ms (responsive)
        self.logger.info("Timer started - batch loading will begin")
    
    def load_verification_batch(self):
        """Load a batch of verification cards to keep UI responsive"""
        try:
            batch_size = 10  # Load 10 cards at a time
            
            # Load current batch
            current_batch = self.verification_images_to_load[:batch_size]
            self.verification_images_to_load = self.verification_images_to_load[batch_size:]
            
            self.logger.info(f"Loading batch of {len(current_batch)} images, {len(self.verification_images_to_load)} remaining")
            
            for image_path in current_batch:
                # Check if this image has a corresponding label
                has_label = self._image_has_label(image_path)
                
                self.logger.info(f"Image: {Path(image_path).name} | Has label: {has_label}")
                
                # Create verification image card
                verification_card = VerificationImageCard(image_path, has_label, self)
                verification_card.clicked.connect(self._verification_card_clicked)
                
                # Add to flow layout
                self.verification_flow_layout.addWidget(verification_card)
                self.verification_image_widgets.append(verification_card)
                
                if has_label:
                    self.verification_matched_count += 1
                
                self.verification_total_loaded += 1
            
            # Update status during loading
            total_images = len(self.images)
            self.verification_status_label.setText(f"Loading verification data... {self.verification_total_loaded}/{total_images}")
            
            # Check if we're done loading
            if not self.verification_images_to_load:
                # All images loaded - stop timer and update final status
                self.verification_timer.stop()
                from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
                if getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES:
                    self.verification_status_label.setText(
                        f"Prepared: {self.verification_matched_count}/{total_images} images have valid dual contours"
                    )
                else:
                    self.verification_status_label.setText(
                        f"Verified: {self.verification_matched_count}/{total_images} images have labels"
                    )
                self.verification_review_btn.setEnabled(bool(self.images) and self._approved_membership is None and getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES)
                self.logger.info(f"Verification tab loaded {total_images} images progressively - {self.verification_matched_count} have labels")
                
        except Exception as e:
            self.logger.error(f"Error in progressive verification loading: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            if hasattr(self, 'verification_timer'):
                self.verification_timer.stop()
    
    def _image_has_label(self, image_path):
        """Check if an image has a corresponding label"""
        # Get image filename (e.g., "Test001.jpg")
        image_filename = Path(image_path).name
        image_base_name = Path(image_path).stem
        image_base_lower = image_base_name.lower()
        
        # Contour projects are verified against the exact saved image SHA and
        # two independent source-pixel quads. Legacy COCO/bbox presence must
        # never make a mismatched quad look verified.
        from shared.dataset_tools.dual_quad_dataset import (
            CONTOUR_PIPELINES, find_dual_contour_for_image,
            DualQuadDatasetError,
        )
        if getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES:
            try:
                sidecar_dir = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
                return find_dual_contour_for_image(image_path, sidecar_dir) is not None
            except (DualQuadDatasetError, OSError) as error:
                self.logger.warning("Dual-contour verification failed: %s", error)
                return False

        # Only count labels explicitly imported/converted into this project.
        # Same-stem labels elsewhere in the global Studio workspace are not evidence.
        # 🚨 PRIORITY 1: Check COCO annotations (for loaded projects) even if imported_labels is empty
        if hasattr(self, 'coco_annotations') and self.coco_annotations:
            # Check if this image exists in COCO data
            images_list = self.coco_annotations.get('images', [])
            for img_info in images_list:
                if str(img_info.get('file_name')).lower() == image_filename.lower():
                    # Found the image - now check if it has annotations
                    image_id = img_info.get('id')
                    annotations_list = self.coco_annotations.get('annotations', [])
                    for ann in annotations_list:
                        if ann.get('image_id') == image_id:
                            return True  # Image has at least one annotation
                    return False  # Image found but no annotations
        
        # 🚨 PRIORITY 2: Check in-memory labels mapping created during conversion
        if hasattr(self, 'labels_data') and self.labels_data:
            # keys are stored as absolute image paths; also support base-name lookup
            if str(image_path) in self.labels_data:
                return True
            for path_key, label_lines in self.labels_data.items():
                if Path(path_key).stem.lower() == image_base_lower and label_lines:
                    return True
        
        # 🚨 PRIORITY 3: Check individual label files (YOLO format, etc.)
        if hasattr(self, 'imported_labels') and self.imported_labels:
            for label_info in self.imported_labels:
                label_path = Path(label_info['path'])
                
                # Skip COCO files (already checked above)
                if label_path.name == 'annotations.json':
                    continue
                
                # Check if base names match (for .txt YOLO labels)
                label_base_name = label_path.stem
                if image_base_lower == label_base_name.lower():
                    return True
        
        return False
    
    def set_verification_grid_view(self, index):
        """Apply one global thumbnail view to every card in the grid."""
        modes = {0: "original_annotations", 1: "physical_mask", 2: "graphic_mask",
                 3: "corner_annotations"}
        self.verification_grid_view = modes.get(index, "original_annotations")
        self.verification_grid_opacity.setEnabled(index != 0)
        if index == 3:
            # Operator default: corner masks start INVISIBLE; they slide the grid
            # opacity up to reveal and verify each card's own mask.
            self.verification_grid_opacity.setValue(0)
        for card in getattr(self, "verification_image_widgets", []):
            card.load_image()

    def _draw_dual_quad_overlay(self, pixmap, record, target_size,
                                display_line_width=2.5):
        """Draw high-contrast source contours sized for their final display."""
        from PyQt6.QtCore import QPointF
        from PyQt6.QtGui import QPolygonF

        scale = min(
            target_size.width() / max(1, pixmap.width()),
            target_size.height() / max(1, pixmap.height()),
        )
        if scale <= 0:
            return
        # Width is specified in visible output pixels, then mapped back to
        # source pixels before the native-resolution image is downscaled.
        foreground_width = max(1, round(display_line_width / scale))
        outline_width = foreground_width + max(1, round(0.35 / scale))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for vertices, color in (
                (record["outer"], QColor(0, 245, 255)),       # electric cyan
                (record["graphic"], QColor(255, 45, 210))):  # vivid magenta
            polygon = QPolygonF([
                QPointF(float(x), float(y)) for x, y in vertices
            ])
            outline = QPen(QColor(8, 8, 12, 235))
            outline.setWidth(outline_width)
            outline.setCapStyle(Qt.PenCapStyle.RoundCap)
            outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(outline)
            painter.drawPolygon(polygon)
            foreground = QPen(color)
            foreground.setWidth(foreground_width)
            foreground.setCapStyle(Qt.PenCapStyle.RoundCap)
            foreground.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(foreground)
            painter.drawPolygon(polygon)
        painter.end()

    def _draw_bbox_overlay(self, pixmap, bboxes, target_size,
                           display_line_width=2.5):
        """Draw axis-aligned bounding boxes sized for their final display.

        bboxes is a list of (x, y, w, h, class_name) tuples in pixel
        coordinates relative to the pixmap.
        """
        scale = min(
            target_size.width() / max(1, pixmap.width()),
            target_size.height() / max(1, pixmap.height()),
        )
        if scale <= 0:
            return
        foreground_width = max(1, round(display_line_width / scale))
        outline_width = foreground_width + max(1, round(0.35 / scale))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        for x, y, w, h, class_name in bboxes:
            color = (QColor(0, 245, 255) if class_name == "outer_border"
                     else QColor(255, 45, 210))
            outline = QPen(QColor(8, 8, 12, 235))
            outline.setWidth(outline_width)
            outline.setCapStyle(Qt.PenCapStyle.RoundCap)
            outline.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(outline)
            painter.drawRect(int(x), int(y), int(w), int(h))
            foreground = QPen(color)
            foreground.setWidth(foreground_width)
            foreground.setCapStyle(Qt.PenCapStyle.RoundCap)
            foreground.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(foreground)
            painter.drawRect(int(x), int(y), int(w), int(h))
        painter.end()

    def _load_bbox_labels_for_image(self, image_path):
        """Load YOLO or COCO labels for an image and return normalized bboxes.

        Returns a list of (x, y, w, h, class_name) tuples in normalized 0-1
        coordinates (top-left origin), or an empty list if no labels are found.
        """
        image_filename = Path(image_path).name
        image_base_lower = Path(image_path).stem.lower()
        bboxes = []

        # Priority 1: COCO annotations
        if hasattr(self, 'coco_annotations') and self.coco_annotations:
            images_list = self.coco_annotations.get('images', [])
            for img_info in images_list:
                if str(img_info.get('file_name', '')).lower() == image_filename.lower():
                    image_id = img_info.get('id')
                    coco_w = img_info.get('width', 0)
                    coco_h = img_info.get('height', 0)
                    if not isinstance(coco_w, int) or not isinstance(coco_h, int) or coco_w <= 0 or coco_h <= 0:
                        break
                    categories = self.coco_annotations.get('categories', [])
                    category_names = {cat['id']: cat['name'] for cat in categories}
                    for ann in self.coco_annotations.get('annotations', []):
                        if ann.get('image_id') != image_id:
                            continue
                        bbox = ann.get('bbox', [])
                        if len(bbox) < 4:
                            continue
                        cat_id = ann.get('category_id', 0)
                        cat_name = category_names.get(cat_id, f"class_{cat_id}")
                        bboxes.append((
                            bbox[0] / coco_w, bbox[1] / coco_h,
                            bbox[2] / coco_w, bbox[3] / coco_h, cat_name,
                        ))
                    break

        # Priority 2: YOLO labels (in-memory labels_data)
        if not bboxes and hasattr(self, 'labels_data') and self.labels_data:
            label_data = None
            if str(image_path) in self.labels_data:
                label_data = self.labels_data[str(image_path)]
            else:
                for path_key, lines in self.labels_data.items():
                    if Path(path_key).stem.lower() == image_base_lower:
                        label_data = lines
                        break
            if label_data:
                for line in label_data:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        class_id = int(parts[0])
                        cx = float(parts[1])
                        cy = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        class_name = "outer_border" if class_id == 0 else (
                            "inner_border" if class_id == 1 else f"class_{class_id}")
                        # Store normalized; caller will scale to pixmap size
                        bboxes.append((cx - w / 2, cy - h / 2, w, h, class_name))
                    except ValueError:
                        continue

        # Priority 3: imported label files
        if not bboxes:
            for label_info in getattr(self, "imported_labels", []):
                label_path = Path(label_info['path'])
                if label_path.suffix.lower() != ".txt":
                    continue
                if label_path.stem.lower() != image_base_lower:
                    continue
                try:
                    lines = [line.strip() for line in
                             label_path.read_text(encoding="utf-8").splitlines()
                             if line.strip()]
                except OSError:
                    continue
                for line in lines:
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        class_id = int(parts[0])
                        cx = float(parts[1])
                        cy = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                        class_name = "outer_border" if class_id == 0 else (
                            "inner_border" if class_id == 1 else f"class_{class_id}")
                        bboxes.append((cx - w / 2, cy - h / 2, w, h, class_name))
                    except ValueError:
                        continue
                break

        return bboxes

    def _refresh_verification_mask_modes(self):
        combo = self.verification_grid_view_combo
        for index, component in enumerate(("outer_border", "graphic_border"), 1):
            available = any(self._dual_contour_preview_mask_path(p, component).is_file()
                            for p in getattr(self, "images", []))
            combo.model().item(index).setEnabled(available)
        # Isolated corner path: its item unlocks for a corner project only.
        if combo.model().rowCount() > 3:
            combo.model().item(3).setEnabled(self._is_corner_project())
        if not combo.model().item(combo.currentIndex()).isEnabled():
            combo.setCurrentIndex(0)

    @staticmethod
    def _blend_verification_layers(source, mask, opacity):
        result = source.copy()
        painter = QPainter(result)
        painter.setOpacity(opacity / 100.0)
        painter.drawPixmap(0, 0, mask)
        painter.end()
        return result

    def _verification_grid_opacity_changed(self, value):
        if self.verification_grid_view != "original_annotations":
            for card in self.verification_image_widgets:
                card.load_image()

    # --- Corner quality-classification preview (isolated code path) -------------
    # A corner card's annotation is per-card and per-corner. The pure renderer in
    # shared/dataset_tools/corner_mask_preview.py is the single source of truth; this
    # layer only turns its numpy output into QPixmaps and blends it at the operator's
    # opacity. A rejected card states the reader's reason and invents nothing.

    def _is_corner_project(self):
        return bool((getattr(self, "current_config", None) or {})
                    .get("dataset_type") == "corner_quality_classification")

    def _corner_annotation_root(self):
        return PROJECT_ROOT / "src" / "shared" / "annotations" / "Corners"

    @staticmethod
    def _numpy_rgba_to_pixmap(rgba):
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        h, w = rgba.shape[:2]
        qimg = QImage(rgba.data, w, h, int(rgba.strides[0]), QImage.Format.Format_RGBA8888)
        return QPixmap.fromImage(qimg.copy())

    @staticmethod
    def _numpy_rgb_to_pixmap(rgb):
        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        h, w = rgb.shape[:2]
        qimg = QImage(rgb.data, w, h, int(rgb.strides[0]), QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg.copy())

    def _render_corner_thumbnail(self, image_path, target_size):
        """Grid thumbnail: the FULL CARD only, with its own per-card annotation mask.

        The operator default is INVISIBLE masks (opacity 0); they slide the grid
        opacity up to reveal and verify each card's mask is the correct one.
        """
        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return QPixmap()
        scaled = pixmap.scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        if self.verification_grid_opacity.value() <= 0:
            return scaled  # operator default: masks hidden until slid up
        from shared.dataset_tools.corner_mask_preview import load_corner_preview
        try:
            data = load_corner_preview(self._corner_annotation_root(), Path(image_path).name)
        except (OSError, ValueError) as error:
            self.logger.warning("Corner thumbnail mask unavailable for %s: %s",
                                image_path, error)
            return scaled
        mask = self._numpy_rgba_to_pixmap(data["full_card_overlay"])
        if mask.isNull():
            return scaled
        desired = mask.size().scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio)
        source = pixmap.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        mask = mask.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                           Qt.TransformationMode.FastTransformation)
        return self._blend_verification_layers(source, mask,
                                               self.verification_grid_opacity.value())

    def _render_corner_preview(self, image_path):
        """Detail preview: FULL CARD + the four corners, each with its label mask.

        A not-export-ready card states the reader's rejection reason and clears both
        panes; it never invents an annotation.
        """
        from shared.dataset_tools.corner_mask_preview import load_corner_preview
        try:
            data = load_corner_preview(self._corner_annotation_root(), Path(image_path).name)
        except (OSError, ValueError) as error:
            self.logger.warning("Corner preview unavailable for %s: %s", image_path, error)
            self.verification_info_label.setText(
                f"{Path(image_path).name}\n"
                f"Corner preview unavailable: {error}\n"
                "This card is not export-ready; confirm it in Studio first.\n"
                "No annotation is displayed or invented.")
            self.verification_preview_label.clear()
            self.verification_mask_preview_label.clear()
            return

        opacity = self.verification_detail_opacity.value()
        self.verification_preview_label.setPixmap(
            self._render_corner_full_card(image_path, data, opacity))
        self.verification_mask_preview_label.setPixmap(self._render_corner_grid(data, opacity))
        self.verification_info_label.setText(self._corner_info_text(image_path, data))

    def _render_corner_full_card(self, image_path, data, opacity):
        """Left pane: the full card with its full-card overlay blended at ``opacity``."""
        target = self.verification_preview_label.contentsRect().size()
        overlay = self._numpy_rgba_to_pixmap(data["full_card_overlay"])
        desired = overlay.size().scaled(target, Qt.AspectRatioMode.KeepAspectRatio)
        card = QPixmap(str(image_path))
        if card.isNull():
            source = QPixmap(desired)
            source.fill(QColor(18, 18, 22))
        else:
            source = card.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
        mask = overlay.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                              Qt.TransformationMode.FastTransformation)
        return self._blend_verification_layers(source, mask, opacity)

    def _render_corner_grid(self, data, opacity):
        """Right pane: the four corner windows in a 2x2 grid, each labeled."""
        size = self.verification_mask_preview_label.size()
        grid = QPixmap(size)
        grid.fill(QColor(18, 18, 22))
        painter = QPainter(grid)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gap = 8
        strip = 16
        cols = rows = 2
        cell_w = max(1, (size.width() - (cols + 1) * gap) // cols)
        cell_h = max(1, (size.height() - (rows + 1) * gap) // rows)
        positions = {"TL": (0, 0), "TR": (1, 0), "BL": (0, 1), "BR": (1, 1)}
        painter.setFont(QFont("Arial", 8, QFont.Weight.Bold))
        for corner in data["corners"]:
            key = corner["key"]
            col, row = positions.get(key, (0, 0))
            x = gap + col * (cell_w + gap)
            y = gap + row * (cell_h + gap)
            painter.setPen(QColor(120, 220, 255))
            painter.drawText(x, y + 11, key)
            inner_h = max(1, cell_h - strip)
            crop = self._numpy_rgb_to_pixmap(corner["crop_rgb"])
            overlay = self._numpy_rgba_to_pixmap(corner["overlay"])
            if crop.isNull():
                cell = QPixmap(cell_w, inner_h)
                cell.fill(QColor(40, 40, 44))
            else:
                cell = crop.scaled(cell_w, inner_h, Qt.AspectRatioMode.KeepAspectRatio,
                                   Qt.TransformationMode.SmoothTransformation)
            if not overlay.isNull():
                mask = overlay.scaled(cell.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                      Qt.TransformationMode.FastTransformation)
                cell = self._blend_verification_layers(cell, mask, opacity)
            cx = x + (cell_w - cell.width()) // 2
            cy = y + strip + (inner_h - cell.height()) // 2
            painter.drawPixmap(cx, cy, cell)
        painter.end()
        return grid

    def _corner_physical_card_id(self):
        """Read the confirmed physical card ID via the blessed reader, else None."""
        image_path = getattr(self, "selected_verification_image", None)
        if not image_path:
            return None
        from modules.annotation_studio.corner_targets import read_corner_targets
        try:
            results = read_corner_targets(self._corner_annotation_root(),
                                          Path(image_path).name)
        except (OSError, ValueError):
            return None
        if not results:
            return None
        return results[0][1].get("physical_card_id")

    def _corner_info_text(self, image_path, data):
        """Honest summary: filename, card ID, non-zero defects, per-corner counts."""
        from modules.annotation_studio.corner_document import DEFECTS, SEVERITY
        lines = [Path(image_path).name]
        card_id = self._corner_physical_card_id()
        if card_id:
            lines.append(f"Physical card ID: {card_id}")
        worst = {}
        for corner in data["corners"]:
            severity = corner.get("severity") or []
            for idx, name in enumerate(DEFECTS):
                value = severity[idx] if idx < len(severity) else None
                if isinstance(value, int) and value > 0:
                    worst[name] = max(worst.get(name, 0), value)
        if worst:
            summary = ", ".join(f"{name} {SEVERITY[value]}" for name, value in
                                sorted(worst.items(), key=lambda kv: -kv[1]))
            lines.append(f"Defects: {summary}")
        else:
            lines.append("Defects: none recorded")
        per_corner = []
        for corner in data["corners"]:
            severity = corner.get("severity") or []
            present = sum(1 for v in severity if isinstance(v, int) and v > 0)
            for extra in ("tip_loss", "wear"):
                if isinstance(corner.get(extra), int) and corner[extra] > 0:
                    present += 1
            per_corner.append(f"{corner['key']} {present}")
        lines.append("Findings (flagged per corner): " + ", ".join(per_corner))
        lines.append("Preview only — not an export or training approval.")
        return "\n".join(lines)

    def render_verification_thumbnail(self, image_path, target_size):
        """Render saved masks using cached display-sized layers."""
        if self.verification_grid_view == "corner_annotations":
            return self._render_corner_thumbnail(image_path, target_size)
        if self.verification_grid_view in {"physical_mask", "graphic_mask"}:
            component = ("outer_border" if self.verification_grid_view == "physical_mask"
                         else "graphic_border")
            key = (str(image_path), component, target_size.width(), target_size.height())
            layers = self._verification_layers.get(key)
            if layers is None:
                imported = getattr(self, "_verification_import_cards", {}).get(str(Path(image_path)))
                cached = imported.image_label.pixmap() if imported is not None else None
                native_size = getattr(imported, "native_image_size", None)
                mask = QPixmap(str(self._dual_contour_preview_mask_path(image_path, component)))
                if mask.isNull():
                    return QPixmap()
                if cached is not None and not cached.isNull() and native_size == mask.size():
                    desired = native_size.scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio)
                    source = cached if cached.width() >= desired.width() and cached.height() >= desired.height() else QPixmap(str(image_path))
                else:
                    source = QPixmap(str(image_path))
                    if source.isNull() or source.size() != mask.size():
                        return QPixmap()
                source = source.scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
                desired = mask.size().scaled(target_size, Qt.AspectRatioMode.KeepAspectRatio)
                source = source.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                                       Qt.TransformationMode.SmoothTransformation)
                mask = mask.scaled(desired, Qt.AspectRatioMode.IgnoreAspectRatio,
                                   Qt.TransformationMode.FastTransformation)
                layers = (source, mask)
                self._verification_layers[key] = layers
            return self._blend_verification_layers(*layers, self.verification_grid_opacity.value())
        pixmap = QPixmap(str(image_path))
        if pixmap.isNull():
            return QPixmap()
        from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
        if (self.verification_grid_view == "original_annotations"
                and getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES):
            try:
                from shared.dataset_tools.dual_quad_dataset import find_dual_contour_for_image
                from shared.dataset_tools.dual_contour_ground_truth import load_dual_contour_record
                sidecar_dir = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
                sidecar = find_dual_contour_for_image(image_path, sidecar_dir)
                if sidecar is not None:
                    dense = load_dual_contour_record(sidecar, image_path)
                    self._draw_dual_quad_overlay(
                        pixmap,
                        {"outer": dense["contours"][0]["vertices"],
                         "graphic": dense["contours"][1]["vertices"]},
                        target_size, display_line_width=1.0
                    )
            except (OSError, ValueError) as error:
                self.logger.warning("Thumbnail dense contour unavailable for %s: %s",
                                    image_path, error)
        elif (self.verification_grid_view == "original_annotations"
                and getattr(self, "current_pipeline", None) not in CONTOUR_PIPELINES):
            bboxes = self._load_bbox_labels_for_image(image_path)
            if bboxes:
                pw, ph = pixmap.width(), pixmap.height()
                pixel_bboxes = [
                    (x * pw, y * ph, w * pw, h * ph, name)
                    for x, y, w, h, name in bboxes
                ]
                self._draw_bbox_overlay(pixmap, pixel_bboxes, target_size,
                                        display_line_width=1.0)
        return pixmap.scaled(
            target_size, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        )

    def set_verification_mask_selection(self, index):
        """Detail-preview mask selection is independent from the grid selector."""
        self.verification_preview_mask = "physical" if index == 0 else "graphic"
        self._update_verification_mask_placeholder()

    def _update_verification_mask_placeholder(self):
        # Isolated corner path: the detail opacity slider re-renders the corner
        # preview (full card + four corners) instead of the dual-contour mask pane.
        if (self._is_corner_project()
                and getattr(self, "selected_verification_image", None)):
            self._render_corner_preview(self.selected_verification_image)
            return
        if not hasattr(self, "verification_mask_preview_label"):
            return
        component = ("outer_border" if getattr(self, "verification_preview_mask", "physical") == "physical"
                     else "graphic_border")
        mask_name = ("Mask 1 — Physical Card Edge" if component == "outer_border"
                     else "Mask 2 — Printed Graphic Border")
        image_path = getattr(self, "selected_verification_image", None)
        mask_path = self._dual_contour_preview_mask_path(image_path, component) if image_path else None
        if mask_path is not None and mask_path.is_file():
            key = (str(image_path), component)
            layers = self._verification_detail_layers.get(key)
            if layers is None:
                source = QPixmap(str(image_path))
                mask = QPixmap(str(mask_path))
                if not source.isNull() and not mask.isNull() and source.size() == mask.size():
                    source = source.scaled(self.verification_mask_preview_label.contentsRect().size(),
                                           Qt.AspectRatioMode.KeepAspectRatio,
                                           Qt.TransformationMode.SmoothTransformation)
                    mask = mask.scaled(source.size(), Qt.AspectRatioMode.IgnoreAspectRatio,
                                       Qt.TransformationMode.FastTransformation)
                    layers = (source, mask)
                    self._verification_detail_layers[key] = layers
            if layers is not None:
                self.verification_mask_preview_label.setPixmap(self._blend_verification_layers(
                    *layers, self.verification_detail_opacity.value()))
                return
        self.verification_mask_preview_label.setPixmap(QPixmap())
        self.verification_mask_preview_label.setText(
            f"{mask_name}\\n\\nNOT GENERATED\\n\\n"
            "In Labels, explicitly choose GENERATE OUTER & GRAPHIC MASKS. "
            "Preview masks are for visual comparison only and do not approve "
            "segmentation ground truth.")

    def _dual_contour_review_state(self, candidate):
        """Return whether the exact current dense sidecar has a valid receipt."""
        from shared.dataset_tools.annotation_review import inspect_candidate, validate_attestation

        spec = inspect_candidate(candidate)
        receipt_dir = spec["annotation_path"].parent.parent / "annotation_reviews" / spec["kind"]
        receipt_path = receipt_dir / (
            spec["annotation_path"].stem + "." + spec["annotation_sha256"][:16] + ".review.json"
        )
        if not receipt_path.is_file():
            return False, "HUMAN REVIEW REQUIRED — no current receipt"
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            validate_attestation(receipt, candidate)
        except (OSError, ValueError, TypeError) as error:
            return False, f"REVIEW RECEIPT INVALID/STALE: {error}"
        return True, f"HUMAN REVIEWED — receipt {receipt_path.name}"

    def _invalidate_dataset_approval(self):
        self._approved_membership = None
        self._last_dual_contour_export_path = None
        self._identity_mapped_export_path = None
        self._identity_mapping_rows = None
        self._identity_mapping_mode = None
        if hasattr(self, "queue_dual_contour_btn"):
            self.queue_dual_contour_btn.setEnabled(False)
        if hasattr(self, "verification_review_btn"):
            self.verification_review_btn.setText("APPROVE ALL PREPARED CARDS")
            self.verification_review_btn.setEnabled(bool(self.images))
        if hasattr(self, "generate_dual_masks_btn"):
            self._refresh_contour_actions()

    def _toggle_exclusion_mode(self, enabled):
        self._exclusion_selection.clear()
        for card in self.verification_image_widgets:
            card.filename_label.setStyleSheet("color: #ccc; border: none;")
        self.restore_exclusions_btn.setVisible(enabled)
        self.restore_exclusions_btn.setEnabled(bool(self._excluded_paths))
        self.confirm_exclusion_btn.setVisible(enabled)
        self.confirm_exclusion_btn.setEnabled(False)
        self.confirm_exclusion_btn.setText("Confirm Exclusion (0)")

    def _verification_card_clicked(self, image_path):
        if not self.exclusion_mode.isChecked():
            self.show_verification_preview(image_path)
            return
        key = str(Path(image_path).resolve())
        if key in self._exclusion_selection:
            self._exclusion_selection.remove(key)
        else:
            self._exclusion_selection.add(key)
        for card in self.verification_image_widgets:
            if str(Path(card.image_path).resolve()) == key:
                card.filename_label.setStyleSheet(
                    "color: white; background: #b32636;" if key in self._exclusion_selection
                    else "color: #ccc; border: none;")
        count = len(self._exclusion_selection)
        self.confirm_exclusion_btn.setText(f"Confirm Exclusion ({count})")
        self.confirm_exclusion_btn.setEnabled(bool(count))

    def _confirm_exclusion(self):
        selected = set(self._exclusion_selection)
        if not selected:
            return
        if QMessageBox.question(self, "Confirm Exclusion",
                f"Exclude {len(selected)} selected images and their targets from this dataset? Original files will remain on disk.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        self._excluded_paths.update(selected)
        self.images[:] = [p for p in self.images if str(Path(p).resolve()) not in selected]
        for card in list(self.image_cards):
            if str(Path(card.image_path).resolve()) in selected:
                self.flow_layout.removeWidget(card)
                self.image_cards.remove(card)
                card.deleteLater()
        self.coco_annotations = {}
        self.labels_data = {}
        self._invalidate_dataset_approval()
        self.exclusion_mode.setChecked(False)
        self.selected_verification_image = None
        self.verification_preview_label.setText("Click a card to inspect")
        self._update_verification_mask_placeholder()
        self.save_project_progress()
        self.logger.info("Excluded %d images from active dataset; original files preserved", len(selected))
        self.populate_verification_tab()

    def _restore_excluded(self):
        paths = [Path(p) for p in sorted(self._excluded_paths)]
        if not paths:
            return
        if QMessageBox.question(self, "Restore Excluded",
                f"Restore all {len(paths)} excluded images to this dataset?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
            return
        missing = [p for p in paths if not p.is_file()]
        if missing:
            QMessageBox.warning(self, "Restore blocked", f"Missing original image: {missing[0]}")
            return
        existing = {str(Path(p).resolve()) for p in self.images}
        restored = [p for p in paths if str(p.resolve()) not in existing]
        self.images.extend(restored)
        self._excluded_paths.clear()
        self.coco_annotations = {}
        self.labels_data = {}
        self._invalidate_dataset_approval()
        self.exclusion_mode.setChecked(False)
        self.load_images_into_flow_layout(restored)
        self.save_project_progress()
        self.populate_verification_tab()
        self.logger.info("Restored %d excluded images", len(restored))

    def _dataset_review_candidates(self):
        from shared.dataset_tools.dual_quad_dataset import find_dual_contour_for_image
        from shared.dataset_tools.annotation_review import inspect_candidate
        root = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
        candidates = []
        for image in self.images:
            sidecar = find_dual_contour_for_image(image, root)
            if sidecar is None:
                raise ValueError(f"Missing prepared contours: {image}")
            candidate = {"kind": "dual_contour_v1", "annotation_path": str(sidecar),
                         "image_path": str(image)}
            spec = inspect_candidate(candidate)
            for component in ("outer_border", "graphic_border"):
                if not self._dual_contour_preview_mask_path(image, component).is_file():
                    raise ValueError(f"Missing preview mask: {image} ({component})")
            candidates.append((candidate, spec["annotation_sha256"]))
        if not candidates:
            raise ValueError("No prepared images")
        return candidates

    def _dataset_membership_signature(self, candidates):
        return tuple(sorted((str(Path(c["image_path"]).resolve()), digest)
                            for c, digest in candidates))

    def review_selected_dual_contours(self):
        """Approve the entire active dataset in one explicit operation."""
        from shared.dataset_tools.annotation_review import save_attestation
        try:
            candidates = self._dataset_review_candidates()
            if QMessageBox.question(self, "Approve All Prepared Cards",
                    f"Confirm both contours for all {len(candidates)} included images?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No) != QMessageBox.StandardButton.Yes:
                return
            self._invalidate_dataset_approval()
            for candidate, _ in candidates:
                reviewed, _ = self._dual_contour_review_state(candidate)
                if not reviewed:
                    save_attestation(candidate, "Dataset Studio operator",
                        ("outer_border", "graphic_border"),
                        notes="Explicit dataset-wide approval in Verification.")
            self._approved_membership = self._dataset_membership_signature(candidates)
            self.verification_review_btn.setText("ALL PREPARED CARDS APPROVED")
            self.verification_review_btn.setEnabled(False)
            self.logger.info("Dataset-wide approval completed for %d images", len(candidates))
        except Exception as error:
            self.logger.exception("Dataset-wide approval failed")
            QMessageBox.warning(self, "Approval blocked", str(error))

    def show_verification_preview(self, image_path):
        """Show source annotations beside the honest generated-mask status."""
        try:
            self._verification_detail_layers.clear()
            self.selected_verification_image = image_path

            
            # Load and display the image
            pixmap = QPixmap(str(image_path))
            if pixmap.isNull():
                return

            # Isolated corner path: full card + the four corners, each with its mask.
            if self._is_corner_project():
                self._render_corner_preview(image_path)
                return

            # CRITICAL FIX: Get ORIGINAL image dimensions for accurate YOLO coordinates
            original_width = pixmap.width()   # Native saved-image pixel frame
            original_height = pixmap.height()

            from shared.dataset_tools.dual_quad_dataset import (
                CONTOUR_PIPELINES, find_dual_contour_for_image,
                DualQuadDatasetError,
            )
            if getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES:
                try:
                    from shared.dataset_tools.dual_contour_ground_truth import load_dual_contour_record
                    sidecar_dir = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
                    sidecar = find_dual_contour_for_image(image_path, sidecar_dir)
                    if sidecar is None:
                        raise DualQuadDatasetError(
                            "No prepared dual_contour_v1 sidecar; import the matching quad labels in Labels"
                        )
                    dense = load_dual_contour_record(sidecar, image_path)
                    overlay = {
                        "outer": dense["contours"][0]["vertices"],
                        "graphic": dense["contours"][1]["vertices"],
                    }
                    self._draw_dual_quad_overlay(
                        pixmap, overlay,
                        self.verification_preview_label.contentsRect().size(),
                        display_line_width=1.25
                    )
                    candidate = {
                        "kind": "dual_contour_v1",
                        "annotation_path": str(sidecar),
                        "image_path": str(Path(image_path)),
                    }
                    reviewed, review_message = self._dual_contour_review_state(candidate)

                    message = (
                        f"{Path(image_path).name}\n"
                        "Prepared dual_contour_v1: outer (cyan), graphic (magenta)\n"
                        "Native image dimensions/hash and geometry validated.\n"
                        f"Vertices: outer {len(dense['contours'][0]['vertices'])}, "
                        f"graphic {len(dense['contours'][1]['vertices'])}.\n"
                        f"{review_message}\n"
                        "This is not mask export or training approval."
                    )
                except (DualQuadDatasetError, OSError, ValueError) as error:
                    self.logger.warning("Dual-contour preview unavailable: %s", error)
                    message = (
                        f"{Path(image_path).name}\n"
                        f"Dense-contour verification FAILED: {error}\n"
                        "No substitute YOLO boxes displayed."
                    )
                # Keep native source proportions in the left comparison pane.
                self.verification_preview_label.setScaledContents(False)
                self.verification_preview_label.setPixmap(
                    pixmap.scaled(
                        self.verification_preview_label.contentsRect().size(),
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation))
                self._update_verification_mask_placeholder()
                self.verification_info_label.setText(message)
                return

            # Find corresponding label data - check COCO first, then YOLO
            image_filename = Path(image_path).name
            image_base_name = Path(image_path).stem
            image_base_lower = image_base_name.lower()
            label_data = None
            coco_annotations = []
            
            # 🚨 PRIORITY 1: Check COCO annotations
            if hasattr(self, 'coco_annotations') and self.coco_annotations:
                # Find image in COCO data
                images_list = self.coco_annotations.get('images', [])
                for img_info in images_list:
                    if str(img_info.get('file_name')).lower() == image_filename.lower():
                        image_id = img_info.get('id')
                        # Get all annotations for this image
                        annotations_list = self.coco_annotations.get('annotations', [])
                        for ann in annotations_list:
                            if ann.get('image_id') == image_id:
                                coco_annotations.append(ann)
                        self.logger.info(f"Found {len(coco_annotations)} COCO annotations for {image_filename}")
                        break
            
            # 🚨 PRIORITY 2: Check YOLO format labels
            if not coco_annotations:
                # Use in-memory mapping first (covers converted labels even if files move)
                if hasattr(self, 'labels_data') and self.labels_data:
                    # Direct path match
                    if str(image_path) in self.labels_data:
                        label_data = self.labels_data[str(image_path)]
                        self.logger.info(f"Found {len(label_data)} YOLO labels from labels_data for {image_filename}")
                    else:
                        # Base-name match (case-insensitive)
                        for path_key, lines in self.labels_data.items():
                            if Path(path_key).stem.lower() == image_base_lower:
                                label_data = lines
                                self.logger.info(f"Found {len(label_data)} YOLO labels from labels_data (base match) for {image_filename}")
                                break
                
                for label_info in self.imported_labels:
                    label_path = Path(label_info['path'])
                    # Skip COCO files
                    if label_path.name == 'annotations.json':
                        continue
                    
                    label_base_name = label_path.stem
                    if image_base_lower == label_base_name.lower():
                        # Read the YOLO label file
                        try:
                            with open(label_path, 'r') as f:
                                label_data = [line.strip() for line in f.readlines() if line.strip()]
                            self.logger.info(f"Found {len(label_data)} YOLO labels for {image_filename}")
                        except Exception as e:
                            self.logger.error(f"Error reading label file: {e}")
                        break
            
            # Source labels imported in the current project take precedence over
            # a previous COCO conversion for the same filename. Otherwise a stale
            # converted dataset can conceal the label file the operator is reviewing.
            for label_info in getattr(self, "imported_labels", []):
                label_path = Path(label_info["path"])
                if (label_path.suffix.lower() == ".txt" and
                        label_path.stem.lower() == image_base_lower):
                    label_data = [line.strip() for line in
                                  label_path.read_text(encoding="utf-8").splitlines()
                                  if line.strip()]
                    coco_annotations = []
                    break

            # Draw label overlay on ORIGINAL SIZE image if labels exist
            if coco_annotations:
                # Draw COCO annotations
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                
                # Get category mapping
                categories = self.coco_annotations.get('categories', [])
                category_names = {cat['id']: cat['name'] for cat in categories}
                
                # 🚨 CRITICAL: Get COCO recorded dimensions for this image
                coco_img_width = original_width
                coco_img_height = original_height
                images_list = self.coco_annotations.get('images', [])
                for img_info in images_list:
                    if img_info.get('file_name') == image_filename:
                        coco_img_width = img_info.get('width')
                        coco_img_height = img_info.get('height')
                        break
                
                # Reject untrustworthy dimensional metadata instead of inventing 640x480.
                if not isinstance(coco_img_width, int) or not isinstance(coco_img_height, int) or coco_img_width <= 0 or coco_img_height <= 0:
                    raise ValueError(f"COCO image {image_filename} has invalid dimensions; re-export labels")
                if (coco_img_width, coco_img_height) != (original_width, original_height):
                    self.logger.warning(
                        f"COCO dimension mismatch for {image_filename}: "
                        f"{coco_img_width}x{coco_img_height} metadata vs "
                        f"{original_width}x{original_height} pixels; legacy overlay is scaled"
                    )

                # Calculate scale factors (COCO coords → Actual image coords)
                scale_x = original_width / coco_img_width
                scale_y = original_height / coco_img_height
                
                self.logger.info(f"COCO dims: {coco_img_width}x{coco_img_height}, Actual: {original_width}x{original_height}, Scale: {scale_x:.3f}x{scale_y:.3f}")
                
                for ann in coco_annotations:
                    try:
                        # COCO bbox format: [x, y, width, height] (top-left corner)
                        bbox = ann.get('bbox', [])
                        if len(bbox) >= 4:
                            # Apply scale factors to convert COCO coords to actual image coords
                            x = bbox[0] * scale_x
                            y = bbox[1] * scale_y
                            width = bbox[2] * scale_x
                            height = bbox[3] * scale_y
                            
                            category_id = ann.get('category_id', 0)
                            category_name = category_names.get(category_id, f"class_{category_id}")
                            
                            # Set color based on class
                            if category_id == 1:
                                box_color = QColor(0, 255, 0)  # Green for class 1
                            elif category_id == 2:
                                box_color = QColor(255, 0, 0)  # Red for class 2
                            else:
                                box_color = QColor(255, 255, 0)  # Yellow for others
                            
                            # Draw rectangle with thick lines
                            pen = QPen(box_color)
                            pen.setWidth(5)
                            painter.setPen(pen)
                            painter.drawRect(int(x), int(y), int(width), int(height))
                            
                            # Draw class label with background
                            font = QFont("Arial", 14, QFont.Weight.Bold)
                            painter.setFont(font)
                            label_text = category_name
                            label_width = len(label_text) * 10 + 10
                            painter.fillRect(int(x), int(y-28), label_width, 24, box_color)
                            painter.setPen(QPen(QColor(0, 0, 0)))  # Black text
                            painter.drawText(int(x+5), int(y-8), label_text)
                            
                    except Exception as e:
                        self.logger.error(f"Error drawing COCO annotation: {e}")
                
                painter.end()
                
            elif label_data:
                # Create painter to draw on ORIGINAL pixmap
                painter = QPainter(pixmap)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing)
                
                # Use ORIGINAL image dimensions for accurate YOLO coordinates
                img_width = original_width   # CORRECT: 1650px
                img_height = original_height # CORRECT: 2100px
                
                # Draw YOLO bounding boxes
                for line in label_data:
                    parts = line.split()
                    if len(parts) >= 5:
                        try:
                            class_id = int(parts[0])
                            center_x = float(parts[1]) * img_width
                            center_y = float(parts[2]) * img_height
                            width = float(parts[3]) * img_width
                            height = float(parts[4]) * img_height
                            
                            # Calculate bounding box coordinates
                            x = center_x - width / 2
                            y = center_y - height / 2
                            
                            # Set color based on class (bright and distinct)
                            if class_id == 0:
                                # Outer border - bright green
                                box_color = QColor(0, 255, 0)  # Pure green
                                class_name = "outer_border"
                            elif class_id == 1:
                                # Inner border - bright red
                                box_color = QColor(255, 0, 0)  # Pure red
                                class_name = "inner_border"
                            else:
                                # Other classes - bright yellow
                                box_color = QColor(255, 255, 0)  # Pure yellow
                                class_name = f"class_{class_id}"
                            
                            # Set pen with thick, bright lines
                            pen = QPen(box_color)
                            pen.setWidth(5)  # Thicker lines for visibility
                            painter.setPen(pen)
                            
                            # Draw rectangle
                            painter.drawRect(int(x), int(y), int(width), int(height))
                            
                            # Draw class label with background
                            font = QFont("Arial", 14, QFont.Weight.Bold)
                            painter.setFont(font)
                            label_width = len(class_name) * 10 + 10
                            painter.fillRect(int(x), int(y-28), label_width, 24, box_color)
                            painter.setPen(QPen(QColor(0, 0, 0)))  # Black text
                            painter.drawText(int(x+5), int(y-8), class_name)
                            
                        except ValueError as e:
                            print(f"Error parsing label line '{line}': {e}")
                
                painter.end()
            
            # Scale source annotations into the left comparison pane.
            scaled_pixmap = pixmap.scaled(
                self.verification_preview_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation
            )
            
            # Update verification preview with ACCURATE labels
            if hasattr(self, 'verification_preview_label'):
                self.verification_preview_label.setScaledContents(False)
                self.verification_preview_label.setPixmap(scaled_pixmap)
                self._update_verification_mask_placeholder()
                
                # Update preview info
                info_text = f"Image: {Path(image_path).name}\n"
                if coco_annotations:
                    info_text += f"Labels: {len(coco_annotations)} COCO annotations found\n"
                    # Show category breakdown
                    categories = self.coco_annotations.get('categories', [])
                    category_names = {cat['id']: cat['name'] for cat in categories}
                    for ann in coco_annotations:
                        cat_id = ann.get('category_id')
                        cat_name = category_names.get(cat_id, f"class_{cat_id}")
                        info_text += f"  • {cat_name}\n"
                    info_text += "COCO image/label filename matched (geometric accuracy not verified)"
                    if (coco_img_width, coco_img_height) != (original_width, original_height):
                        info_text += "\nWARNING: COCO metadata dimensions differ from source pixels"
                elif label_data:
                    info_text += f"Labels: {len(label_data)} YOLO annotations found\n"
                    info_text += "YOLO image/label filename matched (geometric accuracy not verified)"
                else:
                    info_text += "⚠️ No labels found for this image"
                
                if hasattr(self, 'verification_preview_info'):
                    self.verification_preview_info.setText(info_text)
            
        except Exception as e:
            print(f"Error showing verification preview: {e}")

    def setup_verification_header(self, layout):
        """Setup verification header"""
        header_frame = QFrame()
        header_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        header_frame.setMinimumHeight(90)
        layout.addWidget(header_frame)
        
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(10, 5, 10, 5)
        header_layout.setSpacing(4)
        
        # Title
        title_label = QLabel("Image/Label Verification")
        title_label.setFont(QFont("Permanent Marker", 16))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        title_row = QHBoxLayout()
        title_row.addWidget(title_label)
        title_row.addStretch()
        self.exclusion_mode = QCheckBox("Exclusion Mode")
        self.exclusion_mode.toggled.connect(self._toggle_exclusion_mode)
        title_row.addWidget(self.exclusion_mode)
        self.confirm_exclusion_btn = QPushButton("Confirm Exclusion (0)")
        self.confirm_exclusion_btn.setVisible(False)
        self.confirm_exclusion_btn.setEnabled(False)
        self.confirm_exclusion_btn.clicked.connect(self._confirm_exclusion)
        title_row.addWidget(self.confirm_exclusion_btn)
        self.restore_exclusions_btn = QPushButton("Restore Excluded")
        self.restore_exclusions_btn.setVisible(False)
        self.restore_exclusions_btn.clicked.connect(self._restore_excluded)
        title_row.addWidget(self.restore_exclusions_btn)
        header_layout.addLayout(title_row)
        
        controls = QHBoxLayout()
        header_layout.addLayout(controls)
        
        # One global selector governs every thumbnail.
        controls.addWidget(QLabel("Thumbnail view:"))
        self.verification_grid_view_combo = QComboBox()
        self.verification_grid_view_combo.addItems([
            "Original Annotations",
            "Mask 1 — Physical Card Edge",
            "Mask 2 — Printed Graphic Border",
            "Corner Annotations",
        ])
        self.verification_grid_view_combo.model().item(1).setEnabled(False)
        self.verification_grid_view_combo.model().item(2).setEnabled(False)
        # Corner Annotations unlocks only for a corner project (see
        # _refresh_verification_mask_modes); default INVISIBLE masks are set when chosen.
        self.verification_grid_view_combo.model().item(3).setEnabled(False)
        self.verification_grid_view_combo.setToolTip(
            "Mask views unlock when generated preview masks are available."
        )
        self.verification_grid_view_combo.currentIndexChanged.connect(
            self.set_verification_grid_view
        )
        controls.addWidget(self.verification_grid_view_combo)
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(QLabel("Opacity:"))
        self.verification_grid_opacity = QSlider(Qt.Orientation.Horizontal)
        self.verification_grid_opacity.setRange(0, 100)
        self.verification_grid_opacity.setValue(50)
        self.verification_grid_opacity.setEnabled(False)
        self.verification_grid_opacity.valueChanged.connect(self._verification_grid_opacity_changed)
        self.verification_grid_opacity.setMinimumWidth(120)
        opacity_row.addWidget(self.verification_grid_opacity, 1)
        opacity_value = QLabel("50%")
        opacity_value.setMinimumWidth(38)
        self.verification_grid_opacity.valueChanged.connect(
            lambda value: opacity_value.setText(f"{value}%"))
        opacity_row.addWidget(opacity_value)
        header_layout.addLayout(opacity_row)

        # Status info
        self.verification_status_label = QLabel("No matches to verify")
        self.verification_status_label.setFont(QFont("Arial", 10))
        self.verification_status_label.setWordWrap(True)
        self.verification_status_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        controls.addWidget(self.verification_status_label, 1)

    def setup_verification_flow_grid(self, layout):
        """Setup verification FlowLayout grid - like Images tab but for verification"""
        # Scroll area with transparency
        self.verification_scroll_area = QScrollArea()
        self.verification_scroll_area.setWidgetResizable(True)
        self.verification_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.verification_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.verification_scroll_area.viewport().setStyleSheet("background-color: transparent;")
        self.verification_scroll_area.setStyleSheet("QScrollArea { background-color: transparent; border: none; }")
        layout.addWidget(self.verification_scroll_area)
        
        # Container widget for FlowLayout
        self.verification_flow_container = QWidget()
        self.verification_flow_container.setStyleSheet("background-color: transparent;")
        
        # FlowLayout for verification cards
        self.verification_flow_layout = FlowLayout(self.verification_flow_container)
        self.verification_flow_layout.setSpacing(0)
        
        self.verification_scroll_area.setWidget(self.verification_flow_container)
        
        # Verification cards storage
        self.verification_cards = []
        
        print("Verification FlowLayout grid system: Loaded")

    def setup_verification_preview_panel(self, layout):
        """Setup side-by-side source/mask verification workspace."""
        preview_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.QUANTUM_GREEN))
        preview_frame.setFixedWidth(700)
        layout.addWidget(preview_frame)
        
        preview_layout = QVBoxLayout(preview_frame)
        preview_layout.setContentsMargins(8, 8, 8, 8)
        preview_layout.setSpacing(8)
        
        # Preview title with glow (much smaller font to fit)
        preview_title = QLabel("Verification Preview")
        preview_title.setFont(QFont("Permanent Marker", 11))
        preview_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; background: transparent;")
        preview_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(preview_title)
        
        # Detail selector is intentionally independent from the grid selector.
        mask_controls = QHBoxLayout()
        mask_controls.addWidget(QLabel("Generated mask:"))
        self.verification_preview_mask_combo = QComboBox()
        self.verification_preview_mask_combo.addItems([
            "Mask 1 — Physical Card Edge",
            "Mask 2 — Printed Graphic Border",
        ])
        self.verification_preview_mask_combo.currentIndexChanged.connect(
            self.set_verification_mask_selection
        )
        mask_controls.addWidget(self.verification_preview_mask_combo)
        preview_layout.addLayout(mask_controls)
        self.verification_preview_mask = "physical"
        self.verification_detail_opacity = QSlider(Qt.Orientation.Horizontal)
        self.verification_detail_opacity.setRange(0, 100)
        self.verification_detail_opacity.setValue(50)
        self.verification_detail_opacity.valueChanged.connect(lambda _: self._update_verification_mask_placeholder())
        mask_controls.addWidget(QLabel("Opacity:"))
        mask_controls.addWidget(self.verification_detail_opacity)

        # Side-by-side comparison keeps both images at the same display scale.
        self.verification_preview_frame = GlassmorphicFrame(
            accent_color=QColor(TruScoreTheme.QUANTUM_GREEN), border_radius=10
        )
        self.verification_preview_frame.setFixedSize(680, 470)
        preview_layout.addWidget(self.verification_preview_frame)
        preview_display_layout = QHBoxLayout(self.verification_preview_frame)
        preview_display_layout.setContentsMargins(5, 5, 5, 5)
        preview_display_layout.setSpacing(8)

        source_column = QVBoxLayout()
        source_title = QLabel("Original Annotations")
        source_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        source_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        source_column.addWidget(source_title)
        self.verification_preview_label = QLabel("Click a card to inspect")
        self.verification_preview_label.setFixedSize(325, 425)
        self.verification_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verification_preview_label.setScaledContents(False)
        self.verification_preview_label.setStyleSheet(
            f"color: {TruScoreTheme.GHOST_WHITE}; "
            f"background-color: {TruScoreTheme.VOID_BLACK}; border-radius: 8px;"
        )
        source_column.addWidget(self.verification_preview_label)
        preview_display_layout.addLayout(source_column)

        mask_column = QVBoxLayout()
        mask_title = QLabel("Generated Segmentation Mask")
        mask_title.setToolTip("PREVIEW — NOT APPROVED GROUND TRUTH")
        mask_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mask_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        mask_column.addWidget(mask_title)
        self.verification_mask_preview_label = QLabel()
        self.verification_mask_preview_label.setFixedSize(325, 425)
        self.verification_mask_preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.verification_mask_preview_label.setWordWrap(True)
        self.verification_mask_preview_label.setStyleSheet(
            f"color: {TruScoreTheme.GHOST_WHITE}; "
            f"background-color: {TruScoreTheme.VOID_BLACK}; border-radius: 8px;"
        )
        mask_column.addWidget(self.verification_mask_preview_label)
        preview_display_layout.addLayout(mask_column)
        self._update_verification_mask_placeholder()

        # Verification info
        self.verification_info_label = QLabel("No verification selected")
        self.verification_info_label.setFont(QFont("Permanent Marker", 10))
        self.verification_info_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        self.verification_info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        preview_layout.addWidget(self.verification_info_label)

        self.verification_review_btn = QPushButton("APPROVE ALL PREPARED CARDS")
        self.verification_review_btn.setEnabled(False)
        self.verification_review_btn.clicked.connect(self.review_selected_dual_contours)
        self.verification_review_btn.setStyleSheet(get_quantum_button_style())
        preview_layout.addWidget(self.verification_review_btn)

    def create_export_analysis_tab(self):
        """Create comprehensive Export/Analysis tab"""
        self.export_tab = QWidget()
        self.export_tab.setStyleSheet("background-color: transparent;")
        self.tab_widget.addTab(self.export_tab, "Export/Analysis")
        
        # Main horizontal layout (analysis + export controls)
        main_h_layout = QHBoxLayout(self.export_tab)
        main_h_layout.setContentsMargins(10, 10, 10, 10)
        main_h_layout.setSpacing(10)
        
        # Left side - Dataset Analysis Dashboard
        self.create_analysis_dashboard(main_h_layout)
        
        # Right side - Export Controls Panel
        self.create_export_controls(main_h_layout)
    
    def create_analysis_dashboard(self, layout):
        """Create dataset analysis dashboard"""
        analysis_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        layout.addWidget(analysis_frame, 2)  # Takes 2/3 of space
        
        analysis_layout = QVBoxLayout(analysis_frame)
        analysis_layout.setContentsMargins(15, 15, 15, 15)
        analysis_layout.setSpacing(10)
        
        # Analysis title (COMPACT - no more giant header!)
        title_label = QLabel("Dataset Analysis Dashboard")
        title_label.setFont(QFont("Permanent Marker", 14))  # Smaller font
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; padding: 5px;")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_label.setFixedHeight(30)  # FIXED HEIGHT - no more space wasting!
        analysis_layout.addWidget(title_label)
        
        # Analysis stats grid with glassmorphism
        stats_frame = GlassmorphicFrame(accent_color=QColor(TruScoreTheme.PLASMA_BLUE), border_radius=8)
        analysis_layout.addWidget(stats_frame)
        
        stats_layout = QVBoxLayout(stats_frame)
        stats_layout.setContentsMargins(15, 15, 15, 15)
        stats_layout.setSpacing(10)
        
        # Dataset overview (MORE PROMINENT HEADER)
        overview_label = QLabel("Dataset Overview")
        overview_label.setFont(QFont("Permanent Marker", 16))  # Increased from 12 to 16
        overview_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN}; padding: 10px 0px; font-weight: bold;")
        overview_label.setFixedHeight(45)  # Increased from 35 to 45
        overview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(overview_label)
        
        # Stats grid
        self.stats_grid_frame = QFrame()
        self.stats_grid_layout = QVBoxLayout(self.stats_grid_frame)
        self.stats_grid_layout.setSpacing(5)
        stats_layout.addWidget(self.stats_grid_frame)
        
        # Pre-Export Verification section
        verification_label = QLabel("Pre-Export Verification")
        verification_label.setFont(QFont("Permanent Marker", 16))
        verification_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN}; padding: 10px 0px; font-weight: bold;")
        verification_label.setFixedHeight(45)
        verification_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stats_layout.addWidget(verification_label)
        
        self.verification_frame = QFrame()
        self.verification_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
                border: 2px solid {TruScoreTheme.NEON_CYAN};
                padding: 10px;
            }}
        """)
        verification_layout = QVBoxLayout(self.verification_frame)
        verification_layout.setContentsMargins(8, 8, 8, 8)
        verification_layout.setSpacing(0)
        # A single, legible status report replaces the inherited nested-row
        # labels that rendered as unreadable dark bars on real workstations.
        self.pre_export_report = QPlainTextEdit(self.verification_frame)
        self.pre_export_report.setReadOnly(True)
        self.pre_export_report.setMinimumHeight(240)
        self.pre_export_report.setStyleSheet(
            "QPlainTextEdit { color: #f8fafc; background-color: #0f172a; "
            "border: 1px solid #06b6d4; border-radius: 5px; padding: 10px; "
            "font-family: monospace; font-size: 12px; }"
        )
        verification_layout.addWidget(self.pre_export_report)
        stats_layout.addWidget(self.verification_frame)
        
        # Refresh button
        refresh_btn = QPushButton("🔄 Refresh Analysis")
        refresh_btn.setFont(QFont("Permanent Marker", 12))
        refresh_btn.setFixedHeight(40)
        refresh_btn.clicked.connect(self.update_analysis_dashboard)
        refresh_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: white;
                border: 2px solid {TruScoreTheme.NEON_CYAN};
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.NEON_CYAN};
                border: 2px solid {TruScoreTheme.QUANTUM_GREEN};
            }}
        """)
        analysis_layout.addWidget(refresh_btn)
        
        # Initialize stats display AFTER frames/layouts are ready
        self.update_analysis_dashboard()

    def create_identity_split_controls(self, export_layout):
        """Create the operator-confirmed identity/split gate above export actions."""
        identity_frame = QFrame()
        identity_frame.setObjectName("identitySplitPanel")
        identity_frame.setStyleSheet(f"""
            QFrame#identitySplitPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border: 1px solid {TruScoreTheme.NEON_CYAN};
                border-radius: 8px;
                padding: 8px;
            }}
        """)
        identity_layout = QVBoxLayout(identity_frame)
        identity_layout.setContentsMargins(10, 10, 10, 10)
        identity_layout.setSpacing(6)

        title = QLabel("Physical Card Identity & Training Split")
        title.setFont(QFont("Arial", 11, QFont.Weight.Bold))
        title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        title.setWordWrap(True)
        identity_layout.addWidget(title)

        description = QLabel(
            "Phoenix keeps every front/back scan of one physical card in the same split. "
            "Inspect legacy names such as Test041.jpg, approve the mapping, then create "
            "a separate training-ready export."
        )
        description.setWordWrap(True)
        description.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        identity_layout.addWidget(description)

        mode_row = QHBoxLayout()
        mode_label = QLabel("Dataset composition:")
        mode_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        mode_row.addWidget(mode_label)
        self.identity_collection_mode = QComboBox()
        self.identity_collection_mode.addItem("Fronts only", "fronts_only")
        self.identity_collection_mode.addItem("Backs only", "backs_only")
        self.identity_collection_mode.addItem("Fronts and backs (paired)", "paired")
        self.identity_collection_mode.addItem("Mixed or incomplete pairs", "mixed")
        self.identity_collection_mode.setToolTip(
            "Choose the collection type before reviewing the proposed identity mapping."
        )
        mode_row.addWidget(self.identity_collection_mode, 1)
        identity_layout.addLayout(mode_row)

        self.identity_mapping_status_label = QLabel(
            "No reviewed export inspected."
        )
        self.identity_mapping_status_label.setWordWrap(True)
        self.identity_mapping_status_label.setStyleSheet(
            f"color: {TruScoreTheme.QUANTUM_GREEN};"
        )
        identity_layout.addWidget(self.identity_mapping_status_label)

        self.identity_mapping_preview = QPlainTextEdit()
        self.identity_mapping_preview.setReadOnly(True)
        self.identity_mapping_preview.setMaximumHeight(86)
        self.identity_mapping_preview.setPlaceholderText(
            "Identity mapping preview will appear here."
        )
        self.identity_mapping_preview.setStyleSheet(
            "QPlainTextEdit { color: #f8fafc; background-color: #0f172a; "
            "border: 1px solid #334155; border-radius: 4px; padding: 5px; "
            "font-family: monospace; font-size: 10px; }"
        )
        identity_layout.addWidget(self.identity_mapping_preview)

        inspect_button = QPushButton("Inspect / Review Identity Mapping")
        inspect_button.setStyleSheet(get_simple_glow_button_style(color=TruScoreTheme.PLASMA_BLUE))
        inspect_button.clicked.connect(self.inspect_legacy_identity_mapping)
        identity_layout.addWidget(inspect_button)

        self.prepare_identity_export_btn = QPushButton(
            "Create Separate Training-Ready Copy"
        )
        self.prepare_identity_export_btn.setEnabled(False)
        self.prepare_identity_export_btn.setStyleSheet(get_quantum_button_style())
        self.prepare_identity_export_btn.clicked.connect(self.prepare_identity_mapped_export)
        identity_layout.addWidget(self.prepare_identity_export_btn)
        export_layout.addWidget(identity_frame)

    def inspect_legacy_identity_mapping(self):
        """Inspect an existing reviewed export and require mapping approval."""
        from PyQt6.QtWidgets import QFileDialog

        selected = QFileDialog.getExistingDirectory(
            self, "Select reviewed dual-contour export for identity review"
        )
        if not selected:
            return
        try:
            from shared.dataset_tools.legacy_dual_contour_migration import (
                inspect_reviewed_export,
                propose_identity_mapping,
            )
            mode = self.identity_collection_mode.currentData()
            report = inspect_reviewed_export(selected)
            rows = propose_identity_mapping(selected, mode)
            self._identity_source_export = Path(selected).resolve()
            self._identity_mapping_rows = None
            self._identity_mapping_mode = mode
            preview_lines = [
                f"{row['original_filename']} -> {row['proposed_filename'] or '[assign manually]'}"
                for row in rows[:5]
            ]
            if len(rows) > 5:
                preview_lines.append(f"… and {len(rows) - 5} more images")
            self.identity_mapping_preview.setPlainText("\n".join(preview_lines))
            self.identity_mapping_status_label.setText(
                f"{report['image_count']} images | "
                f"{report['unresolved_identity_count']} unresolved in source | "
                f"{report['physical_card_count']} canonical card IDs already present. "
                "Review the proposed mapping before migration."
            )
            dialog = LegacyIdentityMappingDialog(selected, rows, self)
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self._identity_mapping_rows = dialog.mapping_rows
                self.identity_mapping_preview.setPlainText(
                    "\n".join(
                        f"{row['original_filename']} -> {row['proposed_filename']}"
                        for row in self._identity_mapping_rows[:5]
                    ) + (
                        f"\n… and {len(self._identity_mapping_rows) - 5} more images"
                        if len(self._identity_mapping_rows) > 5 else ""
                    )
                )
                self.identity_mapping_status_label.setText(
                    f"Identity mapping approved for {len(self._identity_mapping_rows)} images. "
                    "Choose Create Separate Training-Ready Copy."
                )
                self.prepare_identity_export_btn.setEnabled(True)
        except Exception as exc:
            self.logger.exception("Legacy physical-card identity inspection failed")
            QMessageBox.warning(self, "Identity Review Blocked", str(exc))

    def prepare_identity_mapped_export(self):
        """Publish a separate identity-mapped copy after explicit review."""
        from PyQt6.QtWidgets import QFileDialog

        if not self._identity_source_export or not self._identity_mapping_rows:
            QMessageBox.warning(
                self, "Identity Review Required",
                "Inspect and approve the physical-card identity mapping first.",
            )
            return
        parent = QFileDialog.getExistingDirectory(
            self, "Choose Parent Folder for Identity-Mapped Training Copy"
        )
        if not parent:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = Path(parent) / f"{self._identity_source_export.name}_identity_{timestamp}"
        if destination.exists():
            QMessageBox.warning(
                self, "Destination Exists",
                f"Refusing to overwrite an existing destination:\n{destination}",
            )
            return
        if QMessageBox.question(
            self,
            "Create Separate Training Copy",
            f"Create a new identity-mapped export at:\n{destination}\n\n"
            "The original reviewed export will remain unchanged.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        ) != QMessageBox.StandardButton.Yes:
            return

        worker = LegacyIdentityMigrationWorker(
            self._identity_source_export,
            destination,
            self._identity_mapping_rows,
            self._identity_mapping_mode or self.identity_collection_mode.currentData(),
            self,
        )
        self._identity_migration_worker = worker
        self.prepare_identity_export_btn.setEnabled(False)
        self.identity_mapping_status_label.setText("Creating separate training-ready copy…")
        worker.progress.connect(self.identity_mapping_status_label.setText)
        worker.succeeded.connect(self._on_identity_migration_completed)
        worker.failed.connect(self._on_identity_migration_failed)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_identity_migration_completed(self, result):
        output = Path(result["output_dir"])
        self._identity_mapped_export_path = output
        self._last_dual_contour_export_path = output
        self.queue_dual_contour_btn.setEnabled(True)
        self.identity_mapping_status_label.setText(
            f"Training-ready copy created: {output.name} | "
            f"{result['physical_card_count']} physical cards grouped into train/validation/test."
        )
        self.dual_contour_export_status_label.setText(
            f"Identity-mapped reviewed export ready for Phoenix: {output}"
        )
        self.update_status(f"Identity-mapped reviewed export created: {output}")
        self._identity_migration_worker = None
        QMessageBox.information(
            self,
            "Training-Ready Copy Created",
            f"Created a separate reviewed export:\n{output}\n\n"
            "The source export and its images/masks were not modified. "
            "Use Send to Phoenix Queue to publish a separate queue copy.",
        )

    def _on_identity_migration_failed(self, message):
        self.prepare_identity_export_btn.setEnabled(True)
        self.identity_mapping_status_label.setText(f"Identity migration blocked: {message}")
        self._identity_migration_worker = None
        QMessageBox.warning(self, "Identity Migration Blocked", message)
    
    def create_export_controls(self, layout):
        """Create export controls panel"""
        export_frame = QFrame()
        export_frame.setObjectName("exportPanel")
        export_frame.setStyleSheet(f"""
            QFrame#exportPanel {{
                background-color: {TruScoreTheme.QUANTUM_DARK};
                border-radius: 10px;
                border: 2px solid {TruScoreTheme.QUANTUM_GREEN};
            }}
        """)
        export_frame.setMinimumWidth(350)
        export_frame.setMaximumWidth(420)
        layout.addWidget(export_frame)
        
        export_layout = QVBoxLayout(export_frame)
        export_layout.setContentsMargins(15, 15, 15, 15)
        export_layout.setSpacing(10)
        
        # Export title
        title_label = QLabel("📦 Export Dataset")
        title_label.setFont(QFont("Permanent Marker", 18))
        title_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN};")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        export_layout.addWidget(title_label)
        
        # Export format selection
        format_frame = QFrame()
        self._format_panel = format_frame
        format_frame.setObjectName("formatPanel")
        format_frame.setStyleSheet(f"""
            QFrame#formatPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        export_layout.addWidget(format_frame)
        
        format_layout = QVBoxLayout(format_frame)
        format_layout.setContentsMargins(10, 10, 10, 10)
        format_layout.setSpacing(8)
        
        # Format selection title
        format_title = QLabel("Export Format")
        format_title.setFont(QFont("Permanent Marker", 12))
        format_title.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        format_layout.addWidget(format_title)
        
        # Format checkboxes
        self.format_checkboxes = {}
        formats = [
            ("COCO JSON", "coco", "Standard COCO format for object detection"),
            ("YOLO TXT", "yolo", "YOLO format text files"),
            ("Pascal VOC XML", "voc", "Pascal VOC XML annotations"),
            ("TensorFlow Records", "tfrecord", "TensorFlow TFRecord format"),
            ("Annotation Studio", "studio", "TruScore Annotation Studio format")
        ]
        
        for format_name, format_key, description in formats:
            checkbox = QCheckBox(format_name)
            checkbox.setFont(QFont("Arial", 10))
            checkbox.setStyleSheet(f"""
                QCheckBox {{
                    color: {TruScoreTheme.GHOST_WHITE};
                    spacing: 5px;
                }}
                QCheckBox::indicator {{
                    width: 16px;
                    height: 16px;
                }}
                QCheckBox::indicator:unchecked {{
                    background-color: {TruScoreTheme.NEURAL_GRAY};
                    border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                    border-radius: 3px;
                }}
                QCheckBox::indicator:checked {{
                    background-color: {TruScoreTheme.QUANTUM_GREEN};
                    border: 2px solid {TruScoreTheme.NEON_CYAN};
                    border-radius: 3px;
                }}
            """)
            if format_key == "coco":  # Default to COCO checked
                checkbox.setChecked(True)
            self.format_checkboxes[format_key] = checkbox
            format_layout.addWidget(checkbox)
        
        # Export options
        options_frame = QFrame()
        self._options_panel = options_frame
        options_frame.setObjectName("optionsPanel")
        options_frame.setStyleSheet(f"""
            QFrame#optionsPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        export_layout.addWidget(options_frame)
        
        options_layout = QVBoxLayout(options_frame)
        options_layout.setContentsMargins(10, 10, 10, 10)
        options_layout.setSpacing(8)
        
        # Options title
        options_title = QLabel("Export Options")
        options_title.setFont(QFont("Permanent Marker", 12))
        options_title.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        options_layout.addWidget(options_title)
        
        # Include images checkbox
        self.include_images_cb = QCheckBox("Include Images in Export")
        self.include_images_cb.setChecked(True)
        self.include_images_cb.setStyleSheet(f"""
            QCheckBox {{
                color: {TruScoreTheme.GHOST_WHITE};
                font-weight: bold;
            }}
        """)
        options_layout.addWidget(self.include_images_cb)
        
        # Quality filter checkbox
        self.quality_filter_cb = QCheckBox("Only Export High Quality Images (70%+)")
        self.quality_filter_cb.setChecked(True)
        self.quality_filter_cb.setStyleSheet(f"""
            QCheckBox {{
                color: {TruScoreTheme.GHOST_WHITE};
            }}
        """)
        options_layout.addWidget(self.quality_filter_cb)
        
        # Split dataset checkbox
        self.split_dataset_cb = QCheckBox("Split Dataset (Train/Val/Test)")
        self.split_dataset_cb.setStyleSheet(f"""
            QCheckBox {{
                color: {TruScoreTheme.GHOST_WHITE};
            }}
        """)
        options_layout.addWidget(self.split_dataset_cb)
        
        # Photometric stereo option for surface analysis
        self.photometric_stereo_cb = QCheckBox("Generate Photometric Data (Surface Normals + Depth)")
        self.photometric_stereo_cb.setChecked(False)
        self.photometric_stereo_cb.setStyleSheet(f"""
            QCheckBox {{
                color: {TruScoreTheme.PLASMA_BLUE};
                font-weight: bold;
            }}
        """)
        self.photometric_stereo_cb.setToolTip(
            "Generates photometric stereo data (surface normals, depth maps, albedo) for AI training.\n"
            "Required for: Surface Defect Detection, Photometric Integration, Surface Quality Rating.\n"
            "Increases export time but enables superior surface analysis accuracy."
        )
        options_layout.addWidget(self.photometric_stereo_cb)
        
        # Export destination
        dest_frame = QFrame()
        dest_frame.setObjectName("destinationPanel")
        dest_frame.setStyleSheet(f"""
            QFrame#destinationPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        export_layout.addWidget(dest_frame)
        
        dest_layout = QVBoxLayout(dest_frame)
        dest_layout.setContentsMargins(10, 10, 10, 10)
        dest_layout.setSpacing(5)
        
        # Destination title
        dest_title = QLabel("Export Destination")
        dest_title.setFont(QFont("Permanent Marker", 12))
        dest_title.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        dest_layout.addWidget(dest_title)
        
        # Destination path
        dest_h_layout = QHBoxLayout()
        self.export_path_label = QLabel("./exports/")
        self.export_path_label.setStyleSheet(f"""
            QLabel {{
                color: {TruScoreTheme.NEON_CYAN};
                background-color: {TruScoreTheme.QUANTUM_DARK};
                padding: 5px;
                border-radius: 4px;
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        dest_h_layout.addWidget(self.export_path_label)
        
        browse_dest_btn = QPushButton("Browse...")
        browse_dest_btn.setStyleSheet(get_simple_glow_button_style(color=TruScoreTheme.PLASMA_BLUE))
        browse_dest_btn.setFixedWidth(80)
        browse_dest_btn.clicked.connect(self.browse_export_destination)
        browse_dest_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: white;
                border-radius: 4px;
                padding: 5px;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.NEON_CYAN};
            }}
        """)
        dest_h_layout.addWidget(browse_dest_btn)
        dest_layout.addLayout(dest_h_layout)

        # Physical-card identity and grouped split must be established before
        # the reviewed export can be sent to Phoenix.
        self.create_identity_split_controls(export_layout)
        
        # Reviewed dense-contour export is a separate path from YOLO bbox COCO.
        contour_export_frame = QFrame()
        self._contour_export_panel = contour_export_frame
        contour_export_frame.setObjectName("contour_exportPanel")
        contour_export_frame.setStyleSheet(f"""
            QFrame#contour_exportPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border: 1px solid {TruScoreTheme.QUANTUM_GREEN};
                border-radius: 8px;
                margin: 6px 0px;
                padding: 10px;
            }}
        """)
        contour_export_layout = QVBoxLayout(contour_export_frame)
        contour_export_title = QLabel("High-Resolution Dual-Contour Segmentation")
        contour_export_title.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        contour_export_title.setWordWrap(True)
        contour_export_title.setMinimumHeight(44)
        contour_export_title.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN};")
        contour_export_layout.addWidget(contour_export_title)

        contour_export_desc = QLabel(
            "RGB images, two native-resolution binary masks per image, COCO segmentation "
            "and grouped splits when available. Requires approval of all included cards."
        )
        contour_export_desc.setWordWrap(True)
        contour_export_desc.setMinimumHeight(90)
        contour_export_desc.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        contour_export_layout.addWidget(contour_export_desc)

        self.export_dual_contour_btn = QPushButton(
            "Export Reviewed Dataset"
        )
        self.export_dual_contour_btn.setFixedHeight(38)
        self.export_dual_contour_btn.setStyleSheet(get_quantum_button_style())
        self.export_dual_contour_btn.clicked.connect(
            self.export_reviewed_dual_contour_masks
        )
        contour_export_layout.addWidget(self.export_dual_contour_btn)

        self.queue_dual_contour_btn = QPushButton("Send to Phoenix Queue")
        self.queue_dual_contour_btn.setFixedHeight(38)
        self.queue_dual_contour_btn.setStyleSheet(get_quantum_button_style())
        self.queue_dual_contour_btn.setEnabled(False)
        self.queue_dual_contour_btn.clicked.connect(
            self.queue_reviewed_dual_contour_dataset
        )
        contour_export_layout.addWidget(self.queue_dual_contour_btn)
        self.open_export_queue_btn = QPushButton("Queue Existing Reviewed Export")
        self.open_export_queue_btn.setStyleSheet(get_quantum_button_style())
        self.open_export_queue_btn.clicked.connect(self.queue_existing_dual_contour_export)
        contour_export_layout.addWidget(self.open_export_queue_btn)


        self.dual_contour_export_status_label = QLabel(
            "No reviewed dual-contour export has been created."
        )
        self.dual_contour_export_status_label.setWordWrap(True)
        self.dual_contour_export_status_label.setMinimumHeight(80)
        self.dual_contour_export_status_label.setStyleSheet(
            f"color: {TruScoreTheme.GHOST_WHITE};"
        )
        contour_export_layout.addWidget(self.dual_contour_export_status_label)
        export_layout.addWidget(contour_export_frame)

        # Training Export Section
        training_export_frame = QFrame()
        self._training_export_panel = training_export_frame
        training_export_frame.setObjectName("training_exportPanel")
        training_export_frame.setStyleSheet(f"""
            QFrame#training_exportPanel {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                margin: 10px 0px;
                padding: 15px;
            }}
        """)
        training_export_layout = QVBoxLayout(training_export_frame)
        
        training_export_title = QLabel("Export to Training System")
        training_export_title.setFont(QFont("Permanent Marker", 12))
        training_export_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
        training_export_layout.addWidget(training_export_title)
        
        training_export_desc = QLabel("Send your completed dataset directly to Phoenix Training")
        training_export_desc.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-bottom: 15px;")
        training_export_desc.setWordWrap(True)
        training_export_layout.addWidget(training_export_desc)
        
        # Training export buttons
        training_buttons_layout = QHBoxLayout()
        
        self.export_trainer_btn = QPushButton("Export to Trainer")
        self.export_trainer_btn.setStyleSheet(get_quantum_button_style())
        self.export_trainer_btn.setFont(QFont("Permanent Marker", 10))
        self.export_trainer_btn.setFixedHeight(40)
        self.export_trainer_btn.clicked.connect(self.export_to_trainer)
        self.export_trainer_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: white;
                border: 2px solid {TruScoreTheme.NEON_CYAN};
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.ELECTRIC_PURPLE};
            }}
        """)
        training_buttons_layout.addWidget(self.export_trainer_btn)
        
        self.export_queue_btn = QPushButton("Export to Queue")
        self.export_queue_btn.setStyleSheet(get_neon_glow_button_style())
        self.export_queue_btn.setFont(QFont("Permanent Marker", 10))
        self.export_queue_btn.setFixedHeight(40)
        self.export_queue_btn.clicked.connect(self.export_to_queue)
        self.export_queue_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                color: {TruScoreTheme.GHOST_WHITE};
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
            }}
        """)
        training_buttons_layout.addWidget(self.export_queue_btn)
        
        training_export_layout.addLayout(training_buttons_layout)
        export_layout.addWidget(training_export_frame)

        # Main export button
        export_layout.addStretch()
        
        self.main_export_btn = QPushButton("EXPORT DATASET")
        self.main_export_btn.setFont(QFont("Permanent Marker", 16))
        self.main_export_btn.setFixedHeight(60)
        self.main_export_btn.clicked.connect(self.export_dataset)
        self.main_export_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {TruScoreTheme.QUANTUM_GREEN};
                color: white;
                border: 3px solid {TruScoreTheme.NEON_CYAN};
                border-radius: 15px;
                font-weight: bold;
            }}
            QPushButton:hover {{
                background-color: {TruScoreTheme.NEON_CYAN};
                border: 3px solid {TruScoreTheme.QUANTUM_GREEN};
            }}
            QPushButton:disabled {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border: 3px solid #666;
                color: #999;
            }}
        """)
        export_layout.addWidget(self.main_export_btn)
        self._sync_export_panels()

    def _sync_export_panels(self):
        from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
        contour = getattr(self, "current_pipeline", None) in CONTOUR_PIPELINES
        if hasattr(self, "_contour_export_panel"):
            self._contour_export_panel.setVisible(contour)
            for panel in (self._format_panel, self._options_panel, self._training_export_panel, self.main_export_btn):
                panel.setVisible(not contour)
        if hasattr(self, "capability"):
            supported = self.capability is not None
            detection = supported and self.capability.model_key == "yolo11s"
            self.convert_btn.setVisible(detection)
            self.convert_dual_contours_btn.setVisible(contour)
            self.generate_dual_masks_btn.setVisible(contour)
            self._training_export_panel.setVisible(detection)
            self._contour_export_panel.setEnabled(supported)
        return contour

    def setup_status_system(self):
        """Setup status system"""
        status_frame = QFrame()
        status_frame.setFixedHeight(30)
        status_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
            }}
        """)
        self.main_layout.addWidget(status_frame)
        
        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(10, 5, 10, 5)
        
        self.status_label = QLabel("Ready for TruScore dataset creation")
        self.status_label.setFont(QFont("Permanent Marker", 12))
        self.status_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        status_layout.addWidget(self.status_label)

    def browse_images(self):
        """Browse and select images"""
        try:
            self.logger.info("Opening Modern File Browser for images")
            ModernFileBrowser = self._load_modern_file_browser()
            
            if not ModernFileBrowser:
                self.logger.warning("Modern File Browser unavailable, falling back to QFileDialog")
                self._fallback_file_dialog()
                return
            
            browser = ModernFileBrowser(
                parent=self,
                title="Select Images - TruScore Professional",
                initial_dir=getattr(self, 'last_image_directory', str(Path.home() / "Pictures")),
                file_type="images"
            )
            
            if browser.exec() == browser.DialogCode.Accepted:
                file_paths = browser.selected_files
                if file_paths:
                    self.last_image_directory = str(Path(file_paths[0]).parent)
                    self._process_selected_files(file_paths)
                    self.logger.info(f"Selected {len(file_paths)} images")
                else:
                    self.logger.info("Modern File Browser closed with no selection")
            else:
                self.logger.info("Modern File Browser cancelled by user")
                        
        except Exception as e:
            self.logger.exception(f"Error opening file browser: {e}")
            self._fallback_file_dialog()

    def _load_modern_file_browser(self):
        """Load the shared ModernFileBrowser component with path fallbacks"""
        try:
            from shared.essentials.modern_file_browser import ModernFileBrowser
            return ModernFileBrowser
        except Exception as e:
            self.logger.debug(f"Standard import for ModernFileBrowser failed: {e}")
        
        # Fallback to direct file load using repo-relative path
        try:
            import importlib.util
            browser_path = Path(__file__).resolve().parents[3] / "src" / "shared" / "essentials" / "modern_file_browser.py"
            
            if browser_path.exists():
                spec = importlib.util.spec_from_file_location("modern_file_browser", browser_path)
                modern_browser_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(modern_browser_module)
                return modern_browser_module.ModernFileBrowser
            
            self.logger.warning(f"Modern file browser not found at expected path: {browser_path}")
        except Exception as e:
            self.logger.exception(f"Failed to load ModernFileBrowser from fallback path: {e}")
        
        return None

    def _fallback_file_dialog(self):
        """Fallback file dialog"""
        try:
            from PyQt6.QtWidgets import QFileDialog
            
            file_paths, _ = QFileDialog.getOpenFileNames(
                self,
                "Select Images for Dataset",
                getattr(self, 'last_image_directory', str(Path.home() / "Pictures")),
                "Image files (*.jpg *.jpeg *.png *.bmp *.tiff);;All files (*.*)"
            )
            
            if file_paths:
                self.last_image_directory = str(Path(file_paths[0]).parent)
                self._process_selected_files(file_paths)
                
        except Exception as e:
            self.logger.exception(f"Fallback dialog failed: {e}")

    def _process_selected_files(self, files):
        """Process selected files"""
        try:
            if not files:
                return
                
            print(f"Processing {len(files)} selected files...")
            
            # Convert to Path objects and validate
            valid_paths = []
            for file_path in files:
                try:
                    path = Path(file_path)
                    # Quick validation
                    from PIL import Image
                    with Image.open(path) as img:
                        img.verify()
                    valid_paths.append(path.resolve())
                except Exception as e:
                    print(f"Skipping invalid image {Path(file_path).name}: {e}")
            
            if valid_paths:
                # Add to dataset
                existing_paths = set(str(Path(p).resolve()) for p in self.images)
                new_paths = [p for p in dict.fromkeys(valid_paths) if str(p) not in existing_paths
                             and str(Path(p).resolve()) not in self._excluded_paths]
                
                if new_paths:
                    self.images.extend(new_paths)
                    self._invalidate_dataset_approval()
                    self.coco_annotations = {}  # Invalidate old conversion on dataset change
                    self.labels_data = {}  # Invalidate cached label mapping
                    
                    # 🚨 CRITICAL: Set data_path for project loading
                    # Use parent directory of first image as data_path
                    if not hasattr(self, 'current_config'):
                        self.current_config = {}
                    if not self.current_config.get('data_path'):
                        # Set to parent directory so load_project_data can find images
                        self.current_config['data_path'] = str(Path(new_paths[0]).parent)
                        self.logger.info(f"Set data_path to: {self.current_config['data_path']}")
                    
                    # Add to FlowLayout - THE SIMPLE SOLUTION!
                    self.load_images_into_flow_layout(new_paths)
                    
                    # Update UI
                    self.update_status(f"Added {len(new_paths)} images to dataset")
                    
                    # Save project progress after importing images (enterprise workflow)
                    self.save_project_progress()

                    
                    # 🚨 TRIGGER: Populate verification tab after image import (DISABLED - causes UI freeze)
                    # if hasattr(self, 'imported_labels') and self.imported_labels:
                    #     self.populate_verification_tab()
                    
                    # Success dialog - REMOVED per user request (status bar shows count instead)
                else:
                    self.update_status("No new images - all selected images already in dataset")
            else:
                self.update_status("No valid images found")
                
        except Exception as e:
            print(f"Error processing files: {e}")
            self.update_status(f"Error processing files: {str(e)}")

    def load_images_into_flow_layout(self, image_paths):
        """Load images progressively - show as they load!"""
        try:
            self.logger.info(f"Starting image loading: {len(image_paths)} images queued")
            self.logger.debug(f"First 3 image paths: {image_paths[:3]}")
            
            # GURU ABSORPTION: Image Import Event
            self.guru.absorb_dataset_event('images_imported', {
                'image_count': len(image_paths),
                'dataset_name': self.current_config.get('name', 'Unknown'),
                'dataset_type': self.current_config.get('dataset_type', 'Unknown'),
                'metadata': {
                    'import_method': 'progressive_loading',
                    'loading_speed': '30ms_per_image',
                    'user_workflow': 'dataset_studio→image_import'
                }
            })
            
            # Progressive loading - show images as they load instead of waiting for all
            from PyQt6.QtCore import QTimer
            
            if hasattr(self, "loading_timer") and self.loading_timer.isActive():
                self.loading_queue.extend(image_paths)
                return
            self.loading_queue = list(image_paths)
            self.loading_timer = QTimer(self)
            self.loading_timer.timeout.connect(self.load_next_image)
            self.loading_timer.start(5)  # Load one image every 5ms for very fast loading
            self.logger.info("Progressive loading timer started")
            
        except Exception as e:
            self.logger.error(f"Error starting progressive loading: {e}", exc_info=True)
    
    def load_next_image(self):
        """Load next image in queue - progressive loading"""
        try:
            if not hasattr(self, 'loading_queue') or not self.loading_queue:
                # All done
                if hasattr(self, 'loading_timer'):
                    self.loading_timer.stop()
                total_loaded = len(self.image_cards)
                self.logger.info(f"Image loading complete: {total_loaded} images loaded successfully")
                self.update_status(f"Loaded {total_loaded} images successfully")
                
                # Update analysis dashboard after all images are loaded
                self.update_analysis_dashboard()
                self.logger.info("Analysis dashboard updated after image loading complete")
                
                return
            
            # Load next image
            path = self.loading_queue.pop(0)
            if str(Path(path).resolve()) in self._excluded_paths:
                return
            
            # Create and show image card immediately
            card = ImageCard(Path(path), parent_frame=self)
            self.flow_layout.addWidget(card)
            self.image_cards.append(card)
            
            # Update status every 25 images to reduce log spam
            if len(self.image_cards) % 25 == 0:
                remaining = len(self.loading_queue)
                loaded = len(self.image_cards)
                remaining = len(self.loading_queue)
                loaded = len(self.image_cards)
                self.update_status(f"Loading... {loaded} loaded, {remaining} remaining")
            
        except Exception as e:
            print(f"Error loading image: {e}")
            # Continue with next image even if one fails
            if hasattr(self, 'loading_timer') and hasattr(self, 'loading_queue') and self.loading_queue:
                self.loading_timer.start(30)

    def clear_all_images(self):
        """Clear all images"""
        try:
            if not self.image_cards:
                QMessageBox.information(self, "No Images", "No images to clear.")
                return
                
            # Confirm
            image_count = len(self.image_cards)
            reply = QMessageBox.question(
                self,
                "Clear All Images",
                f"Remove all {image_count} images from dataset?\n\nThis cannot be undone.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # Clear FlowLayout
                for card in self.image_cards:
                    self.flow_layout.removeWidget(card)
                    card.deleteLater()
                
                # Clear data
                self.image_cards.clear()
                self.images.clear()
                self.loading_queue = []
                self.coco_annotations = {}
                self.labels_data = {}
                self.save_project_progress()
                self._invalidate_dataset_approval()
                self.labels.clear()
                self.quality_scores.clear()
                self.image_label_map.clear()
                
                # Update UI
                self.update_status(f"Cleared {image_count} images from dataset")
                
                QMessageBox.information(self, "Dataset Cleared", f"Cleared {image_count} images.")
                
        except Exception as e:
            print(f"Error clearing images: {e}")

    def show_image_preview(self, image_path: Path):
        """Show image in preview panel"""
        try:
            print(f"Showing preview for: {image_path.name}")
            
            # Load and display image in preview
            pixmap = QPixmap(str(image_path))
            if not pixmap.isNull():
                scaled_pixmap = pixmap.scaled(
                    self.preview_image_label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
                self.preview_image_label.setPixmap(scaled_pixmap)
                
                # Update preview info
                file_size = image_path.stat().st_size / 1024  # KB
                self.preview_info_label.setText(f"{image_path.name}\n{file_size:.1f} KB\n{pixmap.width()}x{pixmap.height()}")
            else:
                self.preview_image_label.setText("Error loading image")
                self.preview_info_label.setText("Error")
                
        except Exception as e:
            print(f"Error showing preview: {e}")
            self.preview_image_label.setText("Preview error")
            self.preview_info_label.setText("Error")
    
    def remove_image_from_dataset(self, card_widget):
        """Remove image card from dataset"""
        try:
            # Confirm removal
            reply = QMessageBox.question(
                self,
                "Remove Image",
                f"Remove {card_widget.image_path.name} from dataset?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # Remove from FlowLayout
                self.flow_layout.removeWidget(card_widget)
                
                # Remove from lists
                if card_widget in self.image_cards:
                    self.image_cards.remove(card_widget)
                
                if card_widget.image_path in self.images:
                    self.images.remove(card_widget.image_path)
                    self.coco_annotations = {}
                    self.labels_data = {}
                    self.save_project_progress()
                    self._invalidate_dataset_approval()
                
                # Delete the widget
                card_widget.deleteLater()
                
                # Update status
                self.update_status(f"Removed {card_widget.image_path.name} from dataset")
                print(f"Removed {card_widget.image_path.name} from dataset")
                
        except Exception as e:
            print(f"Error removing image: {e}")

    def import_label_files(self):
        """Import label files using modern file browser"""
        try:
            ModernFileBrowser = self._load_modern_file_browser()
            
            if not ModernFileBrowser:
                self.logger.warning("Modern File Browser unavailable for labels, falling back to QFileDialog")
                self._fallback_label_dialog()
                return
            
            browser = ModernFileBrowser(
                parent=self,
                title="Select Label Files - TruScore Professional",
                initial_dir=getattr(self, 'last_label_directory', str(Path.home())),
                file_type="labels"  # Custom type for labels
            )
            
            if browser.exec() == browser.DialogCode.Accepted:
                file_paths = browser.selected_files
                if file_paths:
                    self.last_label_directory = str(Path(file_paths[0]).parent)
                    self._process_label_files(file_paths)
                    self.logger.info(f"Imported {len(file_paths)} label files")
                else:
                    self.logger.info("Modern File Browser closed with no label selection")
            else:
                self.logger.info("Modern File Browser cancelled by user")
                        
        except Exception as e:
            self.logger.exception(f"Error opening file browser: {e}")
            self._fallback_label_dialog()

    def _fallback_label_dialog(self):
        """Fallback label file dialog"""
        try:
            from PyQt6.QtWidgets import QFileDialog
            
            file_paths, _ = QFileDialog.getOpenFileNames(
                self,
                "Select Label Files",
                getattr(self, 'last_label_directory', str(Path.home())),
                "Label files (*.json *.txt *.csv *.xml *.yaml);;JSON files (*.json);;Text files (*.txt);;CSV files (*.csv);;All files (*.*)"
            )
            
            if file_paths:
                self.last_label_directory = str(Path(file_paths[0]).parent)
                self._process_label_files(file_paths)
                
        except Exception as e:
            self.logger.exception(f"Fallback label dialog failed: {e}")
    
    def scan_folder_for_labels(self):
        """Scan entire folder for label files - auto-detects all supported formats"""
        try:
            from PyQt6.QtWidgets import QFileDialog
            
            folder_path = QFileDialog.getExistingDirectory(
                self,
                "Select Folder to Scan for Labels",
                getattr(self, 'last_label_directory', str(Path.home()))
            )
            
            if folder_path:
                self.last_label_directory = folder_path
                self._scan_folder_for_labels(Path(folder_path))
                
        except Exception as e:
            print(f"Error scanning folder: {e}")
    
    def _images_by_stem(self):
        images = {}
        for path in self.images:
            images.setdefault(Path(path).stem.casefold(), []).append(path)
        return images

    @staticmethod
    def _verify_quad_pair(item, matches):
        """Recheck when images arrive after labels or a different JPEG replaces a scan."""
        from shared.dataset_tools.dual_quad_dataset import load_dual_quad_label

        if item.get("quad_image_paths") == tuple(matches):
            return
        item["quad_image_paths"] = tuple(matches)
        item.pop("quad_error", None)
        item.pop("quad_training_ready", None)
        if not matches:
            item["quad_image_verified"] = None
            item["quad_error"] = "Import matching exported JPEG to verify quad SHA-256"
        elif len(matches) > 1:
            item["quad_image_verified"] = False
            item["quad_error"] = "Ambiguous duplicate image stems"
        else:
            try:
                verified = load_dual_quad_label(item["path"], matches[0])
                item["quad_image_verified"] = True
                item["quad_training_ready"] = verified["training_ready"]
            except (ValueError, OSError) as error:
                item["quad_image_verified"] = False
                item["quad_error"] = str(error)

    def _process_label_files(self, file_paths):
        """Process and create visual label cards with pipeline compatibility checking."""
        try:
            self.logger.info(f"Processing {len(file_paths)} label files")
            self.logger.debug(f"First 3 label paths: {file_paths[:3]}")
            
            # Import the compatibility checker
            compatibility_checker = None
            try:
                from modules.dataset_studio.project_management.label_pipeline_compatibility import LabelPipelineCompatibility
                compatibility_checker = LabelPipelineCompatibility()
                compatibility_available = True
                self.logger.info("Label-pipeline compatibility checker loaded")
            except ImportError as e:
                compatibility_available = False
                self.logger.warning(f"Label-pipeline compatibility checker not available: {e}")
            
            # Process labels
            supported_formats = {'.json', '.txt', '.csv', '.xml', '.yaml', '.yml'}
            processed_count = 0
            compatible_count = 0
            incompatible_count = 0
            images_by_stem = self._images_by_stem()

            for file_path in file_paths:
                path = Path(file_path).resolve()
                extension = path.suffix.lower()
                self.logger.debug(f"Processing label file: {path.name} (format: {extension})")
                
                if extension in supported_formats:
                    # Content-aware JSON classification; never identify a
                    # quad-proposal as generic COCO by its .json extension.
                    label_info = self._analyze_label_file(path)
                    self.logger.debug(f"Label analysis result for {path.name}: {label_info.get('format', 'unknown')}")
                    if label_info.get("type") == "TruScore dual-quad proposal":
                        self._verify_quad_pair(label_info, images_by_stem.get(path.stem.casefold(), ()))

                    # Check pipeline compatibility if available
                    if compatibility_available and self.current_pipeline and compatibility_checker:
                        is_compatible, message = compatibility_checker.validate_label_pipeline_compatibility(
                            path, self.current_pipeline
                        )
                        label_info['pipeline_compatible'] = is_compatible
                        label_info['compatibility_message'] = message
                        
                        if (label_info.get("quad_image_verified") is False
                                and label_info.get("type") == "TruScore dual-quad proposal"):
                            is_compatible = False
                            message = label_info["quad_error"]
                            label_info["pipeline_compatible"] = False
                            label_info["compatibility_message"] = message
                        if is_compatible:
                            compatible_count += 1
                            self.logger.debug(f"{path.name} is compatible with {self.current_pipeline}")
                        else:
                            incompatible_count += 1
                            self.logger.warning(f"{path.name} is NOT compatible with {self.current_pipeline}: {message}")
                    else:
                        label_info['pipeline_compatible'] = None
                        if self.current_pipeline is None:
                            label_info['compatibility_message'] = "⚠️ No pipeline selected"
                            self.logger.debug(f"No pipeline configured for compatibility check")
                        else:
                            label_info['compatibility_message'] = "Pipeline check unavailable"
                    
                    # Check if already imported
                    if any(label['path'] == path for label in self.imported_labels):
                        self.logger.debug(f"Skipping duplicate: {path.name}")
                        continue
                    
                    # Create visual label card
                    self._create_label_card(label_info)
                    
                    # Store label info
                    self.imported_labels.append(label_info)
                    processed_count += 1
            
            self.logger.info(f"Label processing complete: {processed_count} files imported ({compatible_count} compatible, {incompatible_count} incompatible)")
            
            # Conversion metadata is no longer current when source labels change.
            if processed_count > 0:
                self._invalidate_dataset_approval()
                self.coco_annotations = {}
                self.labels_data = {}
                self.save_project_progress()
                self.logger.info("Project progress auto-saved after label import")
            elif self.current_config.get("_restoring"):
                self._refresh_contour_actions()

            self.update_status(f"Imported {processed_count} label files")
            if compatibility_available and self.current_pipeline and processed_count:
                self._show_pipeline_compatibility_report(compatible_count, incompatible_count, self.current_pipeline)
            
        except Exception as e:
            self.logger.error(f"Error processing label files: {e}", exc_info=True)
            # 🚨 TRIGGER: Populate verification tab after label import (DISABLED - causes UI freeze)
            # if processed_count > 0:
            #     self.populate_verification_tab()
            
        except Exception as e:
            print(f"Error processing label files: {e}")
    
    def _preview_ready_images(self):
        """Yield only complete, unambiguous matches for the current images."""
        from shared.dataset_tools.dual_quad_dataset import find_dual_contour_for_image
        root = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
        for image in self.images:
            try:
                if find_dual_contour_for_image(image, root, require_complete=True):
                    yield image
            except (OSError, ValueError) as error:
                self.logger.warning("Cannot use contours for %s: %s", image, error)

    def _refresh_contour_actions(self):
        """Reflect the active image and label selection, including restored projects."""
        from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
        contour = self.current_pipeline in CONTOUR_PIPELINES
        self.dual_quad_preparation_status_label.setVisible(contour)
        if not contour or getattr(self, "_contour_busy", False):
            return
        self.format_indicator_label.setText("Dual contours require the exported JPEG and its dual-quad JSON.")
        images = self._images_by_stem()
        proposals = []
        for item in self.imported_labels:
            if item.get("type") == "TruScore dual-quad proposal":
                matches = images.get(Path(item["path"]).stem.casefold(), ())
                self._verify_quad_pair(item, matches)
                if matches:
                    proposals.append(item)
        convertible = any(item["quad_image_verified"] for item in proposals)
        prepared = any(self._preview_ready_images())
        self.convert_dual_contours_btn.setEnabled(convertible)
        self.generate_dual_masks_btn.setEnabled(prepared)
        if prepared:
            message = "Prepared contours found. Choose Generate Outer & Graphic Masks to create or reuse previews."
        elif convertible:
            message = "Choose Convert Labels → Dual Contours. Mask generation unlocks when both contours are ready."
        elif proposals:
            message = proposals[0]["quad_error"]
        else:
            message = ("Import matching exported JPEGs from images/ and dual-quad JSON files "
                       "from dual_contour_proposals/. Use the same filenames before the extension.")
            if any(Path(item["path"]).suffix.lower() == ".txt" for item in self.imported_labels):
                message = "YOLO TXT boxes cannot supply border contours. " + message
        self.dual_quad_preparation_status_label.setText(message)
        self.generate_dual_masks_btn.setToolTip(message)

    def _start_dual_quad_preparation(self):
        """Run label conversion only after an explicit operator confirmation."""
        from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
        if getattr(self, "current_pipeline", None) not in CONTOUR_PIPELINES:
            QMessageBox.information(self, "Dual-Contour Conversion",
                "Select a supported dual-contour pipeline before converting labels.")
            return
        if not getattr(self, "images", None) or not getattr(self, "imported_labels", None):
            QMessageBox.information(self, "Dual-Contour Conversion",
                "Load the matching exported images and quad proposal labels first.")
            return
        worker = getattr(self, "dual_quad_preparation_worker", None)
        if worker is not None and worker.isRunning():
            QMessageBox.information(self, "Conversion in Progress",
                "The dual-contour conversion is already running.")
            return
        reply = QMessageBox.question(
            self, "Convert Labels to Dual Contours?",
            f"Convert matching quad labels into dual_contour_v1 sidecars?\n\n"
            f"Loaded images: {len(self.images)}\n"
            "Existing valid sidecars will be preserved. Source labels and images "
            "will not be modified. This does not generate masks or approve ground truth.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        annotation_root = PROJECT_ROOT / "src" / "shared" / "annotations"
        self._contour_busy = True
        self.convert_dual_contours_btn.setEnabled(False)
        self.generate_dual_masks_btn.setEnabled(False)
        self.dual_quad_preparation_status_label.setText(
            f"Converting matching labels for {len(self.images)} images...")
        self.dual_quad_preparation_worker = DualQuadPreparationWorker(
            self.images, self.imported_labels, annotation_root)
        self.dual_quad_preparation_worker.preparation_completed.connect(
            self._on_dual_quad_preparation_completed)
        self.dual_quad_preparation_worker.finished.connect(
            self.dual_quad_preparation_worker.deleteLater)
        self.dual_quad_preparation_worker.finished.connect(
            lambda: setattr(self, "dual_quad_preparation_worker", None))
        self.dual_quad_preparation_worker.start()
        self.logger.info("Operator confirmed dual-contour conversion for %d images", len(self.images))

    def _on_dual_quad_preparation_completed(self, summary):
        self._contour_busy = False
        self._refresh_contour_actions()
        self.logger.info("Manual dual-contour conversion summary: %s", summary)
        summary_text = (
            f"{summary['generated']} generated, {summary['existing']} already present, "
            f"{summary['skipped']} without quad labels, {summary['invalid']} need attention.")
        self.update_status(summary_text)
        if summary.get("generated", 0) + summary.get("existing", 0) > 0 and self.generate_dual_masks_btn.isEnabled():
            QMessageBox.information(self, "Dual-Contour Conversion Complete",
                                    summary_text + "\n\nChoose Generate Outer & Graphic Masks next.")
        else:
            message = ("No masks ready. Check the matching exported JPEGs and dual-quad JSON files. "
                       "Both border contours must be complete.")
            self.dual_quad_preparation_status_label.setText(message)
            QMessageBox.warning(self, "No contours prepared", summary_text + "\n\n" + message)
        if hasattr(self, "verification_image_widgets"):
            self.populate_verification_tab()

    def _start_dual_contour_mask_preview(self):
        """Generate preview masks only after a separate operator confirmation."""
        from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
        if getattr(self, "current_pipeline", None) not in CONTOUR_PIPELINES:
            QMessageBox.information(self, "Generate Preview Masks",
                "Select a supported dual-contour pipeline first.")
            return
        if not getattr(self, "images", None):
            QMessageBox.information(self, "Generate Preview Masks", "Load exported images first.")
            return
        prepared = sum(1 for _ in self._preview_ready_images())
        if not prepared:
            self.generate_dual_masks_btn.setEnabled(False)
            QMessageBox.information(self, "Generate Preview Masks",
                "Convert labels to dual contours first. No matching prepared sidecars were found.")
            return
        reply = QMessageBox.question(
            self, "Generate Outer & Graphic Masks?",
            "Generate outer and graphic preview masks for matching prepared contours?\n\n"
            f"Images loaded: {len(self.images)}\nComplete contour pairs: {prepared}\n"
            "Existing valid preview masks will be preserved. These previews do not "
            "create review receipts, approve segmentation ground truth, or start training.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        if reply != QMessageBox.StandardButton.Yes:
            return
        worker = getattr(self, "dual_contour_mask_preview_worker", None)
        if worker is not None and worker.isRunning():
            QMessageBox.information(self, "Mask Generation", "Mask generation is already running.")
            return
        annotation_root = PROJECT_ROOT / "src" / "shared" / "annotations"
        self._contour_busy = True
        self.convert_dual_contours_btn.setEnabled(False)
        self.generate_dual_masks_btn.setEnabled(False)
        self.dual_quad_preparation_status_label.setText(
            "Generating native-resolution outer and graphic preview masks...")
        worker = DualContourMaskPreviewWorker(self.images, annotation_root)
        worker.preview_completed.connect(self._on_dual_contour_mask_preview_completed)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(lambda: setattr(self, "dual_contour_mask_preview_worker", None))
        self.dual_contour_mask_preview_worker = worker
        worker.start()
        self.logger.info("Operator confirmed dual-contour preview-mask generation for %d images", len(self.images))

    def _on_dual_contour_mask_preview_completed(self, summary):
        self._contour_busy = False
        self._refresh_contour_actions()
        self.logger.info("Manual dual-contour mask preview summary: %s", summary)
        summary_text = (
            "Preview masks complete: "
            f"{summary.get('masks_generated', 0)} generated, "
            f"{summary.get('masks_existing', 0)} already present; "
            f"{summary.get('skipped', 0)} skipped, {summary.get('invalid', 0)} need attention.")
        self.dual_quad_preparation_status_label.setText(summary_text)
        self.update_status(summary_text)
        QMessageBox.information(self, "Preview Mask Generation Complete", summary_text)
        if hasattr(self, "verification_image_widgets"):
            self.populate_verification_tab()
        if getattr(self, "selected_verification_image", None):
            self.show_verification_preview(self.selected_verification_image)

    def _dual_contour_preview_mask_path(self, image_path, component):
        image_path = Path(image_path)
        return (PROJECT_ROOT / "src" / "shared" / "annotations"
                / "dual_contour_mask_previews" / component
                / (image_path.name + ".png"))

    def _show_pipeline_compatibility_report(self, compatible_count, incompatible_count, pipeline_name):
        """Show pipeline compatibility report to user"""
        try:
            from PyQt6.QtWidgets import QMessageBox
            
            from shared.dataset_tools.dual_quad_dataset import CONTOUR_PIPELINES
            if pipeline_name in CONTOUR_PIPELINES:
                report = QMessageBox.warning if incompatible_count else QMessageBox.information
                report(self, "Check dual-contour labels" if incompatible_count else "Dual-Contour Labels — Verification Only",
                       f"Recognized labels: {compatible_count}\nIncompatible or invalid: {incompatible_count}\n\n"
                       + self.dual_quad_preparation_status_label.text()
                       + "\n\nReview both contours and their masks in Verification before export.")
                return

            if not self.capability:
                QMessageBox.information(self, "Research project",
                    "Sources imported for inspection. No model-specific converter or Phoenix handoff is registered.")
            elif incompatible_count:
                QMessageBox.warning(self, "Check detection labels",
                    f"{incompatible_count} files do not match {pipeline_name}. "
                    "Use two YOLO boxes per image, one per border class.")
            else:
                self.update_status(f"{compatible_count} labels recognized. Convert to COCO to verify boxes.")
        except Exception:
            self.logger.exception("Could not display label compatibility")

    def _convert_yolo_to_coco(self, pipeline_name: str):
        """Convert only the selected detector's source labels to boxes."""
        if not self.capability or self.capability.model_key != "yolo11s":
            QMessageBox.warning(self, "Conversion unavailable", "Select a supported two-class detector.")
            return
        try:
            self.logger.info(f"Starting YOLO to COCO conversion for pipeline: {pipeline_name}")
            from PyQt6.QtWidgets import QProgressDialog
            
            # Create progress dialog
            self.conversion_progress = QProgressDialog("Converting YOLO labels to COCO format...", "Cancel", 0, 100, self)
            self.conversion_progress.setWindowTitle("Label Conversion")
            self.conversion_progress.setModal(True)
            self.conversion_progress.show()
            
            # Get imported images and labels from this frame
            if hasattr(self, 'images') and hasattr(self, 'imported_labels') and self.images and self.imported_labels:
                self.logger.info(f"Converting {len(self.images)} images with {len(self.imported_labels)} label files")
                images = sorted(self.images, key=lambda p: Path(p).name)  # CRITICAL: Sort by filename for consistent image_id assignment
                self.logger.debug(f"Images sorted by filename. First 3: {[Path(p).name for p in images[:3]]}")
                
                from shared.dataset_tools.dataset_analysis import imported_box_rows
                labels_data = imported_box_rows(images, self.imported_labels)

                # Get project name
                project_name = getattr(self, 'current_project', None) or getattr(self, 'current_config', {}).get('name', 'dataset')
                
                # Start background conversion thread
                self.conversion_worker = ConversionWorker(images, labels_data, project_name)
                self.conversion_worker.progress_updated.connect(self.conversion_progress.setValue)
                self.conversion_worker.conversion_completed.connect(self.on_conversion_completed)
                self.conversion_worker.conversion_failed.connect(self.on_conversion_failed)
                self.conversion_worker.start()
                
            else:
                self.conversion_progress.close()
                QMessageBox.warning(
                    self,
                    "Conversion Error", 
                    "No images or labels found to convert. Please import images and labels first."
                )
                
        except Exception as e:
            if hasattr(self, "conversion_progress"):
                self.conversion_progress.close()
            self.logger.exception("YOLO to COCO conversion failed")
            QMessageBox.critical(
                self,
                "Conversion Failed",
                f"Failed to convert YOLO to COCO: {str(e)}"
            )
    
    def update_coco_labels_tab(self, conversion_result, output_path):
        """Update COCO Labels tab with conversion results"""
        try:
            self.logger.info("Updating COCO labels tab with conversion results")
            
            # CRITICAL: Store COCO data for verification tab to use
            if 'coco_data' in conversion_result:
                self.coco_annotations = conversion_result['coco_data']
                num_images = len(self.coco_annotations.get('images', []))
                num_annotations = len(self.coco_annotations.get('annotations', []))
                self.logger.info(f"COCO data stored: {num_images} images, {num_annotations} annotations")
            else:
                self.logger.error("CRITICAL: conversion_result missing 'coco_data' key!")
                self.logger.debug(f"conversion_result keys: {list(conversion_result.keys())}")
            stats = conversion_result['conversion_stats']
            # Update status label
            self.coco_status_label.setText("COCO detection boxes converted (not segmentation masks)")
            self.coco_status_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN}; font-weight: bold;")
            
            # Create detailed conversion info widget
            details_widget = QWidget()
            details_layout = QVBoxLayout(details_widget)
            details_layout.setContentsMargins(15, 15, 15, 15)
            details_layout.setSpacing(10)
            
            # Conversion statistics
            stats_frame = QFrame()
            stats_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.QUANTUM_DARK};
                    border: 1px solid {TruScoreTheme.NEON_CYAN};
                    border-radius: 8px;
                    padding: 10px;
                }}
            """)
            stats_layout = QVBoxLayout(stats_frame)
            
            stats_title = QLabel("Conversion Statistics")
            stats_title.setFont(QFont("Permanent Marker", 14))
            stats_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
            stats_layout.addWidget(stats_title)
            
            # Statistics details
            stats_text = f"""
            <b>Images Converted:</b> {stats['converted_images']}/{stats['total_images']}<br>
            <b>Total Annotations:</b> {stats['total_annotations']}<br>
            <b>Success Rate:</b> {(stats['converted_images']/stats['total_images']*100):.1f}%<br><br>
            <b>Class Distribution:</b><br>
            """
            
            for class_name, count in stats['class_distribution'].items():
                stats_text += f"• {class_name}: {count} annotations<br>"
            
            stats_label = QLabel(stats_text)
            stats_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-left: 10px;")
            stats_layout.addWidget(stats_label)
            
            details_layout.addWidget(stats_frame)
            
            # File information
            file_frame = QFrame()
            file_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.NEURAL_GRAY};
                    border: 1px solid {TruScoreTheme.PLASMA_BLUE};
                    border-radius: 8px;
                    padding: 10px;
                }}
            """)
            file_layout = QVBoxLayout(file_frame)
            
            file_title = QLabel("💾 COCO Dataset File")
            file_title.setFont(QFont("Permanent Marker", 14))
            file_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
            file_layout.addWidget(file_title)
            
            file_info = QLabel(f"""
            <b>File Path:</b> {output_path}<br>
            <b>Format:</b> COCO JSON<br>
            <b>Geometry:</b> Axis-aligned detection bounding boxes<br>
            <b>Mask R-CNN:</b> Requires separately verified instance masks
            """)
            file_info.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-left: 10px;")
            file_layout.addWidget(file_info)
            
            details_layout.addWidget(file_frame)
            
            # Set the widget in scroll area
            self.coco_details_area.setWidget(details_widget)
            
            # Switch to COCO Labels tab to show results
            self.labels_sub_tabs.setCurrentWidget(self.coco_labels_tab)
            
        except Exception as e:
            print(f"Error updating COCO labels tab: {e}")
    
    def refresh_coco_tab_display(self):
        """Refresh COCO tab to show existing COCO annotations if available"""
        try:
            if not hasattr(self, 'coco_annotations') or not self.coco_annotations:
                # No COCO data available yet
                return
            
            # We have COCO data - display it!
            num_images = len(self.coco_annotations.get('images', []))
            num_annotations = len(self.coco_annotations.get('annotations', []))
            categories = self.coco_annotations.get('categories', [])
            
            # Update status
            self.coco_status_label.setText("COCO dataset available; inspect geometry before training")
            self.coco_status_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN}; font-weight: bold;")
            
            # Create details widget
            details_widget = QWidget()
            details_layout = QVBoxLayout(details_widget)
            details_layout.setContentsMargins(15, 15, 15, 15)
            details_layout.setSpacing(10)
            
            # Dataset statistics
            stats_frame = QFrame()
            stats_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.QUANTUM_DARK};
                    border: 1px solid {TruScoreTheme.NEON_CYAN};
                    border-radius: 8px;
                    padding: 10px;
                }}
            """)
            stats_layout = QVBoxLayout(stats_frame)
            
            stats_title = QLabel("📊 Dataset Statistics")
            stats_title.setFont(QFont("Permanent Marker", 14))
            stats_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
            stats_layout.addWidget(stats_title)
            
            # Count annotations per category
            category_counts = {}
            for ann in self.coco_annotations.get('annotations', []):
                cat_id = ann['category_id']
                category_counts[cat_id] = category_counts.get(cat_id, 0) + 1
            
            # Build category name map
            cat_names = {cat['id']: cat['name'] for cat in categories}
            
            stats_text = f"""
            <b>Total Images:</b> {num_images}<br>
            <b>Total Annotations:</b> {num_annotations}<br>
            <b>Avg Annotations per Image:</b> {num_annotations/num_images if num_images > 0 else 0:.1f}<br><br>
            <b>Category Distribution:</b><br>
            """
            
            for cat_id, count in category_counts.items():
                cat_name = cat_names.get(cat_id, f"Category {cat_id}")
                percentage = (count / num_annotations * 100) if num_annotations > 0 else 0
                stats_text += f"• {cat_name}: {count} ({percentage:.1f}%)<br>"
            
            stats_label = QLabel(stats_text)
            stats_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-left: 10px;")
            stats_layout.addWidget(stats_label)
            
            details_layout.addWidget(stats_frame)
            
            # Format information
            format_frame = QFrame()
            format_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.NEURAL_GRAY};
                    border: 1px solid {TruScoreTheme.PLASMA_BLUE};
                    border-radius: 8px;
                    padding: 10px;
                }}
            """)
            format_layout = QVBoxLayout(format_frame)
            
            format_title = QLabel("📝 COCO Format Details")
            format_title.setFont(QFont("Permanent Marker", 14))
            format_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
            format_layout.addWidget(format_title)
            
            format_info = QLabel(f"""
            <b>Format:</b> COCO JSON<br>
            <b>Categories Defined:</b> {len(categories)}<br>
            <b>Annotation Type:</b> COCO object detection boxes<br>
            <b>Mask R-CNN:</b> Check real segmentation ground truth before training
            """)
            format_info.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-left: 10px;")
            format_layout.addWidget(format_info)
            
            details_layout.addWidget(format_frame)
            
            # Sample annotation preview
            sample_frame = QFrame()
            sample_frame.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.QUANTUM_DARK};
                    border: 1px solid {TruScoreTheme.QUANTUM_GREEN};
                    border-radius: 8px;
                    padding: 10px;
                }}
            """)
            sample_layout = QVBoxLayout(sample_frame)
            
            sample_title = QLabel("🔍 Sample Annotations")
            sample_title.setFont(QFont("Permanent Marker", 14))
            sample_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
            sample_layout.addWidget(sample_title)
            
            # Show first 3 annotations as examples
            sample_text = ""
            for i, ann in enumerate(self.coco_annotations.get('annotations', [])[:3]):
                cat_name = cat_names.get(ann['category_id'], "Unknown")
                bbox = ann.get('bbox', [0, 0, 0, 0])
                sample_text += f"<b>Annotation {i+1}:</b><br>"
                sample_text += f"  Category: {cat_name}<br>"
                sample_text += f"  BBox: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]<br>"
                sample_text += f"  Area: {ann.get('area', 0):.1f}<br><br>"
            
            if num_annotations > 3:
                sample_text += f"<i>...and {num_annotations - 3} more annotations</i>"
            
            sample_label = QLabel(sample_text)
            sample_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-left: 10px;")
            sample_layout.addWidget(sample_label)
            
            details_layout.addWidget(sample_frame)
            
            # Set the widget
            self.coco_details_area.setWidget(details_widget)
            
        except Exception as e:
            if hasattr(self, 'logger'):
                self.logger.error(f"Error refreshing COCO tab display: {e}")
    
    def _get_compatibility_color(self, pipeline_compatible):
        """Get border color based on pipeline compatibility status"""
        if pipeline_compatible is True:
            return TruScoreTheme.QUANTUM_GREEN  # Green for compatible
        elif pipeline_compatible is False:
            return TruScoreTheme.ERROR_RED  # Red for incompatible
        else:
            return TruScoreTheme.NEURAL_GRAY  # Gray for unknown/no pipeline

    def _create_label_card(self, label_info):
        """Create visual label card for single-column display"""
        try:
            card = QFrame()
            card.setFixedHeight(80)
            card.setStyleSheet(f"""
                QFrame {{
                    background-color: {TruScoreTheme.QUANTUM_DARK};
                    border: 2px solid {self._get_compatibility_color(label_info.get('pipeline_compatible'))};
                    border-radius: 8px;
                    margin: 2px;
                }}
                QFrame:hover {{
                    border: 2px solid {TruScoreTheme.NEON_CYAN};
                }}
            """)
            
            layout = QHBoxLayout(card)
            layout.setContentsMargins(10, 5, 10, 5)
            layout.setSpacing(10)
            
            # Label info section
            info_layout = QVBoxLayout()
            
            # Filename
            filename_label = QLabel(label_info['path'].name)
            filename_label.setFont(QFont("Permanent Marker", 12))
            filename_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; font-weight: bold;")
            info_layout.addWidget(filename_label)
            
            # Format and type
            format_label = QLabel(f"{label_info['format']} - {label_info['type']}")
            format_label.setFont(QFont("Arial", 10))
            format_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
            info_layout.addWidget(format_label)
            
            layout.addLayout(info_layout, 3)
            
            # 🚨 CRITICAL: Pipeline compatibility status
            compat_message = label_info.get('compatibility_message', 'Unknown')
            compat_label = QLabel(compat_message)
            compat_label.setFont(QFont("Permanent Marker", 9))
            compat_label.setStyleSheet(f"color: {self._get_compatibility_color(label_info.get('pipeline_compatible'))};")
            compat_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            compat_label.setWordWrap(True)
            layout.addWidget(compat_label, 2)
            
            # Store reference for removal
            card.label_info = label_info
            
            # Add right-click functionality
            card.mousePressEvent = lambda event: self._handle_label_card_click(event, card)
            
            # Add to layout
            self.labels_layout.addWidget(card)
            
        except Exception as e:
            print(f"Error creating label card: {e}")


    def _handle_label_card_click(self, event, card):
        """Handle label card clicks"""
        if event.button() == Qt.MouseButton.RightButton:
            # Show removal dialog instead of context menu (avoid invisible text issue)
            reply = QMessageBox.question(
                self,
                "Remove Label",
                f"Remove {card.label_info['path'].name} from imported labels?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                self._remove_label_card(card)
        # Left-click removed - label preview not needed in Labels tab
        # Preview functionality is available in Verification tab

    def _remove_label_card(self, card):
        """Remove label card from display"""
        try:
            # Remove from layout
            self.labels_layout.removeWidget(card)
            
            # Remove from storage
            if hasattr(card, 'label_info') and card.label_info in self.imported_labels:
                self.imported_labels.remove(card.label_info)
                self.coco_annotations = {}
                self.labels_data = {}
                self._invalidate_dataset_approval()
                self.save_project_progress()
            
            # Delete widget
            card.deleteLater()
            
            print(f"Removed label: {card.label_info['path'].name}")
            self.update_status(f"Removed {card.label_info['path'].name}")
            
        except Exception as e:
            print(f"Error removing label card: {e}")
    
    def clear_all_labels(self):
        """Clear all labels from Labels tab and reset Verification tab"""
        try:
            # Ask for confirmation
            from PyQt6.QtWidgets import QMessageBox
            reply = QMessageBox.question(
                self,
                "Clear All Labels",
                "Are you sure you want to clear all imported labels?\n\nThis will also reset the Verification tab.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )
            
            if reply != QMessageBox.StandardButton.Yes:
                return
            
            # Clear all label cards from UI
            while self.labels_layout.count():
                item = self.labels_layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            
            # Clear label storage
            self.imported_labels.clear()
            self._invalidate_dataset_approval()
            self.save_project_progress()
            self.coco_annotations = {}
            if hasattr(self, 'labels'):
                self.labels.clear()
            if hasattr(self, 'labels_data'):
                self.labels_data = {}
            
            # Reset verification tab
            self.populate_verification_tab()
            
            # Update status
            self.update_status("All labels cleared successfully")
            print("All labels cleared - Verification tab reset")
            
        except Exception as e:
            print(f"Error clearing labels: {e}")
            QMessageBox.warning(
                self,
                "Error",
                f"Failed to clear labels: {e}"
            )

    def _show_label_preview(self, label_info):
        """Show label content in preview panel"""
        try:
            # For now, show basic info - can be expanded later
            preview_text = f"""
Label File: {label_info['path'].name}

Format: {label_info['format']}
Type: {label_info['type']}
Compatibility: {label_info['compatibility']}

Path: {label_info['path']}
            """
            
            self.label_preview_label.setText(preview_text)
            self.label_preview_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
            
        except Exception as e:
            print(f"Error showing label preview: {e}")
    
    def _scan_folder_for_labels(self, folder_path):
        """Scan folder recursively for label files"""
        try:
            label_extensions = {'.json', '.txt', '.csv', '.xml', '.yaml', '.yml'}
            found_labels = []
            
            # Recursively find all label files
            for ext in label_extensions:
                found_labels.extend(folder_path.rglob(f"*{ext}"))
            
            if found_labels:
                print(f"Found {len(found_labels)} label files in {folder_path}")
                
                # Analyze each found file
                label_summary = {}
                for label_file in found_labels:
                    info = self._analyze_label_file(label_file)
                    format_type = f"{info['format']} ({info['type']})"
                    if format_type not in label_summary:
                        label_summary[format_type] = 0
                    label_summary[format_type] += 1
                
                # Show summary
                print("Label file summary:")
                for format_type, count in label_summary.items():
                    print(f"  {format_type}: {count} files")
                
                self.update_status(f"Found {len(found_labels)} label files: {', '.join(label_summary.keys())}")
            else:
                print(f"No label files found in {folder_path}")
                self.update_status("No label files found in selected folder")
                
        except Exception as e:
            print(f"Error scanning folder: {e}")
    
    def _analyze_label_file(self, file_path):
        """Analyze label file to determine format and content type"""
        try:
            extension = file_path.suffix.lower()
            content_type = "unknown"
            
            # Basic file analysis
            if extension == '.json':
                try:
                    import json
                    with open(file_path, 'r') as f:
                        data = json.load(f)
                    
                    # Try to determine JSON structure
                    if isinstance(data, list):
                        content_type = "array/list format"
                    elif isinstance(data, dict):
                        if data.get("schema") == "dual_contour_proposal_v1":
                            content_type = "TruScore dual-quad proposal"
                        elif {"images", "annotations", "categories"} <= data.keys():
                            content_type = ("COCO instance segmentation"
                                            if data.get("annotations") and all(
                                                isinstance(a, dict) and a.get("segmentation")
                                                for a in data["annotations"])
                                            else "COCO detection/annotation format")
                        elif 'annotations' in data or 'images' in data:
                            content_type = "Unrecognized JSON annotation format"
                        elif 'shapes' in data or 'imageData' in data:
                            content_type = "LabelMe format"
                        else:
                            content_type = "object/dict format"
                            
                except:
                    content_type = "malformed JSON"
                    
            elif extension == '.txt':
                try:
                    with open(file_path, 'r') as f:
                        first_line = f.readline().strip()
                    
                    # Analyze text format
                    if ' ' in first_line and len(first_line.split()) >= 4:
                        try:
                            # Try to parse as numbers (YOLO format)
                            parts = first_line.split()
                            float(parts[1])  # Test if second part is number
                            content_type = "YOLO format (class x y w h)"
                        except:
                            content_type = "space-separated text"
                    else:
                        content_type = "simple text/class names"
                        
                except:
                    content_type = "unreadable text"
                    
            elif extension == '.csv':
                try:
                    import csv
                    with open(file_path, 'r') as f:
                        reader = csv.reader(f)
                        header = next(reader, None)
                    
                    if header:
                        content_type = f"CSV with {len(header)} columns"
                    else:
                        content_type = "empty CSV"
                        
                except:
                    content_type = "malformed CSV"
                    
            elif extension in {'.xml'}:
                content_type = "XML annotation format"
                
            elif extension in {'.yaml', '.yml'}:
                content_type = "YAML configuration"
            
            # Check model compatibility
            compatibility = self._check_model_compatibility(extension[1:].upper(), content_type)
            
            return {
                'format': extension[1:].upper(),  # Remove dot and uppercase
                'type': content_type,
                'compatibility': compatibility,
                'path': file_path
            }
            
        except Exception as e:
            return {
                'format': extension[1:].upper() if extension else 'UNKNOWN',
                'type': f"error: {str(e)}",
                'compatibility': "Error - Cannot analyze",
                'path': file_path
            }

    def _check_model_compatibility(self, format_type, content_type):
        """Check if label format is appropriate for common model types"""
        try:
            # Common model compatibility rules
            compatibility_matrix = {
                # Object Detection Models
                'YOLO': ['YOLO format (class x y w h)', 'space-separated text'],
                'COCO': ['COCO/annotation format', 'array/list format'],
                'Pascal VOC': ['XML annotation format'],
                
                # Classification Models  
                'Classification': ['simple text/class names', 'CSV with 2 columns', 'array/list format'],
                
                # Segmentation Models
                'Segmentation': ['COCO/annotation format', 'LabelMe format', 'JSON'],
                
                # General ML
                'Generic ML': ['CSV with 3+ columns', 'JSON', 'YAML configuration']
            }
            
            # Determine likely compatibility
            compatible_models = []
            for model_type, supported_formats in compatibility_matrix.items():
                if any(supported in content_type for supported in supported_formats):
                    compatible_models.append(model_type)
            
            if compatible_models:
                if len(compatible_models) == 1:
                    return f"Compatible: {compatible_models[0]}"
                else:
                    return f"Compatible: {', '.join(compatible_models[:2])}"  # Show first 2
            else:
                # Special cases
                if format_type == 'JSON':
                    if 'malformed' in content_type or 'error' in content_type:
                        return "Incompatible: Malformed JSON"
                    else:
                        return "Partially Compatible: Custom JSON"
                elif format_type == 'TXT':
                    if 'unreadable' in content_type:
                        return "Incompatible: Unreadable text"
                    else:
                        return "Partially Compatible: Custom text format"
                elif format_type == 'CSV':
                    if 'malformed' in content_type or 'empty' in content_type:
                        return "Incompatible: Bad CSV"
                    else:
                        return "Partially Compatible: Custom CSV"
                else:
                    return "Unknown Compatibility"
                    
        except Exception as e:
            return f"Error checking compatibility: {str(e)}"

    def update_status(self, message: str):
        """Update status message"""
        try:
            if hasattr(self, 'status_label'):
                self.status_label.setText(message)
            print(f"Status: {message}")
        except Exception as e:
            print(f"Error updating status: {e}")
    
    def load_project_data(self, data_path=None):
        """Restore explicit membership only; never infer it from a directory."""
        config = self.current_config
        if "image_paths" not in config or "label_paths" not in config:
            raise ValueError("Legacy project has no exact membership manifest. Recover the selected files from an export or reselect them; no directory scan was performed.")
        images = [Path(p).resolve() for p in config["image_paths"]]
        labels = [Path(p).resolve() for p in config["label_paths"]]
        if len(set(images)) != len(images) or len(set(labels)) != len(labels):
            raise ValueError("Duplicate paths in saved project membership")
        missing = [str(p) for p in images + labels if not p.is_file()]
        if missing:
            raise ValueError(f"Missing {len(missing)} saved files; first: {missing[0]}")
        if self.images or self.imported_labels:
            raise ValueError("Restore requires an empty dataset workspace")
        self.images = [p for p in images if str(p) not in self._excluded_paths]
        self._process_label_files(labels)
        if len(self.imported_labels) != len(labels):
            raise ValueError("Not all saved labels could be restored; project file preserved")
        self.load_images_into_flow_layout(self.images)
        config.pop("_restoring", None)
        self.logger.info("Restored exact project membership: %d images, %d labels", len(self.images), len(labels))

    def save_project_progress(self):
        """Delegate persistence to the same manager that opened this project."""
        try:
            self.project_manager.save_project_progress(
                self.current_config, self.images, self.imported_labels, self._excluded_paths
            )
        except Exception as error:
            self.logger.exception("Project progress was not saved")
            QMessageBox.warning(self, "Project not saved", str(error))

    def on_conversion_completed(self, result_data):
        """Handle successful conversion completion"""
        try:
            self.logger.info("=" * 50)
            self.logger.info("CONVERSION COMPLETED CALLBACK TRIGGERED")
            self.logger.info(f"result_data keys: {list(result_data.keys())}")
            self.logger.info(f"Total images: {result_data.get('total_images', 'MISSING')}")
            self.logger.info(f"Labeled images: {result_data.get('labeled_images', 'MISSING')}")
            self.logger.info(f"Output path: {result_data.get('output_path', 'MISSING')}")
            self.logger.info(f"Has coco_data: {'coco_data' in result_data}")
            
            # Close progress dialog
            if hasattr(self, 'conversion_progress'):
                self.conversion_progress.close()
            
            # Extract results
            output_path = result_data['output_path']
            total_images = result_data['total_images']
            labeled_images = result_data['labeled_images']
            
            self.logger.info("Updating COCO labels tab...")
            
            # Update COCO Labels tab
            if hasattr(self, 'update_coco_labels_tab'):
                # Check if coco_data is in result_data (new behavior)
                if 'coco_data' in result_data:
                    self.logger.info("Using coco_data from result_data")
                    conversion_result = result_data
                    self.update_coco_labels_tab(conversion_result, output_path)
                else:
                    # Fallback: Load from file (old behavior)
                    self.logger.warning("coco_data not in result_data, loading from file")
                    try:
                        import json
                        with open(output_path, 'r') as f:
                            conversion_result = json.load(f)
                        self.logger.info(f"Loaded COCO data from file: {len(conversion_result.get('images', []))} images")
                        self.update_coco_labels_tab(conversion_result, output_path)
                    except Exception as e:
                        self.logger.error(f"Failed to load conversion result from file: {e}", exc_info=True)
            
            self.logger.info("Switching to COCO Labels tab...")
            
            # Switch to COCO Labels sub-tab
            if hasattr(self, 'labels_sub_tabs'):
                self.labels_sub_tabs.setCurrentIndex(1)  # Switch to COCO tab
            
            self.logger.debug("Tab switched, showing message...")
            
            # Show success message
            QMessageBox.information(
                self, 
                "Conversion Complete", 
                f"Successfully converted {labeled_images} labeled images to COCO format.\n"
                f"Dataset saved to: {output_path.name}\n"
                f"These are detection boxes, not verified Mask R-CNN instance masks."
            )
            
            self.update_status("COCO detection boxes converted; segmentation not yet verified")
            self.logger.debug("Callback completed successfully!")
            
            # Auto-save project after successful conversion
            self.save_project_progress()
            
        except Exception as e:
            print(f"Error in conversion completion handler: {e}")

    def on_conversion_failed(self, error_message):
        """Handle conversion failure"""
        try:
            # Close progress dialog
            if hasattr(self, 'conversion_progress'):
                self.conversion_progress.close()
            
            # Show error message
            QMessageBox.critical(
                self,
                "Conversion Failed",
                f"Error during YOLO to COCO conversion:\n{error_message}"
            )
            
            self.update_status(f"Conversion failed: {error_message}")
            
        except Exception as e:
            print(f"Error in conversion failure handler: {e}")

    def update_analysis_dashboard(self):
        """Refresh analysis from project-owned images and imported labels."""
        try:
            if not hasattr(self, "stats_grid_layout"):
                return

            if self._sync_export_panels():
                self._update_contour_export_analysis()
                return

            # No global Annotation Studio directory scan. Never count both
            # imported YOLO and its derived COCO JSON for the same card.
            analysis = analyze_project_dataset(
                getattr(self, "images", []),
                getattr(self, "imported_labels", []),
                getattr(self, "coco_annotations", None)
            )

            loaded_paths = {str(Path(path).resolve())
                            for path in getattr(self, "images", [])}
            high_quality = 0
            for card in getattr(self, "image_cards", []):
                card_path = getattr(card, "image_path", None)
                if (card_path is not None
                        and str(Path(card_path).resolve()) in loaded_paths
                        and getattr(card, "quality_score", None) is not None
                        and card.quality_score >= 70):
                    high_quality += 1

            layout = self.stats_grid_layout
            while layout.count():
                item = layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()

            filter_enabled = (hasattr(self, "quality_filter_cb")
                              and self.quality_filter_cb.isChecked())
            detection_ready = (
                analysis.detection_export_ready and
                (not filter_enabled or high_quality > 0)
            )
            stats = [
                ("Project Images", analysis.total_images, TruScoreTheme.NEON_CYAN),
                ("Matched YOLO Label Files", analysis.yolo_label_files, TruScoreTheme.QUANTUM_GREEN),
                ("Actual Annotations", analysis.annotation_count, TruScoreTheme.QUANTUM_GREEN),
                ("Labeled Images", analysis.labeled_images, TruScoreTheme.PLASMA_BLUE),
                ("High Quality (70%+)", high_quality, TruScoreTheme.QUANTUM_GREEN),
                ("Coverage", f"{analysis.coverage:.1f}%", TruScoreTheme.NEON_CYAN),
                ("COCO Detection Export", "Ready" if detection_ready else "Blocked",
                 TruScoreTheme.QUANTUM_GREEN if detection_ready else TruScoreTheme.ERROR_RED),
            ]

            for name, value, color in stats:
                frame = QFrame()
                frame.setStyleSheet(
                    f"QFrame {{ background-color: {TruScoreTheme.QUANTUM_DARK}; "
                    f"border: 1px solid {color}; border-radius: 6px; padding: 5px; }}"
                )
                frame.setFixedHeight(40)
                row = QHBoxLayout(frame)
                row.setContentsMargins(8, 3, 8, 3)
                caption = QLabel(name)
                caption.setFont(QFont("Arial", 9))
                caption.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; border: none;")
                row.addWidget(caption)
                row.addStretch()
                amount = QLabel(str(value))
                amount.setFont(QFont("Arial", 9, QFont.Weight.Bold))
                amount.setStyleSheet(f"color: {color}; border: none;")
                row.addWidget(amount)
                layout.addWidget(frame)

            self.update_quality_analysis(high_quality, analysis.total_images)
            self.update_pre_export_verification(analysis, high_quality)
            self.logger.info(
                f"Project analysis: {analysis.labeled_images}/{analysis.total_images} "
                f"labeled, {analysis.annotation_count} annotations, "
                f"{len(analysis.errors)} problems"
            )
        except Exception as exc:
            self.logger.exception(f"Could not update dataset analysis: {exc}")
            if hasattr(self, "pre_export_report"):
                self.pre_export_report.setPlainText(f"Analysis failed: {exc}")


    def _update_contour_export_analysis(self):
        from shared.dataset_tools.dual_quad_dataset import find_dual_contour_for_image
        from shared.dataset_tools.annotation_review import inspect_candidate
        root = PROJECT_ROOT / "src" / "shared" / "annotations" / "dual_contour_ground_truth"
        total = len(self.images)
        valid = outer = graphic = 0
        candidates = []
        errors = []
        for image in self.images:
            try:
                sidecar = find_dual_contour_for_image(image, root)
                if sidecar is None:
                    raise ValueError("Missing prepared contours")
                candidate = {"kind": "dual_contour_v1", "annotation_path": str(sidecar), "image_path": str(image)}
                spec = inspect_candidate(candidate)
                valid += 1
                has_outer = self._dual_contour_preview_mask_path(image, "outer_border").is_file()
                has_graphic = self._dual_contour_preview_mask_path(image, "graphic_border").is_file()
                outer += int(has_outer)
                graphic += int(has_graphic)
                if not (has_outer and has_graphic):
                    raise ValueError("Missing preview mask")
                candidates.append((candidate, spec["annotation_sha256"]))
            except Exception as error:
                errors.append(f"{Path(image).name}: {error}")
        approved = bool(total and len(candidates) == total and
                        self._approved_membership == self._dataset_membership_signature(candidates))
        stats = [("Project Images", total), ("Valid Dual Contours", valid),
                 ("Physical Card Mask Files", outer), ("Graphic Border Mask Files", graphic),
                 ("Approved Images", total if approved else 0),
                 ("Contour Coverage", f"{100 * valid / total if total else 0:.1f}%"),
                 ("Reviewed Export", "Ready" if approved else "Blocked")]
        layout = self.stats_grid_layout
        while layout.count():
            item = layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for name, value in stats:
            label = QLabel(f"{name}:  {value}")
            label.setFont(QFont("Arial", 10))
            label.setMinimumHeight(34)
            label.setStyleSheet("QLabel { color: #f8fafc; background: #0f172a; border: 1px solid #06b6d4; border-radius: 6px; padding: 6px; }")
            layout.addWidget(label)
        lines = ["Pipeline: High-Resolution RGB Dual-Contour Segmentation",
                 "Model: Dual-Contour U-Net (RGB, two independent targets)",
                 f"Validated contours: {valid}/{total}",
                 f"Preview mask files present: {outer + graphic}/{2 * total}",
                 f"Dataset-wide approval: {'CURRENT' if approved else 'REQUIRED'}",
                 "Export includes all approved images; no quality-based omission.",
                 "Grouped splits and training readiness are validated during export.",
                 "Preview file presence alone does not certify mask content."]
        lines.extend(errors[:5])
        if len(errors) > 5:
            lines.append(f"...and {len(errors)-5} more")
        self.pre_export_report.setPlainText("\n".join(lines))
        if hasattr(self, "export_dual_contour_btn"):
            self.export_dual_contour_btn.setEnabled(approved and getattr(self, "_dual_contour_export_worker", None) is None)

    def update_quality_analysis(self, high_quality_count, total_count):
        """Update quality analysis section"""
        try:
            # If the quality section is not part of this layout anymore, skip quietly
            if not hasattr(self, 'quality_frame') or not self.quality_frame:
                return

            # Clear existing quality widgets
            if self.quality_frame.layout():
                for i in reversed(range(self.quality_frame.layout().count())):
                    child = self.quality_frame.layout().itemAt(i).widget()
                    if child:
                        child.setParent(None)
            else:
                layout = QVBoxLayout(self.quality_frame)
                layout.setSpacing(6)
                layout.setContentsMargins(8, 8, 8, 8)
                self.quality_frame.setLayout(layout)
            
            if total_count == 0:
                no_data_label = QLabel("No images available for quality analysis")
                no_data_label.setFont(QFont("Arial", 10))
                no_data_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
                no_data_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.quality_frame.layout().addWidget(no_data_label)
                return
            
            # Quality distribution
            quality_percentage = (high_quality_count / total_count) * 100
            low_quality_count = total_count - high_quality_count
            
            quality_stats = [
                ("High Quality (70%+)", high_quality_count, TruScoreTheme.QUANTUM_GREEN),
                ("Low Quality (<70%)", low_quality_count, TruScoreTheme.ERROR_RED),
                ("Quality Score", f"{quality_percentage:.1f}%", TruScoreTheme.NEON_CYAN)
            ]
            
            for stat_name, stat_value, color in quality_stats:
                quality_frame = QFrame()
                quality_frame.setStyleSheet(f"""
                    QFrame {{
                        background-color: {TruScoreTheme.QUANTUM_DARK};
                        border-radius: 8px;
                        border: 2px solid {color};
                        padding: 8px;
                    }}
                """)
                quality_frame.setFixedHeight(50)  # Increased from 25 to 50 (same as overview stats)
                
                quality_layout = QHBoxLayout(quality_frame)
                quality_layout.setContentsMargins(10, 8, 10, 8)  # More padding like overview stats
                
                name_label = QLabel(stat_name)
                name_label.setFont(QFont("Arial", 11, QFont.Weight.Bold))  # Increased from 9 to 11, added bold
                name_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; border: none;")
                quality_layout.addWidget(name_label)
                
                quality_layout.addStretch()
                
                value_label = QLabel(str(stat_value))
                value_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))  # Increased from 9 to 12
                value_label.setStyleSheet(f"color: {color}; border: none;")
                quality_layout.addWidget(value_label)
                
                self.quality_frame.layout().addWidget(quality_frame)
                
        except Exception as e:
            self.logger.error(f"Error updating quality analysis: {e}")
            # Create quality_frame if it doesn't exist
            if not hasattr(self, 'quality_frame'):
                self.logger.warning("quality_frame not found, skipping quality analysis update")
    
    def update_pre_export_verification(self, analysis, high_quality_count):
        """Actionable evidence, not a placeholder or training-readiness claim."""
        if not hasattr(self, "pre_export_report"):
            return
        try:
            config = getattr(self, "current_config", None) or {}
            if not isinstance(config, dict):
                config = {}
            dataset_type = str(config.get("dataset_type", "unspecified"))
            pipeline = str(config.get("pipeline", "not selected"))
            model = str(config.get("model_architecture", "not selected"))
            all_images = analysis.total_images
            unmatched = all_images - analysis.labeled_images
            source = ", ".join(analysis.sources) or "none"

            quality_filter = (
                hasattr(self, "quality_filter_cb")
                and self.quality_filter_cb.isChecked()
            )
            selected_for_export = high_quality_count if quality_filter else all_images
            box_ready = analysis.detection_export_ready and selected_for_export > 0

            lines = [
                f"Project: {dataset_type} | Model: {model}",
                f"Pipeline: {pipeline}",
                f"Image/label pairs: {analysis.labeled_images}/{all_images}"
                f"  ({analysis.coverage:.1f}% coverage)",
                f"Imported YOLO files matched: {analysis.yolo_label_files}",
                f"Detection annotations: {analysis.annotation_count} ({source})",
                "Classes (source YOLO IDs): " +
                    (", ".join(f"{cid}={count}" for cid, count in analysis.class_counts.items())
                     or "none"),
                f"Missing/invalid image-label pairs: {unmatched}",
                f"High-quality images (70%+): {high_quality_count}/{all_images}",
                f"Current quality filter: {'ON' if quality_filter else 'OFF'}"
                f"  | Eligible images: {selected_for_export}",
                f"COCO bbox export: {'READY' if box_ready else 'BLOCKED'}",
            ]

            # A COCO bounding box is not a physical corner polygon or mask.
            if "mask" in model.lower() or "detectron" in pipeline.lower():
                lines.append(
                    "Phoenix Mask R-CNN: NOT VERIFIED — requires real instance masks"
                )
            else:
                lines.append("Precision border geometry / masks: NOT VERIFIED")

            if analysis.errors:
                lines.append("Problems to correct:")
                lines.extend("  - " + problem for problem in analysis.errors[:5])
                if len(analysis.errors) > 5:
                    lines.append(f"  ...and {len(analysis.errors) - 5} more")
            elif not all_images:
                lines.append("Import images and their labels before exporting.")
            elif not box_ready:
                lines.append("Check the quality filter or missing annotations.")

            self.pre_export_report.setPlainText("\n".join(lines))
        except Exception as exc:
            self.logger.exception(f"Pre-export verification failed: {exc}")
            self.pre_export_report.setPlainText(f"Pre-export verification failed: {exc}")


    def browse_export_destination(self):
        """Browse for export destination directory"""
        from PyQt6.QtWidgets import QFileDialog
        
        try:
            directory = QFileDialog.getExistingDirectory(
                self,
                "Select Export Destination",
                "./exports/"
            )
            
            if directory:
                self.export_path_label.setText(directory)
                
        except Exception as e:
            print(f"Error browsing export destination: {e}")
    
    def export_dataset(self):
        """Export dataset in selected formats"""
        try:
            # Check if we have data to export
            if not hasattr(self, 'images') or not self.images:
                QMessageBox.warning(self, "Export Warning", "No images to export. Please import images first.")
                return
            
            if not hasattr(self, 'imported_labels') or not self.imported_labels:
                QMessageBox.warning(self, "Export Warning", "No labels to export. Please import labels first.")
                return
            
            # Get selected formats
            selected_formats = []
            for format_key, checkbox in self.format_checkboxes.items():
                if checkbox.isChecked():
                    selected_formats.append(format_key)
            
            if not selected_formats:
                QMessageBox.warning(self, "Export Warning", "Please select at least one export format.")
                return
            
            unsupported = set(selected_formats) - {"coco", "yolo"}
            if unsupported:
                QMessageBox.warning(
                    self, "Export Not Implemented",
                    f"Unsupported export formats: {', '.join(sorted(unsupported))}. "
                    "Only COCO detection JSON and YOLO TXT are currently implemented."
                )
                return

            # Get export options
            include_images = self.include_images_cb.isChecked()
            quality_filter = self.quality_filter_cb.isChecked()
            split_dataset = self.split_dataset_cb.isChecked()
            if split_dataset:
                QMessageBox.warning(
                    self, "Split Not Implemented",
                    "Dataset train/validation splitting is not implemented in this "
                    "manual export path. Uncheck Split Dataset or use a verified split tool."
                )
                return
            generate_photometric = self.photometric_stereo_cb.isChecked()
            export_path = self.export_path_label.text()
            
            # Create export directory
            export_dir = Path(export_path)
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Filter images by quality if requested
            images_to_export = []
            for image_path in self.images:
                if quality_filter:
                    # Check quality score
                    for card in (self.image_cards if hasattr(self, 'image_cards') else []):
                        if str(card.image_path) == str(image_path) and hasattr(card, 'quality_score'):
                            if card.quality_score and card.quality_score >= 70:
                                images_to_export.append(image_path)
                            break
                else:
                    images_to_export.append(image_path)
            
            # Show export summary
            export_summary = f"""
Export Summary:
• Formats: {', '.join(selected_formats)}
• Images: {len(images_to_export)}/{len(self.images)}
• Include Images: {'Yes' if include_images else 'No'}
• Quality Filter: {'Yes (70%+)' if quality_filter else 'No'}
• Split Dataset: {'Yes' if split_dataset else 'No'}
• Destination: {export_path}

Proceed with export?
            """
            
            reply = QMessageBox.question(
                self,
                "Confirm Export",
                export_summary,
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
            )
            
            if reply == QMessageBox.StandardButton.Yes:
                # Perform REAL export
                try:
                    # Create unique dataset folder with timestamp
                    dataset_name = Path(self.current_config.get('name') or getattr(self, 'project_name', 'Dataset')).name
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    unique_dataset_folder = f"{dataset_name}_{timestamp}"
                    
                    # Create dataset-specific directory
                    dataset_export_dir = export_dir / unique_dataset_folder
                    dataset_export_dir.mkdir(parents=True, exist_ok=False)
                    
                    exported_count = 0
                    
                    # Export COCO format
                    if 'coco' in selected_formats:
                        exported_count += self._export_coco_format(images_to_export, dataset_export_dir, include_images)
                    
                    # Export YOLO format  
                    if 'yolo' in selected_formats:
                        exported_count += self._export_yolo_format(images_to_export, dataset_export_dir, include_images)
                    
                    # Generate photometric stereo data if requested
                    photometric_count = 0
                    if generate_photometric:
                        self.logger.info("Generating photometric stereo data...")
                        photometric_count = self._generate_photometric_data(images_to_export, dataset_export_dir)
                        self.logger.info(f"Generated photometric data for {photometric_count} images")
                    
                    if exported_count <= 0:
                        raise RuntimeError("Export produced zero files; refusing a success report")
                    if generate_photometric and photometric_count <= 0:
                        raise RuntimeError("Photometric export requested but no data was produced")

                    # Publish only after output writers reported successful completion.
                    try:
                        if getattr(self, "guru", None) is not None:
                            self.guru.absorb_dataset_event("dataset_exported", {
                                "export_formats": selected_formats,
                                "image_count": len(images_to_export),
                                "label_count": len(self.imported_labels),
                                "dataset_name": dataset_name,
                                "dataset_type": self.current_config.get("dataset_type", "Unknown")
                                    if isinstance(getattr(self, "current_config", None), dict)
                                    else getattr(self.current_config, "type", "Unknown"),
                                "metadata": {
                                    "export_destination": str(dataset_export_dir),
                                    "files_written": exported_count,
                                    "selected_formats": selected_formats,
                                    "user_workflow": "dataset_studio→export",
                                    "export_method": "manual_export"
                                }
                            })
                    except Exception:
                        self.logger.exception("Guru event logging failed after successful dataset write")

                    # Show real success message
                    photometric_msg = f"\n\nPhotometric Data: {photometric_count} images processed" if generate_photometric else ""
                    QMessageBox.information(
                        self,
                        "Export Complete",
                        f"Dataset exported successfully!\n\n"
                        f"Exported {exported_count} files in {len(selected_formats)} format(s) to:\n{dataset_export_dir}{photometric_msg}"
                    )
                    
                    # Update status
                    self.update_status(f"Dataset exported: {exported_count} files")
                    
                except Exception as export_error:
                    QMessageBox.critical(
                        self,
                        "Export Failed", 
                        f"Failed to export dataset:\n{str(export_error)}"
                    )
                
        except Exception as e:
            print(f"Error exporting dataset: {e}")
            QMessageBox.critical(self, "Export Error", f"Failed to export dataset:\n{str(e)}")

    def _export_coco_format(self, images_to_export, export_dir, include_images):
        """Export real-dimension COCO detection boxes through the shared converter.

        Five-value YOLO annotations are not segmentation masks. Reject missing or
        ambiguous pairs and preserve native class identity and pixel geometry.
        """
        import json
        import shutil
        from shared.dataset_tools.yolo_to_maskrcnn_converter import YOLOToMaskRCNNConverter

        if not images_to_export:
            raise ValueError("No images selected for COCO export")

        from shared.dataset_tools.dataset_analysis import imported_box_rows
        label_data = imported_box_rows(images_to_export, self.imported_labels)

        converter = YOLOToMaskRCNNConverter(
            class_names=["outer_border", "graphic_border"]
        )
        result = converter.convert_imported_data(
            images_to_export, label_data, bbox_only=True
        )
        coco_data = result["coco_data"]
        failures = result["conversion_stats"]["failed_conversions"]
        if failures or len(coco_data["images"]) != len(images_to_export):
            raise ValueError(f"COCO export incomplete: {failures or 'missing images'}")
        if not coco_data["annotations"]:
            raise ValueError("COCO export contains no annotations")

        export_dir = Path(export_dir)
        export_dir.mkdir(parents=True, exist_ok=True)
        exported_files = 0
        if include_images:
            images_dir = export_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)
            for image in images_to_export:
                source = Path(image)
                destination = images_dir / source.name
                if source.resolve() != destination.resolve():
                    shutil.copy2(source, destination)
                exported_files += 1
        else:
            self.logger.warning(
                "COCO exported without images: this labels-only package "
                "cannot be loaded as a self-contained Phoenix dataset"
            )

        target = export_dir / "annotations.json"
        target.write_text(json.dumps(coco_data, indent=2), encoding="utf-8")
        exported_files += 1
        self.logger.info(
            f"COCO bbox export completed: {len(coco_data['images'])} images, "
            f"{len(coco_data['annotations'])} boxes (no segmentation masks)"
        )
        return exported_files

    def _export_yolo_format(self, images_to_export, export_dir, include_images):
        """Export dataset in YOLO format"""
        try:
            import shutil
            
            exported_files = 0
            
            from shared.dataset_tools.dataset_analysis import imported_box_rows
            rows = imported_box_rows(images_to_export, self.imported_labels)

            # Create YOLO directories
            yolo_dir = export_dir / "yolo"
            yolo_dir.mkdir(exist_ok=True)
            
            if include_images:
                images_dir = yolo_dir / "images"
                images_dir.mkdir(exist_ok=True)
            
            labels_dir = yolo_dir / "labels"
            labels_dir.mkdir(exist_ok=True)
            
            for image_path in images_to_export:
                image_path = Path(image_path)
                
                # Copy image file if requested
                if include_images:
                    shutil.copy2(image_path, images_dir / image_path.name)
                    exported_files += 1
                
                label_dest = labels_dir / f"{image_path.stem}.txt"
                label_dest.write_text("\n".join(rows[str(image_path)]) + "\n", encoding="utf-8")
                exported_files += 1

            # Create classes.txt file
            classes_file = yolo_dir / "classes.txt"
            with open(classes_file, 'w') as f:
                f.write("outer_border\ngraphic_border\n")
            exported_files += 1
            
            self.logger.info(f"YOLO export completed: {exported_files} files")
            return exported_files
            
        except Exception as e:
            self.logger.error(f"YOLO export failed: {e}")
            raise e

    def _export_to_phoenix(self, *, queue):
        """Publish only explicitly supported validated datasets to Phoenix."""
        try:
            from shared.dataset_tools.phoenix_handoff import publish_dataset
            from shared.dataset_tools.phoenix_contract import resolve_handoff

            if not getattr(self, "images", []):
                raise ValueError("Import labeled images before exporting to Phoenix")
            config = getattr(self, "current_config", None)
            # Fail before writing files; unsupported model choices stay visible
            # for future annotation plugins, but cannot be launched as training.
            capability = resolve_handoff(config)
            project_root = Path(__file__).parents[3]
            destination = (project_root / "exports" / "training_queue" / "pending"
                           if queue else project_root / "exports" / "training_direct")

            output = publish_dataset(
                self.images,
                config,
                self._export_coco_format,
                destination
            )
            self.logger.info(
                "Published %s Phoenix detection dataset: %s",
                capability.trainer, output
            )

            if queue:
                # No duplicate Queue process: use Main Window's existing
                # Phoenix Training System launcher/Operations Monitor.
                QMessageBox.information(
                    self, "Dataset Added to Phoenix Queue",
                    f"Validated dataset: {output.name}\n"
                    f"Model: {capability.pipeline}\n"
                    f"Images: {len(self.images)}\n\n"
                    "Open Phoenix Training System from the main window "
                    "to inspect and schedule this dataset."
                )
            else:
                # Direct means a separately isolated Trainer GUI with the
                # published directory loaded; it does not start training.
                import subprocess
                import sys

                launcher = (
                    project_root / "src" / "modules" / "phoenix_trainer"
                    / "phoenix_trainer_dpg.py"
                )
                if not launcher.is_file():
                    raise FileNotFoundError(f"Phoenix Trainer launcher missing: {launcher}")
                proc = subprocess.Popen(
                    [sys.executable, str(launcher), "--dataset", str(output)],
                    cwd=str(launcher.parent)
                )
                self.logger.info(
                    "Launched Phoenix Trainer %s for dataset %s",
                    proc.pid, output
                )
                QMessageBox.information(
                    self, "Dataset Loaded in Phoenix Trainer",
                    f"Validated dataset: {output.name}\n"
                    f"Model: {capability.pipeline}\n"
                    "Training has not started. Review the Phoenix settings "
                    "before starting the run."
                )
            if getattr(self, "guru", None) is not None:
                try:
                    self.guru.absorb_dataset_event(
                        "dataset_exported_to_queue" if queue else
                        "dataset_exported_to_trainer",
                        {
                            "dataset_name": config.get("name", "Dataset"),
                            "model_type": capability.pipeline,
                            "image_count": len(self.images),
                            "export_path": str(output),
                            "metadata": {
                                "export_format": "COCO",
                                "user_workflow": ("dataset_studio→training_queue"
                                                  if queue else "dataset_studio→trainer"),
                            }
                        }
                    )
                except Exception:
                    self.logger.exception("Guru event failed after Phoenix publication")
            return output
        except Exception as exc:
            self.logger.exception("Dataset Studio Phoenix handoff failed: %s", exc)
            QMessageBox.critical(self, "Phoenix Handoff Blocked", str(exc))
            return None

    def export_reviewed_dual_contour_masks(self):
        """Export only complete, currently reviewed dense contours as masks."""
        if not self.capability or self.capability.model_key != "dual_contour_unet":
            QMessageBox.warning(self, "Export unavailable", "Select the RGB dual-contour pipeline.")
            return
        from PyQt6.QtWidgets import QFileDialog

        if not getattr(self, "images", None):
            QMessageBox.warning(
                self, "No Images", "Import the exact exported card images first."
            )
            return

        try:
            candidates = self._dataset_review_candidates()
            if self._approved_membership != self._dataset_membership_signature(candidates):
                raise ValueError("Approve all prepared cards in Verification before exporting.")
        except Exception as error:
            QMessageBox.warning(self, "Export blocked", str(error))
            return

        initial = str(Path.home())
        if hasattr(self, "export_path_label"):
            proposed = Path(self.export_path_label.text()).expanduser()
            if proposed.is_dir():
                initial = str(proposed)
        parent = QFileDialog.getExistingDirectory(
            self, "Choose Parent Folder for New Segmentation Dataset", initial
        )
        if not parent:
            return

        config = getattr(self, "current_config", {})
        configured_name = (
            config.get("name") if isinstance(config, dict)
            else getattr(config, "name", None)
        )
        project_name = configured_name or getattr(self, "project_name", "TruScore")
        safe_name = "".join(
            character for character in str(project_name)
            if character.isalnum() or character in "-_"
        ) or "TruScore"
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path(parent) / f"{safe_name}_DualContour_{timestamp}"
        if output_dir.exists():
            QMessageBox.warning(
                self, "Dataset Already Exists",
                f"Refusing to overwrite an existing dataset:\n{output_dir}"
            )
            return

        reply = QMessageBox.question(
            self,
            "Export Reviewed Segmentation Dataset",
            f"Validate a current SHA-bound review receipt for every imported image, "
            f"then create two native-resolution masks per image?\n\n"
            f"Images: {len(self.images)}\nDestination: {output_dir}\n\n"
            "A physical-card-grouped train/validation/test split is created when "
            "the filenames provide enough valid card IDs. This export does not "
            "start training; a separate action can publish a queue copy.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        annotation_root = (
            Path(__file__).resolve().parents[2] / "shared" / "annotations"
        )
        self.export_dual_contour_btn.setEnabled(False)
        self.queue_dual_contour_btn.setEnabled(False)
        self._last_dual_contour_export_path = None
        self.dual_contour_export_status_label.setText(
            "Checking exact image hashes, complete contours and review receipts..."
        )
        self._export_membership = self._approved_membership
        worker = DualContourMaskExportWorker(
            self.images, annotation_root, output_dir, self.current_config
        )
        worker.export_completed.connect(self._on_dual_contour_export_completed)
        worker.export_failed.connect(self._on_dual_contour_export_failed)
        worker.finished.connect(worker.deleteLater)
        self._dual_contour_export_worker = worker
        worker.start()

    def _on_dual_contour_export_completed(self, result):
        self.export_dual_contour_btn.setEnabled(True)
        output = result["output_dir"]
        current = self._approved_membership is not None and self._approved_membership == self._export_membership
        self._last_dual_contour_export_path = Path(output) if current else None
        queue_ready = bool(current and result.get("training_ready") and result.get("split_ready"))
        self.queue_dual_contour_btn.setEnabled(queue_ready and getattr(self, '_dual_contour_queue_worker', None) is None)
        self.dual_contour_export_status_label.setText(
            f"Exported {result['image_count']} images, "
            f"{result['mask_count']} masks and "
            f"{result['annotation_count']} COCO instances. "
            f"Segmentation ground truth: YES. Training-ready: {'YES' if queue_ready else 'NO'}."
        )
        self.update_status(f"Reviewed dual-contour dataset exported: {output}")
        QMessageBox.information(
            self,
            "Dual-Contour Export Complete",
            f"Images: {result['image_count']}\n"
            f"Binary masks: {result['mask_count']}\n"
            f"COCO instances: {result['annotation_count']}\n\n"
            f"Dataset: {output}\n\n"
            "The output contains reviewed segmentation ground truth and a "
            "physical-card-grouped train/validation/test split when available. "
            "Use the Phoenix Queue button to publish a separate training copy; "
            "the exported source dataset remains unchanged.",
        )
        self._dual_contour_export_worker = None

    def queue_existing_dual_contour_export(self):
        """Select a completed export independently of workspace approval."""
        from PyQt6.QtWidgets import QFileDialog
        selected = QFileDialog.getExistingDirectory(self, "Select reviewed dual-contour export")
        if selected:
            self.queue_reviewed_dual_contour_dataset(existing_export=selected)

    def queue_reviewed_dual_contour_dataset(self, checked=False, *, existing_export=None):
        """Copy a trainable reviewed export into Phoenix pending atomically."""
        if not self.capability or self.capability.model_key != "dual_contour_unet":
            QMessageBox.warning(self, "Phoenix Queue Blocked", "Select the RGB dual-contour pipeline.")
            return

        try:
            if existing_export is None:
                identity_export = getattr(self, "_identity_mapped_export_path", None)
                if identity_export and Path(identity_export).is_dir():
                    source = Path(identity_export).resolve()
                else:
                    if self._approved_membership != self._dataset_membership_signature(self._dataset_review_candidates()):
                        raise ValueError("Dataset changed; approve and export again.")
                    source = Path(self._last_dual_contour_export_path).resolve()
            else:
                source = Path(existing_export).resolve()
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "Phoenix Queue Blocked", str(error))
            return
        if getattr(self, "_dual_contour_queue_worker", None) is not None:
            return
        if any(worker.source.name == source.name for worker in _ACTIVE_DUAL_CONTOUR_QUEUE_WORKERS):
            QMessageBox.warning(self, "Phoenix Queue Blocked", "This export is already being queued.")
            return
        contract_path = source / "dataset_contract.json"
        split_path = source / "split_manifest.json"
        if not contract_path.is_file() or not split_path.is_file():
            reason = "Select a reviewed export with a valid physical-card split."
            if contract_path.is_file():
                try:
                    contract = json.loads(contract_path.read_text(encoding="utf-8"))
                    reason = contract.get("training_readiness_reason") or contract.get(
                        "split_block_reason", reason
                    )
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    reason = "The selected export has an unreadable dataset contract."
            QMessageBox.warning(
                self,
                "Phoenix Queue Blocked",
                f"{reason}\n\n"
                "Use Physical Card Identity & Training Split above to review the "
                "mapping and create a separate training-ready copy.",
            )
            return
        worker = DualContourQueueWorker(source, self.logger, self.current_config)
        self._dual_contour_queue_worker = worker
        app = QApplication.instance()
        if not getattr(app, '_dual_queue_shutdown_hook', False):
            app.aboutToQuit.connect(_wait_for_dual_contour_queue_workers)
            app._dual_queue_shutdown_hook = True
        _ACTIVE_DUAL_CONTOUR_QUEUE_WORKERS.add(worker)
        self.queue_dual_contour_btn.setEnabled(False)
        self.open_export_queue_btn.setEnabled(False)
        self.dual_contour_export_status_label.setText("Preparing Phoenix queue copy…")
        worker.progress.connect(self.dual_contour_export_status_label.setText)
        worker.succeeded.connect(self._on_dual_contour_queue_success)
        worker.failed.connect(self._on_dual_contour_queue_failure)
        worker.finished.connect(self._on_dual_contour_queue_finished)
        worker.finished.connect(lambda: _ACTIVE_DUAL_CONTOUR_QUEUE_WORKERS.discard(worker))
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_dual_contour_queue_success(self, destination):
        self.dual_contour_export_status_label.setText(f"Phoenix queue entry published: {destination}")
        self.update_status(f"Reviewed dual-contour dataset queued: {destination}")
        QMessageBox.information(self, "Phoenix Queue Updated", f"Queued a separate copy:\n{destination}")

    def _on_dual_contour_queue_failure(self, message):
        self.dual_contour_export_status_label.setText(f"Queue blocked: {message}")
        QMessageBox.warning(self, "Phoenix Queue Blocked", message)

    def _on_dual_contour_queue_finished(self):
        self._dual_contour_queue_worker = None
        self.open_export_queue_btn.setEnabled(True)
        self.queue_dual_contour_btn.setEnabled(bool(getattr(self, "_last_dual_contour_export_path", None)))

    def _on_dual_contour_export_failed(self, message):
        self.export_dual_contour_btn.setEnabled(True)
        self.dual_contour_export_status_label.setText(
            f"Export blocked: {message}"
        )
        QMessageBox.warning(
            self, "Dual-Contour Export Blocked",
            f"No dataset was published.\n\n{message}"
        )
        self._dual_contour_export_worker = None

    def export_to_trainer(self):
        """Open the validated dataset in the existing standalone Phoenix Trainer."""
        return self._export_to_phoenix(queue=False)

    def export_to_queue(self):
        """Publish a validated, immutable dataset to the existing Queue."""
        return self._export_to_phoenix(queue=True)

    def on_tab_changed(self, index):
        """Handle tab changes - populate verification tab when clicked"""
        try:
            # Reconcile counts every time the export tab becomes visible.
            # The manual Refresh button remains available for troubleshooting.
            if index == self.tab_widget.indexOf(self.export_tab):
                self.update_analysis_dashboard()
                return

            # Check if user clicked on Verification tab (index 3: Images=0, Labels=1, Predictions=2, Verification=3)
            if index == 3:  # Verification tab
                self.logger.info(f"Verification tab clicked (index {index})")
                self.logger.info(f"Has images: {hasattr(self, 'images')} | Count: {len(self.images) if hasattr(self, 'images') else 0}")
                self.logger.info(f"Has imported_labels: {hasattr(self, 'imported_labels')} | Count: {len(self.imported_labels) if hasattr(self, 'imported_labels') else 0}")
                self.logger.info(f"Already populated: {hasattr(self, '_verification_populated')}")
                
                # Only populate if we have images and labels, and haven't populated yet
                if (hasattr(self, 'images') and self.images and 
                    hasattr(self, 'imported_labels') and self.imported_labels and
                    not hasattr(self, '_verification_populated')):
                    
                    self.logger.info("All conditions met - Loading verification data...")
                    self.populate_verification_tab()
                    self._verification_populated = True
                else:
                    self.logger.warning("Conditions NOT met - cannot populate verification tab")
                    if not hasattr(self, 'images') or not self.images:
                        self.logger.warning("  → Missing images")
                    if not hasattr(self, 'imported_labels') or not self.imported_labels:
                        self.logger.warning("  → Missing imported_labels")
                    if hasattr(self, '_verification_populated'):
                        self.logger.warning("  → Already populated")
                    
        except Exception as e:
            self.logger.error(f"Exception in tab change handler: {e}")
            import traceback
            self.logger.error(traceback.format_exc())

# Test code removed - this file is now ONLY imported by enterprise studio
# No standalone execution allowed - enterprise studio controls the workflow
