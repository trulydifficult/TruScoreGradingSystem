#!/usr/bin/env python3
"""
Professional Dataset Type Selector - Sophisticated Hierarchy System
======================================================================

Enterprise-grade dataset type selection with proper category organization:
- Non-selectable category headers (Border Analysis, Surface Analysis, etc.)
- Professional visual hierarchy with icons and descriptions
- Smart filtering integration with pipeline compatibility
- TruScore theme integration throughout

Features:
- Proper category separation (non-selectable headers)
- Rich model information display
- Professional visual design
- Integration with pipeline filtering engine
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QComboBox, 
    QFrame, QScrollArea, QListWidget, QListWidgetItem
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont, QColor

from shared.essentials.truscore_theme import TruScoreTheme
from shared.essentials.truscore_logging import setup_truscore_logging


@dataclass
class DatasetTypeInfo:
    """Professional dataset type information structure"""
    key: str
    name: str
    description: str
    category: str
    accuracy_target: str
    requirements: List[str]
    compatible_pipelines: List[str]
    example_use_cases: List[str]
    difficulty_level: str
    estimated_time: str


class ProfessionalDatasetSelector(QWidget):
    """Sophisticated dataset type selector with proper hierarchy"""
    
    dataset_type_changed = pyqtSignal(str)  # dataset_type_key
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = setup_truscore_logging("DatasetSelector", "dataset_studio.log")
        self.current_selection = None
        self.setup_dataset_types()
        self.setup_ui()
        
    def setup_dataset_types(self):
        from ..catalog import DATASETS

        self.dataset_types = {}
        self.categories = {}
        for key, data in DATASETS.items():
            self.dataset_types[key] = DatasetTypeInfo(
                key, data["name"], data["description"], data["category"],
                data["accuracy_target"], data["requirements"], data["pipelines"],
                data.get("example_use_cases", []), data.get("difficulty_level", "Research"),
                data.get("estimated_time", "Not measured"),
            )
            self.categories.setdefault(data["category"], []).append(key)

    def setup_ui(self):
        """Create professional dataset selector interface"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(15)
        
        # Section Header
        header_label = QLabel("Dataset Type Selection")
        header_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 16, 'bold'))
        header_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
        layout.addWidget(header_label)
        
        # Create professional list widget with proper hierarchy
        self.dataset_list = QListWidget()
        self.dataset_list.setMinimumHeight(500)  # Much taller to fill the gap nicely!
        self.dataset_list.setStyleSheet(f"""
            QListWidget {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                padding: 5px;
                selection-background-color: {TruScoreTheme.PLASMA_BLUE};
                outline: none;
            }}
            QListWidget::item {{
                padding: 8px;
                border-radius: 4px;
                margin: 1px;
            }}
            QListWidget::item:hover {{
                background-color: {TruScoreTheme.ELECTRIC_PURPLE};
            }}
            QListWidget::item:selected {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                color: {TruScoreTheme.VOID_BLACK};
            }}
        """)
        
        self.populate_dataset_list()
        
        # Connect selection change
        self.dataset_list.itemClicked.connect(self.on_item_clicked)
        
        layout.addWidget(self.dataset_list)
        
        # Selection Details Area
        self.details_frame = QFrame()
        self.details_frame.setStyleSheet(f"""
            QFrame {{
                background-color: {TruScoreTheme.QUANTUM_DARK};
                border: 1px solid {TruScoreTheme.NEURAL_GRAY};
                border-radius: 8px;
                padding: 15px;
            }}
        """)
        
        self.details_layout = QVBoxLayout(self.details_frame)
        self.details_layout.setContentsMargins(15, 15, 15, 15)
        
        # Initially show instruction
        instruction_label = QLabel("Select a dataset type above to view detailed information")
        instruction_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12))
        instruction_label.setStyleSheet(f"color: {TruScoreTheme.NEURAL_GRAY}; font-style: italic;")
        instruction_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.details_layout.addWidget(instruction_label)
        
        layout.addWidget(self.details_frame)
        
        self.logger.info("Professional dataset selector UI initialized")
    
    def populate_dataset_list(self):
        """Populate list with proper category hierarchy"""
        for category_name, dataset_keys in self.categories.items():
            # Add category header (non-selectable)
            category_item = QListWidgetItem(f"🔹 {category_name}")
            category_item.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 13, 'bold'))
            category_item.setForeground(QColor(TruScoreTheme.GOLD_ELITE))
            category_item.setData(Qt.ItemDataRole.UserRole, "CATEGORY_HEADER")  # Mark as non-selectable
            category_item.setFlags(Qt.ItemFlag.ItemIsEnabled)  # Not selectable
            self.dataset_list.addItem(category_item)
            
            # Add dataset types under this category
            for dataset_key in dataset_keys:
                dataset_info = self.dataset_types[dataset_key]
                item_text = f"    {dataset_info.name}"
                
                dataset_item = QListWidgetItem(item_text)
                dataset_item.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12))
                dataset_item.setForeground(QColor(TruScoreTheme.GHOST_WHITE))
                dataset_item.setData(Qt.ItemDataRole.UserRole, dataset_key)
                dataset_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.dataset_list.addItem(dataset_item)
        
        self.logger.info("Dataset list populated with proper hierarchy")
    
    def on_item_clicked(self, item: QListWidgetItem):
        """Handle item selection"""
        item_data = item.data(Qt.ItemDataRole.UserRole)
        
        # Ignore category headers
        if item_data == "CATEGORY_HEADER":
            self.logger.debug("Category header clicked - ignoring")
            return
        
        # Handle dataset type selection
        if item_data in self.dataset_types:
            self.current_selection = item_data
            self.update_details_display(item_data)
            self.dataset_type_changed.emit(item_data)
            self.logger.info(f"Dataset type selected: {item_data}")
    
    def update_details_display(self, dataset_key: str):
        """Update details area with selected dataset information"""
        # Clear existing content
        for i in reversed(range(self.details_layout.count())):
            self.details_layout.itemAt(i).widget().setParent(None)
        
        dataset_info = self.dataset_types[dataset_key]
        
        # Title
        title_label = QLabel(f"📋 {dataset_info.name}")
        title_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 16, 'bold'))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 8px;")
        self.details_layout.addWidget(title_label)
        
        # Description
        desc_label = QLabel(dataset_info.description)
        desc_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 11))
        desc_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-bottom: 10px;")
        desc_label.setWordWrap(True)
        self.details_layout.addWidget(desc_label)
        
        # Key Metrics
        metrics_layout = QHBoxLayout()
        
        accuracy_label = QLabel(f"Target: {dataset_info.accuracy_target}")
        accuracy_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 10))
        accuracy_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN};")
        metrics_layout.addWidget(accuracy_label)
        
        difficulty_label = QLabel(f"⚡ Level: {dataset_info.difficulty_level}")
        difficulty_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 10))
        difficulty_label.setStyleSheet(f"color: {TruScoreTheme.PLASMA_ORANGE};")
        metrics_layout.addWidget(difficulty_label)
        
        time_label = QLabel(f"⏱️ Time: {dataset_info.estimated_time}")
        time_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 10))
        time_label.setStyleSheet(f"color: {TruScoreTheme.ELECTRIC_PURPLE};")
        metrics_layout.addWidget(time_label)
        
        self.details_layout.addLayout(metrics_layout)
        
        # Compatible Pipelines
        pipelines_label = QLabel(f"🔧 Compatible Pipelines: {len(dataset_info.compatible_pipelines)} available")
        pipelines_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 10))
        pipelines_label.setStyleSheet(f"color: {TruScoreTheme.PLASMA_BLUE}; margin-top: 5px;")
        self.details_layout.addWidget(pipelines_label)
        
        self.logger.debug(f"Updated details display for: {dataset_key}")
    
    def get_selected_dataset_type(self) -> Optional[str]:
        """Get currently selected dataset type key"""
        return self.current_selection
    
    def get_compatible_pipelines(self, dataset_key: str) -> List[str]:
        """Get compatible pipelines for given dataset type"""
        if dataset_key in self.dataset_types:
            return self.dataset_types[dataset_key].compatible_pipelines
        return []
