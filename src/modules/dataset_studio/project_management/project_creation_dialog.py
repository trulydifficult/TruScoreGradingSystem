"""The original embedded project configuration page in the Studio stack."""
from datetime import datetime
from pathlib import Path
from PyQt6.QtWidgets import (
    QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QScrollArea, QVBoxLayout, QWidget,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from shared.essentials.truscore_logging import setup_truscore_logging
from shared.essentials.truscore_theme import TruScoreTheme
from shared.essentials.static_background import StaticBackgroundImage
from shared.essentials.enhanced_glassmorphism import GlassmorphicPanel, GlassmorphicFrame
from shared.essentials.premium_text_effects import GlowTextLabel
from shared.dataset_tools.phoenix_contract import supported_handoffs
from shared.guru_system.guru_dispatcher import get_global_guru
from .project_dashboard import ProfessionalButton
from ..catalog import PIPELINES
from .project_manager import ProjectConfig


class ProjectCreationDialog(QWidget):
    """Enterprise Project Manager - Embedded Configuration Interface"""

    project_created = pyqtSignal(ProjectConfig)
    back_to_dashboard = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = setup_truscore_logging("DatasetStudio.ProjectManager", "dataset_studio.log")
        self.handoffs = {(cap.dataset_type, cap.pipeline): cap for cap in supported_handoffs()}
        self.project_name = None  # Will be set from dashboard

        # Initialize Guru Event Dispatcher for continuous learning
        self.guru = get_global_guru()

        self.setup_ui()

    def resizeEvent(self, event):
        """Handle window resize to update background"""
        super().resizeEvent(event)
        if hasattr(self, 'config_background'):
            self.config_background.setGeometry(0, 0, self.width(), self.height())

    def setup_ui(self):
        """Create professional project manager interface"""
        # Set transparent background
        self.setStyleSheet("background-color: transparent;")

        # Add static background image
        bg_folder = Path(__file__).resolve().parents[3] / "shared" / "essentials" / "background"
        self.config_background = StaticBackgroundImage(self, background_folder=str(bg_folder))
        self.config_background.setGeometry(0, 0, self.width(), self.height())
        self.config_background.lower()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(30, 30, 30, 30)
        layout.setSpacing(20)

        # Header with Back Button (positioned separately from title)
        header_layout = QHBoxLayout()

        back_button = ProfessionalButton("← Back to Dashboard")
        back_button.clicked.connect(self.back_to_dashboard.emit)
        header_layout.addWidget(back_button)
        header_layout.addStretch()  # Push button to left

        layout.addLayout(header_layout)

        # Centered Title (separate from back button)
        title_layout = QHBoxLayout()
        title_label = QLabel("Project Configuration")
        title_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 24, 'bold'))
        title_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title_layout.addStretch()  # Left stretch
        title_layout.addWidget(title_label)
        self.project_name_label = QLabel()
        self.project_name_label.setTextFormat(Qt.TextFormat.PlainText)
        self.project_name_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}")
        title_layout.addWidget(self.project_name_label)
        title_layout.addStretch()  # Right stretch - now truly centered

        layout.addLayout(title_layout)

        # Main Configuration Area (Scroll Area for full content) - TRANSPARENT
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.viewport().setStyleSheet("background-color: transparent;")
        scroll_area.setStyleSheet(f"""
            QScrollArea {{
                background-color: transparent;
                border: none;
            }}
            QScrollBar:vertical {{
                background-color: rgba(30, 41, 59, 0.3);
                width: 12px;
                border-radius: 6px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                border-radius: 6px;
                min-height: 20px;
            }}
        """)

        config_widget = QWidget()
        config_widget.setStyleSheet("background-color: transparent;")

        config_layout = QVBoxLayout(config_widget)
        config_layout.setSpacing(25)

        # Create main horizontal layout with left panel and content area
        main_horizontal = QHBoxLayout()

        # LEFT NAVIGATION PANEL (using dashboard styling)
        left_panel = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.QUANTUM_GREEN))
        left_panel.setFixedWidth(360)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(20, 20, 20, 20)
        left_layout.setSpacing(25)

        # Dataset Types Section with glow effect
        dataset_section_title = GlowTextLabel("Dataset Types", font_size=29)
        left_layout.addWidget(dataset_section_title)

        # Dataset Type List with glassmorphic styling
        self.dataset_list = QListWidget()
        self.dataset_list.setMinimumHeight(400)
        self.dataset_list.setStyleSheet(f"""
            QListWidget {{
                background-color: rgba(30, 41, 59, 0.2);
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                color: {TruScoreTheme.GHOST_WHITE};
                padding: 5px;
            }}
            QListWidget::item {{
                padding: 12px;
                border-radius: 6px;
                margin: 2px;
                background-color: rgba(30, 41, 59, 0.3);
            }}
            QListWidget::item:hover {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
            }}
            QListWidget::item:selected {{
                background-color: {TruScoreTheme.NEON_CYAN};
                color: {TruScoreTheme.VOID_BLACK};
                font-weight: bold;
            }}
        """)
        left_layout.addWidget(self.dataset_list)

        left_layout.addStretch()

        # Pipeline Section with glow effect
        pipeline_section_title = GlowTextLabel("Training Pipelines", font_size=29)
        left_layout.addWidget(pipeline_section_title)

        # Pipeline List with glassmorphic styling
        self.pipeline_list = QListWidget()
        self.pipeline_list.setMinimumHeight(200)
        self.pipeline_list.setStyleSheet(f"""
            QListWidget {{
                background-color: rgba(30, 41, 59, 0.2);
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                color: {TruScoreTheme.GHOST_WHITE};
                padding: 5px;
            }}
            QListWidget::item {{
                padding: 12px;
                border-radius: 6px;
                margin: 2px;
                background-color: rgba(30, 41, 59, 0.3);
            }}
            QListWidget::item:hover {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
            }}
            QListWidget::item:selected {{
                background-color: {TruScoreTheme.NEON_CYAN};
                color: {TruScoreTheme.VOID_BLACK};
                font-weight: bold;
            }}
        """)
        left_layout.addWidget(self.pipeline_list)

        # MAIN CONTENT AREA
        content_area = QVBoxLayout()

        # Dataset Details Section (Top)
        self.dataset_details_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.NEON_CYAN))
        dataset_details_layout = QVBoxLayout(self.dataset_details_frame)
        dataset_details_layout.setContentsMargins(25, 20, 25, 20)

        self.dataset_details_title = QLabel("Select a dataset type from the left panel")
        self.dataset_details_title.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12, 'bold'))
        self.dataset_details_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        dataset_details_layout.addWidget(self.dataset_details_title)

        self.dataset_details_content = QLabel("Dataset details will appear here...")
        self.dataset_details_content.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12))
        self.dataset_details_content.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-top: 10px;")
        self.dataset_details_content.setWordWrap(True)
        dataset_details_layout.addWidget(self.dataset_details_content)

        content_area.addWidget(self.dataset_details_frame)

        # Pipeline Details Section (Bottom)
        self.pipeline_details_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        pipeline_details_layout = QVBoxLayout(self.pipeline_details_frame)
        pipeline_details_layout.setContentsMargins(25, 20, 25, 20)

        self.pipeline_details_title = QLabel("Select a training pipeline from the left panel")
        self.pipeline_details_title.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12, 'bold'))
        self.pipeline_details_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        pipeline_details_layout.addWidget(self.pipeline_details_title)

        self.pipeline_details_content = QScrollArea()
        self.pipeline_details_content.viewport().setStyleSheet("background-color: transparent;")
        self.pipeline_details_content.setStyleSheet(f"""
            QScrollArea {{
                background-color: transparent;
                border: 1px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 6px;
            }}
        """)
        self.pipeline_details_content.setWidgetResizable(True)
        self.pipeline_details_content.setMinimumHeight(300)

        self.pipeline_details_widget = QWidget()
        self.pipeline_details_widget.setStyleSheet("background-color: transparent;")
        self.pipeline_details_layout = QVBoxLayout(self.pipeline_details_widget)

        initial_label = QLabel("Pipeline technical details will appear here...")
        initial_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; padding: 20px;")
        initial_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pipeline_details_layout.addWidget(initial_label)

        self.pipeline_details_content.setWidget(self.pipeline_details_widget)
        pipeline_details_layout.addWidget(self.pipeline_details_content)

        content_area.addWidget(self.pipeline_details_frame)

        # Add to main horizontal layout
        main_horizontal.addWidget(left_panel)
        main_horizontal.addLayout(content_area)

        config_layout.addLayout(main_horizontal)

        # Initialize the selection system
        self.setup_selection_system()

        # Create Project Button
        create_button = ProfessionalButton("Create Enterprise Project", primary=True)
        create_button.setFixedHeight(50)
        create_button.clicked.connect(self.handle_create_project)
        config_layout.addWidget(create_button)

        scroll_area.setWidget(config_widget)
        layout.addWidget(scroll_area)

        self.logger.info("Project Manager view initialized successfully")

    def handle_create_project(self):
        """Handle project creation with sophisticated configuration"""
        self.logger.info("Creating new enterprise project with smart configuration")

        # Get selected dataset type and pipeline from the new list system
        dataset_info = self.dataset_types.get(self.selected_dataset_type)
        pipeline_info = self.pipelines.get(self.selected_pipeline)
        if (not self.project_name or not dataset_info or not pipeline_info
                or pipeline_info.name not in dataset_info.compatible_pipelines):
            # Show professional error message
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Configuration Required",
                "Please select both a dataset type and training pipeline before creating the project."
            )
            return

        cap = self.handoffs.get((self.selected_dataset_type, pipeline_info.name))

        # Create professional project configuration using the REAL project name
        project_config = ProjectConfig(
            name=self.project_name,
            description=f"Professional AI dataset for {dataset_info.description}",
            dataset_type=self.selected_dataset_type,
            pipeline=pipeline_info.name,
            model_architecture=pipeline_info.model_architecture,
            batch_size=pipeline_info.recommended_batch,
            quality_threshold=85.0,
            export_format=pipeline_info.preferred_format,
            created_date=datetime.now().isoformat(),
            requirements=self.selected_requirements,
            model_key=cap.model_key if cap else "",
            project_path=Path(f"./projects/{self.project_name.replace(' ', '_')}")
        )

        self.logger.info(f"Created project: {project_config.name}")
        self.logger.info(f"Architecture: {project_config.model_architecture}")

        self.project_created.emit(project_config)

    def setup_selection_system(self):
        """Initialize the dataset and pipeline selection system"""
        # Import the components to get the data
        from modules.dataset_studio.components.professional_dataset_selector import ProfessionalDatasetSelector
        from modules.dataset_studio.components.pipeline_compatibility_engine import SmartPipelineSelector

        # Create temporary instances to get the data
        temp_dataset_selector = ProfessionalDatasetSelector()
        temp_pipeline_selector = SmartPipelineSelector()

        # Populate dataset types
        for key, dataset_info in temp_dataset_selector.dataset_types.items():
            item = QListWidgetItem(dataset_info.name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.dataset_list.addItem(item)

        # Populate pipelines
        for key, pipeline_info in temp_pipeline_selector.pipelines.items():
            item = QListWidgetItem(pipeline_info.name)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.pipeline_list.addItem(item)

        # Connect selection signals
        self.dataset_list.itemClicked.connect(self.on_dataset_selected)
        self.pipeline_list.itemClicked.connect(self.on_pipeline_selected)

        # Store the data for later use
        self.dataset_types = temp_dataset_selector.dataset_types
        self.pipelines = temp_pipeline_selector.pipelines

        # Track selections
        self.selected_dataset_type = None
        self.selected_pipeline = None

    def on_dataset_selected(self, item):
        """Handle dataset type selection from left panel"""
        dataset_key = item.data(Qt.ItemDataRole.UserRole)
        dataset_info = self.dataset_types.get(dataset_key)

        if dataset_info:
            if self.selected_dataset_type != dataset_key:
                self.selected_pipeline = None
                self.pipeline_list.clearSelection()
                self.clear_pipeline_details()
            self.selected_dataset_type = dataset_key

            self.show_requirements(dataset_info, self.pipelines.get(self.selected_pipeline))
            # Filter compatible pipelines
            self.filter_compatible_pipelines(dataset_info.compatible_pipelines)

            self.guru.absorb_dataset_event('dataset_type_selected', {
                'dataset_type': dataset_key,
                'dataset_name': dataset_info.name,
                'dataset_category': dataset_info.category,
                'difficulty_level': dataset_info.difficulty_level,
                'accuracy_target': dataset_info.accuracy_target,
                'metadata': {
                    'compatible_pipelines_count': len(dataset_info.compatible_pipelines),
                    'user_workflow': 'configuration→dataset_selection'
                }
            })
            self.logger.info(f"Dataset type selected: {dataset_info.name}")

    def show_requirements(self, dataset_info, pipeline_info=None):
        model = PIPELINES[pipeline_info.name] if pipeline_info and (dataset_info.key, pipeline_info.name) in self.handoffs else {}
        self.selected_requirements = list(model.get("requirements", dataset_info.requirements))
        self.dataset_details_title.setText(dataset_info.name)

        details_text = f"""
        <b>Category:</b> {dataset_info.category}<br>
        <b>Description:</b> {dataset_info.description}<br><br>
        <b>Accuracy Target:</b> {dataset_info.accuracy_target}<br>
        <b>Difficulty:</b> {dataset_info.difficulty_level}<br>
        <b>Estimated Training Time:</b> {dataset_info.estimated_time}<br><br>
        <b>Requirements:</b><br>
        """ + "<br>".join([f"• {req}" for req in self.selected_requirements])

        self.dataset_details_content.setText(details_text)

    def on_pipeline_selected(self, item):
        """Handle pipeline selection from left panel"""
        pipeline_key = item.data(Qt.ItemDataRole.UserRole)
        pipeline_info = self.pipelines.get(pipeline_key)

        if pipeline_info and not item.isHidden():
            self.selected_pipeline = pipeline_key

            if self.selected_dataset_type:
                self.show_requirements(self.dataset_types[self.selected_dataset_type], pipeline_info)
            # Update pipeline details with rich content
            self.update_pipeline_details_display(pipeline_info)

            # GURU ABSORPTION: Pipeline Selection Event
            self.guru.absorb_dataset_event('pipeline_selected', {
                'pipeline_key': pipeline_key,
                'pipeline_name': pipeline_info.name,
                'model_architecture': pipeline_info.model_architecture,
                'framework': pipeline_info.framework,
                'accuracy': pipeline_info.accuracy,
                'recommended_batch': pipeline_info.recommended_batch,
                'metadata': {
                    'training_time': pipeline_info.training_time,
                    'hardware_requirements': pipeline_info.hardware_req,
                    'precision_level': pipeline_info.precision_level,
                    'user_workflow': 'configuration→pipeline_selection'
                }
            })

            self.logger.info(f"Pipeline selected: {pipeline_info.name}")

    def filter_compatible_pipelines(self, compatible_pipelines):
        """Filter pipeline list to show only compatible ones"""
        for i in range(self.pipeline_list.count()):
            item = self.pipeline_list.item(i)
            pipeline_key = item.data(Qt.ItemDataRole.UserRole)
            pipeline_info = self.pipelines.get(pipeline_key)

            if pipeline_info and pipeline_info.name in compatible_pipelines:
                item.setHidden(False)
                item.setForeground(QColor(TruScoreTheme.GHOST_WHITE))
            else:
                item.setHidden(True)

    def clear_pipeline_details(self):
        # Clear existing content completely (including stretch items)
        while self.pipeline_details_layout.count():
            child = self.pipeline_details_layout.takeAt(0)
            if child.widget():
                child.widget().setParent(None)
            elif child.spacerItem():
                # Remove spacer items too
                del child

    def update_pipeline_details_display(self, pipeline_info):
        self.clear_pipeline_details()
        # Pipeline title
        title_label = QLabel(pipeline_info.name)
        title_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 16, 'bold'))
        title_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 15px;")
        self.pipeline_details_layout.addWidget(title_label)

        cap = self.handoffs.get((self.selected_dataset_type, pipeline_info.name))
        if cap:
            status = ("Implemented · reviewed masks to Phoenix Queue" if cap.model_key == "dual_contour_unet"
                      else "Implemented · two-class boxes to Phoenix Trainer or Queue")
        else:
            status = "Research proposal · no Phoenix handoff for this pairing"
        status_label = QLabel(status)
        status_label.setWordWrap(True)
        status_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}")
        self.pipeline_details_layout.addWidget(status_label)

        # Description
        desc_label = QLabel(pipeline_info.description)
        desc_label.setToolTip("Catalog goals and technical descriptions are not benchmark results.")
        desc_label.setWordWrap(True)
        desc_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-bottom: 15px;")
        self.pipeline_details_layout.addWidget(desc_label)

        outcome = QLabel(f"Expected output · {pipeline_info.output_type}")
        outcome.setWordWrap(True)
        outcome.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}")
        self.pipeline_details_layout.addWidget(outcome)

        # Architecture details with glassmorphic frame
        arch_frame = GlassmorphicFrame(accent_color=QColor(TruScoreTheme.PLASMA_BLUE), border_radius=8)
        arch_frame.setStyleSheet(f"""
            QFrame {{
                padding: 15px;
                margin: 10px 0px;
            }}
        """)
        arch_layout = QVBoxLayout(arch_frame)

        arch_title = QLabel("Model Architecture")
        arch_title.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 14, 'bold'))
        arch_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN};")
        arch_layout.addWidget(arch_title)

        arch_details = QLabel(f"Architecture: {pipeline_info.model_architecture}")
        arch_details.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin-top: 5px;")
        arch_layout.addWidget(arch_details)

        self.pipeline_details_layout.addWidget(arch_frame)

        # Performance specs
        perf_label = QLabel(f"Unverified target: {pipeline_info.accuracy} | Precision: {pipeline_info.precision_level} | Batch Size: {pipeline_info.recommended_batch or 'Not specified'}")
        perf_label.setWordWrap(True)
        perf_label.setStyleSheet(f"color: {TruScoreTheme.PLASMA_BLUE}; margin: 10px 0px;")
        self.pipeline_details_layout.addWidget(perf_label)

        # Additional details
        details_label = QLabel(f"Framework: {pipeline_info.framework} | Training Time: {pipeline_info.training_time} | Hardware: {pipeline_info.hardware_req}")
        details_label.setWordWrap(True)
        details_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; margin: 5px 0px;")
        self.pipeline_details_layout.addWidget(details_label)

        # Required formats with transparent background
        formats_label = QLabel(f"Required Formats: {', '.join(pipeline_info.required_label_formats)}")
        formats_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-top: 8px; padding: 8px; background-color: rgba(30, 41, 59, 0.3); border: 1px solid {TruScoreTheme.NEON_CYAN}; border-radius: 4px;")
        formats_label.setWordWrap(True)
        self.pipeline_details_layout.addWidget(formats_label)

        self.pipeline_details_layout.addStretch()

    def set_project_name(self, project_name: str):
        """Set the project name from the dashboard"""
        self.project_name = project_name
        self.project_name_label.setText(project_name)
        self.logger.info(f"Project name set to: {project_name}")
