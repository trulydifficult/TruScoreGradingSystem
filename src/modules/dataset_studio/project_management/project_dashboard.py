"""The standalone Studio's project name, create/load actions and recent project cards."""
from pathlib import Path
from PyQt6.QtWidgets import (
    QFrame, QGraphicsDropShadowEffect, QHBoxLayout, QLabel,
    QPushButton, QVBoxLayout, QWidget,
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from shared.essentials.truscore_logging import setup_truscore_logging
from shared.essentials.truscore_theme import TruScoreTheme
from shared.essentials.static_background import StaticBackgroundImage
from shared.essentials.enhanced_glassmorphism import GlassmorphicPanel, GlassmorphicFrame
from shared.essentials.premium_text_effects import GlowTextLabel
from shared.essentials.button_styles import (
    get_neon_glow_button_style, get_quantum_button_style, get_simple_glow_button_style,
)


class ProfessionalButton(QPushButton):
    """Enterprise-grade button with glassmorphism and animations"""

    def __init__(self, text="", parent=None, primary=False):
        super().__init__(text, parent)
        self.primary = primary
        self.setup_styling()
        self.setup_effects()

    def setup_styling(self):
        """Apply professional button styling using premium button styles"""
        # Use the correct premium button styles with real transparency
        if self.primary:
            self.setStyleSheet(get_quantum_button_style())
        else:
            self.setStyleSheet(get_neon_glow_button_style())

    def setup_effects(self):
        """Add enterprise visual effects with professional polish"""
        # Professional drop shadow effect for buttons
        shadow_effect = QGraphicsDropShadowEffect()
        shadow_effect.setBlurRadius(8)   # Moderate blur for buttons
        shadow_effect.setColor(QColor(TruScoreTheme.VOID_BLACK))
        shadow_effect.setOffset(0, 2)    # Subtle offset for depth
        self.setGraphicsEffect(shadow_effect)


class ProjectDashboard(QWidget):
    """Professional Dashboard View - Project Selection Interface"""

    create_project_requested = pyqtSignal(str)  # project_name
    load_project_requested = pyqtSignal(str)  # project_path

    def __init__(self, parent=None):
        super().__init__(parent)
        self.logger = setup_truscore_logging("DatasetStudio.Dashboard", "dataset_studio.log")
        self.selected_project_path = None
        self.main_window = parent  # Store reference to main window
        self.setup_ui()

    def setup_ui(self):
        """Create professional dashboard interface"""
        # Add static background image (random from shared/essentials/background folder)
        bg_folder = Path(__file__).resolve().parents[3] / "shared" / "essentials" / "background"
        self.background = StaticBackgroundImage(self, background_folder=str(bg_folder))
        self.background.setGeometry(0, 0, self.width(), self.height())
        self.background.lower()  # Send to back

        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        layout.setSpacing(30)

        # Set transparent background so static background shows through
        self.setStyleSheet("ProjectDashboard { background-color: transparent; }")

        # Header Section with REAL Glassmorphism
        header_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.NEON_CYAN))
        header_layout = QVBoxLayout(header_frame)
        header_layout.setContentsMargins(30, 20, 30, 20)

        # Main Title
        title_label = QLabel("TruScore Dataset Studio")
        title_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 28))
        title_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE};")
        title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(title_label)

        # Subtitle
        subtitle_label = QLabel("Enterprise-Grade AI Dataset Creation Platform")
        subtitle_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 16))
        subtitle_label.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-top: 5px;")
        subtitle_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        header_layout.addWidget(subtitle_label)

        layout.addWidget(header_frame)

        # Project Name Input Section
        name_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.QUANTUM_GREEN))
        name_layout = QVBoxLayout(name_frame)
        name_layout.setContentsMargins(30, 20, 30, 20)

        # Project Name Label
        name_title = QLabel("Project Name")
        name_title.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 18, 'bold'))
        name_title.setStyleSheet(f"color: {TruScoreTheme.NEON_CYAN}; margin-bottom: 10px;")
        name_layout.addWidget(name_title)

        # Project Name Input Field with glassmorphic transparency
        from PyQt6.QtWidgets import QLineEdit
        self.project_name_input = QLineEdit()
        self.project_name_input.setPlaceholderText("Enter your dataset project name (e.g., 'Card Border Detection v1.0')")
        self.project_name_input.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 14))
        self.project_name_input.setStyleSheet(f"""
            QLineEdit {{
                background-color: rgba(30, 41, 59, 0.3);
                border: 2px solid {TruScoreTheme.PLASMA_BLUE};
                border-radius: 8px;
                padding: 12px 15px;
                color: {TruScoreTheme.GHOST_WHITE};
                font-size: 14px;
            }}
            QLineEdit:focus {{
                border-color: {TruScoreTheme.NEON_CYAN};
                background-color: rgba(30, 41, 59, 0.5);
            }}
            QLineEdit::placeholder {{
                color: {TruScoreTheme.NEURAL_GRAY};
            }}
        """)
        name_layout.addWidget(self.project_name_input)

        layout.addWidget(name_frame)

        # Action Cards Section
        cards_frame = QFrame()
        cards_layout = QHBoxLayout(cards_frame)
        cards_layout.setSpacing(30)

        # Create New Project Card
        create_card = self.create_action_card(
            "Create New Project",
            "Start a new dataset creation project with\nadvanced AI model configuration",
            "",
            True
        )
        create_card.clicked.connect(self.handle_create_project_click)
        cards_layout.addWidget(create_card)

        # Load Existing Project Card
        load_card = self.create_action_card(
            "Load Existing Project",
            "Continue working on an existing\ndataset creation project",
            "",
            False
        )
        load_card.clicked.connect(self.handle_load_project)
        cards_layout.addWidget(load_card)

        layout.addWidget(cards_frame)

        # Recent Projects Section
        self.recent_frame = GlassmorphicPanel(self, accent_color=QColor(TruScoreTheme.PLASMA_BLUE))
        self.recent_layout = QVBoxLayout(self.recent_frame)
        self.recent_layout.setContentsMargins(20, 15, 20, 15)

        # Recent projects header with glow effect
        recent_title = GlowTextLabel("Recent Projects")
        recent_title.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 18, 'bold'))
        self.recent_layout.addWidget(recent_title)

        # Recent projects scrollable list (ALL projects, not just 5!)
        from PyQt6.QtWidgets import QScrollArea

        self.projects_scroll_area = QScrollArea()
        self.projects_scroll_area.setWidgetResizable(True)
        self.projects_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.projects_scroll_area.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Make viewport transparent too!
        self.projects_scroll_area.viewport().setStyleSheet("background-color: transparent;")

        self.projects_scroll_area.setStyleSheet(f"""
            QScrollArea {{
                border: none;
                background-color: transparent;
            }}
            QScrollBar:vertical {{
                background-color: {TruScoreTheme.NEURAL_GRAY};
                width: 12px;
                border-radius: 6px;
            }}
            QScrollBar::handle:vertical {{
                background-color: {TruScoreTheme.PLASMA_BLUE};
                border-radius: 6px;
                min-height: 20px;
            }}
        """)

        self.recent_projects_widget = QWidget()
        self.recent_projects_widget.setStyleSheet("background-color: transparent;")
        self.recent_projects_layout = QVBoxLayout(self.recent_projects_widget)
        self.recent_projects_layout.setSpacing(5)

        self.projects_scroll_area.setWidget(self.recent_projects_widget)
        self.recent_layout.addWidget(self.projects_scroll_area)

        # Load recent projects on startup
        self.refresh_recent_projects()

        layout.addWidget(self.recent_frame)

        # Status Bar
        status_frame = QFrame()
        status_layout = QHBoxLayout(status_frame)

        status_label = QLabel("TruScore Dataset Studio: Ready")
        status_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12))
        status_label.setStyleSheet(f"color: {TruScoreTheme.QUANTUM_GREEN}; padding: 10px;")
        status_layout.addWidget(status_label)

        layout.addWidget(status_frame)

        self.logger.info("Dashboard view initialized successfully")

    def resizeEvent(self, event):
        """Handle window resize to update background"""
        super().resizeEvent(event)
        if hasattr(self, 'background'):
            self.background.setGeometry(0, 0, self.width(), self.height())

    def refresh_recent_projects(self):
        """Refresh the recent projects display with ALL projects"""
        try:
            # Clear existing projects
            while self.recent_projects_layout.count():
                child = self.recent_projects_layout.takeAt(0)
                if child.widget():
                    child.widget().deleteLater()


            all_projects = self.main_window.get_recent_projects() if self.main_window else []
            if all_projects:
                # Display each project with enhanced info
                for project in all_projects:
                    # Create project frame with glassmorphism
                    # Status color coding
                    status_colors = {
                        "Exported": TruScoreTheme.QUANTUM_GREEN,
                        "In Progress": TruScoreTheme.PLASMA_BLUE,
                        "Created": TruScoreTheme.NEON_CYAN,
                        "Unknown": TruScoreTheme.NEURAL_GRAY
                    }
                    status_color = status_colors.get(project['status'], TruScoreTheme.NEURAL_GRAY)

                    project_frame = GlassmorphicFrame(accent_color=QColor(status_color), border_radius=10)
                    project_frame.setFixedHeight(80)
                    project_frame.setCursor(Qt.CursorShape.PointingHandCursor)

                    # Project layout
                    project_layout = QHBoxLayout(project_frame)
                    project_layout.setContentsMargins(12, 12, 12, 12)

                    # Left side - Project info
                    info_layout = QVBoxLayout()
                    info_layout.setSpacing(2)

                    # Project name and status
                    name_status_layout = QHBoxLayout()

                    name_label = QLabel(project['name'])
                    name_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12, 'bold'))
                    name_label.setFixedHeight(28)
                    name_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    name_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; border: none;")
                    name_status_layout.addWidget(name_label)

                    name_status_layout.addStretch()

                    status_label = QLabel(project['status'])
                    status_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 9, 'bold'))
                    status_label.setFixedHeight(22)
                    status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    status_label.setStyleSheet(f"color: {status_color}; border: none; padding: 2px 6px; background-color: {TruScoreTheme.VOID_BLACK}; border-radius: 3px;")
                    name_status_layout.addWidget(status_label)

                    info_layout.addLayout(name_status_layout)

                    # Add spacer between name and details
                    info_layout.addSpacing(8)

                    # Project details
                    details = f"{project['dataset_type']} • {project['pipeline'][:40]}{'...' if len(project['pipeline']) > 40 else ''}"
                    details_label = QLabel(details)
                    details_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 10))
                    details_label.setFixedHeight(20)
                    details_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    details_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; border: none;")
                    info_layout.addWidget(details_label)

                    # Last modified
                    modified_label = QLabel(f"Modified: {project['file_modified']}")
                    modified_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 9))
                    modified_label.setFixedHeight(18)
                    modified_label.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    modified_label.setStyleSheet(f"color: {TruScoreTheme.GHOST_WHITE}; border: none;")
                    info_layout.addWidget(modified_label)

                    project_layout.addLayout(info_layout)

                    # Right side - Delete button with premium style
                    delete_button = QPushButton("DELETE")
                    delete_button.setFixedSize(80, 30)
                    delete_button.setStyleSheet(get_simple_glow_button_style(color=TruScoreTheme.ERROR_RED))
                    delete_button.clicked.connect(lambda checked, p=project: self.delete_project(p))
                    project_layout.addWidget(delete_button)

                    # Store project path in frame for selection tracking
                    project_frame.project_path = project['path']

                    # Make entire frame clickable to select (not load)
                    def make_frame_clickable(frame, p):
                        def mousePressEvent(event):
                            if event.button() == Qt.MouseButton.LeftButton:
                                # Ignore clicks on delete button
                                if event.position().x() < frame.width() - 100:
                                    # Select the project (highlight it)
                                    self.select_project(p)
                        frame.mousePressEvent = mousePressEvent

                    make_frame_clickable(project_frame, project)

                    self.recent_projects_layout.addWidget(project_frame)

                # Add stretch to keep projects at top
                self.recent_projects_layout.addStretch()

            else:
                # Show "no projects" message
                no_projects_label = QLabel("No projects found\n\nCreate your first dataset project using\n'Create New Project' above!")
                no_projects_label.setFont(TruScoreTheme.get_font(TruScoreTheme.FONT_FAMILY, 12))
                no_projects_label.setStyleSheet(f"color: {TruScoreTheme.NEURAL_GRAY}; padding: 40px; text-align: center;")
                no_projects_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self.recent_projects_layout.addWidget(no_projects_label)

        except Exception as e:
            self.logger.error(f"Failed to refresh recent projects: {e}")

    def create_action_card(self, title: str, description: str, icon: str, primary: bool = False) -> ProfessionalButton:
        """Create professional action card with premium button styling"""
        card = ProfessionalButton(primary=primary)
        card.setFixedSize(300, 120)
        card.setFont(QFont("Permanent Marker", 11))

        # Use premium button styles (already applied in ProfessionalButton)
        # Set the text content - let Qt handle centering
        card.setText(f"{title}\n\n{description}")

        return card

    def handle_create_project_click(self):
        """Handle create project button click with name validation"""
        project_name = self.project_name_input.text().strip()

        if not project_name:
            # Show error if no name entered
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Project Name Required",
                "Please enter a project name before creating a new dataset project."
            )
            return

        # Validate name is reasonable (not too short/long)
        if len(project_name) < 3:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Invalid Project Name",
                "Project name must be at least 3 characters long."
            )
            return

        if len(project_name) > 100:
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(
                self,
                "Invalid Project Name",
                "Project name must be less than 100 characters long."
            )
            return

        # Store the project name and proceed
        self.project_name = project_name
        self.logger.info(f"Creating new project: {project_name}")
        self.create_project_requested.emit(project_name)

    def handle_load_project(self):
        """Handle load existing project - use selected project or open file browser"""
        self.logger.info("Load project requested")

        try:
            # Check if a project was selected from the recent projects list
            if self.selected_project_path:
                self.logger.info(f"Loading selected project: {self.selected_project_path}")
                self.load_project_requested.emit(self.selected_project_path)
                self.selected_project_path = None
                return

            # No project selected, open file browser
            from shared.essentials.modern_file_browser import ModernFileBrowser

            # Create projects directory if it doesn't exist (in dataset_creator folder!)
            projects_dir = self.main_window.project_manager.projects_dir
            projects_dir.mkdir(exist_ok=True)

            file_browser = ModernFileBrowser(
                parent=self,
                title="Load Existing Dataset Project",
                initial_dir=str(projects_dir),
                file_type="all"  # Allow all files since we want .json files
            )

            if file_browser.exec():
                selected_files = file_browser.selected_files
                if selected_files:
                    project_file = selected_files[0]
                    self.logger.info(f"Selected project file: {project_file}")
                    self.load_project_requested.emit(project_file)
                else:
                    self.logger.info("No project file selected")
            else:
                self.logger.info("Load project cancelled by user")

        except Exception as e:
            self.logger.error(f"Failed to open project browser: {e}")
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to open project browser: {e}"
            )

    def select_project(self, project):
        """Select a project (highlight it) for loading"""
        try:
            # Store selected project path for "Load Existing Project" button
            self.selected_project_path = project['path']
            self.logger.info(f"Selected project: {project['name']}")

            # Visual feedback - highlight selected project frame
            # Find all project frames and update their styles
            for i in range(self.recent_projects_layout.count()):
                item = self.recent_projects_layout.itemAt(i)
                if item and item.widget() and isinstance(item.widget(), QFrame):
                    frame = item.widget()
                    # Check if this is the selected project by comparing stored data
                    if hasattr(frame, 'project_path') and frame.project_path == project['path']:
                        # Selected - bright border
                        frame.setStyleSheet("""
                            QFrame {{
                                background-color: {QUANTUM_DARK};
                                border: 3px solid {PLASMA_BLUE};
                                border-radius: 8px;
                                margin: 2px;
                            }}
                        """)
                    else:
                        # Not selected - restore original style based on status
                        status_colors = {
                            "Exported": TruScoreTheme.QUANTUM_GREEN,
                            "In Progress": TruScoreTheme.PLASMA_BLUE,
                            "Created": TruScoreTheme.NEON_CYAN,
                            "Unknown": TruScoreTheme.NEURAL_GRAY
                        }
                        status_color = status_colors.get(project.get('status', 'Unknown'), TruScoreTheme.NEURAL_GRAY)
                        frame.setStyleSheet("""
                            QFrame {{
                                background-color: {QUANTUM_DARK};
                                border: 2px solid {status_color};
                                border-radius: 8px;
                                margin: 2px;
                            }}
                            QFrame:hover {{
                                background-color: {NEURAL_GRAY};
                                border-color: {GHOST_WHITE};
                            }}
                        """)

        except Exception as e:
            self.logger.error(f"Error selecting project: {e}")

    def delete_project(self, project):
        """Delete a project with confirmation"""
        try:
            from PyQt6.QtWidgets import QMessageBox

            # Confirmation dialog
            reply = QMessageBox.question(
                self,
                "Delete Project",
                f"Are you sure you want to delete the project '{project['name']}'?\n\n"
                f"This will permanently delete:\n"
                f"- Project configuration file\n"
                f"- All associated data\n\n"
                f"This action cannot be undone!",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No
            )

            if reply == QMessageBox.StandardButton.Yes:
                # Delete the project directory
                project_path = Path(project['path'])
                project_dir = project_path.parent

                if project_dir.exists():
                    self.main_window.project_manager.delete_project(project_path)
                    self.logger.info(f"Deleted project: {project['name']} at {project_dir}")

                    # Show success message BEFORE refresh
                    QMessageBox.information(
                        self,
                        "Project Deleted",
                        f"Project '{project['name']}' has been successfully deleted."
                    )

                    # Force Qt to process pending events
                    from PyQt6.QtWidgets import QApplication
                    QApplication.processEvents()

                    # Refresh the recent projects list
                    self.refresh_recent_projects()

                    # Force widget updates
                    self.update()
                    QApplication.processEvents()
                else:
                    self.logger.warning(f"Project directory not found: {project_dir}")

        except Exception as e:
            self.logger.error(f"Error deleting project: {e}")
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to delete project: {e}"
            )
