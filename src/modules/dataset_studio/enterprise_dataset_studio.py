#!/usr/bin/env python3
"""Standalone Dataset Studio process and stacked page navigation."""
import json
import os
from pathlib import Path
import sys

# Ensure project root/src on path before TruScore imports
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = CURRENT_FILE.parents[3]  # /home/.../Vanguard
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

# Default to wayland (since your environment is Wayland); users can still override QT_QPA_PLATFORM externally.
os.environ.setdefault('QT_QPA_PLATFORM', 'wayland')
from PyQt6.QtWidgets import QApplication, QMainWindow, QStackedWidget, QVBoxLayout, QWidget
from shared.essentials.truscore_logging import setup_truscore_logging, log_component_status
from shared.essentials.truscore_theme import TruScoreTheme
from shared.guru_system.guru_dispatcher import get_global_guru
from modules.dataset_studio.dataset_workspace import DatasetStudioView
from modules.dataset_studio.project_management.project_manager import ProjectConfig, ProjectManager
from modules.dataset_studio.project_management.project_creation_dialog import ProjectCreationDialog as ProjectManagerView
from modules.dataset_studio.project_management.project_dashboard import ProjectDashboard as DashboardView


class EnterpriseDatasetStudio(QMainWindow):
    """Main Enterprise Dataset Studio - Single Window Professional Experience"""

    def __init__(self, projects_dir=None):
        super().__init__()
        self.logger = setup_truscore_logging("DatasetStudio.Main", "dataset_studio.log")

        # Initialize Guru Event Dispatcher for continuous learning
        self.guru = get_global_guru()
        self.project_manager = ProjectManager(self.logger, self.guru, projects_dir)
        self.logger.info("Dataset Studio: Guru integration initialized")

        self.setup_window()
        self.setup_ui()
        self.setup_professional_styling()

    def setup_window(self):
        """Configure main window properties"""
        self.setWindowTitle("TruScore Dataset Studio - Enterprise Edition")
        self.setGeometry(100, 100, 1200, 1200)  # Professional full-height for 1440p displays
        self.setMinimumSize(1000, 700)

        # Set window icon (if available)
        # self.setWindowIcon(QIcon("path/to/truscore_icon.png"))

    def setup_ui(self):
        """Create main UI structure"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)

        # Main layout
        layout = QVBoxLayout(central_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # Stacked widget for seamless view transitions
        self.stacked_widget = QStackedWidget()
        layout.addWidget(self.stacked_widget)

        # Create views
        self.dashboard_view = DashboardView(self)
        self.project_manager_view = ProjectManagerView()

        # Add views to stack
        self.stacked_widget.addWidget(self.dashboard_view)
        self.stacked_widget.addWidget(self.project_manager_view)

        # Connect signals
        self.dashboard_view.create_project_requested.connect(self.show_project_manager)
        self.dashboard_view.load_project_requested.connect(self.load_existing_project)
        self.project_manager_view.back_to_dashboard.connect(self.show_dashboard)
        self.project_manager_view.project_created.connect(self.show_dataset_studio)

        # Start with dashboard
        self.stacked_widget.setCurrentWidget(self.dashboard_view)

        self.logger.info("Main UI setup completed")

    def setup_professional_styling(self):
        """Apply enterprise-grade styling to main window"""
        self.setStyleSheet(f"""
            QMainWindow {{
                background: qlineargradient(
                    x1: 0, y1: 0, x2: 1, y2: 1,
                    stop: 0 {TruScoreTheme.QUANTUM_DARK},
                    stop: 0.5 {TruScoreTheme.VOID_BLACK},
                    stop: 1 {TruScoreTheme.QUANTUM_DARK}
                );
            }}
        """)

    def show_dashboard(self):
        """Show dashboard view with professional transition"""
        self.logger.info("Transitioning to dashboard view")
        # Refresh recent projects when returning to dashboard
        self.update_recent_projects()
        self.stacked_widget.setCurrentWidget(self.dashboard_view)
        log_component_status("Dashboard View", True)

    def show_project_manager(self, project_name: str):
        """Show project manager view with project name"""
        self.logger.info(f"Transitioning to project manager view for project: {project_name}")

        # Store the project name for later use
        self.current_project_name = project_name
        self.project_manager_view.set_project_name(project_name)

        self.stacked_widget.setCurrentWidget(self.project_manager_view)
        log_component_status("Project Manager", True)

    def show_dataset_studio(self, project_config: ProjectConfig, restored_data=None):
        """Show dataset studio with project configuration"""
        self.logger.info(f"Transitioning to dataset studio for project: {project_config.name}")

        # Save project data when entering dataset studio (for new projects)
        if restored_data is None:
            try:
                self.save_project_data(project_config)
            except (ValueError, OSError) as error:
                from PyQt6.QtWidgets import QMessageBox
                QMessageBox.warning(self, "Project not created", str(error))
                return

        # Check if dataset studio view already exists to prevent duplicates
        if hasattr(self, 'dataset_studio_view'):
            # Remove existing dataset studio view to prevent accumulation
            self.stacked_widget.removeWidget(self.dataset_studio_view)
            self.dataset_studio_view.deleteLater()

        # Create new dataset studio view with project config
        self.dataset_studio_view = DatasetStudioView(project_config, restored_data=restored_data, project_manager=self.project_manager)
        self.dataset_studio_view.back_to_dashboard.connect(self.show_dashboard)

        # Add to stack and show
        self.stacked_widget.addWidget(self.dataset_studio_view)
        self.stacked_widget.setCurrentWidget(self.dataset_studio_view)

        # Dataset Studio view loaded - no duplicate status message needed

    def load_existing_project(self, project_path: str):
        """Load existing project and go directly to dataset studio"""
        self.logger.info(f"Loading existing project: {project_path}")

        try:
            project_config, project_data = self.project_manager.load_project(project_path)
            # Get data_path before showing studio
            data_path = project_data.get('data_path')

            # Show dataset studio with project config
            self.show_dataset_studio(project_config, restored_data=project_data)

            # CRITICAL: Load the actual images and labels from data directory
            if 'image_paths' in project_data or data_path:
                self.logger.info(f"Loading images and labels from: {data_path}")
                # Use QTimer to ensure dataset_studio_view is fully initialized
                from PyQt6.QtCore import QTimer
                view = self.dataset_studio_view
                QTimer.singleShot(500, lambda: self._do_load_project_data(data_path) if self.dataset_studio_view is view else None)
            else:
                self.logger.warning(f"No data_path in project or path doesn't exist: {data_path}")

        except FileNotFoundError:
            self.logger.error(f"Project file not found: {project_path}")
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Project Not Found",
                f"The selected project file could not be found:\n{project_path}"
            )
        except json.JSONDecodeError as e:
            self.logger.error(f"Invalid project file format: {e}")
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Invalid Project File",
                f"The selected file is not a valid TruScore project:\n{project_path}\n\nError: {e}"
            )
        except Exception as e:
            self.logger.error(f"Failed to load project: {e}")
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Load Error",
                f"Failed to load project:\n{e}"
            )

    def _do_load_project_data(self, data_path: str):
        """Contain restoration errors at the Qt callback boundary."""
        from PyQt6.QtWidgets import QMessageBox
        try:
            frame = self.dataset_studio_view.dataset_frame
            frame.load_project_data(data_path)
        except Exception as error:
            self.logger.exception("Project data restoration failed")
            QMessageBox.warning(self, "Project restoration blocked", str(error))


    def save_project_data(self, project_config):
        self.project_manager.save_project_data(project_config)
        self.update_recent_projects()

    def get_recent_projects(self):
        return self.project_manager.get_recent_projects()

    def update_recent_projects(self):
        """Update the recent projects display in dashboard"""
        try:
            if hasattr(self, 'dashboard_view'):
                self.dashboard_view.refresh_recent_projects()
        except Exception as e:
            self.logger.error(f"Failed to update recent projects display: {e}")


def main():
    """Launch Enterprise Dataset Studio with clean subprocess handling"""
    # Set up logging first
    logger = setup_truscore_logging("DatasetStudio.Launch", "dataset_studio.log")
    logger.info("Dataset Studio main() function called - subprocess launch")

    # Force clean QApplication creation for subprocess
    # Clear any existing instances to prevent conflicts
    app = QApplication(sys.argv)

    # Set application properties
    app.setApplicationName("TruScore Dataset Studio")
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("TruScore Professional")

    # Create and show main window
    studio = EnterpriseDatasetStudio()
    studio.show()

    log_component_status("Enterprise Dataset Studio", True)

    # Run event loop for subprocess
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
