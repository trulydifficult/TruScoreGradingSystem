"""Bind a new or restored project to the five-tab Dataset Studio workspace."""
from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QVBoxLayout, QWidget

from shared.essentials.truscore_logging import setup_truscore_logging
from .project_management.project_manager import ProjectConfig


class DatasetStudioView(QWidget):
    """5-Tab Dataset Studio - Main Dataset Management Interface"""

    back_to_dashboard = pyqtSignal()

    def __init__(self, project_config: ProjectConfig, parent=None, restored_data=None, *, project_manager):
        super().__init__(parent)
        self.restored_data = restored_data
        self.project_config = project_config
        self.project_manager = project_manager
        self.logger = setup_truscore_logging("DatasetStudio.Studio", "dataset_studio.log")
        self.setup_ui()

    def setup_ui(self):
        """Create 5-tab dataset studio interface using TruScoreDatasetFrame"""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)  # No margins for full use of space

        try:
            from .dataset_studio import TruScoreDatasetFrame

            self.logger.info("Creating TruScoreDatasetFrame...")

            # Create the rich dataset frame
            self.dataset_frame = TruScoreDatasetFrame(self)

            self.logger.info("TruScoreDatasetFrame created successfully")

            self.dataset_frame.project_manager = self.project_manager
            project_data = self.project_config.to_manifest()
            if self.restored_data is not None:
                project_data = dict(self.restored_data, _restoring=True)
            self.dataset_frame.set_project_configuration(project_data)

            layout.addWidget(self.dataset_frame)

            self.logger.info(f"Dataset Studio view initialized for project: {self.project_config.name}")

        except Exception as e:
            self.logger.error(f"CRITICAL ERROR creating dataset frame: {e}")
            import traceback
            traceback.print_exc()

            # Show error to user
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.critical(
                self,
                "Dataset Studio Error",
                f"Failed to initialize Dataset Studio:\n\n{str(e)}\n\nCheck logs for details."
            )
            raise
