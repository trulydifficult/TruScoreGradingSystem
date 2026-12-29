"""Studio project configuration, persistence and recent-project discovery."""
from dataclasses import asdict, dataclass, field
from datetime import datetime
import json
import os
import shutil
import tempfile
from pathlib import Path

@dataclass
class ProjectConfig:
    """Professional project configuration data structure"""
    name: str
    description: str
    dataset_type: str
    pipeline: str
    model_architecture: str
    batch_size: int | None
    quality_threshold: float
    export_format: str
    created_date: str
    project_path: Path
    requirements: list[str] = field(default_factory=list)
    model_key: str = ""
    corner_config: dict | None = None

    def to_manifest(self):
        data = asdict(self)
        data.pop("project_path")
        if not self.model_key:
            data.pop("model_key")
        if self.corner_config is None:
            data.pop("corner_config")
        return data


class ProjectManager:
    def __init__(self, logger, guru, projects_dir=None):
        self.logger = logger
        self.guru = guru
        self.projects_dir = Path(projects_dir) if projects_dir else Path(__file__).resolve().parents[1] / "projects"
        self.current_file = None

    def load_project(self, project_path):
        with open(project_path, 'r') as f:
            project_data = json.load(f)

        if not isinstance(project_data, dict):
            raise ValueError("Expected a Dataset Studio project object.")
        for key in ("name", "dataset_type", "pipeline"):
            if not isinstance(project_data.get(key), str) or not project_data[key].strip():
                raise ValueError(f"Missing project {key}. Choose an explicit dataset and model.")
        # Create project config from loaded data
        project_config = ProjectConfig(
            name=project_data['name'],
            description=project_data.get('description', 'Existing dataset project'),
            dataset_type=project_data['dataset_type'],
            pipeline=project_data['pipeline'],
            model_architecture=project_data.get('model_architecture', ''),
            batch_size=project_data.get('batch_size', 8),
            quality_threshold=project_data.get('quality_threshold', 85.0),
            export_format=project_data.get('export_format', 'COCO JSON'),
            created_date=project_data.get('created_date', ''),
            project_path=Path(project_path).parent,
            model_key=project_data.get("model_key", ""),
            requirements=project_data.get("requirements", []),
            corner_config=project_data.get("corner_config"),
        )

        self.logger.info(f"Successfully loaded project: {project_config.name}")

        try:
            created = datetime.fromisoformat(project_config.created_date)
            age_days = (datetime.now(created.tzinfo) - created).days
        except (TypeError, ValueError):
            age_days = None
        # GURU ABSORPTION: Project Loading Event
        self.guru.absorb_dataset_event('project_loaded', {
            'project_name': project_config.name,
            'dataset_type': project_config.dataset_type,
            'pipeline': project_config.pipeline,
            'model_architecture': project_config.model_architecture,
            'project_path': project_path,
            'metadata': {
                'loading_method': 'existing_project',
                'user_workflow': 'dashboard→load_existing',
                'file_age_days': age_days
            }
        })

        self.current_file = Path(project_path).absolute()
        return project_config, project_data

    def save_project_data(self, project_config: ProjectConfig):
        """Create once. A duplicate name must never truncate an existing manifest."""
        slug = project_config.name.replace(" ", "_")
        if not slug or slug in {".", ".."} or "/" in slug or "\\" in slug:
            raise ValueError("Use a project name without path separators.")
        project_dir = self.projects_dir / slug
        project_dir.mkdir(parents=True, exist_ok=False)
        project_file = project_dir / f"{slug}.json"
        data = project_config.to_manifest()
        data.update(last_modified=datetime.now().isoformat(), version="1.0", image_count=0,
                    label_count=0, image_paths=[], label_paths=[], excluded_paths=[], data_path=None)
        self._write_project(project_file, data)
        self.current_file = project_file
        # GURU ABSORPTION: Project Creation Event
        self.guru.absorb_dataset_event('project_created', {
            'project_name': project_config.name,
            'dataset_type': project_config.dataset_type,
            'pipeline': project_config.pipeline,
            'model_architecture': project_config.model_architecture,
            'batch_size': project_config.batch_size,
            'quality_threshold': project_config.quality_threshold,
            'export_format': project_config.export_format,
            'project_path': str(project_file),
            'metadata': {
                'creation_method': 'new_project',
                'user_workflow': 'dashboard→configuration→creation'
            }
        })


    def delete_project(self, project_file):
        """Called only after the dashboard's explicit delete confirmation."""
        folder = Path(project_file).parent
        if folder.is_symlink() or folder.resolve().parent != self.projects_dir.resolve():
            raise ValueError("Only project folders in this Studio library may be removed.")
        shutil.rmtree(folder)

    def get_recent_projects(self):
        """Get ALL projects from projects directory (not just 5!)"""
        try:
            projects_dir = self.projects_dir
            if not projects_dir.exists():
                return []

            all_projects = []
            for project_dir in projects_dir.iterdir():
                if project_dir.is_dir() and not project_dir.is_symlink():
                    # Look for project JSON file
                    for json_file in project_dir.glob("*.json"):
                        try:
                            with open(json_file, 'r') as f:
                                project_data = json.load(f)

                                if not isinstance(project_data, dict) or not all(
                                    isinstance(project_data.get(key), str) for key in ("name", "dataset_type", "pipeline")
                                ):
                                    continue
                                # Get file modification time for sorting
                                mod_time = json_file.stat().st_mtime
                                mod_date = datetime.fromtimestamp(mod_time).strftime("%Y-%m-%d %H:%M")

                                # Determine project status
                                status = self._get_project_status(project_dir, project_data)

                                all_projects.append({
                                    'name': project_data.get('name', 'Unknown'),
                                    'path': str(json_file),
                                    'last_modified': project_data.get('last_modified', ''),
                                    'file_modified': mod_date,
                                    'dataset_type': project_data.get('dataset_type', ''),
                                    'pipeline': project_data.get('pipeline', ''),
                                    'status': status,
                                    'description': project_data.get('description', ''),
                                    'mod_timestamp': mod_time
                                })
                                break  # Only take first JSON file per directory
                        except (OSError, ValueError, AttributeError):
                            continue

            # Sort by file modification time (newest first)
            all_projects.sort(key=lambda x: x['mod_timestamp'], reverse=True)
            return all_projects  # Return ALL projects, not just 5!

        except Exception as e:
            self.logger.error(f"Failed to get recent projects: {e}")
            return []

    def _get_project_status(self, project_dir, project_data):
        """Determine the status of a project"""
        try:
            # Check if project has been exported (look for export history)
            exports_dir = self.projects_dir.parent / "exports"
            project_name = project_data.get('name', '')

            # Look for exports matching this project name
            has_exports = False
            if exports_dir.exists():
                for export_folder in exports_dir.iterdir():
                    if export_folder.is_dir() and project_name.replace(' ', '') in export_folder.name:
                        has_exports = True
                        break

            # Check if project directory has images/labels
            has_data = False
            if project_dir.exists():
                # Look for any data files in subdirectories
                for item in project_dir.rglob("*"):
                    if item.is_file() and item.suffix.lower() in ['.jpg', '.jpeg', '.png', '.txt']:
                        has_data = True
                        break

            # Determine status
            if has_exports:
                return "Exported"
            elif has_data:
                return "In Progress"
            else:
                return "Created"

        except OSError:
            return "Unknown"

    @staticmethod
    def _write_project(project_file, project_data):
        project_dir = project_file.parent
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=project_dir, delete=False) as f:
                temporary = Path(f.name)
                json.dump(project_data, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, project_file)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def save_project_progress(self, config, images, imported_labels, excluded_paths):
        if not config or config.get("_restoring"):
            return
        if self.current_file is None:
            raise ValueError("No project file is open")
        # Keep the original manifest, including nested training settings and any
        # newer fields, when updating the explicit file membership.
        project_data = dict(
            config, last_modified=datetime.now().isoformat(), version=config.get("version", "1.0"),
            image_count=len(images), label_count=len(imported_labels),
            image_paths=[str(Path(p).resolve()) for p in images],
            label_paths=[str(Path(item["path"]).resolve()) for item in imported_labels],
            excluded_paths=sorted(excluded_paths), data_path=config.get("data_path"),
        )
        self._write_project(self.current_file, project_data)
        config.update(project_data)
        # GURU ABSORPTION: Project Progress Save Event
        self.guru.absorb_dataset_event('project_progress_saved', {
            'project_name': project_data['name'],
            'dataset_type': project_data['dataset_type'],
            'pipeline': project_data['pipeline'],
            'image_count': project_data['image_count'],
            'label_count': project_data['label_count'],
            'quality_threshold': project_data.get('quality_threshold'),
            'metadata': {
                'save_method': 'auto_progress_save',
                'project_maturity': 'in_progress',
                'user_workflow': 'dataset_studio→progress_save'
            }
        })
