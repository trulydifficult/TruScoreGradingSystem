"""Gate-1 (dataset-authoring) round-trip for the corner pair.

Pair: corner_quality_classification + ConvNext Classification (catalog key
``convnext_classification``). Acceptance: a reopened project equals the
original selection, file set, exclusions and settings. The corner-specific
settings are not yet persisted by ``ProjectConfig``, so this module pins both
the round-trip and the persistence gap.

Corner values are imported from the canonical annotation-studio sources and
the Dataset Studio catalog; nothing is retyped from memory. The project lives
only under a disposable ``tmp_path`` — no operator data is touched. No
training, export or conversion is asserted (later gates).
"""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.annotation_studio.corner_document import DEFECTS
from modules.annotation_studio.corner_geometry import SIZE, TURNS
from modules.annotation_studio.corner_targets import TARGET_SCHEMA
from modules.dataset_studio import catalog
from modules.dataset_studio.project_management.project_manager import (
    ProjectConfig,
    ProjectManager,
)

DATASET_TYPE = "corner_quality_classification"
PIPELINE = "ConvNext Classification"
MODEL_ARCHITECTURE = catalog.PIPELINES[PIPELINE]["model_architecture"]
MODEL_KEY = catalog.PIPELINES[PIPELINE]["key"]

# The catalog declares exactly this pair; the legacy ViT path is a separate
# route and must not be substituted.
assert DATASET_TYPE in catalog.DATASETS
assert PIPELINE in catalog.DATASETS[DATASET_TYPE]["pipelines"]
assert MODEL_ARCHITECTURE == PIPELINE
assert MODEL_KEY == "convnext_classification"

# Corner-specific settings. Values come from the canonical reader, geometry and
# document so a reopened project can be reproduced exactly:
#   target_version        TARGET_SCHEMA (corner_targets.py:13)
#   defect_class_order    list(DEFECTS) (corner_document.py:19-22)
#   native_frame_px       SIZE == 300 (corner_geometry.py:11)
#   normalization         normalized_sample: CCW quarter-turn per corner into
#                         the TL frame, no resampling (corner_geometry.py:48-57)
# Fronts-alone is valid; identity groups by physical card, not filename.
CORNER_CONFIG = {
    "target_version": TARGET_SCHEMA,
    "defect_class_order": list(DEFECTS),
    "native_frame_px": SIZE,
    "normalization": {
        "canonical_frame": "TL",
        "rotation_ccw_quarter_turns": {key: TURNS[key] for key in ("TL", "TR", "BL", "BR")},
        "resampling": "none",
    },
    "split": {
        "fractions": [0.7, 0.15, 0.15],
        "seed": 42,
        "scheme": "physical_card_grouped",
        "faces": ["front"],
    },
    "identity_scheme": "virtual_assigned_id",
}


def _manager(projects_root):
    logger = logging.getLogger("corner_pair_authoring_test")
    guru = SimpleNamespace(absorb_dataset_event=lambda *args: None)
    return ProjectManager(logger, guru, projects_root)


def _corner_config(projects_root):
    return ProjectConfig(
        name="Corner Pair",
        description="corner_quality_classification + ConvNext Classification authoring",
        dataset_type=DATASET_TYPE,
        pipeline=PIPELINE,
        model_architecture=MODEL_ARCHITECTURE,
        batch_size=16,
        quality_threshold=85.0,
        export_format="Multi-Class JSON",
        created_date="2026-12-26T00:00:00",
        project_path=projects_root,
        model_key=MODEL_KEY,
        corner_config=CORNER_CONFIG,
    )


def test_corner_pair_round_trip_preserves_pair_files_exclusions_and_settings(tmp_path):
    manager = _manager(tmp_path / "projects")
    manager.save_project_data(_corner_config(tmp_path))
    project_file = manager.current_file

    # Representative disposable membership (never the real sample).
    image = tmp_path / "000123_a.jpg"
    label = tmp_path / "000123_a.json"
    excluded = str(tmp_path / "999999_b.jpg")
    _, data = manager.load_project(project_file)
    manager.save_project_progress(data, [image], [{"path": label}], {excluded})

    reopened, reopened_data = manager.load_project(project_file)
    # Same pair, as the catalog declares it.
    assert reopened.dataset_type == DATASET_TYPE
    assert reopened.pipeline == PIPELINE
    assert reopened.model_architecture == MODEL_ARCHITECTURE
    assert reopened.model_key == MODEL_KEY
    # Same file set and exclusions.
    assert reopened_data["image_paths"] == [str(Path(image).resolve())]
    assert reopened_data["label_paths"] == [str(Path(label).resolve())]
    assert reopened_data["excluded_paths"] == [excluded]
    # Same settings: corner_config survives byte-for-byte.
    assert reopened.corner_config == CORNER_CONFIG
    assert reopened.corner_config["target_version"] == TARGET_SCHEMA
    assert reopened.corner_config["defect_class_order"] == list(DEFECTS)
    assert reopened.corner_config["native_frame_px"] == SIZE == 300
    assert reopened.corner_config["split"]["seed"] == 42
    assert reopened.corner_config["identity_scheme"] == "virtual_assigned_id"


def test_corner_config_round_trips_through_save_and_load(tmp_path):
    """Gap pin: load_project must return the corner_config that was saved."""
    manager = _manager(tmp_path / "projects")
    manager.save_project_data(_corner_config(tmp_path))
    reopened, _ = manager.load_project(manager.current_file)
    assert reopened.corner_config == CORNER_CONFIG
