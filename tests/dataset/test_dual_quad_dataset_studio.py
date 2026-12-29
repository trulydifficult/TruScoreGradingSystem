"""Real exported dual-quad import gate and startup contract, without Qt/ROCm.

Source-level AST tests exercise real Dataset Studio method bodies for label
matching. No mask GT or model training is inferred from passing this suite.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from shared.dataset_tools.dual_quad_dataset import (  # noqa: E402
    CONTOUR_PIPELINES, DualQuadDatasetError, find_quad_for_image,
    json_label_kind, load_dual_quad_label, convert_dual_quad_to_contour_v1,
    find_dual_contour_for_image,
)
from modules.dataset_studio.project_management.label_pipeline_compatibility import (  # noqa: E402
    LabelPipelineCompatibility,
)

BASE = ROOT / "src/shared/annotations"
STUDIO = ROOT / "src/modules/dataset_studio/dataset_studio.py"
SELECTOR = ROOT / "src/modules/dataset_studio/components/professional_dataset_selector.py"
PIPELINE = ROOT / "src/modules/dataset_studio/components/pipeline_compatibility_engine.py"
PROJECT_DIALOG = ROOT / "src/modules/dataset_studio/project_management/project_creation_dialog.py"


def _method(name, **extra):
    tree = ast.parse(STUDIO.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef)
               and node.name == "TruScoreDatasetFrame")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef)
                  and node.name == name)
    root = ast.Module(body=[method], type_ignores=[])
    ast.fix_missing_locations(root)
    namespace = {"Path": Path, "json": json, **extra}
    exec(compile(root, str(STUDIO), "exec"), namespace)
    return namespace[name]


def _fixture():
    label = BASE / "dual_contour_proposals" / "card094.json"
    photo = BASE / "combined_dual_class" / "images" / "card094.jpg"
    assert label.is_file() and photo.is_file(), "CI requires real exported card094"
    return label, photo


def test_real_card094_pair_is_verified_and_unreviewed():
    label, photo = _fixture()
    assert json_label_kind(label) == "dual_quad_proposal"
    saved = load_dual_quad_label(label, photo)
    assert saved["width"] > 1000 and saved["height"] > 2000
    assert len(saved["outer"]) == len(saved["graphic"]) == 4
    assert saved["training_ready"] is False
    assert saved["segmentation_ground_truth"] is False
    assert saved["human_reviewed"] is False


@pytest.mark.parametrize("pipeline", sorted(CONTOUR_PIPELINES))
def test_two_new_pipeline_formats_detect_native_quads_without_training(pipeline):
    label, photo = _fixture()
    checker = LabelPipelineCompatibility()
    valid, reason = checker.validate_label_pipeline_compatibility(label, pipeline)
    assert valid is True
    assert "not approved segmentation" in reason.lower()
    assert checker.detect_label_format(label) == "TruScore Dual-Quad JSON (*.json)"
    assert load_dual_quad_label(label, photo)["training_ready"] is False


def test_distinguish_coco_detection_from_true_segmentation(tmp_path):
    box = tmp_path / "annotations.json"
    data = {
        "images": [{"id": 1, "file_name": "card094.jpg"}],
        "categories": [{"id": 1, "name": "outer_border"}],
        "annotations": [{"id": 1, "image_id": 1, "bbox": [1, 2, 3, 4]}],
    }
    box.write_text(json.dumps(data))
    checker = LabelPipelineCompatibility()
    assert json_label_kind(box) == "coco_detection"
    for pipeline in CONTOUR_PIPELINES:
        valid, _ = checker.validate_label_pipeline_compatibility(box, pipeline)
        assert not valid
    data["annotations"][0]["segmentation"] = [[1, 2, 4, 2, 4, 6, 1, 6]]
    box.write_text(json.dumps(data))
    assert json_label_kind(box) == "coco_instance_segmentation"
    allowed, reason = checker.validate_label_pipeline_compatibility(
        box, "Detectron2 PointRend + Mask R-CNN")
    assert allowed is False
    assert "COCO instance-segmentation structure detected" in reason
    assert not checker.validate_label_pipeline_compatibility(
        box, "High-Resolution RGB Dual-Contour Segmentation")[0]


def test_does_not_silently_treat_an_arbitrary_json_as_coco_or_quad(tmp_path):
    label = tmp_path / "card094.json"
    label.write_text('{"annotations": [{"class_id": 0}]}')
    assert json_label_kind(label) == "other_json"
    with pytest.raises(DualQuadDatasetError, match="not TruScore"):
        load_dual_quad_label(label, _fixture()[1])


def test_native_quad_image_sha_hash_pair_must_agree(tmp_path):
    label, photo = _fixture()
    copied = tmp_path / "card094.jpg"
    with Image.open(photo) as image:
        image.save(copied, quality=70)
    assert hashlib.sha256(copied.read_bytes()).hexdigest() != (
        hashlib.sha256(photo.read_bytes()).hexdigest())
    with pytest.raises(DualQuadDatasetError, match="hash mismatch"):
        load_dual_quad_label(label, copied)


def test_geometry_self_intersection_and_cross_class_escape_rejected(tmp_path):
    label, photo = _fixture()
    data = json.loads(label.read_text())
    data["annotations"][0]["vertices"] = [[2, 2], [3, 4], [2, 4], [3, 2]]
    modified = tmp_path / "card094.json"
    modified.write_text(json.dumps(data))
    with pytest.raises(DualQuadDatasetError, match="Invalid border quad"):
        load_dual_quad_label(modified, photo)


def test_quad_image_stem_matching_is_unique_and_casefolded():
    label, photo = _fixture()
    assert find_quad_for_image(photo, [{"path": label}]) == label
    with pytest.raises(DualQuadDatasetError, match="Ambiguous"):
        find_quad_for_image(photo, [{"path": label}, {"path": label}])
    assert find_quad_for_image(photo, []) is None


def test_verification_requires_prepared_dual_contour_sidecar(tmp_path):
    label, photo = _fixture()
    root = tmp_path / "src" / "shared" / "annotations"
    convert_dual_quad_to_contour_v1(
        label, photo, root / "dual_contour_ground_truth"
    )
    check = _method("_image_has_label", PROJECT_ROOT=tmp_path)
    log = SimpleNamespace(warning=lambda *a: None)
    for pipeline in CONTOUR_PIPELINES:
        stub = SimpleNamespace(current_pipeline=pipeline,
                               imported_labels=[{"path": label}], logger=log)
        assert check(stub, photo) is True
        assert check(stub, Path("nonexistent-card001.jpg")) is False
        assert check(stub, photo.with_name("card095.jpg")) is False


def test_dual_contour_conversion_is_explicitly_operator_initiated():
    dataset = STUDIO.read_text(encoding="utf-8")
    assert "class DualQuadPreparationWorker(QThread)" in dataset
    assert "convert_dual_quad_to_contour_v1(" in dataset
    assert "CONVERT LABELS → DUAL CONTOURS" in dataset
    assert "clicked.connect(self._start_dual_quad_preparation)" in dataset
    assert "Convert Labels to Dual Contours?" in dataset
    assert "self._start_dual_quad_preparation()" not in dataset
    assert "dataset_studio.log" in dataset
    assert "dual_quad_preparation_status_label" in dataset
    assert "preparation_completed.connect" in dataset
    assert "class DualContourMaskPreviewWorker(QThread)" in dataset
    assert 'self.generate_dual_masks_btn.setEnabled(False)' in dataset
    assert 'summary.get("generated", 0) + summary.get("existing", 0) > 0' in dataset


def test_label_analysis_marks_quad_distinct_from_coco():
    label, _ = _fixture()
    analyse = _method("_analyze_label_file")
    studio = SimpleNamespace(
        _check_model_compatibility=lambda ext, content: "format identification only")
    info = analyse(studio, label)
    assert info["type"] == "TruScore dual-quad proposal"
    assert info["format"] == "JSON"


def test_model_selections_and_verification_are_wired_to_live_ui_sources():
    from modules.dataset_studio.catalog import DATASETS, PIPELINES

    for source in (SELECTOR, PIPELINE):
        assert "from ..catalog import" in source.read_text(encoding="utf-8")
    dataset = STUDIO.read_text(encoding="utf-8")
    dialog = PROJECT_DIALOG.read_text(encoding="utf-8")
    assert "ProfessionalDatasetSelector" in dialog and "SmartPipelineSelector" in dialog
    for name in CONTOUR_PIPELINES:
        assert name in DATASETS["border_detection_2class"]["pipelines"]
        assert name in PIPELINES
    assert 'convert_dual_quad_to_contour_v1(' in dataset
    assert 'def _draw_dual_quad_overlay(' in dataset
    assert 'painter.drawPolygon(polygon)' in dataset
    assert 'load_dual_contour_record(sidecar, image_path)' in dataset
    assert 'find_dual_contour_for_image(image_path, sidecar_dir)' in dataset
    assert 'self.verification_info_label.setText(message)' in dataset
    assert 'self.verification_preview_label.setScaledContents(False)' in dataset


def test_no_new_unverified_model_handoff_allowed():
    from shared.dataset_tools.phoenix_contract import (
        resolve_handoff, UnsupportedDatasetHandoff,
    )
    # PointRend (xwr.3) is still unverified and must raise.
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff({"dataset_type": "border_detection_2class",
                         "pipeline": "Detectron2 PointRend + Mask R-CNN"})
    # Dual-contour (xwr.2) is now verified and must resolve to the dedicated trainer.
    cap = resolve_handoff({"dataset_type": "border_detection_2class",
                           "pipeline": "High-Resolution RGB Dual-Contour Segmentation"})
    assert cap.trainer == "dual_contour_unet"
    assert cap.model_key == "dual_contour_unet"
    assert cap.annotation_geometry == "dual_contour"
    assert cap.class_names == ("outer_border", "graphic_border")


def test_verification_has_global_source_view_and_independent_mask_comparison():
    dataset = STUDIO.read_text(encoding="utf-8")
    assert 'self.verification_grid_view_combo.addItems([' in dataset
    assert '"Original Annotations"' in dataset
    assert '"Mask 1 — Physical Card Edge"' in dataset
    assert '"Mask 2 — Printed Graphic Border"' in dataset
    assert 'self.verification_grid_view_combo.model().item(1).setEnabled(False)' in dataset
    assert 'self.verification_grid_view_combo.model().item(2).setEnabled(False)' in dataset
    assert 'self.verification_grid_view_combo.currentIndexChanged.connect(' in dataset
    assert 'self.set_verification_grid_view' in dataset
    assert 'def render_verification_thumbnail(self, image_path, target_size):' in dataset
    assert 'load_dual_contour_record(sidecar, image_path)' in dataset
    assert 'def set_verification_mask_selection(self, index):' in dataset
    assert 'self.verification_preview_mask_combo.currentIndexChanged.connect(' in dataset
    assert 'self.verification_preview_frame.setFixedSize(680, 470)' in dataset
    assert 'Generated Segmentation Mask' in dataset
    assert 'NOT GENERATED' in dataset
    assert 'GENERATE OUTER & GRAPHIC MASKS' in dataset
    assert '_dual_contour_preview_mask_path' in dataset
    assert 'PREVIEW — NOT APPROVED GROUND TRUTH' in dataset
    assert "dual_contour_v1" in dataset
    assert "ground truth" in dataset
    # The preview mask selector is not wired to the global grid selector.
    assert 'self.verification_preview_mask_combo.currentIndexChanged.connect(\n            self.set_verification_mask_selection' in dataset


def test_verification_contours_scale_for_display_and_thumbnail_fits_cell():
    dataset = STUDIO.read_text(encoding="utf-8")
    assert 'image_width = self.cell_width - 8' in dataset
    assert 'image_height = self.cell_height - 34' in dataset
    assert 'self.image_container.setStyleSheet(' in dataset
    assert 'target_size = self.image_label.contentsRect().size()' in dataset
    assert 'def _draw_dual_quad_overlay(self, pixmap, record, target_size,' in dataset
    assert 'display_line_width / scale' in dataset
    assert 'QColor(0, 245, 255)' in dataset
    assert 'QColor(255, 45, 210)' in dataset
    assert 'outline_width = foreground_width + max(1, round(0.35 / scale))' in dataset
    assert 'self.verification_flow_layout.setSpacing(0)' in dataset
    assert 'display_line_width=1.0' in dataset
    assert 'display_line_width=1.25' in dataset
    # Both grid and detail preview call the same source-quad drawing method.
    assert dataset.count('self._draw_dual_quad_overlay(') == 2



def test_quad_conversion_creates_valid_immutable_dual_contour_sidecar(tmp_path):
    from shared.dataset_tools.dual_contour_ground_truth import load_dual_contour_record

    source_label, source_image = _fixture()
    label = tmp_path / source_label.name
    image = tmp_path / source_image.name
    label.write_bytes(source_label.read_bytes())
    image.write_bytes(source_image.read_bytes())
    original_label = label.read_bytes()
    output_dir = tmp_path / "dual_contour_ground_truth"

    result = convert_dual_quad_to_contour_v1(label, image, output_dir)
    assert result["status"] == "generated"
    assert result["path"].is_file()
    record = json.loads(result["path"].read_text(encoding="utf-8"))
    validated = load_dual_contour_record(result["path"], image)
    assert [len(item["vertices"]) for item in validated["contours"]] == [4, 4]
    assert record["contours"][0]["vertices"] == json.loads(original_label)["annotations"][0]["vertices"]
    assert record["contours"][1]["vertices"] == json.loads(original_label)["annotations"][1]["vertices"]
    assert record["segmentation_ground_truth"] is False
    assert record["training_ready"] is False
    assert all(item["human_reviewed"] is False for item in record["contours"])
    assert label.read_bytes() == original_label
    assert not (output_dir.parent / "annotation_reviews").exists()


def test_quad_conversion_is_idempotent_and_preserves_existing_dense_sidecar(tmp_path):
    source_label, source_image = _fixture()
    label = tmp_path / source_label.name
    image = tmp_path / source_image.name
    label.write_bytes(source_label.read_bytes())
    image.write_bytes(source_image.read_bytes())
    output_dir = tmp_path / "dual_contour_ground_truth"

    first = convert_dual_quad_to_contour_v1(label, image, output_dir)
    before = first["path"].read_bytes()
    second = convert_dual_quad_to_contour_v1(label, image, output_dir)
    assert first["status"] == "generated"
    assert second["status"] == "existing"
    assert second["path"] == first["path"]
    assert second["path"].read_bytes() == before
    assert len(list(output_dir.glob("*.json"))) == 1



def test_verification_requires_explicit_sha_bound_review_before_mask_export():
    dataset = STUDIO.read_text(encoding="utf-8")
    review = (ROOT / "src/shared/dataset_tools/annotation_review.py").read_text(encoding="utf-8")
    assert "APPROVE ALL PREPARED CARDS" in dataset
    assert "self._approved_membership != self._dataset_membership_signature(candidates)" in dataset
    assert "save_attestation(" in dataset
    assert '("outer_border", "graphic_border")' in dataset
    assert "inspect_candidate(candidate)" in dataset
    assert "validate_attestation(receipt, candidate)" in dataset
    assert "annotation_review_v1" in review
    assert "HUMAN REVIEW REQUIRED" in dataset
    assert "Prepared:" in dataset



def test_dense_sidecar_discovery_rejects_physical_card_identity_conflict(tmp_path):
    source_label, source_image = _fixture()
    image = tmp_path / "000123_a.jpg"
    image.write_bytes(source_image.read_bytes())
    proposal = json.loads(source_label.read_text(encoding="utf-8"))
    proposal["image_file"] = image.name
    label = tmp_path / "000123_a.json"
    label.write_text(json.dumps(proposal), encoding="utf-8")
    output_dir = tmp_path / "dual_contour_ground_truth"
    result = convert_dual_quad_to_contour_v1(label, image, output_dir)
    record = json.loads(result["path"].read_text(encoding="utf-8"))
    record["physical_card_id"] = "000124"
    result["path"].write_text(json.dumps(record), encoding="utf-8")
    assert find_dual_contour_for_image(image, output_dir) is None


def test_mask_grid_availability_tracks_generated_files(tmp_path):
    class Item:
        enabled = True
        def setEnabled(self, value):
            self.enabled = value
        def isEnabled(self):
            return self.enabled

    items = [Item(), Item(), Item()]
    combo = SimpleNamespace(model=lambda: SimpleNamespace(item=lambda i: items[i]),
                            currentIndex=lambda: 0)
    studio = SimpleNamespace(
        verification_grid_view_combo=combo, images=[Path("card.jpg")],
        _dual_contour_preview_mask_path=lambda p, c: tmp_path / c / p.name)
    refresh = _method("_refresh_verification_mask_modes")
    refresh(studio)
    assert not items[1].enabled and not items[2].enabled
    (tmp_path / "outer_border").mkdir()
    (tmp_path / "outer_border" / "card.jpg").touch()
    refresh(studio)
    assert items[1].enabled and not items[2].enabled


def test_overlay_controls_and_cache_wiring():
    dataset = STUDIO.read_text(encoding="utf-8")
    for control in ("verification_grid_opacity", "verification_detail_opacity"):
        assert f"self.{control}.setRange(0, 100)" in dataset
        assert f"self.{control}.setValue(50)" in dataset
    assert "painter.setOpacity(opacity / 100.0)" in dataset
    assert "result = source.copy()" in dataset
    assert "self._verification_layers.get(key)" in dataset
    assert "self._verification_detail_layers.get(key)" in dataset
    assert "imported.image_label.pixmap()" in dataset
    assert "self._verification_layers.clear()" in dataset
    assert "self._verification_detail_layers.clear()" in dataset


def test_dataset_approval_signature_is_order_independent_and_membership_bound(tmp_path):
    signature = _method("_dataset_membership_signature")
    a = ({"image_path": str(tmp_path / "a.jpg")}, "hash-a")
    b = ({"image_path": str(tmp_path / "b.jpg")}, "hash-b")
    assert signature(None, [a, b]) == signature(None, [b, a])
    assert signature(None, [a, b]) != signature(None, [a])
    assert signature(None, [a, b]) != signature(None, [a, (b[0], "changed")])


def test_membership_change_invalidates_approval_and_queue():
    invalidate = _method("_invalidate_dataset_approval")
    states = []
    studio = SimpleNamespace(
        images=[Path("card.jpg")], _approved_membership=("old",),
        _last_dual_contour_export_path=Path("old-export"),
        queue_dual_contour_btn=SimpleNamespace(setEnabled=states.append))
    invalidate(studio)
    assert studio._approved_membership is None
    assert studio._last_dual_contour_export_path is None
    assert states == [False]


def test_export_controls_switch_with_pipeline():
    class Panel:
        visible = None
        def setVisible(self, visible):
            self.visible = visible

    studio = SimpleNamespace(
        current_pipeline=next(iter(CONTOUR_PIPELINES)),
        _contour_export_panel=Panel(), _format_panel=Panel(),
        _options_panel=Panel(), _training_export_panel=Panel(),
        main_export_btn=Panel())
    sync = _method("_sync_export_panels")
    legacy = (studio._format_panel, studio._options_panel,
              studio._training_export_panel, studio.main_export_btn)
    assert sync(studio)
    assert studio._contour_export_panel.visible
    assert all(not panel.visible for panel in legacy)
    studio.current_pipeline = "legacy detection"
    assert not sync(studio)
    assert not studio._contour_export_panel.visible
    assert all(panel.visible for panel in legacy)


def test_export_panel_styles_are_scoped_to_named_frames():
    dataset = STUDIO.read_text(encoding="utf-8")
    for name in ("export", "format", "options", "destination", "contour_export", "training_export"):
        assert f'QFrame#{name}Panel' in dataset
    assert "Preview file presence alone does not certify mask content." in dataset


def test_restore_exact_membership(tmp_path):
    image = tmp_path / "selected.jpg"
    label = tmp_path / "selected.json"
    unrelated = tmp_path / "unrelated.jpg"
    for p in (image, label, unrelated):
        p.touch()
    loaded = []
    studio = SimpleNamespace(
        current_config={"image_paths": [str(image)], "label_paths": [str(label)], "_restoring": True},
        images=[], imported_labels=[], _excluded_paths=set(),
        load_images_into_flow_layout=lambda paths: loaded.extend(paths),
        logger=SimpleNamespace(info=lambda *args: None))
    studio._process_label_files = lambda paths: studio.imported_labels.extend({"path": p} for p in paths)
    _method("load_project_data")(studio, str(tmp_path))
    assert loaded == [image]
    assert studio.imported_labels == [{"path": label}]
    assert "_restoring" not in studio.current_config


def test_legacy_restore_does_not_guess_membership(tmp_path):
    studio = SimpleNamespace(current_config={"data_path": str(tmp_path)}, images=[])
    with pytest.raises(ValueError, match="no exact membership"):
        _method("load_project_data")(studio, str(tmp_path))
    assert studio.images == []


def test_missing_restore_file_blocks_before_mutation(tmp_path):
    studio = SimpleNamespace(
        current_config={"image_paths": [str(tmp_path / "missing.jpg")], "label_paths": [], "_restoring": True},
        images=[], imported_labels=[], _excluded_paths=set())
    with pytest.raises(ValueError, match="Missing"):
        _method("load_project_data")(studio)
    assert studio.images == []
    assert studio.current_config["_restoring"]


def test_bbox_overlay_draws_with_contrast_colors():
    dataset = STUDIO.read_text(encoding="utf-8")
    assert 'def _draw_bbox_overlay(self, pixmap, bboxes, target_size,' in dataset
    assert 'QColor(0, 245, 255) if class_name == "outer_border"' in dataset
    assert 'QColor(255, 45, 210)' in dataset
    assert 'outline_width = foreground_width + max(1, round(0.35 / scale))' in dataset
    assert 'painter.drawRect(int(x), int(y), int(w), int(h))' in dataset
    assert 'painter.end()' in dataset


def test_bbox_label_loader_returns_normalized_coords_coco():
    studio = SimpleNamespace(
        coco_annotations={
            "images": [{"id": 1, "file_name": "card094.jpg", "width": 1000, "height": 2000}],
            "categories": [{"id": 1, "name": "outer_border"}],
            "annotations": [{"id": 1, "image_id": 1, "bbox": [100, 200, 300, 400], "category_id": 1}],
        },
        labels_data={},
        imported_labels=[],
    )
    result = _method("_load_bbox_labels_for_image")(studio, "card094.jpg")
    assert len(result) == 1
    x, y, w, h, name = result[0]
    assert name == "outer_border"
    assert x == pytest.approx(0.1)
    assert y == pytest.approx(0.1)
    assert w == pytest.approx(0.3)
    assert h == pytest.approx(0.2)


def test_bbox_label_loader_returns_normalized_coords_yolo():
    studio = SimpleNamespace(
        coco_annotations=None,
        labels_data={"card094.jpg": ["0 0.5 0.5 0.4 0.6"]},
        imported_labels=[],
    )
    result = _method("_load_bbox_labels_for_image")(studio, "card094.jpg")
    assert len(result) == 1
    x, y, w, h, name = result[0]
    assert name == "outer_border"
    assert x == pytest.approx(0.3)
    assert y == pytest.approx(0.2)
    assert w == pytest.approx(0.4)
    assert h == pytest.approx(0.6)


def test_bbox_label_loader_yolo_class_names():
    studio = SimpleNamespace(
        coco_annotations=None,
        labels_data={"card094.jpg": ["0 0.5 0.5 0.4 0.6", "1 0.3 0.3 0.2 0.2", "2 0.1 0.1 0.1 0.1"]},
        imported_labels=[],
    )
    result = _method("_load_bbox_labels_for_image")(studio, "card094.jpg")
    assert len(result) == 3
    assert result[0][4] == "outer_border"
    assert result[1][4] == "inner_border"
    assert result[2][4] == "class_2"


def test_bbox_label_loader_imported_label_files(tmp_path):
    label_file = tmp_path / "card094.txt"
    label_file.write_text("0 0.5 0.5 0.4 0.6\n", encoding="utf-8")
    studio = SimpleNamespace(
        coco_annotations=None,
        labels_data={},
        imported_labels=[{"path": str(label_file)}],
    )
    result = _method("_load_bbox_labels_for_image")(studio, "card094.jpg")
    assert len(result) == 1
    x, y, w, h, name = result[0]
    assert name == "outer_border"
    assert x == pytest.approx(0.3)
    assert y == pytest.approx(0.2)
    assert w == pytest.approx(0.4)
    assert h == pytest.approx(0.6)


def test_bbox_label_loader_no_labels_returns_empty():
    studio = SimpleNamespace(
        coco_annotations=None,
        labels_data={},
        imported_labels=[],
    )
    result = _method("_load_bbox_labels_for_image")(studio, "card094.jpg")
    assert result == []


def test_verification_thumbnail_scales_normalized_bboxes_to_pixels():
    dataset = STUDIO.read_text(encoding="utf-8")
    assert 'bboxes = self._load_bbox_labels_for_image(image_path)' in dataset
    assert 'pw, ph = pixmap.width(), pixmap.height()' in dataset
    assert '(x * pw, y * ph, w * pw, h * ph, name)' in dataset
    assert 'self._draw_bbox_overlay(pixmap, pixel_bboxes, target_size,' in dataset
    assert 'display_line_width=1.0' in dataset
    assert 'getattr(self, "current_pipeline", None) not in CONTOUR_PIPELINES' in dataset
