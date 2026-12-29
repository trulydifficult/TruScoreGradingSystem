"""Dataset Studio regression checks using disposable projects and the live widgets."""
import json
import os
from pathlib import Path
import sys

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from modules.dataset_studio.project_management.project_manager import ProjectConfig, ProjectManager
from shared.dataset_tools.phoenix_contract import resolve_handoff, UnsupportedDatasetHandoff


RGB = "High-Resolution RGB Dual-Contour Segmentation"
BOX = "YOLO11s Optimized"


def test_progress_preserves_open_file_config_and_membership(tmp_path, monkeypatch):
    import logging
    from types import SimpleNamespace
    manager = ProjectManager(logging.getLogger(__name__),
                             SimpleNamespace(absorb_dataset_event=lambda *args: None), tmp_path)
    p = ProjectConfig("New project", "description", "border_detection_2class", RGB,
                      "Dual-Contour U-Net", 2, 85, "dual_contour_masks", "2026-12-24", tmp_path)
    manager.save_project_data(p)
    with pytest.raises(FileExistsError):
        manager.save_project_data(p)
    file = manager.current_file
    assert file == tmp_path / "New_project/New_project.json"
    assert manager.get_recent_projects()[0]["path"] == str(file)
    _, data = manager.load_project(file)
    before = file.read_bytes()
    data.update(_restoring=True, training_config={"epochs": 37}, custom={"operator": True})
    manager.save_project_progress(data, [], [], [])
    assert file.read_bytes() == before
    data.pop("_restoring")
    image, label = tmp_path / "a.jpg", tmp_path / "a.json"
    manager.save_project_progress(data, [image], [{"path": label}], {"excluded.jpg"})
    saved = json.loads(file.read_text())
    assert saved["training_config"] == {"epochs": 37}
    assert saved["custom"] == {"operator": True}
    assert saved["image_paths"] == [str(image)]
    assert saved["label_paths"] == [str(label)]
    assert saved["excluded_paths"] == ["excluded.jpg"]
    assert saved["batch_size"] == 2
    def fail(*args):
        raise OSError("simulated write failure")
    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        manager.save_project_progress(data, [], [], [])
    assert json.loads(file.read_text()) == saved
    assert list(file.parent.iterdir()) == [file]


def test_pre_refactor_rgb_project_resolves_only_the_saved_pair():
    config = dict(dataset_type="border_detection_2class", pipeline=RGB,
                  model_architecture="3-channel RGB high-resolution dual-boundary U-Net-style baseline (planned)")
    assert resolve_handoff(config).model_key == "dual_contour_unet"
    with pytest.raises(UnsupportedDatasetHandoff):
        resolve_handoff(dict(config, model_key="yolo11s"))


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication, QMessageBox
    from modules.dataset_studio.enterprise_dataset_studio import EnterpriseDatasetStudio
    from modules.dataset_studio import dataset_studio
    app = QApplication.instance() or QApplication([])
    messages = []
    for method in ("warning", "information", "critical"):
        monkeypatch.setattr(QMessageBox, method, lambda parent, title, *args: messages.append(title))
    # Redirect only Studio output roots, never write to real projects, exports or annotations.
    fake = tmp_path / "src/modules/dataset_studio/dataset_studio.py"
    fake.parent.mkdir(parents=True)
    monkeypatch.setattr(dataset_studio, "__file__", str(fake))
    monkeypatch.setattr(dataset_studio, "PROJECT_ROOT", tmp_path)
    window = EnterpriseDatasetStudio(projects_dir=tmp_path / "projects")
    yield window, messages
    window.close()
    window.deleteLater()
    app.processEvents()


def _button(view, name):
    from PyQt6.QtWidgets import QPushButton
    return next(b for b in view.findChildren(QPushButton) if b.text().startswith(name))


def _items(widget):
    from PyQt6.QtCore import Qt
    return {widget.item(i).data(Qt.ItemDataRole.UserRole): widget.item(i) for i in range(widget.count())}


def _select(window, model):
    dashboard = window.dashboard_view
    dashboard.project_name_input.setText("Reference One")
    _button(dashboard, "Create New Project").click()
    panel = window.project_manager_view
    assert window.stacked_widget.currentWidget() is panel
    panel.dataset_list.itemClicked.emit(_items(panel.dataset_list)["border_detection_2class"])
    assert "Requirements" in panel.dataset_details_content.text()
    item = _items(panel.pipeline_list)[model]
    assert not item.isHidden()
    panel.pipeline_list.itemClicked.emit(item)
    # Re-clicking the same type must retain the selected model's requirements.
    panel.dataset_list.itemClicked.emit(_items(panel.dataset_list)["border_detection_2class"])
    _button(panel, "Create Enterprise Project").click()
    assert window.stacked_widget.currentWidget() is window.dataset_studio_view
    return window.dataset_studio_view.dataset_frame


def test_live_dashboard_rgb_create_import_reopen(studio, tmp_path, monkeypatch):
    from PyQt6.QtTest import QTest
    window, messages = studio
    dash = window.dashboard_view
    dash.project_name_input.setText("ab")
    _button(dash, "Create New Project").click()
    assert messages == ["Invalid Project Name"]
    assert window.stacked_widget.currentWidget() is dash
    frame = _select(window, "rgb_dual_contour")
    assert [frame.tab_widget.tabText(i) for i in range(frame.tab_widget.count())] == [
        "Images", "Labels", "Predictions", "Verification", "Export/Analysis"]
    assert frame.current_pipeline == RGB
    assert frame.current_config["batch_size"] == 2
    assert frame.current_config["requirements"]
    assert not frame.convert_dual_contours_btn.isHidden()
    assert frame.convert_btn.isHidden()
    source = ROOT / "src/shared/annotations"
    img = source / "combined_dual_class/images/card094.jpg"
    label = source / "dual_contour_proposals/card094.json"
    frame._process_selected_files([img])
    frame._process_label_files([label])
    assert frame.imported_labels[0]["quad_image_verified"]
    from PyQt6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    frame.convert_dual_contours_btn.click()
    assert frame.dual_quad_preparation_worker.wait(15000)
    QTest.qWait(30)
    window.show()
    frame.tab_widget.setCurrentWidget(frame.labels_tab)
    QTest.qWait(50)
    assert frame.generate_dual_masks_btn.isVisible()
    assert not frame.generate_dual_masks_btn.visibleRegion().isEmpty()
    assert frame.generate_dual_masks_btn.isEnabled()
    frame.generate_dual_masks_btn.click()
    assert frame.dual_contour_mask_preview_worker.wait(15000)
    QTest.qWait(30)
    annotations = tmp_path / "src/shared/annotations"
    assert len(list((annotations / "dual_contour_mask_previews").rglob("*.png"))) == 2
    assert not (annotations / "annotation_reviews").exists()
    assert frame._approved_membership is None
    frame.tab_widget.setCurrentIndex(3)
    for _ in range(100):
        QTest.qWait(30)
        if frame.verification_image_widgets:
            break
    assert frame.verification_image_widgets
    assert frame._image_has_label(img)
    window.show_dashboard()
    recent = window.get_recent_projects()
    dash.select_project(recent[0])
    file = Path(recent[0]["path"])
    before = file.read_bytes()
    saved = json.loads(before)
    assert saved["batch_size"] == 2
    assert saved["model_key"] == "dual_contour_unet"
    assert saved["export_format"] == "dual_contour_masks"
    _button(dash, "Load Existing Project").click()
    loaded = window.dataset_studio_view.dataset_frame
    for _ in range(100):
        QTest.qWait(30)
        if "_restoring" not in loaded.current_config:
            break
    assert loaded is not frame
    assert loaded.current_config == saved
    assert file.read_bytes() == before
    assert loaded.images == [img]
    loaded.tab_widget.setCurrentWidget(loaded.labels_tab)
    assert loaded.generate_dual_masks_btn.isVisible()
    assert loaded.generate_dual_masks_btn.isEnabled()
    assert [v["path"] for v in loaded.imported_labels] == [label]


def test_live_dashboard_box_create_import_reopen(studio, tmp_path):
    """The YOLO11s box pair must survive create, import, and reopen with its settings."""
    from PyQt6.QtTest import QTest
    window, messages = studio
    frame = _select(window, "yolo11s_optimized")
    assert frame.current_pipeline == BOX
    images = [tmp_path / f"box{i}.jpg" for i in range(2)]
    for path in images:
        Image.new("RGB", (120, 140), "white").save(path)
        path.with_suffix(".txt").write_text("0 0.5 0.5 0.9 0.9\n1 0.5 0.5 0.7 0.7\n")
    frame._process_selected_files(images)
    frame._process_label_files([p.with_suffix(".txt") for p in images])
    assert all(info["pipeline_compatible"] for info in frame.imported_labels)
    window.show_dashboard()
    recent = window.get_recent_projects()
    window.dashboard_view.select_project(recent[0])
    file = Path(recent[0]["path"])
    before = file.read_bytes()
    saved = json.loads(before)
    assert saved["dataset_type"] == "border_detection_2class"
    assert saved["pipeline"] == BOX
    _button(window.dashboard_view, "Load Existing Project").click()
    loaded = window.dataset_studio_view.dataset_frame
    for _ in range(100):
        QTest.qWait(30)
        if "_restoring" not in loaded.current_config:
            break
    assert loaded is not frame
    assert loaded.current_config == saved
    assert file.read_bytes() == before
    assert loaded.images == images
    assert [v["path"] for v in loaded.imported_labels] == [p.with_suffix(".txt") for p in images]


def test_filtered_model_cannot_leak_into_another_dataset(studio):
    window, messages = studio
    window.show_project_manager("Test project")
    panel = window.project_manager_view
    datasets, models = _items(panel.dataset_list), _items(panel.pipeline_list)
    panel.dataset_list.itemClicked.emit(datasets["border_detection_2class"])
    panel.pipeline_list.itemClicked.emit(models["rgb_dual_contour"])
    panel.dataset_list.itemClicked.emit(datasets["centering_stations_24"])
    assert models["rgb_dual_contour"].isHidden()
    assert panel.selected_pipeline is None
    _button(panel, "Create Enterprise Project").click()
    assert messages == ["Configuration Required"]
    assert not window.get_recent_projects()
    panel.pipeline_list.itemClicked.emit(models["contour_station_regression"])
    _button(panel, "Create Enterprise Project").click()
    frame = window.dataset_studio_view.dataset_frame
    assert frame.capability is None
    assert frame._training_export_panel.isHidden()
    assert frame.convert_btn.isHidden()


def test_live_box_conversion_and_phoenix_publication(studio, tmp_path):
    from PyQt6.QtTest import QTest
    from modules.phoenix_trainer.trainer_registry import resolve_trainer_kind, TrainerKind
    window, messages = studio
    frame = _select(window, "yolo11s_optimized")
    assert frame.current_pipeline == BOX
    assert "YOLO TXT" in frame.current_config["requirements"][0]
    assert not frame.convert_btn.isHidden()
    assert frame.convert_dual_contours_btn.isHidden()
    images = [tmp_path / f"sample{i}.jpg" for i in range(2)]
    for path in images:
        Image.new("RGB", (120, 140), "white").save(path)
        path.with_suffix(".txt").write_text("0 0.5 0.5 0.9 0.9\n1 0.5 0.5 0.7 0.7\n")
    frame._process_selected_files(images)
    frame._process_label_files([p.with_suffix(".txt") for p in images])
    assert all(info["pipeline_compatible"] for info in frame.imported_labels)
    frame.convert_btn.click()
    assert frame.conversion_worker.wait(10000)
    QTest.qWait(100)
    assert len(frame.coco_annotations["annotations"]) == 4
    assert "Conversion Failed" not in messages
    frame._export_yolo_format(images, tmp_path, True)
    assert (tmp_path / "yolo/classes.txt").read_text().splitlines() == ["outer_border", "graphic_border"]
    out = frame._export_to_phoenix(queue=True)
    assert out.parent == tmp_path / "exports/training_queue/pending"
    data = json.loads((out / "dataset_config.json").read_text())
    assert data["training_config"]["batch_size"] == frame.current_config["batch_size"]
    assert data["studio_project"]["name"] == "Reference One"
    assert resolve_trainer_kind(data["pipeline"], data) == TrainerKind.YOLO11S


def test_browse_load_uses_selected_files_list(studio, tmp_path, monkeypatch):
    from PyQt6.QtTest import QTest
    from shared.essentials.modern_file_browser import ModernFileBrowser
    window, messages = studio
    manifest = tmp_path / "external.json"
    manifest.write_text(json.dumps(dict(name="External project", dataset_type="border_detection_2class",
                                        pipeline=RGB, image_paths=[], label_paths=[])))
    before = manifest.read_bytes()

    def choose(browser):
        browser.selected_files = [str(manifest)]
        return True

    monkeypatch.setattr(ModernFileBrowser, "exec", choose)
    _button(window.dashboard_view, "Load Existing Project").click()
    QTest.qWait(650)
    assert messages == []
    assert window.project_manager.current_file == manifest
    assert window.dataset_studio_view.dataset_frame.current_config == json.loads(before)
    assert manifest.read_bytes() == before


def test_standalone_entry_point_has_own_event_loop(tmp_path):
    import subprocess
    pytest.importorskip("PyQt6")
    entry = ROOT / "src/modules/dataset_studio/enterprise_dataset_studio.py"
    smoke = """
import os, runpy, sys
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
run_loop = QApplication.exec
def check(app):
    window, = [w for w in app.topLevelWidgets() if w.isVisible() and hasattr(w, 'dashboard_view')]
    assert window.stacked_widget.currentWidget() is window.dashboard_view
    assert app.applicationName() == 'TruScore Dataset Studio'
    QTimer.singleShot(50, app.quit)
    result = run_loop()
    print('Studio PID', os.getpid(), flush=True)
    return result
QApplication.exec = check
runpy.run_path(sys.argv[1], run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-B", "-c", smoke, str(entry)], cwd=entry.parent,
                            env=dict(os.environ, QT_QPA_PLATFORM="offscreen", HOME=str(tmp_path)),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.split("Studio PID ")[1].split()[0]) != os.getpid()



@pytest.mark.parametrize("row", ["2 0.5 0.5 0.3 0.3", "0 0.3 0.5 nan 0.2", "1 0.9 0.4 0.9 0.1"])
def test_box_exports_reject_bad_rows(tmp_path, row):
    from shared.dataset_tools.dataset_analysis import imported_box_rows
    label = tmp_path / "case.txt"
    label.write_text(row)
    with pytest.raises(ValueError, match="case.txt"):
        imported_box_rows([tmp_path / "case.jpg"], [{"path": label}])


def test_box_exports_reject_ambiguous_duplicate_stems(tmp_path):
    from shared.dataset_tools.dataset_analysis import imported_box_rows
    rows = "0 0.5 0.5 0.9 0.9\n1 0.5 0.5 0.7 0.7\n"
    # Duplicate LABEL stem: two imported label files share the stem "a".
    (tmp_path / "d1").mkdir()
    (tmp_path / "d2").mkdir()
    label_a = tmp_path / "d1" / "a.txt"
    label_b = tmp_path / "d2" / "a.txt"
    label_a.write_text(rows)
    label_b.write_text(rows)
    with pytest.raises(ValueError, match="Ambiguous duplicate labels"):
        imported_box_rows([tmp_path / "a.jpg"], [{"path": label_a}, {"path": label_b}])
    # Duplicate IMAGE stem: two images share the stem "a". One matching label
    # lets the first image pass the missing-label check, so the second image's
    # shared stem is what trips the duplicate-image-stem rejection.
    label_shared = tmp_path / "d1" / "a.txt"
    label_shared.write_text(rows)
    with pytest.raises(ValueError, match="Ambiguous duplicate image stem"):
        imported_box_rows(
            [tmp_path / "d1" / "a.jpg", tmp_path / "d2" / "a.jpg"],
            [{"path": label_shared}],
        )


def test_original_picker_pairings_remain_visible(studio):
    # Captured from the live picker before redistributing the stacked views.
    original = {
        "border_detection_single": ["detectron2_professional", "yolov10x_precision", "yolov9_gelan"],
        "border_detection_2class": ["rgb_dual_contour", "detectron2_pointrend_dual_contour", "detectron2_professional", "detectron2_subpixel", "yolov9_gelan"],
        "border_ultra_precision": ["detectron2_subpixel", "yolov10x_precision"],
        "corner_quality_classification": ["feature_pyramid_networks", "swin_transformer"],
        "corner_damage_detection": ["detectron2_professional", "feature_pyramid_networks"],
        "surface_defect_detection": ["detectron2_subpixel", "feature_pyramid_networks"],
        "surface_quality_rating": ["swin_transformer"],
        "photometric_depth": ["eventps_real_time"],
        "photometric_reflectance": ["eventps_real_time"],
        "photometric_integration": ["detectron2_subpixel"],
        "multi_modal_fusion": ["detectron2_professional"],
        "defect_detection_specialist": ["detectron2_subpixel", "feature_pyramid_networks"],
        "centering_analysis_expert": ["detectron2_subpixel", "yolov10x_precision"],
        "edge_definition_specialist": ["feature_pyramid_networks"],
        "photometric_surface_normals": ["feature_pyramid_networks", "swin_transformer"],
        "uncertainty_quantification": ["bayesian_ensembles"],
        "tesla_hydra_phoenix": ["llm_meta_learner"],
        "vision_language_fusion": ["detectron2_professional", "swin_transformer"],
    }
    window, _ = studio
    window.show_project_manager("Original pairings")
    panel = window.project_manager_view
    datasets, models = _items(panel.dataset_list), _items(panel.pipeline_list)
    assert list(datasets)[:len(original)] == list(original)
    for key, expected in original.items():
        panel.dataset_list.itemClicked.emit(datasets[key])
        assert all(not models[model].isHidden() for model in expected), key

def test_rgb_box_labels_explain_why_masks_are_blocked(studio, tmp_path, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    window, messages = studio
    frame = _select(window, "rgb_dual_contour")
    image = tmp_path / "Test045.jpg"
    label = image.with_suffix(".txt")
    Image.new("RGB", (120, 140), "white").save(image)
    label.write_text("0 0.5 0.5 0.9 0.9\n1 0.5 0.5 0.7 0.7\n")
    frame._process_selected_files([image])
    frame._process_label_files([label])
    assert "Dual-Contour Labels — Verification Only" not in messages
    guidance = frame.dual_quad_preparation_status_label.text()
    assert "YOLO" in guidance and "dual_contour_proposals" in guidance
    assert "JPEG" in guidance and "JSON" in guidance
    assert not frame.generate_dual_masks_btn.isEnabled()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("No valid pairs"))
    frame.convert_dual_contours_btn.click()
    assert not getattr(frame, "dual_quad_preparation_worker", None)
    assert not (tmp_path / "src/shared/annotations").exists()


def test_rgb_same_name_different_jpeg_shows_reason(studio, tmp_path):
    window, messages = studio
    frame = _select(window, "rgb_dual_contour")
    image = tmp_path / "card094.jpg"
    Image.new("RGB", (120, 140), "white").save(image)
    frame._process_selected_files([image])
    frame._process_label_files([ROOT / "src/shared/annotations/dual_contour_proposals/card094.json"])
    assert "JPEG hash mismatch" in frame.dual_quad_preparation_status_label.text()
    assert not frame.generate_dual_masks_btn.isEnabled()
    assert not frame.convert_dual_contours_btn.isEnabled()

def test_rgb_labels_first_recheck_when_images_change(studio, tmp_path):
    window, _ = studio
    frame = _select(window, "rgb_dual_contour")
    sources = ROOT / "src/shared/annotations"
    frame._process_label_files([sources / "dual_contour_proposals/card094.json"])
    assert not frame.convert_dual_contours_btn.isEnabled()
    wrong = tmp_path / "card094.jpg"
    Image.new("RGB", (120, 140), "white").save(wrong)
    frame._process_selected_files([wrong])
    assert not frame.convert_dual_contours_btn.isEnabled()
    assert "JPEG hash mismatch" in frame.dual_quad_preparation_status_label.text()
    frame.images[:] = [sources / "combined_dual_class/images/card094.jpg"]
    frame._invalidate_dataset_approval()
    assert frame.convert_dual_contours_btn.isEnabled()
    assert not frame.generate_dual_masks_btn.isEnabled()
