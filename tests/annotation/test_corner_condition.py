"""RGB corner workflow tests use disposable scans. Real offline SAM inference is opt-in."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from modules.annotation_studio import annotation_store
from modules.annotation_studio.corner_document import (
    CORNERS, FIELDS, CornerDocument, UNKNOWN,
)


@pytest.fixture
def source(tmp_path):
    path = tmp_path / "card.png"
    pixels = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pixels[80:1520, 80:1120] = (200, 100, 10)
    Image.fromarray(pixels).save(path)
    return path


def open_card(source):
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    return CornerDocument(source.parent / "out", source, sha, 1200, 1600)


def test_five_folders_draft_reopen_undo_and_confirm(source):
    doc = open_card(source)
    doc.remember()
    doc.labels["TR"]["observations"]["crease"] = 1
    doc.labels["BL"]["observations"]["tear"] = UNKNOWN
    doc.save()
    out = source.parent / "out"
    assert {p.name for p in out.iterdir()} == {"images", *CORNERS}
    assert (out / "images" / source.name).read_bytes() == source.read_bytes()
    doc = open_card(source)
    assert not doc.confirmed
    with pytest.raises(ValueError, match="Review"):
        doc.save(True)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.undo()
    assert doc.labels["TL"]["observations"]["tip_loss"] is None
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    restored = open_card(source)
    assert restored.confirmed
    assert restored.labels["TR"]["observations"]["crease"] == 1
    assert restored.labels["BL"]["observations"]["tear"] == UNKNOWN
    assert restored.labels["BR"]["crop_xywh"] == [900, 1300, 300, 300]
    assert restored.physical_card_id is None
    assert restored.labels["TL"]["observations"]["wear"] == 0


@pytest.mark.parametrize("corruption", ["crop", "severity", "wrong_position", "revision",
                                        "missing", "identity", "unknown_field", "incomplete"])
def test_invalid_records_block_reopen(source, corruption):
    doc = open_card(source)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    path = doc.store.paths["TL"]
    record = json.loads(path.read_bytes())
    if corruption == "crop":
        record["label"]["crop_xywh"][0] = -1
    elif corruption == "severity":
        record["label"]["observations"]["fold"] = True
    elif corruption == "wrong_position":
        record["corner"] = "BR"
    elif corruption == "revision":
        record["revision"] = "different"
    elif corruption == "identity":
        record["image_sha256"] = "0" * 64
    elif corruption == "missing":
        path.rename(path.with_suffix(".bak"))
    elif corruption == "unknown_field":
        record["label"]["observations"]["other"] = 1
    else:
        record["label"]["observations"]["wear"] = None
    if corruption != "missing":
        path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        open_card(source)


def test_refuse_stale_edit_or_changed_source(source):
    doc = open_card(source)
    competing = open_card(source)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    competing.fill_unreviewed(CORNERS, FIELDS, UNKNOWN)
    with pytest.raises(ValueError, match="another session"):
        competing.save()
    before = doc.store.paths["TL"].read_bytes()
    source.write_bytes(b"different scan")
    doc.remember()
    with pytest.raises(ValueError, match="Source image changed"):
        doc.save()
    assert doc.store.paths["TL"].read_bytes() == before
    with pytest.raises(ValueError, match="Different image"):
        open_card(source)


def test_interrupted_publication_recovers_and_does_not_mix_revisions(source, monkeypatch):
    doc = open_card(source)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    doc.remember()
    doc.labels["BR"]["observations"]["tear"] = 2
    publish = annotation_store._publish

    def fail_after_first(path, data, **kwargs):
        if path == doc.store.paths["TR"]:
            raise OSError("disk full")
        publish(path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(annotation_store, "_publish", fail_after_first)
        with pytest.raises(OSError):
            doc.save()
    assert doc.store.pending.exists()
    recovered = open_card(source)
    assert recovered.dirty and not recovered.confirmed
    assert recovered.labels["BR"]["observations"]["tear"] == 2
    recovered.save()
    assert not recovered.store.pending.exists()
    assert open_card(source).labels == recovered.labels


def test_verified_outer_quad_is_used_and_stale_one_rejected(source):
    images = source.parent / "images"
    images.mkdir()
    path = images / source.name
    path.write_bytes(source.read_bytes())
    folder = images.parent / "dual_contour_proposals"
    folder.mkdir()
    quad = dict(schema="dual_contour_proposal_v1", image_file=path.name,
                image_width=1200, image_height=1600, segmentation_ground_truth=False,
                coordinate_frame="exported_rotated_image_pixels",
                image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                annotations=[dict(class_id=i, geometry_format="quad_v1",
                                  segmentation_ground_truth=False,
                                  vertices=[[p, p], [1200-p, p], [1200-p, 1600-p], [p, 1600-p]])
                             for i, p in enumerate((80, 120))])
    proposal = folder / "card.json"
    proposal.write_text(json.dumps(quad))
    doc = open_card(path)
    assert [label["crop_xywh"][:2] for label in doc.labels.values()] == [
        [35, 35], [865, 35], [35, 1265], [865, 1265]]
    quad["image_sha256"] = "1" * 64
    proposal.write_text(json.dumps(quad))
    with pytest.raises(ValueError, match="mismatch"):
        open_card(path)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    from modules.annotation_studio.modular_annotation_studio import ModularAnnotationStudio
    monkeypatch.setattr("modules.annotation_studio.plugins.corner_condition_plugin.CHECKPOINT",
                        tmp_path / "no-checkpoint")
    app = qt.QApplication.instance() or qt.QApplication([])
    window = ModularAnnotationStudio()
    window.document_root = tmp_path / "out"
    window.resize(1680, 1050)
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()


def finish_test_card(editor):
    """Explicitly annotate intact corners in test fixtures without navigating."""
    doc = editor.document
    for key, label in doc.labels.items():
        if not label["findings"]:
            doc.mark_pristine(key)
    doc.fill_unreviewed(CORNERS, FIELDS)
    editor.changed()


def add_test_point(detail, field, score, xy=(20, 30)):
    detail.tools.button(0).click()
    detail.damage_buttons[field].click()
    detail.press(*xy, False)
    detail.scores.button(score).click()
    detail.commit.click()
    assert not detail.pending


def test_real_studio_switch_save_reopen_and_shortcuts(source, studio):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    second = source.with_name("other.png")
    original = source.read_bytes()
    second.write_bytes(original)
    assert studio.set_image_files([source, second])
    assert studio.plugin_manager.discover_plugins() == [
        "border_detection_plugin", "corner_condition_plugin", "edge_condition_plugin"]
    studio.plugin_selector.setCurrentIndex(2)
    QApplication.processEvents()
    editor = studio.document_plugin
    assert editor is studio.get_active_plugin()
    assert editor.tiles["TR"].pixmap.width() == 300
    assert not studio.save_document(final=True)
    assert studio.current_index == 0
    QTest.keyClick(studio, Qt.Key.Key_9)
    assert editor.key == "TR"
    editor.ratings_button.click()
    editor.field_picker.setCurrentIndex(editor.field_picker.findData("whitening"))
    assert editor.inputs["whitening"].isVisible()
    editor.inputs["whitening"].setCurrentIndex(2)
    editor.toggle_detail()
    assert open_card(source).labels["TR"]["observations"]["whitening"] == 1
    add_test_point(editor.detail, "whitening", 1)
    editor.unknown.click()
    editor.inspect("TR", 50, 60)
    assert studio._magnifier_locked_center == (1139, 50)
    assert not studio.magnifier_display.pixmap().isNull()
    finish_test_card(editor)
    QTest.keyClick(studio, Qt.Key.Key_Space)
    assert studio.current_index == 1
    assert open_card(source).confirmed
    editor.toggle_overview()
    editor.position_crop(100, 130)
    assert editor.document.labels["TL"]["crop_xywh"][:2] == [55, 85]
    studio.prev_image_placeholder()
    assert studio.current_index == 0
    assert editor.document.confirmed
    assert editor.document.labels["TR"]["observations"]["crease"] == UNKNOWN
    editor.select("TR")
    editor.ratings_button.click()
    assert editor.inputs["whitening"].currentData() == 1
    editor.toggle_detail()
    editor.detail.edit(editor.detail.listing.item(0))
    editor.detail.rate_and_save(2)
    assert studio.navigate_document(1)
    assert not open_card(source).confirmed
    assert open_card(source).labels["TR"]["observations"]["whitening"] == 2
    assert editor.document.labels["TL"]["crop_xywh"][:2] == [55, 85]
    finish_test_card(editor)
    assert studio.save_and_next_image()
    assert studio._annotation_complete
    assert studio._successfully_saved_indices == {1}
    editor.load_detail()
    editor.detail.edit(editor.detail.listing.item(0))
    editor.detail.remove_item()
    add_test_point(editor.detail, "wear", 1)
    assert not studio._annotation_complete
    assert studio.close()
    assert open_card(second).labels["TL"]["observations"]["wear"] == 1
    assert source.read_bytes() == second.read_bytes() == original


def test_save_failure_keeps_current_card_grid_and_editor(source, studio, monkeypatch):
    assert studio.load_plugin_from_file("corner_condition_plugin")
    other = source.with_name("next.png")
    other.write_bytes(source.read_bytes())
    assert studio.set_image_files([source, other])
    editor = studio.document_plugin
    finish_test_card(editor)

    def fail(*args):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(editor.document, "save", fail)
        editor.detail_button.click()
        assert editor.canvas.currentWidget() is editor.grid
        assert not studio.save_and_next_image()
        studio.next_image_placeholder()
        assert not studio.load_plugin_from_file("border_detection_plugin")
        assert studio.current_index == 0 and studio.document_plugin is editor
        assert not studio.close()
        assert "disk full" in studio.plugin_status_label.text()
    assert studio.save_and_next_image()
    assert studio.current_index == 1
    assert not studio.set_image_files([source, source])
    assert studio.current_index == 1


def test_location_is_bound_to_positive_observation_and_source_pixels(source, studio):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    QApplication.processEvents()
    QTest.keyClick(studio, Qt.Key.Key_3, Qt.KeyboardModifier.KeypadModifier)
    assert editor.key == "BR"
    editor.ratings_button.click()
    editor.field_picker.setCurrentIndex(editor.field_picker.findData("fold"))
    assert not editor.point_buttons["fold"].isVisible()
    editor.inputs["fold"].setCurrentIndex(2)
    editor.point_buttons["fold"].click()
    tile = editor.tiles["BR"]
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.viewport().center())
    assert studio.save_draft()
    label = open_card(source).labels["BR"]
    x, y = label["points"]["fold"]
    assert abs(x - 1050) <= 3 and abs(y - 1450) <= 3
    editor.inputs["fold"].setCurrentIndex(1)
    assert editor.document.labels["BR"]["points"] == {}
    editor.undo()
    assert editor.document.labels["BR"]["points"] == label["points"]
    editor.document.labels["BR"]["points"]["fold"] = [0, 0]
    assert not studio.save_draft()
    editor.remove_point("fold", None)
    assert studio.save_draft()


def test_offscreen_switch_retires_pending_detector_and_restores_draft(source, studio, monkeypatch):
    from PyQt6.QtTest import QTest
    from modules.annotation_studio.plugins.border_detection_plugin import (
        BorderDetectionPlugin, BorderDetectionSettingsWidget,
    )
    calls = []
    monkeypatch.setattr(BorderDetectionPlugin, "_load_default_model", lambda self: None)
    monkeypatch.setattr(BorderDetectionSettingsWidget, "load_model", lambda self: None)
    monkeypatch.setattr(BorderDetectionSettingsWidget, "run_detection",
                        lambda *a, **kw: calls.append(kw))
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    studio.document_plugin.inputs["wear"].setCurrentIndex(2)
    assert studio.load_plugin_from_file("border_detection_plugin")
    assert studio.workspace.currentWidget() is studio.image_panel
    assert studio.load_plugin_from_file("corner_condition_plugin")
    QTest.qWait(650)
    assert not calls
    assert studio.document_plugin.inputs["wear"].currentData() == 1
    assert not studio.document_plugin.document.confirmed
    assert studio.active_key == studio.plugin_selector.currentData()


def test_confirmed_record_rechecked_and_autosave_on_idle(source, studio):
    from PyQt6.QtTest import QTest
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    finish_test_card(editor)
    QTest.qWait(800)
    assert not editor.document.dirty and not open_card(source).confirmed
    assert studio.save_and_next_image()
    assert open_card(source).confirmed
    before = editor.document.store.paths["TR"].read_bytes()
    editor.document.store.paths["TR"].write_bytes(b"wrong")
    with pytest.raises(ValueError, match="changed"):
        editor.document.save(True)
    assert before != editor.document.store.paths["TR"].read_bytes()


def test_failed_confirmation_preserves_draft_and_can_recover_elsewhere(source, studio, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    editor.inputs["tip_loss"].setCurrentIndex(2)
    assert not studio.save_document(final=True)
    assert open_card(source).labels["TL"]["observations"]["tip_loss"] == 1
    concurrent = open_card(source)
    concurrent.fill_unreviewed(CORNERS, FIELDS, UNKNOWN)
    concurrent.save()
    editor.inputs["tip_loss"].setCurrentIndex(3)
    assert not studio.save_draft()
    destination = source.parent / "recovery"
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *args: str(destination))
    studio.change_document_root()
    assert studio.document_root == destination
    assert not editor.document.dirty
    assert open_card(source).labels["TL"]["observations"]["tip_loss"] == 1
    saved = json.loads((destination / "TL" / "card.json").read_bytes())
    assert saved["label"]["observations"]["tip_loss"] == 2
    assert saved["status"] == "draft"


@pytest.mark.parametrize("size", [300, 400, 512, 640, 800])
@pytest.mark.parametrize("key", CORNERS)
def test_lossless_normalization_all_corners(key, size):
    from modules.annotation_studio.corner_geometry import (
        TURNS, decode_mask, encode_mask, normalized_sample, rotate_point, transform_shape,
    )
    scan = np.zeros((size+10, size+20, 3), np.uint8)
    mask = np.zeros((size, size), np.uint8)
    x = size-1 if key[1] == "R" else 0
    y = size-1 if key[0] == "B" else 0
    scan[y+3, x+9] = [1, 8, 234]
    mask[y, x] = mask[15, 23] = 1
    label = dict(crop_xywh=[9, 3, size, size], points={"fold": [x+9, y+3]},
                 findings=[dict(shape=dict(kind="mask", bits=encode_mask(mask))),
                           dict(shape=dict(kind="line", vertices=[[x, y], [23, 15]]))])
    image, items, points = normalized_sample(scan, label, key)
    assert image[0, 0].tolist() == [1, 8, 234]
    assert points["fold"] == [0, 0]
    actual = decode_mask(items[0]["shape"]["bits"], size)
    assert actual.sum() == 2
    for u, v in items[1]["shape"]["vertices"]:
        assert actual[v, u]
    for item, original in zip(items, label["findings"]):
        assert transform_shape(item["shape"], size, -TURNS[key]) == original["shape"]
    assert rotate_point([0, 0], size, -TURNS[key]) == [x, y]


def set_historical_size(doc, side):
    doc.size = side
    for key, label in doc.labels.items():
        x = 0 if key[1] == "L" else doc.width - side
        y = 0 if key[0] == "T" else doc.height - side
        label["crop_xywh"] = [x, y, side, side]


def test_old_label_reopens_and_quick_location_survives_new_mark(source):
    doc = open_card(source)
    set_historical_size(doc, 400)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.labels["TR"]["observations"]["crease"] = 3
    doc.labels["TR"]["points"]["crease"] = [1111, 50]
    doc.save(True)
    for path in doc.store.paths.values():
        value = json.loads(path.read_bytes())
        del value["capture"]
        for field in ("tip_xy", "normalize_ccw", "findings"):
            del value["label"][field]
        value["schema"] = "corner_rgb_v1"
        path.write_text(json.dumps(value))
    original = doc.store.paths["TR"].read_bytes()
    doc = open_card(source)
    doc.save(True)
    assert doc.legacy and doc.store.paths["TR"].read_bytes() == original
    obj = {"class": "crease", "severity": 2, "method": "manual", "id": "first",
           "shape": {"kind": "line", "vertices": [[2, 4], [4, 6]]}}
    doc.update_finding("TR", obj)
    doc.undo()
    assert doc.labels["TR"]["points"]["crease"] == [1111, 50]
    doc.undo(redo=True)
    doc.save(True)
    doc = open_card(source)
    label = doc.labels["TR"]
    assert not doc.legacy and not label["points"]
    assert label["findings"][1]["shape"]["vertices"] == [[311, 50]]
    assert label["observations"]["crease"] == 5
    doc.update_finding("TR", replace_id=label["findings"][1]["id"])
    assert label["observations"]["crease"] == 2
    doc.update_finding("TR", replace_id="first")
    assert label["observations"]["crease"] is None
    with pytest.raises(ValueError, match="Review"):
        doc.save(True)


@pytest.fixture
def detail(studio, source):
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtTest import QTest
    from PyQt6.QtCore import Qt
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    editor.normalized.setChecked(True)
    QApplication.processEvents()
    tile = editor.tiles["TR"]
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.viewport().center())
    QApplication.processEvents()
    assert editor.editing() and editor.key == "TR"
    yield editor.detail
    editor.detail.reset()


def test_editor_mouse_keyboard_autosave_and_multiple_issues(detail, studio, source):
    from PyQt6.QtCore import Qt, QPointF
    from PyQt6.QtTest import QTest
    editor = detail.plugin
    view = detail.view
    assert detail.tool == "SAM 2"
    detail.set_tool(0)
    view.zoom(1)
    pos = view.mapFromScene(QPointF(83, 101))
    QTest.mouseClick(view.viewport(), Qt.MouseButton.LeftButton, pos=pos)
    assert detail.vertices == [[83, 101]]
    QTest.keyClick(view, Qt.Key.Key_2, Qt.KeyboardModifier.AltModifier)
    assert not detail.pending
    assert len(detail.items) == 1
    detail.set_tool(0)
    detail.press(90, 58, False)
    editor.select("BL")
    editor.normalized.click()
    assert not studio.save_and_next_image()
    assert editor.key == "TR" and not editor.normalized.isChecked()
    assert detail.vertices == [[241, 90]]
    editor.normalized.click()
    assert detail.vertices == [[90, 58]]
    QTest.qWait(800)
    first = open_card(source).labels["TR"]["findings"]
    assert len(first) == 1 and first[0]["shape"]["vertices"] == [[198, 83]]
    detail.scores.button(4).click()
    QTest.keyClick(view, Qt.Key.Key_Return)
    assert len(detail.items) == 2
    assert detail.items[1]["severity"] == 4
    detail.edit(detail.listing.item(0))
    detail.edit(detail.listing.item(1))
    assert detail.listing.currentRow() == 0
    detail.rate_and_save(5)
    assert detail.items[0]["severity"] == 5
    editor.undo()
    assert detail.items[0]["severity"] == 2
    editor.undo(True)
    assert detail.items[0]["severity"] == 5
    detail.damage_buttons["tear"].click()
    detail.set_tool(1)
    detail.press(9, 5, False)
    detail.rate_and_save(1)
    assert detail.pending
    detail.press(19, 9, False)
    detail.accept()
    finish_test_card(editor)
    assert studio.save_and_next_image()
    saved = open_card(source)
    assert saved.confirmed and all(saved.labels[k]["findings"][0]["class"] == "pristine" for k in ("TL", "BR", "BL"))
    assert saved.labels["TR"]["observations"]["whitening"] == 5
    assert [f["class"] for f in saved.labels["TR"]["findings"]] == ["whitening", "whitening", "tear"]


def test_segmentation_preview_cancel_and_edit_mask(detail, studio, source):
    from modules.annotation_studio.corner_geometry import decode_mask
    assert detail.tool == "SAM 2"
    mask = np.zeros((300, 300), np.uint8)
    mask[80, 60] = 1
    token = detail.token
    detail.reset()
    detail.receive_mask(token, [mask], "")
    assert not detail.pending
    detail.receive_mask(detail.token, [mask], "")
    assert detail.pending and not detail.items
    detail.set_tool(4)
    detail.radius.setValue(1)
    detail.press(33, 50, False)
    detail.drag(39, 50)
    detail.release()
    detail.press(35, 50, True)
    detail.release()
    assert not detail.mask[50, 35]
    detail.undo_mark()
    detail.rate_and_save(3)
    detail.plugin.normalized.click()
    detail.edit(detail.listing.item(0))
    assert detail.mask[60, 219]
    detail.rate_and_save(1)
    assert studio.save_draft()
    obj = open_card(source).labels["TR"]["findings"][0]
    saved = decode_mask(obj["shape"]["bits"], 300)
    assert saved[35, 249] and saved[60, 219] and saved.sum() == 8
    assert obj["severity"] == 1 and obj["method"] == "sam2.1-hiera-tiny"


def test_contour_independent_of_defect_and_invalid_shapes(detail):
    detail.set_tool(3)
    for xy in [(32, 99), (32, 38), (39, 32), (90, 31)]:
        detail.press(*xy, False)
    detail.accept()
    assert detail.items[0]["class"] == "physical_boundary"
    assert detail.items[0]["severity"] is None
    assert all(v is None for v in detail.plugin.document.labels["TR"]["observations"].values())
    detail.set_tool(2)
    for xy in [(1, 1), (2, 2), (3, 3)]:
        detail.press(*xy, False)
    detail.rate_and_save(3)
    assert detail.pending and len(detail.items) == 1
    detail.cancel()
    detail.set_tool(4)
    detail.press(10, 12, False)
    detail.release()
    detail.press(10, 12, True)
    detail.release()
    detail.rate_and_save(2)
    assert detail.pending and len(detail.items) == 1


def test_blind_comparison_preserves_identity_and_rejects_stale_records(detail, source):
    from modules.annotation_studio.plugins.corner_comparison import (
        ComparisonDialog, comparison_pairs, record_choice,
    )
    doc = detail.plugin.document
    root = doc.store.image.parent.parent
    log = root / "corner_preferences.jsonl"
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save()
    with pytest.raises(ValueError, match="Confirm"):
        comparison_pairs(detail.plugin, [doc.store.image])
    doc.save(True)
    dlg = ComparisonDialog(detail.plugin, [doc.store.image])
    assert len(dlg.pairs) == 6
    dlg.answer(None)
    assert not log.exists()
    dlg.answer("tie")
    record = json.loads(log.read_bytes())
    assert record["cleaner"] == "tie"
    assert record["left"]["corner"] != record["right"]["corner"]
    assert record["left"]["revision"] == json.loads(doc.store.paths["TL"].read_bytes())["revision"]
    other = source.with_name("another.png")
    Image.new("RGB", (1200, 1600), "red").save(other)
    second = open_card(other)
    second.fill_unreviewed(CORNERS, FIELDS)
    second.save(True)
    pairs, cards = comparison_pairs(detail.plugin, [doc.store.image, second.store.image])
    assert len(pairs) == 4
    for left, right in pairs:
        assert left[0]["corner"] == right[0]["corner"]
        assert left[0]["image_sha256"] != right[0]["image_sha256"]
    second.remember()
    second.save()
    with pytest.raises(ValueError, match="changed"):
        record_choice(cards, pairs[0], "left")
    assert len(log.read_bytes().splitlines()) == 1


def test_local_sam_missing_weights_rejected(tmp_path):
    from modules.annotation_studio.corner_sam import CornerSAM
    with pytest.raises(FileNotFoundError, match="Missing"):
        CornerSAM(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"test")
    with pytest.raises(ValueError, match="Unverified"):
        CornerSAM(tmp_path)


def test_settings_persist_on_next_scan_and_reopen(detail, source, studio, monkeypatch):
    from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QSpinBox

    def configure(dlg):
        stock, finish, shape = dlg.findChildren(QComboBox)
        stock.setCurrentText("Foil")
        finish.setCurrentText("Refractor")
        shape.setCurrentText("Factory rounded")
        dlg.findChild(QSpinBox).setValue(600)
        dlg.findChild(QCheckBox).setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", configure)
    editor = detail.plugin
    editor.card_settings()
    finish_test_card(editor)
    assert studio.save_and_next_image()
    doc = open_card(source)
    assert doc.metadata == dict(stock="Foil", finish="Refractor", factory_shape="Factory rounded", dpi=600)
    assert doc.size == 300 and doc.labels["BR"]["crop_xywh"] == [900, 1300, 300, 300]
    second = source.with_name("second.png")
    second.write_bytes(source.read_bytes())
    assert studio.set_image_files([second])
    assert editor.document.size == 300 and editor.document.metadata == doc.metadata
    editor.position_crop(25, 23)
    assert editor.document.labels["TL"]["tip_xy"] == [25, 23]
    assert editor.document.labels["TL"]["crop_origin"] == "manual"


@pytest.mark.skipif(os.environ.get("TRUSCORE_TEST_LOCAL_SAM") != "1",
                    reason="Opt in with a verified local SAM 2.1 Tiny checkpoint")
def test_offline_real_sam_clicks_and_reuse():
    from modules.annotation_studio.corner_sam import CornerSAM
    rgb = np.zeros((300, 300, 3), dtype=np.uint8)
    rgb[80:145, 100:135] = 255
    engine = CornerSAM()
    positive = [(117, 112, 1)]
    assert engine.predict(rgb, positive)
    first = engine.embedding
    corrected = engine.predict(rgb, positive + [(20, 20, 0)])
    assert engine.embedding is first
    assert len({m.tobytes() for m in corrected}) == len(corrected)
    assert all(m.shape == (300, 300) and m[112, 117] and not m[20, 20] for m in corrected)


def test_precision_gestures_and_sam_threshold(detail):
    from modules.annotation_studio.plugins.corner_detail import TOOLS
    assert detail.tool == "SAM 2" and "Eraser" not in TOOLS
    # Logits are rethresholded without discarding the foreground/background constraints.
    scores = np.full((300, 300), -3, dtype=np.float32)
    scores[7, 5:8] = [2, .5, -.5]
    detail.prompts = [(5, 7, 1), (20, 22, 0)]
    detail.receive_mask(detail.token, [scores, scores.copy()], "")
    assert len(detail.candidates) == 1 and detail.mask.sum() == 2
    detail.threshold.setValue(-4)
    assert detail.mask.sum() == 3
    detail.threshold.setValue(4)
    assert detail.mask.sum() == 1
    detail.threshold.setValue(9)
    assert detail.mask is None and not detail.candidates
    detail.threshold_label.click()
    assert detail.mask.sum() == 2
    detail.tools.button(TOOLS.index("Brush")).click()
    detail.radius.setValue(1)
    detail.press(32, 52, False)
    detail.drag(37, 52)
    detail.release()
    detail.press(35, 52, True)
    detail.release()
    assert detail.mask.sum() == 7
    detail.plugin.undo()
    assert detail.mask.sum() == 8
    detail.plugin.undo()
    assert detail.mask.sum() == 2
    detail.rate_and_save(1)
    assert detail.tool == "SAM 2"
    detail.edit(detail.listing.item(0))
    assert detail.tool == "Brush"
    detail.accept()
    assert detail.tool == "SAM 2"
    for tool, expected in (("Point", [[7, 8]]), ("Line", [[1, 2], [3, 4]]),
                           ("Polygon", [[1, 2], [3, 4], [7, 8]]),
                           ("Contour", [[1, 2], [3, 4], [7, 8]])):
        detail.tools.button(TOOLS.index(tool)).click()
        for xy in ((1, 2), (3, 4), (7, 8)):
            detail.press(*xy, False)
        assert detail.vertices == expected
        detail.press(1, 2, True)
        assert detail.vertices == expected[:-1]
        detail.cancel()
        if not detail.plugin.editing():
            detail.plugin.toggle_detail()


def test_tab_loops_same_card_and_space_starts_next_at_tl(source, studio):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    other = source.with_name("second.png")
    other.write_bytes(source.read_bytes())
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source, other])
    editor = studio.document_plugin
    editor.toggle_detail()
    QApplication.processEvents()
    view = editor.detail.view
    view.setFocus()
    for key in ("TR", "BL", "BR", "TL"):
        QTest.keyClick(view, Qt.Key.Key_Tab)
        assert editor.editing() and editor.key == key and studio.current_index == 0
    editor.detail.set_tool(1)
    editor.detail.press(10, 20, False)
    QTest.keyClick(view, Qt.Key.Key_Tab)
    assert editor.key == "TL" and editor.detail.pending
    editor.detail.cancel()
    QTest.keyClick(view, Qt.Key.Key_Right)
    assert studio.current_index == 0
    editor.select("BR")
    finish_test_card(editor)
    QTest.keyClick(view, Qt.Key.Key_Space)
    assert studio.current_index == 1 and editor.key == "TL" and editor.editing()
    assert editor.detail.tool == "SAM 2" and open_card(source).confirmed


def wait_for_resume(window):
    from PyQt6.QtTest import QTest
    for _ in range(200):
        if window.resume_progress is None:
            return
        QTest.qWait(10)
    pytest.fail("Resume worker did not finish")


def test_restart_resume_draft_out_of_order_and_open_export(source, studio, monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    files = [source, source.with_name("2.png"), source.with_name("3.png")]
    for path in files[1:]:
        path.write_bytes(source.read_bytes())
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files(files)
    editor = studio.document_plugin
    finish_test_card(editor)
    assert studio.save_and_next_image()
    editor.inputs["wear"].setCurrentIndex(3)
    assert studio.navigate_document(2)
    finish_test_card(editor)
    assert studio.save_and_next_image()
    assert studio.close()
    other = type(studio)()
    other.document_root = source.parent / "out"
    assert other.load_plugin_from_file("corner_condition_plugin")
    other.show()
    try:
        other.resume_document_batch()
        wait_for_resume(other)
        assert other.current_index == 1
        assert other._successfully_saved_indices == {0, 2}
        assert other.document_plugin.inputs["wear"].currentData() == 2
        changed = open_card(source)
        changed.remember()
        changed.save()
        other.resume_document_batch()
        wait_for_resume(other)
        assert other.current_index == 0
        assert other._successfully_saved_indices == {2}
        path = other.document_root / "images" / files[2].name
        monkeypatch.setattr(QFileDialog, "getOpenFileNames", lambda *a: ([str(path)], ""))
        assert other.open_annotated_images()
        assert len(other.image_files) == 1 and other.document_plugin.document.confirmed
        other.document_plugin.toggle_detail()
        d = other.document_plugin.detail
        d.edit(d.listing.item(0))
        d.remove_item()
        add_test_point(d, "wear", 1)
        assert other.save_draft()
        assert open_card(files[2]).labels["TL"]["observations"]["wear"] == 1
        assert not open_card(files[2]).confirmed
    finally:
        other.close()


def test_checkpoint_failure_keeps_card_and_invalid_state_intact(source, studio, monkeypatch):
    from modules.annotation_studio import document_batch
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    finish_test_card(studio.document_plugin)
    path = studio.document_batch.path
    prior = path.read_bytes()

    def fail(*args):
        raise OSError("checkpoint disk full")

    with monkeypatch.context() as patch:
        patch.setattr(document_batch, "save_session", fail)
        assert not studio.save_and_next_image()
        assert not studio._annotation_complete
        assert path.read_bytes() == prior
    assert studio.save_and_next_image()
    path.write_text("invalid")
    studio.resume_document_batch()
    assert studio.resume_progress is None and path.read_text() == "invalid"


def test_next_card_loads_only_unreviewed_predictions_and_keeps_human_edits(source, studio):
    images = source.parent / "images"
    images.mkdir()
    other = images / "predicted.png"
    other.write_bytes(source.read_bytes())
    folder = images.parent / "corner_proposals"
    folder.mkdir()
    sidecar = folder / "predicted.json"
    labels = open_card(source).labels
    suggestions = {k: {"crop_xywh": labels[k]["crop_xywh"], "suggestions": []} for k in CORNERS}
    suggestions["TR"]["suggestions"] = [
        {"id": i, "class": "whitening", "shape": {"kind": "point", "vertices": [[u, 43]]}}
        for i, u in (("one", 90), ("two", 107))]
    payload = dict(schema="corner_proposals_v1", coordinate_frame="tip_tl_pixels",
                   image_file=other.name, image_width=1200, image_height=1600,
                   image_sha256="incorrect", model_id="test-model-v1", corners=suggestions)
    sidecar.write_text(json.dumps(payload))
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source, other])
    editor = studio.document_plugin
    finish_test_card(editor)
    assert not studio.save_and_next_image() and studio.current_index == 0
    payload["image_sha256"] = hashlib.sha256(other.read_bytes()).hexdigest()
    sidecar.write_text(json.dumps(payload))
    assert studio.save_and_next_image()
    tr = editor.document.labels["TR"]
    assert tr["suggestions"][0]["shape"]["vertices"] == [[256, 90]]
    assert not tr["findings"]
    editor.pristine_button.click()
    assert editor.key == "TR"
    assert tr["observations"]["whitening"] is None and not studio.save_and_next_image()
    assert editor.editing() and editor.normalized.isChecked()
    detail = editor.detail
    detail.edit(detail.listing.item(0))
    assert detail.vertices == [[90, 43]]
    detail.accept()
    assert detail.pending and not tr["findings"]
    detail.rate_and_save(2)
    assert len(tr["suggestions"]) == 1 and tr["findings"][0]["model_id"] == "test-model-v1"
    assert studio.save_draft()
    assert studio.navigate_document(0) and studio.navigate_document(1)
    editor.select("TR")
    assert len(detail.items) == 2
    detail.edit(detail.listing.item(0))
    detail.remove_item()
    assert not editor.document.labels["TR"]["suggestions"]
    finish_test_card(editor)
    assert studio.save_and_next_image()
    sidecar.write_text("bad replacement")
    assert studio.navigate_document(0) and studio.navigate_document(1)
    assert editor.document.confirmed and len(editor.document.labels["TR"]["findings"]) == 1


@pytest.mark.parametrize("diameter", [1, 2, 5, 12, 47, 48])
def test_paint_and_erase_have_exact_selected_diameter(diameter):
    pytest.importorskip("PyQt6.QtWidgets")
    from modules.annotation_studio.plugins.corner_detail import brush_segment
    mask = np.zeros((80, 80), np.uint8)
    brush_segment(mask, (40, 40), (40, 40), diameter, 1)
    assert mask.any(axis=0).sum() == mask.any(axis=1).sum() == diameter
    brush_segment(mask, (40, 40), (40, 40), diameter, 0)
    assert not mask.any()


def test_sam_cutoff_keeps_selected_alternative(detail):
    scores = np.full((300, 300), -3, dtype=np.float32)
    scores[10:20, 10:20] = 2
    tiny = scores.copy()
    scores[20:50, 10:20] = 2
    detail.prompts = [(15, 15, 1)]
    detail.receive_mask(detail.token, [scores, tiny], "")
    detail.next_mask()
    assert detail.mask.sum() == 100
    detail.threshold.setValue(1)
    assert detail.mask.sum() == 100


@pytest.mark.parametrize("width,height,hint", [(1500, 2100, 600), (2090, 1495, 600),
                                               (600, 800, None), (3000, 4200, None)])
def test_new_scan_standard_and_dpi_is_only_an_estimate(tmp_path, width, height, hint):
    path = tmp_path / "standard.png"
    Image.new("RGB", (width, height), "navy").save(path)
    doc = CornerDocument(tmp_path / "out", path, hashlib.sha256(path.read_bytes()).hexdigest(),
                         width, height)
    assert doc.size == 300 and doc.estimated_dpi() == hint
    assert doc.labels["BR"]["crop_xywh"] == [width-300, height-300, 300, 300]
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    for record in doc.store.paths.values():
        value = json.loads(record.read_bytes())
        assert value["capture"]["dpi"] is None
        assert value["label"]["crop_xywh"][2:] == [300, 300]
    doc.metadata["dpi"] = 1200
    assert doc.scale_hint() == "1200 DPI"


def test_scale_hint_prefers_outline_to_scanner_margins(tmp_path):
    doc = CornerDocument(tmp_path / "out", tmp_path / "unused.png", "0"*64, 1880, 2550)
    assert doc.estimated_dpi() is None
    for key, xy in zip(CORNERS, ([150, 200], [1650, 200], [150, 2300], [1650, 2300])):
        doc.labels[key].update(tip_xy=xy, crop_origin="outer_quad")
    assert doc.estimated_dpi() == 600 and doc.metadata["dpi"] is None


@pytest.mark.parametrize("size", [400, 512, 640, 800])
def test_saved_v2_mask_retains_original_crop_and_bytes(tmp_path, size):
    from modules.annotation_studio.corner_geometry import encode_mask, normalized_sample, decode_mask
    source = tmp_path / "prior.png"
    scan = np.zeros((2100, 1650, 3), np.uint8)
    Image.fromarray(scan).save(source)
    args = (tmp_path / "out", source, hashlib.sha256(source.read_bytes()).hexdigest(), 1650, 2100)
    doc = CornerDocument(*args)
    set_historical_size(doc, size)
    mask = np.zeros((size, size), np.uint8)
    mask[12, size-9] = 1
    doc.update_finding("TR", {"id": "old-mask", "class": "whitening", "severity": 1,
                              "method": "sam2.1-hiera-tiny",
                              "shape": {"kind": "mask", "bits": encode_mask(mask)}})
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(True)
    prior = [p.read_bytes() for p in doc.store.paths.values()]
    reopened = CornerDocument(*args)
    assert reopened.size == size
    crop, items, _ = normalized_sample(scan, reopened.labels["TR"], "TR")
    assert crop.shape == (size, size, 3)
    assert decode_mask(items[0]["shape"]["bits"], size)[8, 12]
    reopened.save(True)
    assert [p.read_bytes() for p in doc.store.paths.values()] == prior


def test_normalize_while_sam_working_then_brush_reorient_and_undo(detail, studio, source, monkeypatch):
    from modules.annotation_studio.corner_geometry import decode_mask
    from modules.annotation_studio.plugins import corner_detail
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    queue = []
    class Pool:
        @staticmethod
        def globalInstance():
            return Pool()

        def start(self, job):
            queue.append(job)

    monkeypatch.setattr(corner_detail, "QThreadPool", Pool)
    editor = detail.plugin
    check = editor.normalized
    detail.press(25, 17, False)
    assert detail.busy
    check.click()
    assert not check.isChecked() and detail.prompts == [(282, 25, 1)]
    scores = np.full((300, 300), -5, dtype=np.float32)
    scores[17, 25] = 1
    job = queue.pop()
    job.signals.ready.emit(job.token, [scores], "")
    assert detail.mask[25, 282] and detail.mask.sum() == 1
    QTest.mouseClick(check, Qt.MouseButton.LeftButton)
    assert check.isChecked() and "normalized" in check.text()
    assert detail.mask[17, 25] and detail.prompts == [(25, 17, 1)]
    detail.threshold.setValue(2)
    assert detail.mask[17, 25]
    detail.set_tool(4)
    detail.radius.setValue(1)
    detail.press(70, 83, False)
    detail.release()
    detail.view.zoom(4)
    zoom = detail.view.transform().m11()
    check.click()
    assert detail.view.transform().m11() == zoom
    assert detail.mask[70, 216] and detail.mask.sum() == 2
    detail.undo_mark()
    assert detail.mask[25, 282] and detail.mask.sum() == 1
    check.click()
    detail.rate_and_save(2)
    assert studio.save_draft()
    saved = open_card(source).labels["TR"]["findings"][0]
    assert decode_mask(saved["shape"]["bits"], 300)[25, 282]
    assert check.isChecked() and "normalized" in check.text()
    editor.select("BR")
    editor.toggle_detail()
    assert check.isChecked() and editor.tiles["BR"].pixmap.width() == 300


def test_empty_plugin_exposes_only_ready_message_until_valid_scan(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QPushButton, QCheckBox, QComboBox

    assert studio.load_plugin_from_file("corner_condition_plugin")
    editor = studio.document_plugin
    QApplication.processEvents()
    assert editor.ready.isVisible() and "loaded successfully" in editor.ready.text()
    assert not editor.controls.isVisible()
    assert not any(w.isVisible() for kind in (QPushButton, QComboBox, QCheckBox)
                   for w in editor.panel.findChildren(kind))
    assert all(not button.isVisible() for button in studio.document_save_buttons)
    assert not studio.card_counter.isVisible() and not studio.prev_btn.isVisible()
    assert {"Resume batch", "Open annotated", "Change export folder"} <= {
        button.text() for button in studio.document_actions.findChildren(QPushButton) if button.isVisible()}
    assert not studio.set_image_files([source.with_name("missing.png")])
    for key in (Qt.Key.Key_F1, Qt.Key.Key_F2, Qt.Key.Key_A, Qt.Key.Key_Tab, Qt.Key.Key_Space):
        QTest.keyClick(studio, key)
    assert editor.document is None and editor.ready.isVisible()
    assert not studio.document_root.exists()
    assert studio.set_image_files([source])
    QApplication.processEvents()
    assert not editor.ready.isVisible() and editor.controls.isVisible()
    assert all(button.isVisible() for button in studio.document_save_buttons)
    assert editor.progress.text() == "0 of 4 corners reviewed"
    assert not editor.ratings.isVisible()
    assert not any("13 open" in tile.text() for tile in editor.titles.values())
    assert not any(b.text().startswith(("F1", "F2", "F3", "F4"))
                   for b in editor.panel.findChildren(QPushButton))
    assert not editor.document.dirty


def test_one_pass_combines_multiple_defects_and_optional_ratings(detail, studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest

    editor = detail.plugin
    assert detail.threshold_panel.isVisible() and not detail.brush_controls.isVisible()
    assert detail.listing.count() == 0 and not detail.remove.isVisible()
    detail.set_tool(4)
    assert detail.brush_controls.isVisible() and not detail.threshold_panel.isVisible()
    detail.set_tool(3)
    assert not detail.damage_controls.isVisible() and not detail.score_hint.isVisible()
    detail.set_tool(0)
    assert detail.damage_controls.isVisible() and detail.score_hint.isVisible()
    for field, severity in (("Whitening", 1), ("Fold", 3)):
        detail.set_tool(0)
        detail.damage_buttons[field.lower()].click()
        detail.press(62, 91, False)
        assert not editor.ratings_button.isVisible() and detail.pending
        detail.rate_and_save(severity)
    assert detail.listing.isVisible() and not detail.remove.isVisible()
    detail.edit(detail.listing.item(0))
    assert detail.remove.isVisible()
    detail.cancel()
    add_test_point(detail, "wear", 2)
    add_test_point(detail, "tip_loss", 3)
    assert studio.save_and_next_image() and editor.key == "BL"
    add_test_point(detail, "crease", 1)
    editor.toggle_detail()
    editor.select("TR")
    editor.ratings_button.click()
    assert editor.ratings.isVisible()
    editor.field_picker.setCurrentIndex(editor.field_picker.findData("whitening"))
    assert not editor.inputs["whitening"].isEnabled()
    assert editor.progress.text() == "1 of 4 corners reviewed"
    assert "whitening" in editor.summary.text() and "fold" in editor.summary.text()
    editor.select("BL")
    editor.unknown.click()
    assert editor.progress.text() == "2 of 4 corners reviewed"
    assert "unassessable" in editor.summary.text()
    finish_test_card(editor)
    assert editor.progress.text() == "4 of 4 corners reviewed"
    assert studio.save_and_next_image()
    restored = open_card(source)
    assert restored.confirmed
    tr = restored.labels["TR"]
    assert [f["class"] for f in tr["findings"]] == ["whitening", "fold", "wear", "tip_loss"]
    assert tr["observations"]["wear"] == 2 and tr["observations"]["tip_loss"] == 3
    assert set(restored.labels["BL"]["observations"].values()) == {UNKNOWN, 1}


def test_tighter_sam_cutoff_is_recorded_and_can_exclude_all_pixels(detail, studio, source):
    scores = np.zeros((300, 300), np.float32)
    scores[9, 12:15] = [14, 6.25, 6.5]
    detail.prompts = [(12, 9, 1)]
    detail.receive_mask(detail.token, [scores], "")
    detail.threshold.setValue(24)
    assert detail.mask.sum() == 3
    detail.threshold.setValue(64)
    assert detail.threshold_label.text() == "Cutoff 16.00" and detail.mask is None
    detail.threshold.setValue(28)
    assert detail.mask.sum() == 1
    detail.rate_and_save(2)
    assert studio.save_draft()
    item = open_card(source).labels["TR"]["findings"][0]
    assert item["sam_cutoff"] == 7 and item["method"] == "sam2.1-hiera-tiny"


def test_card_defaults_survive_plugin_restart_and_respect_saved_exceptions(detail, studio, source, monkeypatch):
    from PyQt6.QtWidgets import QCheckBox, QComboBox, QDialog, QLabel, QSpinBox
    from modules.annotation_studio.plugins.corner_condition_plugin import CornerConditionPlugin

    def configure(dlg):
        assert any("300 × 300" in line.text() for line in dlg.findChildren(QLabel))
        assert dlg.findChild(QCheckBox).isChecked()
        dlg.findChildren(QComboBox)[0].setCurrentText("Paper")
        dlg.findChild(QSpinBox).setValue(600)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", configure)
    detail.plugin.card_settings()
    original = open_card(source)
    assert original.revision and original.metadata["stock"] == "Paper"
    second = source.with_name("new.png")
    second.write_bytes(source.read_bytes())
    args = (second, original.store.sha, 1200, 1600)
    editor = CornerConditionPlugin()
    assert editor.open_document(studio.document_root, *args).metadata == original.metadata
    assert editor.open_document(source.parent / "elsewhere", *args).metadata["dpi"] is None
    assert studio.set_image_files([second])

    def exception(dlg):
        dlg.findChild(QCheckBox).setChecked(False)
        dlg.findChildren(QComboBox)[0].setCurrentText("Chrome")
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(QDialog, "exec", exception)
    detail.plugin.card_settings()
    assert editor.open_document(studio.document_root, *args).metadata["stock"] == "Chrome"
    assert editor.capture_defaults(studio.document_root) == original.metadata


def test_studio_previews_legacy_crop_and_archives_exact_labels_before_save(studio, source):
    from modules.annotation_studio.corner_document import state_folder
    from modules.annotation_studio.corner_geometry import decode_mask, encode_mask
    doc = open_card(source)
    set_historical_size(doc, 400)
    mask = np.zeros((400, 400), np.uint8)
    mask[313, 355:357] = 1
    doc.update_finding("BR", {"id": "tiny", "class": "tear", "severity": 1, "method": "manual",
                              "shape": {"kind": "mask", "bits": encode_mask(mask)}})
    doc.update_finding("TR", {"id": "edge", "class": "bend", "severity": 2, "method": "manual",
                              "shape": {"kind": "line", "vertices": [[320, 3], [305, 5]]}})
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.labels["BL"]["observations"]["fold"] = 2
    doc.labels["BL"]["points"]["fold"] = [50, 1570]
    doc.save(True)
    old = {key: path.read_bytes() for key, path in doc.store.paths.items()}
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    preview = studio.document_plugin.document
    assert preview.size == 300 and not preview.confirmed and not preview.dirty
    assert preview.labels["BL"]["points"]["fold"] == [50, 1570]
    assert preview.labels["TR"]["findings"][0]["shape"]["vertices"] == [[220, 3], [205, 5]]
    bits = preview.labels["BR"]["findings"][0]["shape"]["bits"]
    np.testing.assert_array_equal(decode_mask(bits, 300), mask[100:, 100:])
    assert {key: path.read_bytes() for key, path in doc.store.paths.items()} == old
    assert not studio.save_document(final=True)
    preview.mark_pristine("TL")
    preview.update_finding("BL", {"id": "observed", "class": "fold", "severity": 2,
                                  "method": "manual", "shape": {"kind": "point", "vertices": [[51, 270]]}})
    assert studio.save_document(final=True)
    history = state_folder(studio.document_root) / "history"
    assert {p.stem: p.read_bytes() for p in history.glob("*/*.json")} == old
    saved = open_card(source)
    assert saved.confirmed and saved.size == 300 and saved.revision != doc.revision


def test_smaller_window_never_clips_marks(source):
    from modules.annotation_studio.corner_geometry import encode_mask
    doc = open_card(source)
    set_historical_size(doc, 400)
    mask = np.zeros((400, 400), np.uint8)
    mask[0, [1, 301]] = 1
    doc.update_finding("TL", {"id": "wide", "class": "tear", "severity": 1, "method": "manual",
                              "shape": {"kind": "mask", "bits": encode_mask(mask)}})
    doc.save()
    old = open_card(source)
    with pytest.raises(ValueError, match="TL marks"):
        old.prepare_standard_crop()
    assert old.size == 400 and old.labels == doc.labels
    old.store.verify_saved()


def test_corner_targets_are_read_only_aligned_and_repeatable(source):
    from modules.annotation_studio.corner_geometry import decode_mask, encode_mask
    from modules.annotation_studio.corner_targets import read_corner_targets
    with Image.open(source) as image:
        image.putpixel((1189, 20), (13, 127, 250))
        image.save(source)
    doc = open_card(source)
    doc.physical_card_id = "card-01"
    doc.metadata["dpi"] = 600
    mask = np.zeros((300, 300), np.uint8)
    mask[20, 289] = 1
    for i, shape in enumerate([{"kind": "polygon", "vertices": [[288, 21], [284, 21], [288, 30]]},
                               {"kind": "mask", "bits": encode_mask(mask)}]):
        doc.update_finding("TR", {"id": str(i), "class": "whitening", "severity": i+1,
                                  "method": "manual", "shape": shape})
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.labels["TR"]["observations"].update(fold=UNKNOWN, wear=UNKNOWN, chipping=1)
    doc.labels["TR"]["points"]["chipping"] = [1189, 20]
    doc.save(True)
    root = source.parent / "out"
    pairs = read_corner_targets(root, source.name)
    assert tuple(t["corner"] for _, t in pairs) == CORNERS
    for (rgb, target), (again, check) in zip(pairs, read_corner_targets(root, source.name)):
        assert rgb.shape == (300, 300, 3) and rgb.dtype == np.uint8
        np.testing.assert_array_equal(rgb, again)
        assert json.loads(json.dumps(target, allow_nan=False)) == check
        assert target["label_sha256"] == doc.store.previous and target["revision"] == doc.revision
    rgb, tr = pairs[1]
    assert rgb[10, 20].tolist() == [13, 127, 250]
    assert tr["physical_card_id"] == "card-01" and tr["capture"]["dpi"] == 600
    assert tr["severity"][:3] == [2, 1, 0] and tr["presence"][:3] == [1, 1, 0]
    assert tr["severity"][5] is tr["presence"][5] is tr["wear"] is None
    assert tr["dense_valid"][:3] == [False, False, True] and not tr["dense_valid"][5]
    assert tr["points"]["chipping"] == [20, 10]
    assert tr["findings"][0]["shape"]["vertices"][0] == [21, 11]
    assert decode_mask(tr["findings"][1]["shape"]["bits"], 300)[10, 20] == 1
    doc.store.verify_saved()


@pytest.mark.parametrize("case", ["physical", "draft", "missing", "mixed", "pending", "old", "image"])
def test_corner_targets_block_incomplete_or_mismatched_card(source, case):
    from modules.annotation_studio.corner_targets import read_corner_targets
    doc = open_card(source)
    if case == "old":
        set_historical_size(doc, 400)
    if case != "physical":
        doc.physical_card_id = "card-01"
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.save(case != "draft")
    path = doc.store.paths["BL"]
    if case == "pending":
        doc.store.pending.write_text("{}")
    elif case == "missing":
        path.rename(path.with_suffix(".bak"))
    elif case == "mixed":
        record = json.loads(path.read_bytes())
        record["revision"] = "other"
        path.write_text(json.dumps(record))
    elif case == "image":
        Image.new("RGB", (1200, 1600), "red").save(doc.store.image)
    with pytest.raises(ValueError):
        read_corner_targets(source.parent / "out", source.name)


def test_tightening_does_not_switch_to_another_sam_object(detail):
    scores = np.zeros((300, 300), np.float32)
    scores[1, 1] = 7
    detail.prompts = [(1, 1, 1)]
    detail.receive_mask(detail.token, [scores, np.full_like(scores, 15)], "")
    assert detail.mask.sum() == 1
    detail.threshold.setValue(32)
    assert detail.mask is None and detail.alternate.isVisible()
    detail.threshold.setValue(24)
    assert detail.mask.sum() == 1
    detail.threshold.setValue(32)
    detail.alternate.click()
    assert detail.mask.sum() == 90000


def test_complete_region_review_is_per_class_and_invalidated_on_edit(detail, studio, source):
    from modules.annotation_studio.corner_targets import read_corner_targets
    editor = detail.plugin
    doc = editor.document
    doc.physical_card_id = "card-01"
    check = editor.region_checks["whitening"]
    assert check.isHidden()
    marked = {"id": "a", "class": "whitening", "method": "manual", "severity": 2,
              "shape": {"kind": "polygon", "vertices": [[1, 2], [7, 9], [2, 8]]}}
    doc.update_finding("TR", marked)
    editor.refresh()
    assert check.isVisible() and not check.isChecked()
    check.click()
    finish_test_card(editor)
    assert studio.save_document(final=True)
    tr = read_corner_targets(studio.document_root, source.name)[1][1]
    assert tr["dense_valid"][0] and tr["severity"][0] == 2
    doc.update_finding("TR", dict(marked, id="b", shape={"kind": "point", "vertices": [[99, 4]]}))
    assert not doc.labels["TR"]["complete_regions"]
    with pytest.raises(ValueError, match="tracing"):
        doc.review_regions("TR", "whitening", True)
    doc.undo()
    assert doc.labels["TR"]["complete_regions"] == ["whitening"]
    doc.update_finding("TR", dict(marked, severity=3), "a")
    assert not doc.labels["TR"]["complete_regions"]


def test_recover_interrupted_large_crop_without_publishing_on_open(source, monkeypatch):
    from modules.annotation_studio.corner_document import state_folder
    monkeypatch.setenv("XDG_STATE_HOME", str(source.parent / "state"))
    doc = open_card(source)
    set_historical_size(doc, 400)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.labels["TL"]["observations"]["bend"] = 2
    publish = annotation_store._publish

    def interrupt(path, data, **kwargs):
        if path == doc.store.paths["TR"]:
            raise OSError("disk full")
        publish(path, data, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(annotation_store, "_publish", interrupt)
        with pytest.raises(OSError):
            doc.save()
    original = doc.store.pending.read_bytes()
    preview = open_card(source)
    preview.prepare_standard_crop()
    assert not preview.dirty and preview.store.pending.read_bytes() == original
    preview.save(final=True)
    assert open_card(source).labels["TL"]["observations"]["bend"] == 2
    history = state_folder(source.parent / "out") / "history"
    assert next(history.glob("*/transaction.json")).read_bytes() == original


def test_paired_scan_names_use_shared_identity_and_face(source):
    from modules.annotation_studio.corner_targets import read_corner_targets
    for side, face in (("a", "front"), ("b", "back")):
        path = source.with_name(f"000123_{side}.png")
        path.write_bytes(source.read_bytes())
        doc = open_card(path)
        assert doc.physical_card_id == "000123"
        doc.fill_unreviewed(CORNERS, FIELDS)
        doc.save(True)
        pairs = read_corner_targets(path.parent / "out", path.name)
        assert all(t["face"] == face and t["physical_card_id"] == "000123" for _, t in pairs)
    doc.remember()
    doc.physical_card_id = "000124"
    doc.save(True)
    with pytest.raises(ValueError, match="conflicts"):
        read_corner_targets(path.parent / "out", path.name)
    assert open_card(source).physical_card_id is None


def test_grid_and_detail_magnifier_follow_hovered_corner_and_toggle(studio, source):
    # Deliberately asymmetric pixels expose rotation, reflection and off-by-one errors.
    y, x = np.indices((1600, 1200), dtype=np.uint16)
    scan = np.stack([x % 251, y % 241, (x + 2*y) % 239], axis=-1).astype(np.uint8)
    Image.fromarray(scan).save(source)
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin

    def check_pixels(expected, u, v, zoom):
        image = studio.magnifier_display.pixmap().toImage()
        assert not image.isNull()
        for dx, dy in ((0, 0), (9, 13), (13, 9), (-5, -7)):
            rgb = image.pixelColor(200 + dx*zoom, 200 + dy*zoom).getRgb()[:3]
            want = expected[v+dy, u+dx] if u+dx >= 0 and v+dy >= 0 else (0, 0, 0)
            assert rgb == tuple(want)

    for key, turns in zip(CORNERS, (0, 1, 3, 2)):
        editor.normalized.setChecked(True)
        left, top, _, _ = editor.document.labels[key]["crop_xywh"]
        crop = scan[top:top+300, left:left+300]
        normalized = np.rot90(crop, turns)
        editor.tiles[key].hovered.emit(32, 55)
        for zoom in (2, 4):
            studio.set_magnification(zoom)
            check_pixels(normalized, 32, 55, zoom)
        anchor = studio._magnifier_locked_center
        editor.normalized.click()
        assert studio._magnifier_locked_center == anchor
        check_pixels(crop, anchor[0]-left, anchor[1]-top, 4)
        editor.normalized.click()
        check_pixels(normalized, 32, 55, 4)
        editor.select(key)
        editor.toggle_detail()
        editor.detail.view.inspected.emit(1, 2)
        for zoom in (4, 2):
            studio.set_magnification(zoom)
            check_pixels(normalized, 1, 2, zoom)
        assert studio.magnifier_follow_btn.isHidden()
        editor.cycle_selection()
        assert studio._magnifier_locked_center is None
        editor.show_grid()
    editor.tiles["TR"].hovered.emit(32, 55)
    editor.toggle_overview()
    assert studio._magnifier_locked_center is None
    editor.overview.hovered.emit(100, 175)
    check_pixels(scan, 100, 175, 2)
    assert not editor.document.dirty
    editor.show_grid()
    editor.tiles["BR"].hovered.emit(40, 55)
    assert studio._magnifier_turns == 2
    assert studio.load_plugin_from_file("border_detection_plugin")
    assert studio._magnifier_turns == 0
    assert not studio.magnifier_follow_btn.isHidden()


def test_contour_allows_optional_tip_rating_and_exports_both(detail, studio, source):
    from modules.annotation_studio.corner_targets import read_corner_targets
    editor = detail.plugin
    editor.document.physical_card_id = "trace-test"
    detail.set_tool(3)
    vertices = [[32, 99], [32, 38], [39, 32], [90, 31]]
    for xy in vertices:
        detail.press(*xy, False)
    detail.accept()
    assert editor.detail.damage_buttons["tip_loss"].isVisible()
    assert "Tip condition" in detail.message.text()
    finish_test_card(editor)
    doc = editor.document
    assert doc.labels["TR"]["observations"]["tip_loss"] == 0
    assert doc.labels["TL"]["observations"]["tip_loss"] == 0
    add_test_point(detail, "tip_loss", 3)
    assert studio.save_document(final=True)
    assert open_card(source).labels["TR"]["observations"]["tip_loss"] == 3
    _, target = read_corner_targets(studio.document_root, source.name)[1]
    assert target["tip_loss"] == 3
    assert target["condition_findings"][0]["class"] == "tip_loss"
    trace, = target["findings"]
    assert trace["class"] == "physical_boundary" and trace["severity"] is None
    assert trace["shape"] == {"kind": "contour", "vertices": vertices}


def test_space_defaults_only_active_corner_and_returns_to_skipped_one(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    editor.inputs["wear"].setCurrentText("Trace")
    editor.select("BR")
    editor.toggle_detail()
    QTest.keyClick(editor.detail.view, Qt.Key.Key_P)
    QApplication.processEvents()
    assert studio.current_index == 0 and editor.key == "TL"
    assert editor.inputs["tip_loss"].currentData() is None
    assert editor.inputs["wear"].currentText() == "Trace"
    saved = open_card(source)
    assert set(saved.labels["BR"]["observations"].values()) == {0}
    assert saved.labels["TL"]["observations"]["wear"] == 1
    assert saved.labels["TL"]["observations"]["tip_loss"] is None
    close_button = next(b for b in studio.document_save_buttons if b.text() == "Save draft and close")
    close_button.click()
    assert not studio.isVisible() and not open_card(source).confirmed


def test_reopened_draft_review_order_and_shortcut_after_choosing_tip(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    doc = open_card(source)
    doc.remember()
    doc.labels["TL"]["observations"]["wear"] = 1
    doc.save()
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    QApplication.processEvents()
    editor.toggle_detail()
    add_test_point(editor.detail, "tip_loss", 1)
    assert studio.save_and_next_image()
    assert editor.editing() and editor.key == "TR"
    for key in ("TR", "BL", "BR"):
        assert editor.key == key
        QTest.keyClick(editor.detail.view, Qt.Key.Key_P)
    saved = open_card(source)
    assert saved.confirmed
    assert saved.labels["TL"]["observations"]["wear"] == 1
    assert saved.labels["TL"]["observations"]["tip_loss"] == 1


def test_pending_close_saves_accepted_work_and_requires_explicit_discard(detail, studio, source, monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    detail.set_tool(0)
    detail.press(9, 15, False)
    detail.rate_and_save(2)
    detail.set_tool(0)
    detail.press(30, 32, False)
    assert detail.pending
    choices = iter((QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Discard))

    def decide(parent, title, text, buttons, default):
        assert default == QMessageBox.StandardButton.Cancel
        assert len(open_card(source).labels["TR"]["findings"]) == 1
        return next(choices)

    monkeypatch.setattr(QMessageBox, "question", decide)
    assert not studio.close() and detail.pending
    assert studio.close() and not detail.pending
    assert len(open_card(source).labels["TR"]["findings"]) == 1


def test_failed_draft_write_takes_priority_over_review_hint(studio, source, monkeypatch):
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    doc = studio.document_plugin.document
    doc.mark_pristine("TL")
    with monkeypatch.context() as patch:
        def fail(records):
            raise OSError("disk full")

        patch.setattr(doc.store, "save", fail)
        assert not studio.save_and_next_image()
        assert "disk full" in studio.plugin_status_label.text()
        assert not studio.close() and doc.dirty
    assert studio.close()


def test_space_four_corner_loop_and_two_click_crease(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication

    second = source.with_name("next.png")
    second.write_bytes(source.read_bytes())
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source, second])
    editor = studio.document_plugin
    editor.toggle_detail()
    QApplication.processEvents()
    detail = editor.detail
    assert editor.key == "TL" and editor.normalized.isChecked()
    editor.inputs["wear"].setCurrentText("Trace")
    detail.threshold.setValue(40)
    detail.radius.setValue(12)
    detail.tools.button(1).click()
    detail.press(10, 20, False)
    detail.press(35, 42, False)
    detail.damage_buttons["crease"].click()
    detail.scores.button(3).click()
    assert detail.scores.button(3).isChecked()
    assert not editor.document.labels["TL"]["findings"]
    assert editor.document.labels["TL"]["observations"]["crease"] is None
    QTest.keyClick(detail.view, Qt.Key.Key_Space)
    assert editor.key == "TL" and detail.pending
    detail.commit.click()
    assert detail.listing.count() == 1 and not detail.pending
    editor.normalized.click()
    assert not editor.normalized.isChecked()
    QTest.keyClick(detail.view, Qt.Key.Key_Space)
    assert editor.key == "TR" and editor.editing() and editor.normalized.isChecked()
    assert detail.tool == "SAM 2" and detail.category == "whitening"
    assert detail.severity is None and detail.scores.checkedId() == -1
    assert detail.threshold.value() == 0 and detail.radius.value() == 5
    assert detail.listing.count() == 0 and not detail.pending
    first = open_card(source)
    assert not first.confirmed
    assert set(first.labels["TR"]["observations"].values()) == {None}
    tl = first.labels["TL"]
    assert tl["observations"]["tip_loss"] == 0 and tl["observations"]["wear"] == 1
    assert tl["observations"]["crease"] == 3 and tl["observations"]["fold"] == 0
    item, = tl["findings"]
    assert item["class"] == "crease" and item["severity"] == 3
    assert item["shape"] == {"kind": "line", "vertices": [[10, 20], [35, 42]]}
    add_test_point(detail, "tear", 1)
    editor.unknown.click()
    for key in ("BL", "BR"):
        if key == "BL":
            QTest.keyClick(detail.view, Qt.Key.Key_Space)
        else:
            editor.pristine_button.click()
        assert editor.key == key and studio.current_index == 0 and editor.editing()
        assert not open_card(source).confirmed
    editor.pristine_button.click()
    assert studio.current_index == 1 and editor.key == "TL" and editor.editing()
    saved = open_card(source)
    assert saved.confirmed and saved.labels["TR"]["observations"]["tip_loss"] == UNKNOWN
    assert set(saved.labels["BR"]["observations"].values()) == {0}
    assert editor.inputs["tip_loss"].currentData() is None
    assert editor.inputs["wear"].currentData() is None
    assert not editor.document.dirty and not editor.document.store.image.exists()


def test_partial_review_resume_and_save_failure_stay_on_correct_corner(studio, source, monkeypatch):
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    with monkeypatch.context() as patch:
        def fail(records):
            raise OSError("disk full")

        patch.setattr(editor.document.store, "save", fail)
        editor.pristine_button.click()
        assert editor.key == "TL" and studio.current_index == 0
        assert "disk full" in studio.plugin_status_label.text()
    assert studio.save_and_next_image()
    assert editor.key == "TR" and editor.editing()
    assert studio.set_image_files([source])
    assert editor.key == "TR"
    assert editor.document.labels["TR"]["observations"]["wear"] is None
    editor.cycle_selection()
    editor.cycle_selection()
    assert editor.key == "BR"
    editor.pristine_button.click()
    assert editor.key == "TR"
    editor.pristine_button.click()
    assert editor.key == "BL"
    assert not open_card(source).confirmed
    editor.pristine_button.click()
    assert studio._annotation_complete
    assert open_card(source).confirmed


def test_four_explicit_pristine_reviews_gate_space_tab_and_confirmation(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    from modules.annotation_studio.corner_targets import read_corner_targets
    second = source.with_name("next.png")
    second.write_bytes(source.read_bytes())
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source, second])
    QApplication.processEvents()
    editor = studio.document_plugin
    editor.document.physical_card_id = "explicit"
    for key in (Qt.Key.Key_A, Qt.Key.Key_Space, Qt.Key.Key_Tab):
        QTest.keyClick(studio, key)
    assert editor.key == "TR" and not editor.document.dirty
    assert not editor.document.store.image.exists()
    assert not studio.save_document(final=True)
    assert not studio.next_image_placeholder()
    assert studio.current_index == 0
    for corner in ("TR", "BL", "BR"):
        assert editor.key == corner
        editor.pristine_button.click()
        saved = open_card(source)
        assert not saved.confirmed and studio.current_index == 0
        finding, = saved.labels[corner]["findings"]
        assert finding["class"] == "pristine" and finding["severity"] == 0
        assert finding["shape"] == {"kind": "review"}
        assert set(saved.labels[corner]["observations"].values()) == {0}
    assert editor.key == "TL"
    assert not studio.save_and_next_image()
    editor.select("BR")
    assert "Pristine corner" in editor.detail.listing.item(0).text()
    assert "No Damage" in editor.detail.listing.item(0).text()
    editor.select("TL")
    QTest.keyClick(editor.detail.view, Qt.Key.Key_P)
    assert studio.current_index == 1 and editor.key == "TL"
    assert not editor.document.dirty
    for _, target in read_corner_targets(studio.document_root, source.name):
        assert target["pristine"] and not target["findings"] and not target["condition_findings"]
        assert target["severity"] == [0] * 11 and all(target["dense_valid"])
        assert target["wear"] == target["tip_loss"] == 0


def test_button_workflow_crease_tip_and_wear_roundtrip(detail, studio, source):
    from PyQt6.QtWidgets import QComboBox
    from modules.annotation_studio.corner_targets import read_corner_targets
    from modules.annotation_studio.corner_document import DEFECTS
    editor = detail.plugin
    editor.document.physical_card_id = "test-conditions"
    assert not any(c.isVisible() for c in editor.panel.findChildren(QComboBox))
    assert set(detail.damage_buttons) == set(FIELDS)
    detail.tools.button(1).click()
    detail.damage_buttons["crease"].click()
    detail.press(43, 19, False)
    detail.press(55, 93, False)
    detail.scores.button(3).click()
    assert not editor.document.labels["TR"]["findings"]
    assert not studio.save_and_next_image()
    detail.commit.click()
    assert detail.tool == "SAM 2" and detail.severity is None
    assert detail.category == "whitening" and detail.listing.count() == 1
    assert "Crease" in detail.listing.item(0).text()
    detail.tools.button(0).click()
    detail.damage_buttons["tip_loss"].click()
    assert "Minor" in detail.scores.button(2).text()
    detail.scores.button(2).click()
    assert detail.pending and not studio.save_and_next_image()
    detail.commit.click()
    assert "Minor point loss" in detail.listing.item(1).text()
    add_test_point(detail, "wear", 3, (37, 15))
    assert detail.listing.count() == 3
    editor.pristine_button.click()
    assert editor.key == "TR" and len(editor.document.labels["TR"]["findings"]) == 3
    assert studio.save_and_next_image()
    for corner in ("BL", "BR", "TL"):
        assert editor.key == corner
        editor.pristine_button.click()
    assert studio._annotation_complete
    _, target = read_corner_targets(studio.document_root, source.name)[1]
    assert target["defect_order"] == list(DEFECTS) and not target["pristine"]
    line, = target["findings"]
    assert line["class"] == "crease" and line["severity"] == 3
    assert line["shape"] == {"kind": "line", "vertices": [[43, 19], [55, 93]]}
    assert target["tip_loss"] == 2 and target["wear"] == 3
    tip, wear = target["condition_findings"]
    assert tip["shape"] == {"kind": "review"}
    assert wear["shape"] == {"kind": "point", "vertices": [[37, 15]]}


def test_pristine_rejects_unknown_and_can_be_removed_edited_and_undone(detail, studio, source):
    editor = detail.plugin
    doc = editor.document
    editor.unknown.click()
    editor.pristine_button.click()
    assert editor.key == "TR" and not doc.labels["TR"]["findings"]
    assert not studio.save_and_next_image()
    editor.undo()
    editor.pristine_button.click()
    editor.select("TR")
    assert editor.is_pristine()
    detail.edit(detail.listing.item(0))
    detail.remove.click()
    assert not editor.is_pristine() and not studio.save_and_next_image()
    editor.undo()
    assert editor.is_pristine()
    editor.undo(True)
    add_test_point(detail, "tip_loss", 7)
    assert doc.labels["TR"]["observations"]["tip_loss"] == 7
    detail.edit(detail.listing.item(0))
    assert detail.scores.checkedId() == 7
    detail.scores.button(2).click()
    detail.commit.click()
    assert studio.save_draft()
    assert open_card(source).labels["TR"]["observations"]["tip_loss"] == 2


def test_tab_keeps_accepted_marks_and_leaves_defaults_unset_until_confirmation(detail, studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    editor = detail.plugin
    for key in ("TR", "BL", "BR", "TL"):
        assert editor.key == key
        add_test_point(detail, "chipping", 2)
        QTest.keyClick(detail.view, Qt.Key.Key_Tab)
        assert not studio._annotation_complete
    assert editor.key == "TR" and detail.listing.count() == 1
    assert studio.save_draft()
    for label in open_card(source).labels.values():
        assert label["observations"]["chipping"] == 2
        assert label["observations"]["wear"] is None
    QTest.keyClick(detail.view, Qt.Key.Key_Space)
    assert studio._annotation_complete
    for label in open_card(source).labels.values():
        assert label["observations"]["chipping"] == 2
        assert label["observations"]["wear"] == 0
        assert len(label["findings"]) == 1


def test_grade_guides_measure_from_actual_tips_and_follow_rotation(studio, source):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.set_image_files([source])
    editor = studio.document_plugin
    assert not any(tile.guides for tile in editor.tiles.values())
    quad = [[80, 80], [1119, 80], [1119, 1519], [80, 1519]]
    editor.tips_ready(editor.tip_token, quad, "")
    assert not editor.document.dirty
    for key, (x, y) in {"TL": (45, 45), "TR": (45, 44), "BL": (44, 45), "BR": (44, 44)}.items():
        corner = (x+200, y+200)
        first, second = editor.tiles[key].guides
        assert first[1] == corner == second[0]
        assert {first[0], second[1]} == {(x+200, y), (x, y+200)}
    editor.select("BR")
    editor.toggle_detail()
    d = editor.detail
    assert d.view.guides == editor.tiles["BR"].guides
    d.tools.button(1).click()
    d.press(244, 60, False)
    image = d.view.image_item.pixmap().toImage()
    QTest.keyClick(d.view, Qt.Key.Key_G)
    assert not d.view.guides and d.vertices == [[244, 60]]
    assert d.view.image_item.pixmap().toImage() == image
    editor.guides.click()
    editor.normalized.click()
    assert d.view.guides[0][1] == (56, 56)
    assert d.vertices == [[55, 239]]
    assert not editor.document.dirty and not editor.document.store.image.exists()
    d.reset()


def test_set_tip_and_late_locator_preserve_existing_marks(detail, studio, source):
    editor = detail.plugin
    add_test_point(detail, "chipping", 2, (81, 80))
    assert studio.save_draft()
    label = editor.document.labels["TR"]
    original = json.loads(json.dumps(label))
    editor.tips_ready(editor.tip_token, [[80, 80], [1119, 80], [1119, 1519], [80, 1519]], "")
    assert not editor.document.dirty and label == original
    assert detail.view.guides[0][1] == (280, 280)
    editor.set_tip.click()
    detail.press(71, 75, False)
    assert label["tip_xy"] == [1124, 71]
    assert label["crop_xywh"] == original["crop_xywh"]
    assert label["findings"] == original["findings"]
    assert studio.save_draft()
    assert open_card(source).labels["TR"]["tip_xy"] == [1124, 71]
    editor.undo()
    assert editor.document.labels["TR"] == original


def test_angled_zone_tracks_the_same_distances_as_strip_geometry():
    from modules.annotation_studio.grading_zone import CLOCKWISE, corner_guides
    from modules.annotation_studio.edge_document import geometry
    quad = [[60, 70], [1059, 91], [1030, 1490], [31, 1469]]
    tips = dict(zip(CLOCKWISE, quad))
    guides = corner_guides("TL", tips, [10, 20, 300, 300])
    side = geometry(quad, 1200, 1600)["Top"]
    u, v = np.asarray(side["to_scan"])[:, 0]
    assert np.allclose(np.subtract(guides[1][0], guides[1][1]), [200*u, 200*v])
    assert np.isclose(np.linalg.norm(np.subtract(*guides[0])), 200)


def test_pristine_conflicts_rejected_by_record_validator(source):
    doc = open_card(source)
    doc.mark_pristine("TL")
    doc.labels["TL"]["observations"]["tear"] = 2
    with pytest.raises(ValueError, match="pristine"):
        doc.save()
    doc.labels["TL"]["observations"]["tear"] = 0
    with pytest.raises(ValueError, match="pristine"):
        doc.update_finding("TL", {"id": "a", "class": "tear", "severity": 2, "method": "manual",
                                  "shape": {"kind": "point", "vertices": [[5, 10]]}})
    assert not doc.store.image.exists()
