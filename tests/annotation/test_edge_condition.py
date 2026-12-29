"""Edge strips, source integrity, window labels and offscreen Studio behavior."""
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from modules.annotation_studio.annotation_store import digest
from modules.annotation_studio.corner_geometry import decode_mask, encode_mask
from modules.annotation_studio.edge_document import EDGES, EdgeDocument, geometry, strip
from modules.annotation_studio.edge_locator import outline, PATCH
from modules.annotation_studio.edge_targets import read_edge_targets, read_edge_windows, starts

QUAD = [[55, 65], [1554, 65], [1554, 2164], [55, 2164]]


@pytest.fixture
def scan(tmp_path):
    image = np.full((2230, 1610, 3), 15, np.uint8)
    image[65:2165, 55:1555] = [40, 70, 110]
    image[65:70, 475:486] = 255
    path = tmp_path / "000123_a.png"
    assert cv2.imwrite(str(path), image)
    return path


def document(path, root=None):
    h, w = cv2.imread(str(path)).shape[:2]
    return EdgeDocument(root or path.parent / "out", path, digest(path.read_bytes()), w, h)


def mark(doc, field="crease", shape=None):
    doc.update_finding("Top", {"class": field, "method": "manual", "severity": 3, "id": field,
                               "shape": shape or {"kind": "line", "vertices": [[400, 42], [498, 65]]}})


def complete(doc):
    for key in EDGES:
        if not doc.labels[key]["findings"]:
            doc.mark_pristine(key)
        doc.advance(key)
    doc.save(True)


def test_clockwise_native_strip_geometry(scan):
    image = cv2.imread(str(scan))
    frames = geometry(QUAD, 1610, 2230)
    for i, key in enumerate(EDGES):
        rgb, valid = strip(image, frames[key])
        assert rgb.shape == (200, (1500, 2100)[i%2], 3)
        assert valid.all()
        assert np.all(rgb[:40] == 15)
        assert np.all(rgb[40:] >= 40)
        for u, point in ((0, QUAD[i]), (-1, QUAD[(i+1)%4])):
            assert np.array_equal(rgb[40, u], image[point[1], point[0]])
    tilted = [[50, 56], [1549, 70], [1537, 2160], [40, 2150]]
    for idx, frame in enumerate(geometry(tilted, 1610, 2230).values()):
        a, b = np.array(frame["to_scan"]) @ np.array([[0, frame["width"]-1], [40, 40], [1, 1]])
        assert np.allclose([a[0], b[0]], tilted[idx])
        assert np.allclose([a[1], b[1]], tilted[(idx+1)%4], atol=.5)
    with pytest.raises(ValueError):
        geometry(QUAD[1:]+QUAD[:1], 1610, 2230)


def test_locator_intersects_real_margins_and_rejects_scan_bounds():
    mask = np.zeros((PATCH, PATCH), np.uint8)
    mask[65:, 55:] = 1
    mask[65:74, 55:69] = 0
    masks = [mask, mask[:, ::-1], mask[::-1, ::-1], mask[::-1]]
    for vertex, expected in zip(outline(masks, 1610, 2230), QUAD):
        assert np.allclose(vertex, expected, atol=.5)
    with pytest.raises(ValueError):
        outline(np.ones((4, PATCH, PATCH), np.uint8), 1610, 2230)


def test_saved_quad_used_before_inference_and_bound_to_scan(scan):
    images = scan.parent / "images"
    images.mkdir()
    path = images / "000123_a.jpg"
    assert cv2.imwrite(str(path), cv2.imread(str(scan)))
    folder = images.parent / "dual_contour_proposals"
    folder.mkdir()
    record = dict(schema="dual_contour_proposal_v1", image_file=path.name,
                  image_width=1610, image_height=2230, segmentation_ground_truth=False,
                  coordinate_frame="exported_rotated_image_pixels", image_sha256=digest(path.read_bytes()),
                  annotations=[dict(class_id=i, geometry_format="quad_v1", segmentation_ground_truth=False,
                                    vertices=vertices) for i, vertices in enumerate(
                                        (QUAD, [[150, 160], [1450, 160], [1450, 2050], [150, 2050]]))])
    proposal = folder / "000123_a.json"
    proposal.write_text(json.dumps(record))
    doc = document(path)
    assert doc.origin["kind"] == "outer_quad" and doc.quad == QUAD
    record["image_sha256"] = "0"*64
    proposal.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="mismatch"):
        document(path)


def test_window_provenance_overlap_and_roundtrip(scan):
    doc = document(scan)
    doc.set_outline(QUAD, {"kind": "manual"})
    mark(doc)
    mask = np.zeros((200, 1500), np.uint8)
    mask[41, 1299] = 1
    mark(doc, "whitening", {"kind": "mask", "bits": encode_mask(mask)})
    doc.save()
    root = scan.parent / "out"
    with pytest.raises(ValueError, match="Confirm"):
        read_edge_targets(root, scan.name)
    complete(doc)
    pairs = read_edge_targets(root, scan.name)
    assert len(pairs) == 4
    assert pairs[0][0][40, 1].tolist() == [110, 70, 40]
    assert [t["pristine"] for _, t in pairs] == [False, True, True, True]
    windows = list(read_edge_windows(root, scan.name))
    assert len(windows) == 16  # Three per short side, five per long side.
    for key, (full, target) in zip(EDGES, pairs):
        last = 200
        assert target["score_x"] == [200, full.shape[1]-200]
        for pixels, item in windows:
            if item["edge"] != key:
                continue
            assert item["physical_card_id"] == "000123"
            start = item["window_xywh"][0]
            assert start >= 200 and start+512 <= full.shape[1]-200
            assert np.array_equal(full[:, start:start+512], pixels)
            assert item["score_x"][0] == last
            last = item["score_x"][1]
            assert start <= item["score_x"][0] < last <= start+512
            assert decode_mask(item["valid_pixels"], (200, 512)).all()
            json.dumps(item)
        assert last == full.shape[1]-200
    assert [item["findings"][0]["id"] for _, item in windows[:2]] == ["crease", "crease"]
    assert windows[0][1]["severity"][0] is None
    assert windows[2][1]["severity"][0] == 3
    assert starts(512) == [0]
    assert starts(513) == [0]
    assert starts(912) == [200]
    assert starts(1500) == [200, 494, 788]
    assert set(p.name for p in root.iterdir()) == {"images", *EDGES}


def test_invalid_pixels_conflicts_and_stale_records(scan):
    doc = document(scan)
    doc.set_outline([[0, 0], [1500, 0], [1500, 2100], [0, 2100]], {"kind": "manual"})
    for xy in ([1, 39], [1510, 50], [10, 200]):
        with pytest.raises(ValueError):
            mark(doc, "dent", {"kind": "point", "vertices": [xy]})
    mask = np.zeros((200, 1501), np.uint8)
    mask[0, 100] = 1
    with pytest.raises(ValueError, match="outside"):
        mark(doc, "dent", {"kind": "mask", "bits": encode_mask(mask)})
    mark(doc)
    with pytest.raises(ValueError, match="pristine"):
        doc.mark_pristine("Top")
    with pytest.raises(ValueError, match="Remove"):
        doc.set_outline(QUAD, {"kind": "manual"})
    with pytest.raises(ValueError, match="Review"):
        doc.save(True)
    complete(doc)
    root = scan.parent / "out"
    path = root / "Right" / (scan.stem + ".json")
    original = path.read_bytes()
    record = json.loads(original)
    record["revision"] = "bad"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Mixed"):
        read_edge_targets(root, scan.name)
    path.write_bytes(original)
    (root / "images" / scan.name).write_bytes(scan.read_bytes()+b"changed")
    with pytest.raises(ValueError, match="match"):
        read_edge_targets(root, scan.name)


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt = pytest.importorskip("PyQt6.QtWidgets")
    from modules.annotation_studio.modular_annotation_studio import ModularAnnotationStudio
    from modules.annotation_studio.plugins import edge_condition_plugin
    monkeypatch.setattr(edge_condition_plugin, "CHECKPOINT", tmp_path / "missing")
    monkeypatch.setattr("modules.annotation_studio.plugins.corner_condition_plugin.CHECKPOINT",
                        tmp_path / "no-checkpoint")
    app = qt.QApplication.instance() or qt.QApplication([])
    window = ModularAnnotationStudio()
    window.document_root = tmp_path / "out"
    window.resize(1680, 1050)
    window.show()
    assert window.load_plugin_from_file("edge_condition_plugin")
    app.processEvents()
    yield window
    if window.document_plugin:
        window.document_plugin.detail.reset()
    window.close()
    app.processEvents()


def test_edge_workflow_draft_resume_and_tab(studio, scan, monkeypatch):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication, QFileDialog
    other = scan.with_name("000124_a.png")
    other.write_bytes(scan.read_bytes())
    e = studio.document_plugin
    assert e.controls.isHidden()
    assert studio.set_image_files([scan, other])
    assert e.placing() and not studio.save_and_next_image()
    token = e.token
    e.place_tip(20, 30)
    e.undo()
    for pt in QUAD:
        e.place_tip(*pt)
    e.located(token, [], "late worker result")
    assert e.document.origin == {"kind": "manual"}
    QApplication.processEvents()
    tile = e.tiles["Right"]
    QTest.mouseClick(tile, Qt.MouseButton.LeftButton, pos=tile.viewport().center())
    d = e.detail
    assert e.key == "Right" and e.editing() and d.raw.shape == (200, 2100, 3)
    assert d.view.sceneRect().width() == 1700
    assert d.view.image_item.pixmap().width() == 2100
    assert "wear" in d.damage_buttons and "tip_loss" not in d.damage_buttons
    d.inspect(1500, 50)
    assert studio._inspection_pixels is e.strips["Right"]
    d.tools.button(1).click()
    d.damage_buttons["crease"].click()
    d.press(1400, 52, False)
    d.press(1770, 75, False)
    d.scores.button(2).click()
    assert not studio.save_and_next_image()
    d.commit.click()
    assert d.tool == "SAM 2" and d.listing.count() == 1
    e.pristine_button.click()
    assert e.key == "Right"
    QTest.keyClick(d.view, Qt.Key.Key_Tab)
    assert e.key == "Bottom" and not studio.save_and_next_image()
    for name in ("Bottom", "Left", "Top"):
        assert e.key == name
        QTest.keyClick(d.view, Qt.Key.Key_P)
    assert studio.current_index == 1 and e.placing()
    assert studio.document_batch.resume() == (1, {0})
    items = document(scan).labels["Right"]["findings"]
    assert items[0]["shape"]["vertices"] == [[1400, 52], [1770, 75]]
    original = studio.document_root
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(scan.parent/"corners"))
    assert studio.load_plugin_from_file("corner_condition_plugin")
    assert studio.document_root == scan.parent/"corners"
    assert studio.load_plugin_from_file("edge_condition_plugin")
    assert studio.document_root == original
    monkeypatch.setattr(QFileDialog, "getOpenFileNames",
                        lambda *args: ([str(original / "images" / scan.name)], ""))
    assert studio.open_annotated_images()
    editor = studio.document_plugin
    editor.select("Top")
    editor.load_detail()
    editor.detail.edit(editor.detail.listing.item(0))
    editor.detail.remove.click()
    assert not studio.save_and_next_image()
    editor.undo()
    assert editor.is_pristine()


def test_edge_mask_edit_undo_and_failed_save(studio, scan, monkeypatch):
    assert studio.set_image_files([scan])
    e = studio.document_plugin
    for p in QUAD:
        e.place_tip(*p)
    e.open_at("Left", 1900, 66)
    d = e.detail
    d.tools.button(4).click()
    d.damage_buttons["wear"].click()
    d.press(1900, 60, False)
    d.release()
    d.press(1910, 60, False)
    d.release()
    e.undo()
    assert d.mask[60, 1900] and not d.mask[60, 1910]
    d.scores.button(2).click()
    d.commit.click()
    assert d.listing.count() == 1
    d.edit(d.listing.item(0))
    assert d.mask.shape == (200, 2100)
    d.cancel()
    with monkeypatch.context() as patch:
        def fail(_):
            raise OSError("disk full")
        patch.setattr(e.document.store, "save", fail)
        assert not studio.save_and_next_image()
        assert e.key == "Left" and e.document.dirty
    assert studio.save_draft()
    assert document(scan).labels["Left"]["findings"][0]["class"] == "wear"


def test_manual_outline_pending_close_and_async_proposal(studio, scan, monkeypatch):
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QMessageBox
    from modules.annotation_studio.plugins import edge_condition_plugin as plugin
    monkeypatch.setattr(plugin, "CHECKPOINT", scan)
    monkeypatch.setattr(plugin, "locate", lambda image, cancelled: QUAD)
    assert studio.set_image_files([scan])
    e = studio.document_plugin
    for _ in range(100):
        if not e.placing():
            break
        QTest.qWait(10)
    assert not e.placing() and e.document.origin["kind"] == "dual_contour"
    assert not e.document.dirty and not studio.document_root.exists()
    e.adjust.click()
    e.place_tip(45, 60)
    assert not studio.save_and_next_image()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Cancel)
    assert not studio.close()
    e.adjust.click()
    assert not e.placing() and e.document.quad == QUAD and e.tips == []


def test_unassigned_id_and_pending_journal_block_conversion(scan):
    path = scan.with_name("unnumbered.png")
    path.write_bytes(scan.read_bytes())
    doc = document(path)
    doc.set_outline(QUAD, {"kind": "manual"})
    complete(doc)
    root = scan.parent / "out"
    with pytest.raises(ValueError, match="physical card ID"):
        read_edge_targets(root, path.name)
    doc.remember()
    doc.physical_card_id = "card-a"
    doc.save(True)
    assert len(read_edge_targets(root, path.name)) == 4
    doc.store.pending.write_bytes(b"{}")
    with pytest.raises(ValueError, match="interrupted"):
        read_edge_targets(root, path.name)


def test_unrelated_window_does_not_inherit_positive_or_invent_clear(scan):
    doc = document(scan)
    doc.set_outline(QUAD, {"kind": "manual"})
    mask = np.zeros((200, 1500), np.uint8)
    mask[70:75, 200] = mask[65:70, 1299] = 1
    mark(doc, "chipping", {"kind": "mask", "bits": encode_mask(mask)})
    complete(doc)
    windows = list(read_edge_windows(scan.parent / "out", scan.name))
    assert [label["severity"][1] for _, label in windows[:3]] == [3, None, 3]
    assert [label["presence"][1] for _, label in windows[:3]] == [1, None, 1]
    assert all(t["severity"][1] == 0 for _, t in windows[3:])


def test_grade_guides_limit_navigation_and_leave_pixels_untouched(studio, scan):
    from PyQt6.QtCore import Qt
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication
    assert studio.set_image_files([scan])
    editor = studio.document_plugin
    for pt in QUAD:
        editor.place_tip(*pt)
    for key, width in zip(EDGES, [1500, 2100, 1500, 2100]):
        lines = [((200, 0), (200, 200)), ((width-200, 0), (width-200, 200))]
        assert editor.tiles[key].guides == lines
        editor.open_at(key, 0, 40)
        QApplication.processEvents()
        d = editor.detail
        assert d.navigator.guides == d.view.guides == lines
        assert d.navigator.boxes[0][0] == 200
        d.jump(width-1, 40)
        x, _, w, _ = d.navigator.boxes[0]
        assert x+w == width-200
        d.view.zoom(None)
        QApplication.processEvents()
        assert d.view.sceneRect().width() == width
        assert d.navigator.boxes[0] == (200, 1, width-400, 198)
        image = d.view.image_item.pixmap().toImage()
        QTest.keyClick(d.view, Qt.Key.Key_G)
        assert not d.navigator.guides and not d.view.guides and not editor.tiles[key].guides
        assert d.view.image_item.pixmap().toImage() == image
        editor.guides.click()
        assert d.view.guides == lines
        editor.show_grid()


def test_corner_only_marks_remain_in_parent_but_outside_edge_windows(scan):
    doc = document(scan)
    doc.set_outline(QUAD, {"kind": "manual"})
    for field, col in (("dent", 199), ("chipping", 1300)):
        mark(doc, field, {"kind": "point", "vertices": [[col, 70]]})
    complete(doc)
    root = scan.parent / "out"
    assert len(read_edge_targets(root, scan.name)[0][1]["findings"]) == 2
    for _, window in read_edge_windows(root, scan.name):
        if window["edge"] == "Top":
            assert not window["findings"]
            assert window["severity"][window["defect_order"].index("dent")] is None


@pytest.mark.skipif(os.environ.get("TRUSCORE_TEST_LOCAL_SAM") != "1", reason="Local SAM opt-in")
def test_local_edge_sam_reprojects_far_end():
    from modules.annotation_studio.corner_sam import propose_scores, ranked_masks
    rgb = np.zeros((200, 2100, 3), np.uint8)
    rgb[80:145, 1980:2020] = 255
    prompts = [(2000, 112, 1), (1920, 25, 0)]
    masks = ranked_masks(propose_scores(rgb, prompts), prompts, 0)
    assert masks
    for mask in masks.values():
        assert mask.shape == (200, 2100) and mask[112, 2000] and not mask[:, :1588].any()
