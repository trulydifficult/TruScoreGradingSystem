"""Offscreen Qt integration test for the corner preview in the Verification tab.

Builds a confirmed corner card (the same pattern the pure renderer test uses) and
drives the thin PyQt6 layer of TruScoreDatasetFrame: the full-card grid thumbnail
with its per-card annotation mask, the detail preview (full card + four corners),
the numpy->QPixmap conversion, the operator's default-invisible grid opacity, and
the no-invention behavior for a rejected (not export-ready) card.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture
def confirmed_card(tmp_path):
    from PIL import Image
    from modules.annotation_studio.corner_document import CORNERS, FIELDS, CornerDocument

    source = tmp_path / "card.png"
    pixels = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pixels[80:1520, 80:1120] = (200, 100, 10)
    Image.fromarray(pixels).save(source)

    root = tmp_path / "out"
    doc = CornerDocument(root, source, hashlib.sha256(source.read_bytes()).hexdigest(),
                         1200, 1600)
    doc.remember()
    doc.update_finding(
        "TL",
        {"id": "f1", "class": "whitening", "severity": 2, "method": "manual",
         "shape": {"kind": "polygon",
                   "vertices": [[10, 10], [60, 10], [60, 60], [10, 60]]}})
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.physical_card_id = "V12345"   # virtual operator ID, not parsed from the filename
    doc.save(True)                    # confirm -> export-ready
    return root, source


@pytest.fixture
def frame(confirmed_card, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication
    from modules.dataset_studio.dataset_studio import TruScoreDatasetFrame

    app = QApplication.instance() or QApplication([])
    root, source = confirmed_card
    f = TruScoreDatasetFrame(None)
    # The verification tab resolves the store by filename; point it at the fixture.
    monkeypatch.setattr(f, "_corner_annotation_root", lambda: root)
    f.current_config = {"dataset_type": "corner_quality_classification",
                        "pipeline": "ConvNext Classification"}
    f.current_pipeline = "ConvNext Classification"
    f.images = [str(source)]
    yield f
    f.close()
    f.deleteLater()
    app.processEvents()


def test_numpy_rgba_to_pixmap_is_valid(frame):
    """The numpy->QPixmap conversion yields a real, correctly-sized pixmap."""
    pm = frame._numpy_rgba_to_pixmap(np.zeros((4, 4, 4), dtype=np.uint8))
    assert not pm.isNull()
    assert (pm.width(), pm.height()) == (4, 4)


def test_corner_thumbnail_full_card_not_null(frame, confirmed_card):
    """Grid thumbnail renders the full card (non-null) in corner mode."""
    from PyQt6.QtCore import QSize
    _root, source = confirmed_card
    frame.verification_grid_view = "corner_annotations"
    pm = frame.render_verification_thumbnail(str(source), QSize(160, 160))
    assert not pm.isNull()


def test_corner_thumbnail_default_invisible(frame, confirmed_card):
    """Operator default: opacity 0 still yields the (mask-hidden) full card."""
    from PyQt6.QtCore import QSize
    _root, source = confirmed_card
    frame.verification_grid_view = "corner_annotations"
    frame.verification_grid_opacity.setValue(0)
    pm = frame.render_verification_thumbnail(str(source), QSize(160, 160))
    assert not pm.isNull()


def test_corner_detail_preview_renders(frame, confirmed_card):
    """Detail preview: full card + four corners + honest info, no exception.

    Called directly so any real failure propagates (the show_* path swallows it).
    """
    _root, source = confirmed_card
    frame.selected_verification_image = str(source)
    frame._render_corner_preview(str(source))
    text = frame.verification_info_label.text()
    assert text
    assert "not an export or training approval" in text.lower()
    assert Path(source).name in text
    assert "V12345" in text                    # physical card ID from the confirmed record
    assert "whitening" in text.lower()          # the non-zero defect is summarized
    assert not frame.verification_preview_label.pixmap().isNull()
    assert not frame.verification_mask_preview_label.pixmap().isNull()


def test_corner_detail_preview_via_show(frame, confirmed_card):
    """show_verification_preview routes a corner project to the corner renderer."""
    _root, source = confirmed_card
    frame.show_verification_preview(str(source))
    assert frame.verification_info_label.text()
    assert not frame.verification_preview_label.pixmap().isNull()
    assert not frame.verification_mask_preview_label.pixmap().isNull()


def test_corner_preview_renders_on_opacity_change(frame, confirmed_card):
    """Moving the detail opacity slider re-renders the corner preview (guarded path)."""
    _root, source = confirmed_card
    frame.show_verification_preview(str(source))
    base = frame.verification_preview_label.pixmap()
    assert base is not None and not base.isNull()
    frame.verification_detail_opacity.setValue(100)  # emits valueChanged -> re-render
    after = frame.verification_preview_label.pixmap()
    assert after is not None and not after.isNull()


def test_rejected_card_invents_nothing(frame, tmp_path, monkeypatch):
    """A not-confirmed card states the reason and invents no annotation."""
    from PIL import Image
    from modules.annotation_studio.corner_document import CORNERS, FIELDS, CornerDocument

    bad = tmp_path / "bad.png"
    Image.fromarray(np.zeros((1600, 1200, 3), dtype=np.uint8)).save(bad)
    badroot = tmp_path / "badout"
    doc = CornerDocument(badroot, bad, hashlib.sha256(bad.read_bytes()).hexdigest(),
                         1200, 1600)
    doc.remember()
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.physical_card_id = "V99999"
    doc.save()  # draft, NOT confirmed -> reader must reject

    monkeypatch.setattr(frame, "_corner_annotation_root", lambda: badroot)
    frame.selected_verification_image = str(bad)
    frame._render_corner_preview(str(bad))
    text = frame.verification_info_label.text()
    assert "unavailable" in text.lower()
    assert "not export-ready" in text.lower()
    assert frame.verification_preview_label.pixmap().isNull()
    assert frame.verification_mask_preview_label.pixmap().isNull()
