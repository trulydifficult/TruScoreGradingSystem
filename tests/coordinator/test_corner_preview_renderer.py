"""Unit tests for the pure corner annotation preview renderer (no Qt required).

Pins the "annotation mask provider": a corner's findings (mask / polygon / line /
point / contour) render to a deterministic RGBA overlay, color-coded by defect,
and the four corners compose back onto the full card at their positions.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from modules.annotation_studio.corner_document import (
    CORNERS, DEFECTS, FIELDS, CornerDocument,
)
from modules.annotation_studio.corner_geometry import SIZE, encode_mask
from shared.dataset_tools.corner_mask_preview import (
    defect_color, finding_region, load_corner_preview,
    render_corner_overlay, render_full_card_overlay,
)


def test_defect_colors_are_distinct_and_order_aligned():
    assert len(DEFECTS) == 11
    colors = [defect_color(d) for d in DEFECTS]
    assert len(set(colors)) == 11, "each defect needs its own color"
    assert defect_color("physical_boundary") == (255, 255, 255)


def test_finding_region_decodes_mask_bits():
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    mask[10:20, 10:20] = 1
    region = finding_region({"kind": "mask", "bits": encode_mask(mask)}, SIZE)
    assert region.shape == (SIZE, SIZE)
    assert region[10:20, 10:20].all()
    assert region[20:30, 20:30].sum() == 0


def test_finding_region_polygon_point_line():
    poly = finding_region({"kind": "polygon", "vertices": [[10, 10], [30, 10], [30, 30], [10, 30]]}, SIZE)
    assert poly[20, 20] and not poly[5, 5]
    point = finding_region({"kind": "point", "vertices": [[50, 60]]}, SIZE)
    assert point[60, 50] and point.sum() == 1
    line = finding_region({"kind": "line", "vertices": [[0, 0], [100, 0]]}, SIZE)
    assert line[0, 50] and line[5, 50] == 0  # drawn near row 0 (3px thick), clear by row 5


def test_render_overlay_color_and_alpha():
    findings = [{"class": "whitening", "severity": 2,
                 "shape": {"kind": "point", "vertices": [[50, 60]]}}]
    overlay = render_corner_overlay(findings, SIZE)
    assert tuple(overlay[60, 50]) == (255, 45, 45, 255)  # whitening red, opaque
    assert overlay[0, 0, 3] == 0                          # unannotated -> transparent
    # opacity 0 hides the annotation (operator's default)
    hidden = render_corner_overlay(findings, SIZE, alpha=0)
    assert hidden[60, 50, 3] == 0


def test_render_is_deterministic():
    findings = [{"class": "tear", "shape": {"kind": "polygon", "vertices": [[10, 10], [40, 10], [40, 40]]}}]
    assert np.array_equal(render_corner_overlay(findings), render_corner_overlay(findings))


def test_full_card_composes_corners_at_positions():
    point = [{"class": "tear", "shape": {"kind": "point", "vertices": [[50, 60]]}}]
    overlay = render_corner_overlay(point, SIZE)
    # TL corner: turns 0 (no rotation), crop at (100,100) -> point at card (150,160)
    card = render_full_card_overlay(1200, 1600, [((100, 100, SIZE, SIZE), 0, overlay)])
    assert card[160, 150, 3] > 0
    # BR corner: turns 2 (180deg) flips the point to corner-frame (249,239) -> card (1149,1539)
    br = render_full_card_overlay(1200, 1600, [((900, 1300, SIZE, SIZE), 2, overlay)])
    assert br[1539, 1149, 3] > 0
    assert br[0, 0, 3] == 0
    # all four corners at their canonical positions do not overlap
    four = render_full_card_overlay(
        1200, 1600,
        [((100, 100, SIZE, SIZE), 0, overlay), ((900, 100, SIZE, SIZE), 1, overlay),
         ((100, 1300, SIZE, SIZE), 3, overlay), ((900, 1300, SIZE, SIZE), 2, overlay)])
    assert four[160, 150, 3] > 0 and four[1539, 1149, 3] > 0


# --- Data loader: the blessed reader feeds the renderer end-to-end (headless). ---

def _source(tmp_path):
    path = tmp_path / "card.png"
    pixels = np.zeros((1600, 1200, 3), dtype=np.uint8)
    pixels[80:1520, 80:1120] = (200, 100, 10)
    Image.fromarray(pixels).save(path)
    return path


def _open(tmp_path):
    source = _source(tmp_path)
    root = tmp_path / "out"
    doc = CornerDocument(root, source, hashlib.sha256(source.read_bytes()).hexdigest(),
                         1200, 1600)
    doc.remember()
    return doc, root, source


@pytest.fixture
def confirmed_card(tmp_path):
    doc, root, source = _open(tmp_path)
    doc.update_finding(
        "TL",
        {"id": "f1", "class": "whitening", "severity": 2, "method": "manual",
         "shape": {"kind": "polygon",
                   "vertices": [[10, 10], [60, 10], [60, 60], [10, 60]]}})
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.physical_card_id = "V12345"   # virtual operator ID, not parsed from filename
    doc.save(True)                    # confirm -> export-ready
    return root, source


def test_load_corner_preview_renders_finding(confirmed_card):
    """Green: a confirmed card's finding renders to the TL overlay and the full card."""
    root, source = confirmed_card
    data = load_corner_preview(root, source.name)
    assert data["width"] == 1200 and data["height"] == 1600
    assert [c["key"] for c in data["corners"]] == list(CORNERS)
    tl = data["corners"][0]
    assert tl["key"] == "TL"
    assert tl["overlay"].shape == (SIZE, SIZE, 4)
    # whitening (red) polygon covers the 10..60 block in the TL-canonical frame
    assert tuple(tl["overlay"][30, 30][:3]) == (255, 45, 45)
    assert tl["overlay"][30, 30, 3] > 0
    assert tl["severity"][DEFECTS.index("whitening")] == 2
    # the same finding composes onto the full card at the TL crop position
    fx, fy, _fw, _fh = tl["crop_xywh"]
    assert data["full_card_overlay"][fy + 30, fx + 30, 3] > 0
    # a card pixel far from any annotated corner is untouched
    assert data["full_card_overlay"][0, 0, 3] == 0


def test_load_corner_preview_is_deterministic(confirmed_card):
    root, source = confirmed_card
    a = load_corner_preview(root, source.name)
    b = load_corner_preview(root, source.name)
    assert np.array_equal(a["full_card_overlay"], b["full_card_overlay"])
    for ca, cb in zip(a["corners"], b["corners"]):
        assert np.array_equal(ca["overlay"], cb["overlay"])


def test_load_corner_preview_rejects_unconfirmed(tmp_path):
    """Red-guard: a card that is not confirmed is refused, never invented."""
    doc, root, source = _open(tmp_path)
    doc.fill_unreviewed(CORNERS, FIELDS)
    doc.physical_card_id = "V12345"
    doc.save()  # draft, NOT confirmed
    with pytest.raises(ValueError):
        load_corner_preview(root, source.name)
