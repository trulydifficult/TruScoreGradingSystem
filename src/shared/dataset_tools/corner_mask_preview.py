"""Pure (no-Qt) corner annotation preview rendering for Dataset Studio Verification.

A confirmed corner carries findings whose shape is either a 300x300 binary mask
(``{"kind":"mask","bits":base64}``) or vertex geometry (polygon / line / point),
plus the physical-boundary contour. This module renders those findings into an
RGBA overlay color-coded by defect, and composes the four corners back onto the
full card so the verification tab can blend them at any opacity.

All geometry constants (``SIZE``, ``decode_mask``) and the defect order come from
the shipped annotation-studio sources; nothing is retyped. The renderer is a pure
function of the findings -- deterministic, no clock, no external state.
"""
from __future__ import annotations

import cv2
import numpy as np

from modules.annotation_studio.corner_document import DEFECTS
from modules.annotation_studio.corner_geometry import SIZE, decode_mask

# Eleven distinct, high-contrast defect colors, index-aligned with DEFECTS, plus
# a neutral for the physical-boundary contour. Separated so the operator can tell
# which defect sits where on the card.
_DEFECT_COLORS = (
    (255, 45, 45),     # whitening     - red
    (255, 150, 0),     # chipping      - orange
    (255, 215, 0),     # fraying       - yellow
    (255, 90, 200),    # peeling       - pink
    (120, 60, 255),    # discoloration - violet
    (0, 200, 90),      # fold          - green
    (0, 220, 220),     # bend          - cyan
    (255, 120, 255),   # crease        - magenta
    (90, 170, 255),    # tear          - blue
    (255, 120, 60),    # clipped       - salmon
    (200, 200, 200),   # crushing      - light grey
)
_BOUNDARY_COLOR = (255, 255, 255)


def defect_color(name):
    """RGB color for a finding class (defect order aligned with DEFECTS)."""
    if name == "physical_boundary":
        return _BOUNDARY_COLOR
    try:
        return _DEFECT_COLORS[DEFECTS.index(name)]
    except ValueError:
        return _BOUNDARY_COLOR


def _vertices(shape):
    """Clipped list of (x, y) int points from a shape's vertices, else None."""
    verts = shape.get("vertices")
    if not isinstance(verts, (list, tuple)) or not verts:
        return None
    try:
        pts = [(int(round(v[0])), int(round(v[1]))) for v in verts]
    except (IndexError, TypeError, ValueError):
        return None
    return [(min(max(x, 0), SIZE - 1), min(max(y, 0), SIZE - 1)) for x, y in pts]


def finding_region(shape, size=SIZE):
    """Boolean (size,size) region covered by one finding shape."""
    kind = shape.get("kind")
    if kind == "mask":
        return decode_mask(shape.get("bits", ""), size) != 0
    pts = _vertices(shape)
    if not pts:
        return np.zeros((size, size), dtype=bool)
    work = np.zeros((size, size), dtype=np.uint8)
    arr = np.asarray(pts, dtype=np.int32)
    if kind == "polygon" and len(pts) >= 3:
        cv2.fillPoly(work, [arr], 1)
    elif kind == "line" and len(pts) >= 2:
        cv2.line(work, pts[0], pts[1], 1, 3)
    elif kind == "point":
        x, y = pts[0]
        work[y, x] = 1
    elif kind == "contour" and len(pts) >= 2:
        cv2.polylines(work, [arr], True, 1, 3)
    return work.astype(bool)


def render_corner_overlay(findings, size=SIZE, alpha=255):
    """RGBA (size,size,4) overlay: each finding colored by its defect class.

    Alpha is ``alpha`` where the corner is annotated and 0 elsewhere, so the
    verification tab can blend at any opacity (0 hides the annotation).
    """
    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    for finding in findings or []:
        region = finding_region(finding.get("shape", {}), size)
        if not region.any():
            continue
        r, g, b = defect_color(finding.get("class"))
        rgba[region] = (r, g, b, alpha)
    return rgba


def render_full_card_overlay(width, height, corners, size=SIZE):
    """Compose per-corner RGBA overlays back onto the full-card frame.

    ``corners`` is an iterable of ``(crop_xywh, turns, overlay)`` where ``overlay``
    is in the TL-canonical (rotated by ``turns``) corner frame and ``crop_xywh``
    is that corner's position in the scan. Returns ``(height,width,4)`` RGBA with
    alpha>0 where any corner is annotated.
    """
    card = np.zeros((int(height), int(width), 4), dtype=np.uint8)
    for crop_xywh, turns, overlay in corners:
        x, y, w, h = (int(crop_xywh[i]) for i in range(4))
        rot = np.rot90(overlay, (-int(turns)) % 4)
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, int(width)), min(y + h, int(height))
        if x1 <= x0 or y1 <= y0:
            continue
        patch = rot[y0 - y:y0 - y + (y1 - y0), x0 - x:x0 - x + (x1 - x0)]
        target = card[y0:y1, x0:x1]
        sel = patch[:, :, 3] > 0
        target[sel] = patch[sel]
    return card


def load_corner_preview(root, image_file):
    """Load a confirmed corner card via the blessed reader and render its overlays.

    Uses the same ``read_corner_targets`` the trainer consumes, so the preview
    shows exactly what will be exported -- nothing more, nothing less. Returns a
    dict with the full-card RGBA overlay (for the grid thumbnail), the per-corner
    ``(crop_rgb, overlay)`` pairs (for the detail windows) and the card size.

    Raises ``ValueError`` (the reader's rejection reason) when the card is not
    export-ready, so the tab can state why the preview is unavailable instead of
    inventing an annotation.
    """
    from modules.annotation_studio.corner_targets import read_corner_targets

    results = read_corner_targets(root, image_file)
    if not results:
        raise ValueError("The confirmed corner store returned no corners")
    first = results[0][1]
    width = int(first["source"]["image_width"])
    height = int(first["source"]["image_height"])
    corners = []
    composed = []
    for crop_rgb, target in results:
        overlay = render_corner_overlay(target["findings"])
        corners.append({
            "key": target["corner"],
            "crop_rgb": np.asarray(crop_rgb),
            "overlay": overlay,
            "crop_xywh": list(target["crop_xywh"]),
            "normalize_ccw": int(target["normalize_ccw"]),
            "severity": list(target["severity"]),
            "tip_loss": target["tip_loss"],
            "wear": target["wear"],
        })
        composed.append((list(target["crop_xywh"]), int(target["normalize_ccw"]), overlay))
    return {
        "width": width,
        "height": height,
        "corners": corners,
        "full_card_overlay": render_full_card_overlay(width, height, composed),
    }
