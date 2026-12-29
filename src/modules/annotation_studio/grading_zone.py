"""Shared boundaries in native pixels. Scene coordinates refer to pixel edges."""
from math import hypot

from .magnifier_geometry import rotate_point

ZONE = 200
CLOCKWISE = ("TL", "TR", "BR", "BL")


def edge_span(width):
    """Half-open interval owned by the edge, with both physical tips excluded."""
    if width <= 2 * ZONE:
        raise ValueError("Edge too short to separate the two corners")
    return ZONE, width - ZONE


def edge_guides(width, height):
    return [((x, 0), (x, height)) for x in edge_span(width)]


def physical_tips(labels, proposed=None):
    tips = dict(proposed or {})
    for key, label in labels.items():
        if label["crop_origin"] != "image_bounds" and label.get("tip_xy") is not None:
            tips[key] = label["tip_xy"]
    return tips


def corner_guides(key, tips, crop, turns=0):
    """Two inner sides only, keeping both actual cut edges unobstructed.

    Follow the two neighboring edges of a tilted card. A single manually
    placed tip assumes upright axes until the other corners are available.
    """
    if key not in tips:
        return []
    x, y = tips[key]
    left, top, size, _ = crop
    index = CLOCKWISE.index(key)

    def direction(neighbor, fallback):
        if neighbor not in tips:
            return fallback
        a, b = tips[neighbor]
        length = hypot(a-x, b-y)
        return ((a-x)/length, (b-y)/length) if length else fallback

    horizontal = direction(CLOCKWISE[index ^ 1], (1 if key[1] == "L" else -1, 0))
    vertical = direction(CLOCKWISE[3-index], (0, 1 if key[0] == "T" else -1))

    def point(u, v):
        # A tip is the center of the first material pixel. The boundary
        # between the 200th and 201st pixel is 199.5 pitches from that center.
        px = x-left + (u-.5)*horizontal[0] + (v-.5)*vertical[0]
        py = y-top + (u-.5)*horizontal[1] + (v-.5)*vertical[1]
        a, b = rotate_point((px, py), size, turns)
        return a+.5, b+.5

    inside = point(ZONE, ZONE)
    return [(point(ZONE, 0), inside), (inside, point(0, ZONE))]
