"""Lossless corner transforms and the editable corner_rgb_v2 finding contract."""
import base64
import binascii

import cv2
import numpy as np

from .magnifier_geometry import rotate_point

TURNS = {"TL": 0, "TR": 1, "BL": 3, "BR": 2}  # counterclockwise, in quarter turns
SIZE = 300  # Half an inch at 600 DPI, with no image resampling.
V1_SIZE = 400
SAVED_SIZES = (SIZE, V1_SIZE, 512, 640, 800)
STOCK = ("Unknown", "Paper", "Chrome", "Foil", "Thick patch", "Acetate", "Other")
FINISH = ("Unknown", "Matte", "Gloss", "Holographic", "Refractor", "Other")
SHAPE = ("Unknown", "Square", "Factory rounded", "Die cut")
GEOMETRIES = {"point": 1, "line": 2, "polygon": 3, "contour": 3}


def rotate_pixels(image, turns):
    return np.ascontiguousarray(np.rot90(image, turns))


def encode_mask(mask):
    """Binary crop bitmap, row-major, big-endian bit order. No contour simplification."""
    return base64.b64encode(np.packbits(mask != 0)).decode("ascii")


def decode_mask(data, size):
    height, width = (size, size) if isinstance(size, int) else size
    count = height * width
    if not isinstance(data, str) or len(data) != ((count + 23)//24)*4:
        raise ValueError("Wrong mask length")
    try:
        raw = base64.b64decode(data, validate=True)
    except binascii.Error as exc:
        raise ValueError("Invalid mask encoding") from exc
    if len(raw) != (count + 7) // 8:
        raise ValueError("Wrong mask length")
    return np.unpackbits(np.frombuffer(raw, np.uint8), count=count).reshape(height, width)


def transform_shape(shape, size, turns):
    """Coordinates in the local crop, either scan-oriented or normalized."""
    if shape["kind"] == "review":
        return {"kind": "review"}
    if shape["kind"] == "mask":
        mask = rotate_pixels(decode_mask(shape["bits"], size), turns)
        return {"kind": "mask", "bits": encode_mask(mask)}
    return {"kind": shape["kind"],
            "vertices": [rotate_point(p, size, turns) for p in shape["vertices"]]}


def normalized_sample(scan, label, key):
    """Return pixels, instance geometry and legacy points in the same TL frame."""
    x, y, size, h = label["crop_xywh"]
    if h != size or scan[y:y+h, x:x+size].shape[:2] != (size, size):
        raise ValueError("Crop does not fit the source")
    turns = TURNS[key]
    findings = [dict(f, shape=transform_shape(f["shape"], size, turns)) for f in label["findings"]]
    points = {name: rotate_point([u-x, v-y], size, turns)
              for name, (u, v) in label["points"].items()}
    return rotate_pixels(scan[y:y+h, x:x+size], turns), findings, points


def validate_shape(shape, size):
    height, width = (size, size) if isinstance(size, int) else size
    if not isinstance(shape, dict):
        raise ValueError("Missing shape")
    kind = shape.get("kind")
    if kind == "mask":
        if not decode_mask(shape.get("bits"), size).any():
            raise ValueError("Empty defect mask")
        return
    pts = shape.get("vertices")
    if kind not in GEOMETRIES or not isinstance(pts, list) or any(
            not isinstance(p, list) or len(p) != 2 or
            any(type(v) is not int or not 0 <= v < limit for v, limit in zip(p, (width, height))) for p in pts):
        raise ValueError("Invalid shape or vertex outside crop")
    if len(set(map(tuple, pts))) < GEOMETRIES[kind] or (kind == "point" and len(pts) != 1):
        raise ValueError(f"Choose {GEOMETRIES[kind]} distinct point(s) for {kind}")
    if kind == "polygon" and cv2.contourArea(np.asarray(pts, dtype=np.int32)) == 0:
        raise ValueError("Polygon must enclose an area")
