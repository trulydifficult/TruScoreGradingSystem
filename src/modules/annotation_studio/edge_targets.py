"""Read-only edge export adapter. Native RGB windows retain full strip provenance."""
from math import ceil
from pathlib import Path

import cv2
import numpy as np

from .annotation_store import digest
from .corner_geometry import decode_mask, encode_mask
from .edge_document import DAMAGE, EDGES, HEIGHT, WINDOW, EdgeDocument, strip
from .grading_zone import edge_span

TARGET_SCHEMA = "edge_targets_v1"
STRIDE = 384


def starts(width):
    """Keep windows inside the guides when the owned span can fit one."""
    if width < WINDOW:
        raise ValueError("A strip must be at least 512 pixels long")
    left, right = edge_span(width)
    span = right - left - WINDOW
    if span <= 0:
        return [(width - WINDOW)//2]
    count = ceil(span / STRIDE)
    return [left + round(i * span / count) for i in range(count+1)]


def _columns(shape, width):
    """Find intersecting windows. A line remains a line, never a target mask."""
    kind = shape["kind"]
    if kind == "mask":
        return decode_mask(shape["bits"], (HEIGHT, width)).any(axis=0)
    if kind == "review":
        return np.zeros(width, bool)
    xs = [x for x, _ in shape["vertices"]]
    cols = np.arange(width)
    return (min(xs) <= cols) & (cols <= max(xs))


def read_edge_targets(root, image_file):
    """Return one normalized RGB strip and JSON target per physical edge."""
    root = Path(root)
    if not isinstance(image_file, str) or Path(image_file).name != image_file or not Path(image_file).suffix:
        raise ValueError("Use a single exported filename")
    source = root / "images" / image_file
    if (root / f".{source.stem}.pending").exists():
        raise ValueError("Recover this interrupted save in Studio first")
    if not all((root / k / (source.stem + ".json")).is_file() for k in EDGES):
        raise ValueError("Missing edge record")
    data = source.read_bytes()
    scan = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if scan is None:
        raise ValueError("Unreadable scan")
    doc = EdgeDocument(root, source, digest(data), scan.shape[1], scan.shape[0])
    if doc.dirty or not doc.confirmed:
        raise ValueError("Confirm the four edges before conversion")
    if not doc.physical_card_id:
        raise ValueError("Assign a physical card ID before splitting or conversion")
    doc.store.verify_saved()
    pairs = []
    for key in EDGES:
        label = doc.labels[key]
        frame = label["frame"]
        pixels, valid = strip(scan, frame)
        findings = label["findings"]
        severity = [max((f["severity"] for f in findings if f["class"] == field), default=0)
                    for field in DAMAGE]
        target = dict(schema=TARGET_SCHEMA, source=dict(doc.identity), revision=doc.revision,
                      physical_card_id=doc.physical_card_id, edge=key, label_sha256=dict(doc.store.previous),
                      frame=frame, origin=doc.origin, quad=doc.quad, valid_pixels=encode_mask(valid),
                      score_x=list(edge_span(frame["width"])),
                      defect_order=list(DAMAGE), severity=severity, presence=[int(s > 0) for s in severity],
                      findings=findings, pristine=any(f["class"] == "pristine" for f in findings))
        pairs.append((cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB), target))
    return pairs


def read_edge_windows(root, image_file):
    """Yield native 512x200 windows. Geometry stays in parent strip coordinates.

    Score ranges are half-open in strip x. Context remains visible to a model
    even where the corner or the neighboring window owns scoring.
    """
    for rgb, target in read_edge_targets(root, image_file):
        width = rgb.shape[1]
        offsets = starts(width)
        start, end = target["score_x"]
        boundaries = [start] + [(a+b+WINDOW)//2 for a, b in zip(offsets, offsets[1:])] + [end]
        valid = decode_mask(target["valid_pixels"], (HEIGHT, width))
        marks = [(item, _columns(item["shape"], width)) for item in target["findings"]]
        for i, left in enumerate(offsets):
            region = slice(left, left+WINDOW)
            owned = slice(max(start, left), min(end, left+WINDOW))
            items = [mark for mark, cols in marks if cols[owned].any()]
            # Localized positives elsewhere on the strip do not prove this
            # window is clear. Only reviewed whole-edge negatives propagate.
            scores = [max((f["severity"] for f in items if f["class"] == name),
                          default=None if total else 0)
                      for name, total in zip(DAMAGE, target["severity"])]
            window = dict(target, strip_width=width, window_xywh=[left, 0, WINDOW, HEIGHT],
                          score_x=boundaries[i:i+2], valid_pixels=encode_mask(valid[:, region]),
                          findings=items, severity=scores,
                          presence=[None if s is None else int(s > 0) for s in scores])
            yield rgb[:, region].copy(), window
