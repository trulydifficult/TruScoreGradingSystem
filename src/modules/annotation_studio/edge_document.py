"""Editable clockwise RGB edge strips. All marks live in the normalized strip."""
from copy import deepcopy
from datetime import datetime, timezone
from math import dist
from pathlib import Path
from uuid import uuid4

import numpy as np

from shared.dataset_tools.border_quad import validate_quad
from shared.dataset_tools.physical_card_identity import parse_physical_card_filename

from .annotation_store import AnnotationStore, digest
from .corner_geometry import validate_shape, decode_mask
from .edge_locator import MODEL_SHA

EDGES = ("Top", "Right", "Bottom", "Left")
HEIGHT, OUTSIDE, WINDOW = 200, 40, 512
SCHEMA = "edge_rgb_v1"
DAMAGE = ("whitening", "chipping", "fraying", "peeling", "discoloration", "wear",
          "fold", "bend", "crease", "tear", "dent", "crushing")


def geometry(vertices, width, height):
    quad = validate_quad(vertices)
    result = {}
    for index, key in enumerate(EDGES):
        a, b = quad[index], quad[(index + 1) % 4]
        if not (0 <= a[0] <= width-1 and 0 <= a[1] <= height-1):
            raise ValueError("Place the four tips inside the scan.")
        length = dist(a, b)
        dx, dy = (b[0]-a[0])/length, (b[1]-a[1])/length
        if (dx, dy, -dx, -dy)[index] <= .7 or round(length)+1 < WINDOW:
            raise ValueError("Use an upright scan. Select TL, TR, BR, BL with each side at least 512 px.")
        # Each row is a scan coordinate as a function of (strip x, strip y, 1).
        result[key] = dict(width=round(length)+1, height=HEIGHT, outside=OUTSIDE,
                           to_scan=[[dx, -dy, a[0]+OUTSIDE*dy], [dy, dx, a[1]-OUTSIDE*dx]])
    return result


def pixel_map(frame, width, height):
    x = np.arange(frame["width"])
    y = np.arange(HEIGHT)[:, None]
    u, v = (np.rint(a*x + b*y + c).astype(np.int32) for a, b, c in frame["to_scan"])
    valid = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return u, v, valid


def strip(scan, frame):
    """Nearest source pixel at native pitch. Missing background is excluded explicitly."""
    u, v, valid = pixel_map(frame, scan.shape[1], scan.shape[0])
    image = np.zeros((*valid.shape, 3), np.uint8)
    image[valid] = scan[v[valid], u[valid]]
    return image, valid


def validate_items(items, frame, valid):
    if not isinstance(items, list):
        raise ValueError("Missing edge findings")
    ids = set()
    for item in items:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str)
                or not item["id"] or item["id"] in ids):
            raise ValueError("Missing or duplicate finding ID")
        ids.add(item["id"])
        if not {"class", "severity", "shape", "method"} <= item.keys() or not isinstance(item["shape"], dict):
            raise ValueError("Incomplete edge finding")
        category, score, shape = item["class"], item["severity"], item["shape"]
        method = item["method"]
        if method not in ("manual", "sam2.1-hiera-tiny"):
            raise ValueError("Unsupported finding source")
        if method != "manual":
            if shape.get("kind") != "mask" or type(item.get("sam_cutoff")) not in (float, int) or not -6 <= item["sam_cutoff"] <= 16:
                raise ValueError("Missing SAM mask or cutoff")
        elif "sam_cutoff" in item:
            raise ValueError("Manual finding cannot have a SAM cutoff")
        if category == "pristine":
            if len(items) != 1 or shape != {"kind": "review"} or type(score) is not int or score != 0:
                raise ValueError("A pristine edge cannot contain other findings.")
            continue
        if shape == {"kind": "review"}:
            raise ValueError("Mark the affected part of the edge first.")
        validate_shape(shape, (HEIGHT, frame["width"]))
        kind = shape["kind"]
        if kind == "contour":
            if category != "physical_boundary" or score is not None:
                raise ValueError("A boundary trace has no severity")
        elif category not in DAMAGE or type(score) is not int or not 1 <= score <= 5:
            raise ValueError("Choose an edge defect and severity from 1 to 5")
        if kind == "mask":
            if decode_mask(shape["bits"], valid.shape)[~valid].any():
                raise ValueError("Erase mask pixels outside the scan.")
        elif any(not valid[y, x] for x, y in shape["vertices"]):
            raise ValueError("Keep all marks inside the scan.")


class EdgeDocument:
    def __init__(self, root, source, sha, width, height):
        source = Path(source)
        if min(width, height) < WINDOW:
            raise ValueError("Load an upright full scan with at least 512 pixels per edge.")
        self.store = AnnotationStore(root, source, sha, EDGES)
        self.identity = dict(schema=SCHEMA, image_file=source.name, image_sha256=sha,
                             image_width=width, image_height=height,
                             coordinate_frame="clockwise_edge_strip_pixels")
        self.width, self.height = width, height
        identity = parse_physical_card_filename(source.name)
        self.expected_id = identity["physical_card_id"] if identity else None
        self.physical_card_id = self.expected_id
        self.history, self.redo_history = [], []
        self.revision = self.quad = self.origin = None
        self.labels = {}
        self.valid = {}
        self.confirmed = False
        self.dirty = self.store.transaction is not None
        records = self.store.load()
        if records is None:
            proposal = source.parent.parent / "dual_contour_proposals" / (source.stem + ".json")
            if source.parent.name == "images" and proposal.is_file():
                from shared.dataset_tools.dual_quad_dataset import load_dual_quad_label
                fingerprint = digest(proposal.read_bytes())
                outer = load_dual_quad_label(proposal, source)["outer"]
                if digest(proposal.read_bytes()) != fingerprint or digest(source.read_bytes()) != sha:
                    raise ValueError("Source changed while loading saved borders")
                self.set_outline(outer, dict(kind="outer_quad", sha256=fingerprint))
            return
        first = records[EDGES[0]]
        if not isinstance(first, dict) or any(first.get(k) != v for k, v in self.identity.items()):
            raise ValueError("Edge labels do not match this scan or schema")
        header = {k: v for k, v in first.items() if k not in ("edge", "label")}
        self.revision, status = header["revision"], header["status"]
        if not isinstance(self.revision, str) or not self.revision or status not in ("draft", "confirmed"):
            raise ValueError("Invalid edge revision or status")
        self.confirmed = status == "confirmed" and not self.dirty
        self.physical_card_id = header["physical_card_id"]
        self.set_outline(header["quad"], header["origin"])
        for key, record in records.items():
            if not isinstance(record, dict) or not isinstance(record.get("label"), dict):
                raise ValueError("Missing or invalid edge record")
            label = record["label"]
            if record != dict(header, edge=key, label=label) or label["frame"] != self.labels[key]["frame"]:
                raise ValueError("Mixed edge records or inconsistent strip geometry")
            self.labels[key] = label
        self.validate(status == "confirmed")

    def set_outline(self, vertices, origin):
        if any(label["findings"] for label in self.labels.values()):
            raise ValueError("Remove existing findings before changing the outline.")
        if not isinstance(origin, dict) or origin.get("kind") not in ("manual", "outer_quad", "dual_contour"):
            raise ValueError("Unknown outline source")
        if origin["kind"] == "dual_contour" and origin.get("sha256") != MODEL_SHA:
            raise ValueError("Unexpected dual-contour model")
        if origin["kind"] == "outer_quad" and (not isinstance(origin.get("sha256"), str)
                                               or len(origin["sha256"]) != 64):
            raise ValueError("Missing outer quad provenance")
        frames = geometry(vertices, self.width, self.height)
        self.quad = [list(pt) for pt in vertices]
        self.origin = origin
        self.labels = {k: dict(frame=frame, findings=[], reviewed=False) for k, frame in frames.items()}
        self.valid = {k: pixel_map(frame, self.width, self.height)[2] for k, frame in frames.items()}
        self.history.clear()
        self.redo_history.clear()

    def validate(self, final):
        if not self.quad:
            raise ValueError("Set the four card tips first.")
        value = self.physical_card_id
        if value is not None and (not isinstance(value, str) or not value.strip() or value != value.strip()):
            raise ValueError("Invalid physical card ID")
        if self.expected_id and value != self.expected_id:
            raise ValueError("Physical ID conflicts with the paired scan filename")
        ids = set()
        frames = geometry(self.quad, self.width, self.height)
        for key, label in self.labels.items():
            if label["frame"] != frames[key]:
                raise ValueError("Strip geometry disagrees with the scan outline")
            items = label["findings"]
            validate_items(items, label["frame"], self.valid[key])
            for item in items:
                if item["id"] in ids:
                    raise ValueError("Repeated finding ID across edges")
                ids.add(item["id"])
            if type(label["reviewed"]) is not bool or (label["reviewed"] and not items):
                raise ValueError("Invalid review state")
            if final and not label["reviewed"]:
                raise ValueError(f"Review {key} before confirming.")

    def remember(self):
        self.history.append((deepcopy(self.labels), self.physical_card_id))
        self.history = self.history[-80:]
        self.redo_history.clear()
        self.dirty, self.confirmed = True, False

    def undo(self, redo=False):
        source, dest = (self.redo_history, self.history) if redo else (self.history, self.redo_history)
        if source:
            dest.append((self.labels, self.physical_card_id))
            self.labels, self.physical_card_id = source.pop()
            self.dirty, self.confirmed = True, False

    def update_finding(self, key, item=None, replace_id=None):
        label = self.labels[key]
        items = label["findings"].copy()
        if replace_id is not None:
            index = next((i for i, f in enumerate(items) if f["id"] == replace_id), None)
            if index is None:
                raise ValueError("Select an existing finding")
            if item is None:
                items.pop(index)
            else:
                items[index] = item
        elif item:
            items.append(item)
        validate_items(items, label["frame"], self.valid[key])
        if item and any(item["id"] == other["id"] for k, record in self.labels.items()
                        if k != key for other in record["findings"]):
            raise ValueError("Repeated finding ID across edges")
        self.remember()
        label.update(findings=items, reviewed=False)

    def mark_pristine(self, key):
        self.update_finding(key, {"class": "pristine", "method": "manual", "id": uuid4().hex,
                                  "shape": {"kind": "review"}, "severity": 0})

    def advance(self, key):
        if not self.labels[key]["findings"]:
            raise ValueError(f"Add a finding or choose Pristine edge for {key}.")
        start = EDGES.index(key) + 1
        missing = next((k for k in EDGES[start:] + EDGES[:start] if not self.labels[k]["findings"]), None)
        pending = [k for k in ((key,) if missing else EDGES) if not self.labels[k]["reviewed"]]
        if pending:
            self.remember()
            for k in pending:
                self.labels[k]["reviewed"] = True
        return missing

    def rescue_draft(self, root):
        replacement = AnnotationStore(root, self.store.source, self.store.sha, EDGES)
        if replacement.load() is not None:
            raise ValueError("Choose a fresh folder to recover this draft.")
        original, self.store = self.store, replacement
        try:
            self.save()
        except Exception:
            self.store = original
            raise

    def save(self, final=False):
        self.validate(final)
        if not self.dirty and (not final or self.confirmed):
            if final:
                self.store.verify_saved()
            return
        header = dict(self.identity, physical_card_id=self.physical_card_id, quad=self.quad,
                      origin=self.origin, revision=uuid4().hex, saved_at=datetime.now(timezone.utc).isoformat(),
                      status="confirmed" if final else "draft")
        self.store.save({k: dict(header, edge=k, label=v) for k, v in self.labels.items()})
        self.revision = header["revision"]
        self.dirty, self.confirmed = False, final
