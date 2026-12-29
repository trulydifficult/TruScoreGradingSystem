"""Editable RGB observations. Unknown, unreviewed and observed absence are distinct."""
from copy import deepcopy
from datetime import datetime, timezone
from math import dist
from pathlib import Path
import json
from uuid import uuid4

from shared.dataset_tools.physical_card_identity import parse_physical_card_filename

from .annotation_store import AnnotationStore, digest
from .document_batch import folder
from .corner_geometry import (
    FINISH, SAVED_SIZES, SHAPE, SIZE, STOCK, TURNS, V1_SIZE, transform_shape, validate_shape,
    decode_mask, encode_mask,
)

CORNERS = ("TL", "TR", "BL", "BR")
DEFECTS = (
    "whitening", "chipping", "fraying", "peeling", "discoloration",
    "fold", "bend", "crease", "tear", "clipped", "crushing",
)
FIELDS = ("tip_loss", "wear", *DEFECTS)
SEVERITY = ("Absent", "Trace", "Minor", "Moderate", "Significant", "Severe")
SCALES = {
    "tip_loss": ("As manufactured", "Trace softening", "Minor point loss", "Visible softening",
                 "Slight rounding", "Moderate rounding", "Heavy rounding", "Major loss"),
    "wear": ("None", "Trace", "Light", "Moderate", "Heavy", "Extreme"),
}
UNKNOWN = -1
SCHEMA = "corner_rgb_v2"


def rating_name(field):
    return "Tip condition" if field == "tip_loss" else field.title()


class CornerReviewRequired(ValueError):
    """A valid draft with a specific rating left to review."""

    def __init__(self, key, field):
        self.key = key
        self.field = field
        super().__init__(f"Review {key} {rating_name(field)} before advancing.")


def state_folder(root):
    return folder("corner_condition_plugin", root)


def area_classes(label):
    """Classes with only area evidence, eligible for explicit full coverage review."""
    areas = set()
    excluded = set(label["points"])
    for item in label["findings"]:
        if item["class"] not in DEFECTS:
            continue
        if item["shape"]["kind"] in ("mask", "polygon"):
            areas.add(item["class"])
        else:
            excluded.add(item["class"])
    excluded.update(item["class"] for item in label.get("suggestions", []))
    return areas - excluded


def validate_capture(metadata):
    if not isinstance(metadata, dict) or set(metadata) != {"stock", "finish", "factory_shape", "dpi"}:
        raise ValueError("Invalid corner card settings")
    for field, choices in (("stock", STOCK), ("finish", FINISH), ("factory_shape", SHAPE)):
        if metadata[field] not in choices:
            raise ValueError("Invalid card " + field)
    dpi = metadata["dpi"]
    if dpi is not None and (type(dpi) is not int or not 1 <= dpi <= 20000):
        raise ValueError("Invalid scan DPI")


def crop_at(key, x, y, width, height, size=SIZE):
    """Keep 15% around the expected tip, clamped to the original scan."""
    margin = round(size * 0.15)
    left = round(x) - (margin if key[1] == "L" else size - margin)
    top = round(y) - (margin if key[0] == "T" else size - margin)
    return [max(0, min(width - size, left)), max(0, min(height - size, top)), size, size]


def _initial_crops(source, width, height, size):
    corners = [(0, 0), (width, 0), (0, height), (width, height)]
    origin = "image_bounds"
    if source.parent.name == "images":
        proposal = source.parent.parent / "dual_contour_proposals" / (source.stem + ".json")
        if proposal.is_file():
            from shared.dataset_tools.dual_quad_dataset import load_dual_quad_label
            tl, tr, br, bl = load_dual_quad_label(proposal, source)["outer"]
            corners = [tl, tr, bl, br]
            origin = "outer_quad"
    return {key: dict(crop_xywh=crop_at(key, x, y, width, height, size), crop_origin=origin,
                      tip_xy=[x, y], findings=[], normalize_ccw=TURNS[key]*90,
                      observations=dict.fromkeys(FIELDS), points={})
            for key, (x, y) in zip(CORNERS, corners)}


class CornerDocument:
    def __init__(self, root, source, sha, width, height, *, metadata=None):
        if min(width, height) < 2 * SIZE:
            raise ValueError(f"Choose a full scan at least {2*SIZE} pixels on each side.")
        self.width, self.height = width, height
        self.store = AnnotationStore(root, source, sha, CORNERS)
        self.identity = dict(schema=SCHEMA, image_file=Path(source).name, image_sha256=sha,
                             image_width=width, image_height=height,
                             coordinate_frame="upright_rgb_scan_pixels", rotation_degrees=0)
        self.history = []
        self.redo_history = []
        self.metadata = dict(stock="Unknown", finish="Unknown", factory_shape="Unknown", dpi=None)
        self.size = SIZE
        self.previous_size = None
        self.revision = None
        self.legacy = False
        self.dirty = self.store.transaction is not None
        self.confirmed = False
        self.physical_card_id = None
        saved = self.store.load()
        if saved is None:
            self.metadata.update(metadata or {})
            source = Path(source)
            identity = parse_physical_card_filename(source)
            if identity:
                self.physical_card_id = identity["physical_card_id"]
            proposal = source.parent.parent / "corner_proposals" / (source.stem + ".json")
            if source.parent.name == "images" and proposal.is_file():
                self.import_predictions(proposal)
            else:
                self.labels = _initial_crops(source, width, height, self.size)
            self.validate(False)
            return
        self.labels = {}
        self.legacy = saved["TL"].get("schema") == "corner_rgb_v1"
        if not self.legacy:
            self.metadata = saved["TL"]["capture"]
        for key in CORNERS:
            record = saved[key]
            if self.legacy and record.get("schema") == "corner_rgb_v1":
                record = dict(record, schema=SCHEMA)
                label = record["label"]
                if label["crop_xywh"][2:] != [V1_SIZE, V1_SIZE]:
                    raise ValueError("Incompatible v1 crop")
                label.update(findings=[], tip_xy=None, normalize_ccw=TURNS[key]*90)
                for field in DEFECTS:
                    old = label["observations"][field]
                    if type(old) is int and old > 0:
                        if old > 3:
                            raise ValueError("Invalid v1 severity")
                        # Preserve named ratings: minor, moderate, severe.
                        label["observations"][field] = {1: 2, 2: 3, 3: 5}[old]
            elif self.legacy or record.get("capture") != self.metadata:
                raise ValueError("Mixed schemas or capture metadata")
            if not isinstance(record, dict) or record.get("corner") != key or any(
                    record.get(k) != v for k, v in self.identity.items()):
                raise ValueError(f"{key} does not match this image or schema")
            self.labels[key] = record["label"]
        self.size = self.labels["TL"]["crop_xywh"][2]
        header = saved["TL"]
        for field in ("revision", "status", "physical_card_id", "saved_at"):
            if any(record[field] != header[field] for record in saved.values()):
                raise ValueError("Mixed label revisions. Restore the four matching files.")
        self.revision = header["revision"]
        if (not isinstance(self.revision, str) or not self.revision.strip()
                or header["status"] not in ("confirmed", "draft")):
            raise ValueError("Invalid annotation status or revision")
        self.physical_card_id = header["physical_card_id"]
        self.confirmed = header["status"] == "confirmed"
        self.validate(self.confirmed)

    def prepare_standard_crop(self):
        """Preview a smaller native window without writing or dropping marked pixels."""
        if self.size == SIZE:
            return
        labels = deepcopy(self.labels)
        for key, label in labels.items():
            x, y, side, _ = label["crop_xywh"]
            tip = label["tip_xy"] or (x if key[1] == "L" else x+side,
                                      y if key[0] == "T" else y+side)
            left, top, _, _ = crop_at(key, *tip, self.width, self.height)
            dx = max(0, min(side-SIZE, left-x))
            dy = max(0, min(side-SIZE, top-y))
            label["crop_xywh"] = [x+dx, y+dy, SIZE, SIZE]
            label.pop("complete_regions", None)
            error = f"{key} marks extend outside {SIZE} px. Original preserved. Review in a separate export."
            if any(not (x+dx <= u < x+dx+SIZE and y+dy <= v < y+dy+SIZE)
                   for u, v in label["points"].values()):
                raise ValueError(error)
            for item in label["findings"] + label.get("suggestions", []):
                shape = item["shape"]
                if shape["kind"] == "mask":
                    mask = decode_mask(shape["bits"], side)
                    region = mask[dy:dy+SIZE, dx:dx+SIZE]
                    if region.sum() != mask.sum():
                        raise ValueError(error)
                    shape["bits"] = encode_mask(region)
                else:
                    if shape["kind"] == "review":
                        continue
                    vertices = [[u-dx, v-dy] for u, v in shape["vertices"]]
                    if any(not (0 <= u < SIZE and 0 <= v < SIZE) for u, v in vertices):
                        raise ValueError(error)
                    shape["vertices"] = vertices
        self.previous_size, self.size = self.size, SIZE
        self.labels = labels
        self.dirty = False  # No migration on open, including interrupted legacy writes.
        self.confirmed = False
        self.validate(False)

    def estimated_dpi(self):
        """Display hint for a 2.5 × 3.5 inch card. Prefer a measured outline over scan margins."""
        sides = self.width, self.height
        if all(label["tip_xy"] and label["crop_origin"] in ("outer_quad", "manual", "dual_contour")
               for label in self.labels.values()):
            tl, tr, bl, br = (self.labels[key]["tip_xy"] for key in CORNERS)
            sides = (dist(tl, tr) + dist(bl, br))/2, (dist(tl, bl) + dist(tr, br))/2
        short, long = sorted(sides)
        if abs(short-1500) <= 75 and abs(long-2100) <= 105:
            return 600
        return None

    def scale_hint(self):
        if self.metadata["dpi"]:
            return f"{self.metadata['dpi']} DPI"
        estimate = self.estimated_dpi()
        return f"≈{estimate} DPI (estimated)" if estimate else "DPI unknown"

    def import_predictions(self, path):
        """Read one optional prediction sidecar, never replace an existing draft."""
        data = path.read_bytes()
        record = json.loads(data)
        required = ("image_sha256", "image_file", "image_width", "image_height")
        if (not isinstance(record, dict) or record.get("schema") != "corner_proposals_v1"
                or record.get("coordinate_frame") != "tip_tl_pixels"
                or any(record.get(k) != self.identity[k] for k in required)
                or not isinstance(record.get("model_id"), str) or not record["model_id"].strip()
                or not isinstance(record.get("corners"), dict) or set(record["corners"]) != set(CORNERS)):
            raise ValueError("Invalid corner proposal or image mismatch")
        if any(entry["crop_xywh"][2:] != [SIZE, SIZE] for entry in record["corners"].values()):
            raise ValueError(f"New corner proposals must use {SIZE} × {SIZE} native pixels.")
        self.labels = {}
        fingerprint = digest(data)
        for key, corner in record["corners"].items():
            pending = []
            if not isinstance(corner["suggestions"], list):
                raise ValueError("Invalid suggestion list")
            for suggestion in corner["suggestions"]:
                validate_shape(suggestion["shape"], self.size)
                pending.append({"class": suggestion["class"], "id": suggestion["id"],
                                "method": "corner_model", "model_id": record["model_id"],
                                "proposal_sha256": fingerprint, "severity": None,
                                "shape": transform_shape(suggestion["shape"], self.size, -TURNS[key])})
            self.labels[key] = dict(crop_xywh=corner["crop_xywh"], crop_origin="corner_model",
                                    normalize_ccw=TURNS[key]*90, tip_xy=None, points={},
                                    observations=dict.fromkeys(FIELDS), findings=[], suggestions=pending)

    def validate(self, final):
        if self.size not in SAVED_SIZES or 2*self.size > min(self.width, self.height):
            raise ValueError("Invalid crop size")
        validate_capture(self.metadata)
        if self.physical_card_id is not None and (
                not isinstance(self.physical_card_id, str) or not self.physical_card_id.strip()):
            raise ValueError("Invalid physical card ID")
        for key in CORNERS:
            label = self.labels[key]
            x, y, w, h = label["crop_xywh"]
            if (any(type(v) is not int for v in (x, y, w, h)) or (w, h) != (self.size, self.size)
                    or not 0 <= x <= self.width - w or not 0 <= y <= self.height - h
                    or (x + w/2 < self.width/2) != (key[1] == "L")
                    or (y + h/2 < self.height/2) != (key[0] == "T")
                    or label["crop_origin"] not in ("image_bounds", "outer_quad", "manual", "corner_model",
                                                    "dual_contour")):
                raise ValueError(f"Invalid {key} crop")
            values = label["observations"]
            if not isinstance(values, dict) or set(values) != set(FIELDS):
                raise ValueError(f"Incorrect {key} observation fields")
            if label.get("normalize_ccw") != TURNS[key]*90:
                raise ValueError(f"Wrong {key} normalization")
            tip = label["tip_xy"]
            if tip is not None and (not isinstance(tip, list) or len(tip) != 2 or
                    any(type(v) not in (float, int) for v in tip) or
                    not x <= tip[0] <= x+w or not y <= tip[1] <= y+h):
                raise ValueError("Invalid expected tip")
            findings = label.get("findings")
            if not isinstance(findings, list):
                raise ValueError("Missing findings")
            pending = label.get("suggestions", [])
            if not isinstance(pending, list):
                raise ValueError("Invalid suggestions")
            if final and pending:
                raise ValueError(f"Accept or reject the {key} model suggestions first.")
            ids = set()
            for index, item in enumerate(findings + pending):
                self.validate_finding(item, pending=index >= len(findings))
                if item["id"] in ids:
                    raise ValueError("Duplicate finding ID")
                ids.add(item["id"])
            if any(f["class"] == "pristine" for f in findings):
                if (pending or any(v != 0 for v in values.values())
                        or [f["class"] for f in findings if f["class"] != "physical_boundary"] != ["pristine"]):
                    raise ValueError(f"Conflicting pristine review on {key}")
            for field in FIELDS:
                scores = [item["severity"] for item in findings if item["class"] == field]
                if scores and values[field] != max(scores):
                    raise ValueError("Finding severity disagrees with corner summary")
            points = label.get("points")
            if not isinstance(points, dict):
                raise ValueError(f"Invalid {key} points")
            for field, point in points.items():
                if (field not in values or type(values[field]) is not int or values[field] <= 0
                        or not isinstance(point, list) or len(point) != 2
                        or any(type(v) is not int for v in point)
                        or not x <= point[0] < x + w or not y <= point[1] < y + h):
                    raise ValueError(f"Invalid {key} {field} point")
            # JSON is saved with sorted keys. Keep review order stable after reopening.
            for field in FIELDS:
                value = values[field]
                if value is None:
                    if final:
                        raise CornerReviewRequired(key, field)
                elif type(value) is not int or not UNKNOWN <= value < len(SCALES.get(field, SEVERITY)):
                    raise ValueError(f"Invalid {key} {field}")
            complete = label.get("complete_regions", [])
            if (not isinstance(complete, list) or any(field not in DEFECTS for field in complete)
                    or len(set(complete)) != len(complete) or not set(complete) <= area_classes(label)):
                raise ValueError(f"Invalid {key} complete region review")

    def validate_finding(self, item, *, pending=False):
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
            raise ValueError("Missing unique finding ID")
        if item["shape"] == {"kind": "review"}:
            if (pending or item["method"] != "manual" or "sam_cutoff" in item
                    or item["class"] not in (*SCALES, "pristine")):
                raise ValueError("Invalid whole-corner finding")
            if item["class"] == "pristine":
                if type(item["severity"]) is not int or item["severity"] != 0:
                    raise ValueError("A pristine corner has zero damage")
                return
        else:
            validate_shape(item["shape"], self.size)
        if "sam_cutoff" in item and (item["method"] != "sam2.1-hiera-tiny"
                or type(item["sam_cutoff"]) not in (float, int) or not -6 <= item["sam_cutoff"] <= 16):
            raise ValueError("Invalid SAM cutoff")
        if item["method"] == "corner_model":
            if (not isinstance(item.get("model_id"), str) or not item["model_id"].strip()
                    or not isinstance(item.get("proposal_sha256"), str)
                    or len(item["proposal_sha256"]) != 64 or item["shape"]["kind"] == "contour"):
                raise ValueError("Invalid corner model provenance or shape")
        if pending:
            if item["class"] not in DEFECTS or item["method"] != "corner_model" or item["severity"] is not None:
                raise ValueError("Invalid unrated model suggestion")
            return
        if item["shape"]["kind"] == "contour":
            if item["class"] != "physical_boundary" or item["severity"] is not None:
                raise ValueError("A physical boundary is not a damage rating")
        elif (item["class"] not in FIELDS or type(item["severity"]) is not int
              or not 1 <= item["severity"] < len(SCALES.get(item["class"], SEVERITY))):
            raise ValueError("Select a valid severity for this finding")
        if item["method"] not in ("manual", "sam2.1-hiera-tiny", "corner_model") or (
                item["method"] == "sam2.1-hiera-tiny" and item["shape"]["kind"] != "mask"):
            raise ValueError("Invalid finding source")

    def review_regions(self, key, field, checked):
        label = self.labels[key]
        if field not in area_classes(label):
            raise ValueError("Finish tracing each instance of this defect first.")
        complete = set(label.get("complete_regions", []))
        self.remember()
        if checked:
            complete.add(field)
        else:
            complete.discard(field)
        label["complete_regions"] = sorted(complete)

    def mark_pristine(self, key):
        self.update_finding(key, {"id": uuid4().hex, "class": "pristine", "severity": 0,
                                  "method": "manual", "shape": {"kind": "review"}})

    def update_finding(self, key, item=None, replace_id=None):
        label = self.labels[key]
        items = label["findings"]
        pending = label.get("suggestions", [])
        old = next((f for f in items + pending if f["id"] == replace_id), None)
        if replace_id and not old:
            raise ValueError("Select a saved finding")
        pristine = next((f for f in items if f["class"] == "pristine"), None)
        if item and item.get("class") == "pristine":
            if (replace_id or pending or any(f["class"] != "physical_boundary" for f in items)
                    or any(v not in (None, 0) for v in label["observations"].values())):
                raise ValueError("Review existing marks, unknowns or suggestions before marking pristine.")
        elif item and pristine and (old is pristine or item.get("class") != "physical_boundary"):
            raise ValueError("Remove the pristine finding before adding damage.")
        if item is not None:
            if old and old["method"] == "corner_model":
                item = dict(item, model_id=old["model_id"], proposal_sha256=old["proposal_sha256"])
            self.validate_finding(item)
            if any(f is not old and f["id"] == item["id"] for f in items + pending):
                raise ValueError("Duplicate finding ID")
        self.remember()
        if item and item["class"] == "pristine":
            label["observations"] = dict.fromkeys(FIELDS, 0)
        elif pristine is not None and old is pristine:
            label["observations"] = dict.fromkeys(FIELDS)
        for changed in (old, item):
            if changed and changed["class"] in label.get("complete_regions", []):
                label["complete_regions"].remove(changed["class"])
        if old in pending:
            pending.remove(old)
            old = None
        if old and item:
            items[items.index(old)] = item
        elif old:
            items.remove(old)
        elif item:
            items.append(item)
        for field in {f["class"] for f in (old, item) if f} & set(FIELDS):
            # Promote the quick location when the operator adds another
            # instance. Its coordinates used to be in the full scan.
            point = label["points"].pop(field, None)
            if point is not None:
                x, y, _, _ = label["crop_xywh"]
                items.append({"id": uuid4().hex, "class": field, "method": "manual",
                              "severity": label["observations"][field],
                              "shape": {"kind": "point", "vertices": [[point[0]-x, point[1]-y]]}})
            scores = [f["severity"] for f in items if f["class"] == field]
            label["observations"][field] = max(scores, default=None)

    def _snapshot(self):
        return deepcopy((self.labels, self.physical_card_id, self.metadata, self.size))

    def remember(self):
        self.history.append(self._snapshot())
        self.history = self.history[-80:]
        self.redo_history.clear()
        self.dirty = True
        self.confirmed = False

    def undo(self, redo=False):
        source, target = (self.redo_history, self.history) if redo else (self.history, self.redo_history)
        if source:
            target.append(self._snapshot())
            self.labels, self.physical_card_id, self.metadata, self.size = source.pop()
            self.dirty = True
            self.confirmed = False

    def next_unreviewed(self, after=None):
        """Find the next corner missing a finding or awaiting suggestion review."""
        start = CORNERS.index(after) + 1 if after else 0
        order = CORNERS[start:] + CORNERS[:start]
        return next((key for key in order if not self.labels[key]["findings"]
                     or self.labels[key].get("suggestions")), None)

    def fill_unreviewed(self, keys, fields, value=0):
        pending = [(key, field) for key in keys for field in fields
                   if self.labels[key]["observations"][field] is None]
        if not pending:
            return
        self.remember()
        for key, field in pending:
            self.labels[key]["observations"][field] = value

    def rescue_draft(self, root):
        """Recover into a new destination after failure, without replacing any records."""
        original = self.store
        replacement = AnnotationStore(root, original.source, original.sha, CORNERS)
        if replacement.load() is not None:
            raise ValueError("Choose a fresh folder to recover this draft.")
        self.store = replacement
        try:
            self.save()
        except Exception:
            self.store = original
            raise

    def save(self, final=False):
        self.validate(final)
        if not self.dirty:
            if not final:
                return
            if self.confirmed:
                self.store.verify_saved()
                return
        header = dict(self.identity, capture=self.metadata, physical_card_id=self.physical_card_id,
                      revision=uuid4().hex, saved_at=datetime.now(timezone.utc).isoformat(),
                      status="confirmed" if final else "draft")
        if self.previous_size and (self.store.transaction or all(self.store.previous.values())):
            self.store.archive_labels(state_folder(self.store.image.parent.parent) / "history")
        self.store.save({key: dict(header, corner=key, label=label)
                         for key, label in self.labels.items()})
        self.previous_size = None
        self.revision = header["revision"]
        self.legacy = False
        self.dirty = False
        self.confirmed = final
