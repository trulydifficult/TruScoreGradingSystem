"""Read-only, model-independent transfer from confirmed Studio RGB corner records."""
from pathlib import Path

import cv2
import numpy as np

from shared.dataset_tools.physical_card_identity import parse_physical_card_filename

from .annotation_store import digest
from .corner_document import CORNERS, DEFECTS, SCALES, UNKNOWN, CornerDocument
from .corner_geometry import SIZE, normalized_sample

TARGET_SCHEMA = "corner_targets_v1"


def read_corner_targets(root, image_file):
    """Return four (native RGB, JSON-compatible target) pairs or reject the card."""
    root = Path(root)
    if (not isinstance(image_file, str) or not image_file or not Path(image_file).suffix
            or Path(image_file).name != image_file):
        raise ValueError("Use a single exported image filename, including extension")
    source = root / "images" / image_file
    if (root / f".{source.stem}.pending").exists():
        raise ValueError("Recover the pending write in Studio first")
    for key in CORNERS:
        if not (root / key / (source.stem + ".json")).is_file():
            raise ValueError(f"Missing {key} label for {image_file}")
    data = source.read_bytes()
    if not data:
        raise ValueError(f"Empty exported scan {image_file}")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Unreadable exported scan {image_file}")
    height, width = bgr.shape[:2]
    doc = CornerDocument(root, source, digest(data), width, height)
    if doc.legacy or doc.size != SIZE:
        raise ValueError("Reopen and reconfirm all four 300 px crops in Studio")
    if doc.dirty or not doc.confirmed:
        raise ValueError("Confirm the card in Studio before conversion")
    if not doc.physical_card_id or doc.physical_card_id != doc.physical_card_id.strip():
        raise ValueError("Assign a physical card ID before splitting or conversion")
    identity = parse_physical_card_filename(image_file)
    if identity and identity["physical_card_id"] != doc.physical_card_id:
        raise ValueError("Physical ID conflicts with the paired scan name")
    doc.store.verify_saved()
    results = []
    for key in CORNERS:
        label = doc.labels[key]
        crop, findings, points = normalized_sample(bgr, label, key)
        obs = {name: None if rating == UNKNOWN else rating
               for name, rating in label["observations"].items()}
        severity = [obs[field] for field in DEFECTS]
        target = dict(
            schema=TARGET_SCHEMA, source=dict(doc.identity), capture=dict(doc.metadata),
            physical_card_id=doc.physical_card_id, revision=doc.revision,
            face=identity["face"] if identity else None,
            label_sha256=dict(doc.store.previous), corner=key,
            crop_xywh=list(label["crop_xywh"]), crop_origin=label["crop_origin"],
            tip_xy_scan=label["tip_xy"], normalize_ccw=label["normalize_ccw"],
            coordinate_frame="tip_tl_pixels", defect_order=list(DEFECTS),
            presence=[None if v is None else int(v > 0) for v in severity],
            dense_valid=[obs[field] == 0 or field in label.get("complete_regions", [])
                         for field in DEFECTS],
            severity=severity, tip_loss=obs["tip_loss"], wear=obs["wear"],
            # Keep non-defect reviews out of the eleven-class segmentation stream.
            findings=[f for f in findings if f["class"] in DEFECTS or f["class"] == "physical_boundary"],
            condition_findings=[f for f in findings if f["class"] in SCALES],
            pristine=any(f["class"] == "pristine" for f in findings),
            points=points,
        )
        results.append((cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), target))
    return results
