"""Concrete, tested export adapter for the corner quality-classification pair.

Mirrors the dual-contour pattern: pure ``build_*`` functions plus an atomic
``publish_*``. The source of truth for corner targets is the blessed, read-only
reader ``modules.annotation_studio.corner_targets.read_corner_targets``
(schema ``corner_targets_v1``). This adapter never mutates the annotation root.

The trainer objective (documented, NOT implemented here) is per-defect ORDINAL
severity (11 defects x 0-5) plus ``tip_loss`` (0-7) and ``wear`` (0-5).
``None`` (unknown) is preserved, never coerced to 0.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

#: The eleven corner defects, in the shipped reader's (DEFECTS) order. A target
#: carries its own ``defect_order``; these are the names the record must name.
DEFECT_ORDER = (
    "whitening", "chipping", "fraying", "peeling", "discoloration",
    "fold", "bend", "crease", "tear", "clipped", "crushing",
)
N_DEFECTS = 11
N_CORNERS = 4
CORNERS = ("TL", "TR", "BL", "BR")
TARGET_SCHEMA = "corner_targets_v1"
COORDINATE_FRAME = "tip_tl_pixels"
REQUIRED_FILES = ("records.json", "split_manifest.json", "dataset_config.json")
METADATA_FIELDS = (
    "physical_card_id", "corner", "face", "revision", "defect_order",
    "severity", "presence", "tip_loss", "wear", "label_sha256",
    "coordinate_frame", "crop_xywh",
)
PROVENANCE_FIELDS = ("physical_card_id", "revision", "label_sha256")


class CornerExportError(ValueError):
    """A corner target is malformed, or the dataset cannot be exported safely."""


def _require(condition, message):
    if not condition:
        raise CornerExportError(message)


def build_corner_export_record(target):
    """Pure: one corner ``target`` (from ``read_corner_targets``) -> an export record.

    The returned mapping is JSON-serializable and carries exactly the fields
    named by the capability's ``metadata_fields``. ``None`` (unknown) is
    preserved throughout -- it is never coerced to 0. Rejects malformed targets
    (missing physical_card_id, wrong severity/presence length, non-int/None
    severity values, out-of-range tip_loss/wear, missing provenance).
    """
    if not isinstance(target, dict):
        raise CornerExportError("A corner target must be a mapping")

    card_id = target.get("physical_card_id")
    _require(isinstance(card_id, str) and card_id.strip(),
             "Corner target is missing a physical_card_id")

    corner = target.get("corner")
    _require(corner in CORNERS, "corner must be one of TL/TR/BL/BR")

    face = target.get("face")
    _require(face is None or isinstance(face, str),
             "face must be a string (front/back) or None (fronts-only)")

    defect_order = target.get("defect_order")
    _require(isinstance(defect_order, (list, tuple)) and len(defect_order) == N_DEFECTS
             and all(isinstance(name, str) and name for name in defect_order),
             f"defect_order must name the {N_DEFECTS} corner defects")

    severity = target.get("severity")
    _require(isinstance(severity, (list, tuple)) and len(severity) == N_DEFECTS,
             f"severity must carry one value per defect ({N_DEFECTS})")
    for value in severity:
        if value is None:
            continue
        _require(type(value) is int and 0 <= value <= 5,
                 "severity values must be ints 0-5 or None (unknown)")

    presence = target.get("presence")
    _require(isinstance(presence, (list, tuple)) and len(presence) == N_DEFECTS,
             f"presence must carry one value per defect ({N_DEFECTS})")
    for value in presence:
        if value is None:
            continue
        _require(isinstance(value, (bool, int)) and value in (0, 1),
                 "presence values must be 0/1 or None")

    tip_loss = target.get("tip_loss")
    if tip_loss is not None:
        _require(type(tip_loss) is int and 0 <= tip_loss <= 7,
                 "tip_loss must be an int 0-7 or None (unknown)")
    wear = target.get("wear")
    if wear is not None:
        _require(type(wear) is int and 0 <= wear <= 5,
                 "wear must be an int 0-5 or None (unknown)")

    label_sha = target.get("label_sha256")
    _require(isinstance(label_sha, dict) or (isinstance(label_sha, str) and label_sha.strip()),
             "Missing label_sha256 provenance")

    coordinate_frame = target.get("coordinate_frame")
    _require(isinstance(coordinate_frame, str) and coordinate_frame,
             "coordinate_frame is required")

    crop = target.get("crop_xywh")
    _require(isinstance(crop, (list, tuple)) and len(crop) == 4
             and all(type(value) in (int, float) for value in crop),
             "crop_xywh must be a 4-element numeric list")

    revision = target.get("revision")
    _require(revision is None or isinstance(revision, str),
             "revision must be a string or None")

    return {
        "schema": TARGET_SCHEMA,
        "physical_card_id": card_id,
        "corner": corner,
        "face": face,
        "revision": revision,
        "defect_order": list(defect_order),
        "severity": list(severity),
        "presence": list(presence),
        "tip_loss": tip_loss,
        "wear": wear,
        "label_sha256": label_sha,
        "coordinate_frame": coordinate_frame,
        "crop_xywh": list(crop),
    }


def split_corner_by_physical_card(targets, seed=42):
    """Pure: deterministic, leakage-safe train/validation split by physical card.

    Groups corners by ``physical_card_id`` and assigns WHOLE cards to disjoint
    train/validation splits -- a card's four corners are never split across the
    two sets. Ordering is by ``sha256(seed:card_id)`` (stable across Python
    versions and independent of input row order, like ``build_physical_card_split``).
    Requires at least two distinct physical cards (fronts-only is valid). Fails
    closed on a missing/invalid ``physical_card_id``.
    """
    if type(seed) is not int:
        raise CornerExportError("Split seed must be an integer")
    if not isinstance(targets, (list, tuple)) or not targets:
        raise CornerExportError("At least one corner target is required")

    groups = {}
    for index, target in enumerate(targets):
        if not isinstance(target, dict):
            raise CornerExportError(f"Corner target {index} is not an object")
        card_id = target.get("physical_card_id")
        if not isinstance(card_id, str) or not card_id.strip():
            raise CornerExportError(
                f"Corner target {index} has no valid physical_card_id"
            )
        groups.setdefault(card_id, []).append(index)

    cards = list(groups)
    if len(cards) < 2:
        raise CornerExportError(
            "At least two distinct physical cards are required for a disjoint "
            "train/validation split"
        )

    ordered = sorted(
        cards,
        key=lambda card_id: hashlib.sha256(
            f"{seed}:{card_id}".encode("ascii")
        ).hexdigest(),
    )
    # Deterministic 2-way split with a non-empty split on each side. Train takes
    # the larger share; the seed selects the order (and thus which cards land where).
    train_count = max(1, len(ordered) - 1)
    validation_count = len(ordered) - train_count
    train_cards = ordered[:train_count]
    validation_cards = ordered[train_count:]

    splits = {}
    assignments = {}
    for split_name, assigned in (("train", train_cards), ("validation", validation_cards)):
        record_indices = sorted(i for card_id in assigned for i in groups[card_id])
        for i in record_indices:
            assignments[str(i)] = split_name
        splits[split_name] = {
            "physical_card_ids": sorted(assigned),
            "record_indices": record_indices,
            "physical_card_count": len(assigned),
            "record_count": len(record_indices),
        }

    return {
        "schema": "truscore_corner_split_v1",
        "seed": seed,
        "physical_card_count": len(cards),
        "record_count": len(targets),
        "splits": splits,
        "record_assignments": assignments,
    }


def build_corner_dataset(targets, seed=42):
    """Pure: a list of corner targets -> a self-contained, JSON-safe dataset dict.

    Returns ``{export_format, required_files, metadata_fields, records, split,
    manifest}``. No file writes. The manifest carries the record count and the
    sha256 of the canonical JSON of the records (revalidated on publish).
    """
    if not isinstance(targets, (list, tuple)) or not targets:
        raise CornerExportError("At least one corner target is required")

    records = [build_corner_export_record(target) for target in targets]
    split = split_corner_by_physical_card(targets, seed=seed)
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest = {
        "schema": "corner_export_manifest_v1",
        "export_format": TARGET_SCHEMA,
        "record_count": len(records),
        "physical_card_count": split["physical_card_count"],
        "records_sha256": hashlib.sha256(canonical).hexdigest(),
        "seed": seed,
    }
    return {
        "export_format": TARGET_SCHEMA,
        "required_files": list(REQUIRED_FILES),
        "metadata_fields": list(METADATA_FIELDS),
        "records": records,
        "split": split,
        "manifest": manifest,
    }


def publish_corner_export(root, image_files, destination_root, seed=42):
    """Atomically publish a corner dataset from the blessed reader.

    For each exported image filename, read the four confirmed corner targets via
    ``read_corner_targets`` (read-only), flatten them, build the dataset,
    validate the manifest, stage on the same device, then publish by a single
    ``os.replace`` into ``destination_root``. A failed publish removes its
    staging directory and leaves NO visible partial at ``destination_root``.
    The annotation ``root`` is read-only and is never mutated.
    """
    if not isinstance(image_files, (list, tuple)) or not image_files:
        raise CornerExportError("At least one exported image filename is required")
    if type(seed) is not int:
        raise CornerExportError("Split seed must be an integer")
    root = Path(root).expanduser().resolve()
    destination = Path(destination_root).expanduser().resolve()
    _require(destination.name and destination != destination.parent,
             "A dedicated dataset output directory is required")

    # Deferred: pulls cv2/numpy only when actually reading targets, so the pure
    # build functions stay importable without the annotation-studio stack.
    from modules.annotation_studio.corner_targets import read_corner_targets

    staging = None
    try:
        targets = []
        seen_images = set()
        for image_file in image_files:
            _require(isinstance(image_file, str) and image_file,
                     "Image filenames must be nonempty strings")
            if image_file in seen_images:
                raise CornerExportError(f"Duplicate image filename: {image_file}")
            seen_images.add(image_file)
            # One exported image is one physical card: read_corner_targets returns
            # its four corners, all sharing that card's physical_card_id. (A front
            # and a back scan of the same card legitimately share the card ID and
            # are both kept; the split keeps that card's corners together.)
            for _rgb, target in read_corner_targets(root, image_file):
                targets.append(target)

        dataset = build_corner_dataset(targets, seed=seed)
        records = dataset["records"]

        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise CornerExportError(
                f"Refusing to overwrite an existing dataset: {destination}"
            )
        staging = Path(tempfile.mkdtemp(
            prefix="." + destination.name + ".staging-",
            dir=str(destination.parent),
        ))

        records_payload = {
            "export_format": dataset["export_format"],
            "record_count": len(records),
            "records": records,
        }
        (staging / "records.json").write_text(
            json.dumps(records_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (staging / "split_manifest.json").write_text(
            json.dumps(dataset["split"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (staging / "dataset_config.json").write_text(
            json.dumps({
                "export_format": dataset["export_format"],
                "required_files": list(REQUIRED_FILES),
                "metadata_fields": list(METADATA_FIELDS),
                "provenance_fields": list(PROVENANCE_FIELDS),
                "split_rule": "disjoint physical-card IDs + recorded split manifest",
                "source_reader": "modules.annotation_studio.corner_targets.read_corner_targets",
                "adapter": "shared.dataset_tools.corner_export_adapter.publish_corner_export",
                "manifest": dataset["manifest"],
            }, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        # Revalidate the written records against the manifest before publishing.
        written = json.loads((staging / "records.json").read_text(encoding="utf-8"))
        canonical = json.dumps(
            written["records"], sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        if digest != dataset["manifest"]["records_sha256"]:
            raise CornerExportError("Published records do not match the manifest")
        if written["record_count"] != len(records):
            raise CornerExportError("Published record count does not match the manifest")

        # Same-device rename: one atomic publish, never a partial destination.
        os.replace(staging, destination)
        staging = None
        return {
            "output_dir": str(destination),
            "records_file": str(destination / "records.json"),
            "split_manifest_file": str(destination / "split_manifest.json"),
            "dataset_config_file": str(destination / "dataset_config.json"),
            "record_count": len(records),
            "physical_card_count": dataset["manifest"]["physical_card_count"],
            "records_sha256": dataset["manifest"]["records_sha256"],
            "export_format": dataset["export_format"],
        }
    except CornerExportError:
        raise
    except Exception as exc:
        raise CornerExportError(f"Could not publish the corner dataset: {exc}") from exc
    finally:
        if staging is not None:
            import shutil
            shutil.rmtree(staging, ignore_errors=True)
