"""Prepare legacy reviewed dual-contour exports for leakage-safe splitting.

Legacy reviewed exports may contain valid images, masks and review provenance
while lacking the strict ``000001_a`` / ``000001_b`` physical-card identity
required by Phoenix.  This module creates a separate, immutable copy with
operator-confirmed canonical names and rewritten manifests.  It never edits
the source export.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path, PurePosixPath
from typing import Any, Mapping

from .dual_contour_split import DualContourSplitError, build_physical_card_split
from .physical_card_identity import parse_physical_card_filename


class LegacyDualContourMigrationError(ValueError):
    """The reviewed export or identity mapping cannot be migrated safely."""


_CANONICAL_MODES = {"fronts_only", "backs_only", "paired", "mixed"}
_TEST_NAME = re.compile(r"^test(?P<number>[0-9]+)$", re.IGNORECASE)
_FACE_SUFFIX = re.compile(
    r"^(?P<base>.+?)[_-](?P<face>front|back|a|b)$", re.IGNORECASE
)
_REQUIRED_ROOT_FILES = {"annotations.json", "dataset_contract.json", "mask_manifest.json"}


def _safe_relative_path(value: Any, field: str) -> Path:
    if not isinstance(value, str) or not value:
        raise LegacyDualContourMigrationError(f"{field} must be a nonempty relative path")
    posix = PurePosixPath(value)
    if posix.is_absolute() or ".." in posix.parts or not posix.parts:
        raise LegacyDualContourMigrationError(f"Unsafe {field}: {value!r}")
    return Path(*posix.parts)


def _load_json(path: Path, description: str) -> dict | list:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LegacyDualContourMigrationError(
            f"Could not read {description}: {exc}"
        ) from exc


def _load_export(source_dir: str | Path) -> dict[str, Any]:
    source = Path(source_dir).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise LegacyDualContourMigrationError(f"Reviewed export is not a directory: {source}")
    missing = sorted(name for name in _REQUIRED_ROOT_FILES if not (source / name).is_file())
    if not (source / "images").is_dir():
        missing.append("images/")
    if not (source / "masks").is_dir():
        missing.append("masks/")
    if missing:
        raise LegacyDualContourMigrationError(
            "Reviewed export is missing required entries: " + ", ".join(missing)
        )

    annotations = _load_json(source / "annotations.json", "annotations.json")
    contract = _load_json(source / "dataset_contract.json", "dataset_contract.json")
    mask_manifest = _load_json(source / "mask_manifest.json", "mask_manifest.json")
    if not isinstance(annotations, dict) or not isinstance(annotations.get("images"), list):
        raise LegacyDualContourMigrationError("annotations.json must contain an images list")
    if not isinstance(contract, dict):
        raise LegacyDualContourMigrationError("dataset_contract.json must be an object")
    if contract.get("dataset_type") != "dual_contour_segmentation":
        raise LegacyDualContourMigrationError(
            "Only dual_contour_segmentation reviewed exports can be migrated"
        )
    if not isinstance(mask_manifest, list):
        raise LegacyDualContourMigrationError("mask_manifest.json must be a list")

    images = annotations["images"]
    manifest_by_id: dict[int, dict] = {}
    image_by_name: dict[str, dict] = {}
    image_ids: set[int] = set()
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise LegacyDualContourMigrationError(f"Image record {index} is not an object")
        image_id = image.get("id")
        if type(image_id) is not int or image_id <= 0 or image_id in image_ids:
            raise LegacyDualContourMigrationError(f"Invalid or duplicate image ID at record {index}")
        image_ids.add(image_id)
        relative_image = _safe_relative_path(image.get("file_name"), "image file_name")
        if relative_image.parts[0] != "images":
            raise LegacyDualContourMigrationError(
                f"Image {image_id} must be stored below images/: {relative_image}"
            )
        image_path = source / relative_image
        if not image_path.is_file():
            raise LegacyDualContourMigrationError(f"Missing reviewed image: {image_path}")
        name_key = relative_image.name.casefold()
        if name_key in image_by_name:
            raise LegacyDualContourMigrationError(
                f"Duplicate reviewed image basename: {relative_image.name}"
            )
        image_by_name[name_key] = image
        manifest_by_id[image_id] = image

    mask_by_id: dict[int, dict] = {}
    for index, row in enumerate(mask_manifest):
        if not isinstance(row, dict) or type(row.get("image_id")) is not int:
            raise LegacyDualContourMigrationError(f"Mask manifest row {index} is invalid")
        image_id = row["image_id"]
        if image_id in mask_by_id:
            raise LegacyDualContourMigrationError(
                f"Duplicate mask manifest entry for image {image_id}"
            )
        if image_id not in image_ids:
            raise LegacyDualContourMigrationError(
                f"Mask manifest references unknown image {image_id}"
            )
        for component in ("outer_border", "graphic_border"):
            masks = row.get("masks")
            relative_mask = _safe_relative_path(
                masks.get(component) if isinstance(masks, dict) else None,
                f"{component} mask path for image {image_id}",
            )
            if not (source / relative_mask).is_file():
                raise LegacyDualContourMigrationError(f"Missing reviewed mask: {source / relative_mask}")
        mask_by_id[image_id] = row

    missing_masks = sorted(image_ids - set(mask_by_id))
    if missing_masks:
        raise LegacyDualContourMigrationError(
            "Mask manifest has no entry for image IDs: " + ", ".join(map(str, missing_masks))
        )
    return {
        "source": source,
        "annotations": annotations,
        "contract": contract,
        "mask_manifest": mask_manifest,
        "images": images,
        "image_by_name": image_by_name,
        "mask_by_id": mask_by_id,
    }


def _numeric_suffix(stem: str) -> str | None:
    match = _TEST_NAME.fullmatch(stem)
    if match is None:
        return None
    number = int(match.group("number"))
    return f"{number:06d}" if 1 <= number <= 999999 else None


def _face_from_mode(mode: str) -> str | None:
    if mode == "fronts_only":
        return "front"
    if mode == "backs_only":
        return "back"
    return None


def _canonical_filename(card_id: str, face: str, suffix: str) -> str:
    side = "a" if face == "front" else "b"
    return f"{card_id}_{side}{suffix}"


def _proposed_rows(images: list[dict], collection_mode: str) -> list[dict]:
    if collection_mode not in _CANONICAL_MODES:
        raise LegacyDualContourMigrationError(
            f"Unsupported collection mode: {collection_mode!r}"
        )
    rows = []
    ordered = sorted(images, key=lambda item: str(item["file_name"]).casefold())
    groups: dict[str, list[dict]] = {}
    for image in ordered:
        original = Path(image["file_name"]).name
        parsed = parse_physical_card_filename(original)
        if parsed is not None:
            card_id = parsed["physical_card_id"]
            face = parsed["face"]
            confidence = "existing canonical identity"
        else:
            suffix = Path(original).suffix
            stem = Path(original).stem
            face = _face_from_mode(collection_mode)
            card_id = _numeric_suffix(stem)
            confidence = "numeric Test### suggestion" if card_id else "manual assignment required"
            face_match = _FACE_SUFFIX.fullmatch(stem)
            if collection_mode in {"paired", "mixed"} and face_match:
                face_token = face_match.group("face").lower()
                face = "front" if face_token in {"a", "front"} else "back"
                base = face_match.group("base")
                card_id = _numeric_suffix(base)
                confidence = "numeric paired suggestion" if card_id else "manual assignment required"
                if card_id is None:
                    groups.setdefault(base.casefold(), []).append(image)
            if collection_mode in {"paired", "mixed"} and face is None:
                groups.setdefault(stem.casefold(), []).append(image)
            if card_id is None and face is not None and collection_mode in {"fronts_only", "backs_only"}:
                card_id = f"{ordered.index(image) + 1:06d}"
                confidence = "sorted ordinal suggestion; confirm identity"
        proposed = (
            _canonical_filename(card_id, face, Path(original).suffix)
            if card_id and face in {"front", "back"}
            else ""
        )
        rows.append({
            "original_filename": original,
            "proposed_filename": proposed,
            "physical_card_id": card_id,
            "face": face or "",
            "confidence": confidence,
        })

    if groups:
        # Pair/group assignment is intentionally not guessed from a shared
        # basename. The operator must assign the same six-digit ID explicitly.
        for row in rows:
            if row["original_filename"] in {
                Path(item["file_name"]).name for members in groups.values() for item in members
            }:
                row["proposed_filename"] = ""
                row["physical_card_id"] = None
                row["face"] = ""
                row["confidence"] = "manual assignment required"
    return rows


def inspect_reviewed_export(source_dir: str | Path) -> dict[str, Any]:
    """Return a read-only identity/readiness report for a reviewed export."""
    loaded = _load_export(source_dir)
    images = loaded["images"]
    identities = [parse_physical_card_filename(Path(row["file_name"]).name) for row in images]
    known = [identity for identity in identities if identity is not None]
    physical_faces = {(item["physical_card_id"], item["face"]) for item in known}
    contract = loaded["contract"]
    split_path = loaded["source"] / "split_manifest.json"
    blockers = []
    if not split_path.is_file() or not contract.get("split_ready"):
        blockers.append(
            contract.get(
                "split_block_reason",
                "A physical-card-grouped train/validation/test split has not been generated.",
            )
        )
    if len(physical_faces) != len(known):
        blockers.append("The export contains duplicate canonical physical-card faces.")
    return {
        "source_dir": str(loaded["source"]),
        "image_count": len(images),
        "known_identity_count": len(known),
        "unresolved_identity_count": len(images) - len(known),
        "front_count": sum(item["face"] == "front" for item in known),
        "back_count": sum(item["face"] == "back" for item in known),
        "physical_card_count": len({item["physical_card_id"] for item in known}),
        "split_ready": bool(split_path.is_file() and contract.get("split_ready")),
        "blockers": blockers,
    }


def propose_identity_mapping(source_dir: str | Path, collection_mode: str) -> list[dict]:
    """Create a reviewable mapping proposal without changing any files."""
    loaded = _load_export(source_dir)
    return _proposed_rows(loaded["images"], collection_mode)


def _mapping_rows(mapping: Mapping[str, str] | list[dict]) -> list[tuple[str, str]]:
    if isinstance(mapping, Mapping):
        return [(str(source), str(target)) for source, target in mapping.items()]
    if isinstance(mapping, list):
        rows = []
        for index, row in enumerate(mapping):
            if not isinstance(row, dict):
                raise LegacyDualContourMigrationError(f"Mapping row {index} is not an object")
            rows.append((str(row.get("original_filename", "")), str(row.get("proposed_filename", ""))))
        return rows
    raise LegacyDualContourMigrationError("Identity mapping must be an object or list")


def validate_identity_mapping(
    source_dir: str | Path,
    mapping: Mapping[str, str] | list[dict],
) -> list[dict]:
    """Validate a complete one-to-one mapping and return canonical rows."""
    loaded = _load_export(source_dir)
    expected = {Path(row["file_name"]).name.casefold(): row for row in loaded["images"]}
    supplied = _mapping_rows(mapping)
    if len(supplied) != len(expected):
        raise LegacyDualContourMigrationError(
            f"Identity mapping must contain exactly {len(expected)} image rows"
        )
    seen_sources: set[str] = set()
    seen_targets: set[str] = set()
    seen_faces: set[tuple[str, str]] = set()
    result = []
    for original, target in supplied:
        source_key = Path(original).name.casefold()
        if source_key not in expected or source_key in seen_sources:
            raise LegacyDualContourMigrationError(f"Mapping has an unknown or duplicate source: {original!r}")
        target_path = Path(target)
        parsed = parse_physical_card_filename(target_path.name)
        if parsed is None:
            raise LegacyDualContourMigrationError(
                f"Canonical filename must match 000001_a/b.ext: {target!r}"
            )
        source_suffix = Path(expected[source_key]["file_name"]).suffix.casefold()
        if target_path.suffix.casefold() != source_suffix:
            raise LegacyDualContourMigrationError(
                f"Do not change the image format while migrating {original!r}"
            )
        target_key = target_path.name.casefold()
        face_key = (parsed["physical_card_id"], parsed["face"])
        if target_key in seen_targets:
            raise LegacyDualContourMigrationError(f"Duplicate canonical filename: {target}")
        if face_key in seen_faces:
            raise LegacyDualContourMigrationError(
                f"Physical card {parsed['physical_card_id']} has more than one {parsed['face']} image"
            )
        seen_sources.add(source_key)
        seen_targets.add(target_key)
        seen_faces.add(face_key)
        result.append({
            "original_filename": Path(original).name,
            "canonical_filename": target_path.name,
            "physical_card_id": parsed["physical_card_id"],
            "face": parsed["face"],
            "image_id": expected[source_key]["id"],
            "source_sha256": expected[source_key].get("sha256"),
        })
    missing = sorted(set(expected) - seen_sources)
    if missing:
        raise LegacyDualContourMigrationError(
            "Identity mapping is missing: " + ", ".join(missing[:5])
        )
    return result


def _replace_mask_name(path_value: str, canonical_filename: str) -> str:
    path = _safe_relative_path(path_value, "mask path")
    return path.with_name(canonical_filename + ".png").as_posix()


def migrate_reviewed_export(
    source_dir: str | Path,
    destination_dir: str | Path,
    mapping: Mapping[str, str] | list[dict],
    *,
    collection_mode: str = "fronts_only",
    split_seed: int = 42,
) -> dict[str, Any]:
    """Create a separate canonical, split-ready copy of a reviewed export."""
    if collection_mode not in _CANONICAL_MODES:
        raise LegacyDualContourMigrationError(f"Unsupported collection mode: {collection_mode!r}")
    loaded = _load_export(source_dir)
    source = loaded["source"]
    destination = Path(destination_dir).expanduser().resolve()
    if destination == source:
        raise LegacyDualContourMigrationError("The migrated export must be a separate directory")
    if destination.exists():
        raise LegacyDualContourMigrationError(f"Refusing to overwrite existing destination: {destination}")
    rows = validate_identity_mapping(source, mapping)
    by_source = {row["original_filename"].casefold(): row for row in rows}
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=str(destination.parent)))
    try:
        # Preserve supplementary root metadata without copying stale primary
        # manifests that will be rewritten below.
        excluded = _REQUIRED_ROOT_FILES | {"split_manifest.json", "identity_manifest.json"}
        for child in source.iterdir():
            if child.name in {"images", "masks"} or child.name in excluded:
                continue
            target = staging / child.name
            if child.is_dir():
                shutil.copytree(child, target)
            elif child.is_file():
                shutil.copy2(child, target)

        updated_images = []
        image_id_to_row = {}
        for image in loaded["images"]:
            source_name = Path(image["file_name"]).name
            identity = by_source[source_name.casefold()]
            canonical_name = identity["canonical_filename"]
            source_image = source / _safe_relative_path(image["file_name"], "image file_name")
            target_image = staging / "images" / canonical_name
            target_image.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_image, target_image)
            updated = dict(image)
            updated.update({
                "file_name": f"images/{canonical_name}",
                "physical_card_id": identity["physical_card_id"],
                "face": identity["face"],
            })
            updated_images.append(updated)
            image_id_to_row[image["id"]] = (identity, updated)

        updated_manifest = []
        for row in loaded["mask_manifest"]:
            identity, updated_image = image_id_to_row[row["image_id"]]
            updated_masks = {}
            for component in ("outer_border", "graphic_border"):
                original_mask = _safe_relative_path(
                    row["masks"][component], f"{component} mask path"
                )
                target_mask_relative = Path(
                    _replace_mask_name(row["masks"][component], identity["canonical_filename"])
                )
                target_mask = staging / target_mask_relative
                target_mask.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source / original_mask, target_mask)
                updated_masks[component] = target_mask_relative.as_posix()
            updated_manifest.append({
                **row,
                "image_file": updated_image["file_name"],
                "masks": updated_masks,
            })

        try:
            split_manifest = build_physical_card_split(
                updated_images,
                seed=split_seed,
            )
        except DualContourSplitError as exc:
            raise LegacyDualContourMigrationError(
                f"Identity mapping did not produce a valid physical-card split: {exc}"
            ) from exc

        annotations = dict(loaded["annotations"])
        annotations["images"] = updated_images
        info = dict(annotations.get("info") or {})
        info.update({
            "training_ready": True,
            "physical_card_grouping": True,
            "identity_manifest": "identity_manifest.json",
        })
        annotations["info"] = info

        identity_manifest = {
            "schema": "truscore_physical_card_identity_v1",
            "source_export": source.name,
            "collection_mode": collection_mode,
            "image_count": len(rows),
            "physical_card_count": len({row["physical_card_id"] for row in rows}),
            "mappings": rows,
        }
        contract = dict(loaded["contract"])
        contract.update({
            "identity_manifest": "identity_manifest.json",
            "split_manifest": "split_manifest.json",
            "split_ready": True,
            "split_block_reason": None,
            "physical_card_grouping": True,
            "segmentation_ground_truth": True,
            "training_ready": True,
            "training_readiness_reason": (
                "Reviewed dual-contour export with operator-confirmed physical-card identities "
                "and a deterministic grouped train/validation/test split."
            ),
        })
        (staging / "annotations.json").write_text(
            json.dumps(annotations, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "mask_manifest.json").write_text(
            json.dumps(updated_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "split_manifest.json").write_text(
            json.dumps(split_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "identity_manifest.json").write_text(
            json.dumps(identity_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "dataset_contract.json").write_text(
            json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.rename(staging, destination)
        staging = None
        return {
            "source_dir": source,
            "output_dir": destination,
            "image_count": len(updated_images),
            "physical_card_count": split_manifest["physical_card_count"],
            "split_manifest": destination / "split_manifest.json",
            "identity_manifest": destination / "identity_manifest.json",
            "training_ready": True,
        }
    except LegacyDualContourMigrationError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise LegacyDualContourMigrationError(f"Could not create migrated export: {exc}") from exc
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
