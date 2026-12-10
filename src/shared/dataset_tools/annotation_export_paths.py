"""Canonical paths for Annotation Studio image/label exports.

New exports keep one rotated JPEG under annotations/images/ and write
three independent YOLO label files plus one dual-contour proposal JSON.
The resolver also recognizes the pre-consolidation three-copy layout so
saved cards remain recoverable while old datasets are migrated deliberately.

This module never moves, renames, or deletes existing export files.
"""
from __future__ import annotations

from pathlib import Path


def exported_image_candidates(annotation_root: Path, image_name: str) -> tuple[Path, ...]:
    """Return canonical and legacy image locations in deterministic order."""
    root = Path(annotation_root)
    if Path(image_name).name != image_name or not image_name:
        raise ValueError(f"Unsafe exported image filename: {image_name!r}")
    return (
        root / "images" / image_name,
        root / "combined_dual_class" / "images" / image_name,
        root / "outer_border_model" / "images" / image_name,
        root / "graphic_border_model" / "images" / image_name,
    )


def resolve_exported_image_path(annotation_root: Path, image_name: str) -> Path:
    """Resolve one unambiguous shared/legacy JPEG without guessing.

    If the canonical shared image exists, it is authoritative; retained
    legacy copies are ignored. If only legacy copies exist, they must be
    byte-identical or resolution fails instead of guessing.
    """
    import hashlib

    candidates = exported_image_candidates(annotation_root, image_name)
    existing = tuple(path for path in candidates if path.is_file())
    if not existing:
        return candidates[0]
    # Once the canonical path exists it is authoritative for new exports.
    # Old legacy copies are retained as historical data and may legitimately
    # differ after a card is reannotated; never overwrite/delete them here.
    if existing[0] == candidates[0]:
        return existing[0]
    digests = {hashlib.sha256(path.read_bytes()).hexdigest() for path in existing}
    if len(digests) != 1:
        raise ValueError(
            "Conflicting shared/legacy exported image copies: "
            + ", ".join(str(path) for path in existing)
        )
    # Retain the established combined-target path when canonical is absent.
    return existing[0]
