"""Leakage-safe train/validation/test assignment by physical card."""
from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from typing import Any

from .physical_card_identity import parse_physical_card_filename


_CARD_ID = re.compile(r"^[0-9]{6}$")
_SPLIT_NAMES = ("train", "validation", "test")


class DualContourSplitError(ValueError):
    """Dataset cannot be split without risking physical-card leakage."""


def build_physical_card_split(
    images: list[dict[str, Any]],
    *,
    seed: int = 42,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> dict:
    """Build a deterministic split manifest, keeping every card's sides together.

    At least three distinct physical cards are required so all three splits
    contain data. Front-only cards are valid. Missing IDs, unknown faces,
    duplicate sides, and filename/metadata conflicts fail closed.
    """
    fractions = (train_fraction, validation_fraction, test_fraction)
    if any(type(value) not in (int, float) for value in fractions):
        raise DualContourSplitError("Split fractions must be numeric")
    if any(value <= 0 or value >= 1 for value in fractions):
        raise DualContourSplitError("Each split fraction must be between 0 and 1")
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise DualContourSplitError("Train, validation and test fractions must sum to 1")
    if type(seed) is not int:
        raise DualContourSplitError("Split seed must be an integer")
    if not isinstance(images, list) or not images:
        raise DualContourSplitError("A nonempty COCO images list is required")

    groups: dict[str, dict[str, int]] = defaultdict(dict)
    seen_image_ids = set()
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise DualContourSplitError(f"Image record {index} is not an object")
        image_id = image.get("id")
        if type(image_id) is not int or image_id <= 0:
            raise DualContourSplitError(f"Image record {index} has an invalid image ID")
        if image_id in seen_image_ids:
            raise DualContourSplitError(f"Duplicate image ID: {image_id}")
        seen_image_ids.add(image_id)

        card_id = image.get("physical_card_id")
        if not isinstance(card_id, str) or _CARD_ID.fullmatch(card_id) is None:
            raise DualContourSplitError(
                f"Image {image_id} has no valid six-digit physical_card_id"
            )
        face = image.get("face")
        if not isinstance(face, str) or face not in {"front", "back"}:
            raise DualContourSplitError(
                f"Image {image_id} must identify its face as front or back"
            )
        filename = image.get("file_name")
        if not isinstance(filename, str) or not filename:
            raise DualContourSplitError(f"Image {image_id} has no file_name")
        parsed = parse_physical_card_filename(filename)
        if parsed is not None and (
            parsed["physical_card_id"] != card_id or parsed["face"] != face
        ):
            raise DualContourSplitError(
                f"Image {image_id} filename conflicts with physical-card metadata"
            )
        if face in groups[card_id]:
            raise DualContourSplitError(
                f"Physical card {card_id} has more than one {face} image"
            )
        groups[card_id][face] = image_id

    card_ids = list(groups)
    if len(card_ids) < 3:
        raise DualContourSplitError(
            "At least three distinct physical cards are required for nonempty "
            "train, validation and test splits"
        )

    # Hash ordering is stable across Python versions and independent of input
    # row order. Adding a back scan never separates it from its front scan.
    ordered = sorted(
        card_ids,
        key=lambda card_id: hashlib.sha256(
            f"{seed}:{card_id}".encode("ascii")
        ).hexdigest(),
    )
    count = len(ordered)
    train_count = max(1, int(count * train_fraction))
    validation_count = max(1, int(count * validation_fraction))
    test_count = count - train_count - validation_count
    while test_count < 1:
        if train_count > 1:
            train_count -= 1
        elif validation_count > 1:
            validation_count -= 1
        else:
            raise DualContourSplitError("Cannot populate all three dataset splits")
        test_count = count - train_count - validation_count

    card_assignments = {
        "train": ordered[:train_count],
        "validation": ordered[train_count:train_count + validation_count],
        "test": ordered[train_count + validation_count:],
    }
    splits = {}
    image_assignments = {}
    for split_name in _SPLIT_NAMES:
        assigned_cards = card_assignments[split_name]
        image_ids = sorted(
            image_id
            for card_id in assigned_cards
            for image_id in groups[card_id].values()
        )
        splits[split_name] = {
            "physical_card_ids": sorted(assigned_cards),
            "image_ids": image_ids,
            "physical_card_count": len(assigned_cards),
            "image_count": len(image_ids),
        }
        for image_id in image_ids:
            image_assignments[str(image_id)] = split_name

    return {
        "schema": "truscore_physical_card_split_v1",
        "seed": seed,
        "fractions": {
            "train": float(train_fraction),
            "validation": float(validation_fraction),
            "test": float(test_fraction),
        },
        "physical_card_count": len(card_ids),
        "image_count": len(images),
        "image_assignments": image_assignments,
        "splits": splits,
    }
