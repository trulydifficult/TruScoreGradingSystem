from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.dual_contour_split import (  # noqa: E402
    DualContourSplitError,
    build_physical_card_split,
)


def _images():
    return [
        {"id": 1, "file_name": "images/000001_a.jpg", "physical_card_id": "000001", "face": "front"},
        {"id": 2, "file_name": "images/000001_b.jpg", "physical_card_id": "000001", "face": "back"},
        {"id": 3, "file_name": "images/000002_a.jpg", "physical_card_id": "000002", "face": "front"},
        {"id": 4, "file_name": "images/000003_a.jpg", "physical_card_id": "000003", "face": "front"},
    ]


def test_split_keeps_front_and_back_of_physical_card_together():
    result = build_physical_card_split(_images())
    assert result["physical_card_count"] == 3
    assert result["image_count"] == 4
    assert result["image_assignments"]["1"] == result["image_assignments"]["2"]
    assert sorted(result["image_assignments"]) == ["1", "2", "3", "4"]
    assert all(result["splits"][name]["physical_card_count"] == 1
               for name in ("train", "validation", "test"))


def test_front_only_cards_are_valid():
    images = [
        {"id": i, "file_name": f"images/{i:06d}_a.jpg",
         "physical_card_id": f"{i:06d}", "face": "front"}
        for i in range(1, 4)
    ]
    result = build_physical_card_split(images)
    assert result["image_count"] == 3
    assert sum(result["splits"][name]["image_count"]
               for name in ("train", "validation", "test")) == 3


def test_split_is_deterministic_and_independent_of_input_order():
    images = _images()
    first = build_physical_card_split(images, seed=17)
    second = build_physical_card_split(list(reversed(images)), seed=17)
    assert first == second
    assert first != build_physical_card_split(images, seed=18)


@pytest.mark.parametrize("changes, message", [
    ({"physical_card_id": None}, "six-digit physical_card_id"),
    ({"physical_card_id": "card-000001"}, "six-digit physical_card_id"),
    ({"face": "unknown"}, "face as front or back"),
    ({"file_name": "images/000099_a.jpg"}, "filename conflicts"),
])
def test_split_rejects_missing_or_conflicting_identity(changes, message):
    images = _images()
    images[0] = {**images[0], **changes}
    with pytest.raises(DualContourSplitError, match=message):
        build_physical_card_split(images)


def test_split_rejects_duplicate_front_or_back_for_one_card():
    images = _images()
    images.append({
        "id": 5, "file_name": "images/000001_a-copy.jpg",
        "physical_card_id": "000001", "face": "front",
    })
    with pytest.raises(DualContourSplitError, match="more than one front"):
        build_physical_card_split(images)


def test_split_requires_three_distinct_physical_cards():
    images = _images()[:3]
    with pytest.raises(DualContourSplitError, match="At least three"):
        build_physical_card_split(images)


def test_split_rejects_duplicate_image_ids():
    images = _images()
    images[1] = {**images[1], "id": 1}
    with pytest.raises(DualContourSplitError, match="Duplicate image ID"):
        build_physical_card_split(images)
