from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from shared.dataset_tools.physical_card_identity import (  # noqa: E402
    parse_physical_card_filename,
)


def test_front_and_back_names_share_the_same_physical_card_id():
    front = parse_physical_card_filename("000123_a.jpg")
    back = parse_physical_card_filename("000123_b.jpg")

    assert front == {
        "physical_card_id": "000123", "side": "a", "face": "front",
    }
    assert back == {
        "physical_card_id": "000123", "side": "b", "face": "back",
    }
    assert front["physical_card_id"] == back["physical_card_id"]


def test_parser_preserves_leading_zeroes_and_accepts_path_objects():
    parsed = parse_physical_card_filename(Path("/dataset/images/000007_a.jpeg"))
    assert parsed["physical_card_id"] == "000007"
    assert parsed["face"] == "front"


def test_nonconforming_or_ambiguous_names_are_not_guessed():
    for filename in (
        "123_a.jpg", "0000123_a.jpg", "000123_A.jpg",
        "prefix_000123_a.jpg", "000123_c.jpg", "000123.jpg",
        "000123_a_extra.jpg", "00012x_a.jpg",
    ):
        assert parse_physical_card_filename(filename) is None
