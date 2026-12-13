"""Strict filename-based physical-card identity for front/back scans.

The accepted export stem is exactly six decimal digits followed by
_a (front) or _b (back). Nonmatching legacy names return None;
callers must not guess an identity from other filename fragments.
"""
from __future__ import annotations

import re
from pathlib import Path


_PHYSICAL_CARD_STEM = re.compile(r"^(?P<card_id>[0-9]{6})_(?P<side>[ab])$")


def parse_physical_card_filename(filename: str | Path) -> dict | None:
    """Return card ID, side and face for a strictly named image, else None."""
    stem = Path(filename).stem
    match = _PHYSICAL_CARD_STEM.fullmatch(stem)
    if match is None:
        return None
    side = match.group("side")
    return {
        "physical_card_id": match.group("card_id"),
        "side": side,
        "face": "front" if side == "a" else "back",
    }
