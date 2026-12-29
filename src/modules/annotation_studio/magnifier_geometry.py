"""Authoritative image-pixel to magnifier-pixel affine viewport.

The displayed photo crop and polygon edges MUST use this same viewport.
No separate canvas transform, mouse state, or plugin rendering pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def rotate_point(point, size, turns):
    """Rotate a square's zero-based pixel indices by CCW quarter turns."""
    x, y = point
    for _ in range(turns % 4):
        x, y = y, size - 1 - x
    return [x, y]


@dataclass(frozen=True)
class MagnifierViewport:
    """The source image's cropped square mapped to a fixed output square."""

    left: int
    top: int
    side: int
    scale: int
    output: int = 400
    turns: int = 0

    @classmethod
    def centered(cls, image_x: float, image_y: float,
                 magnification: int, output: int = 400, *, turns: int = 0) -> "MagnifierViewport":
        if magnification not in (2, 4):
            raise ValueError("Only the Studio's 2x and 4x levels are supported")
        if output <= 0 or output % magnification:
            raise ValueError("Magnifier dimensions must be divisible by magnification")
        if not all(isfinite(v) for v in (image_x, image_y)):
            raise ValueError("Magnifier position must be finite")
        source_side = output // magnification
        # An even-width crop has two central pixels on each axis. Anchor the
        # selected pixel at the same output index through every rotation.
        center = source_side // 2
        dx, dy = rotate_point((center, center), source_side, -turns)
        return cls(
            left=round(image_x) - dx,
            top=round(image_y) - dy,
            side=source_side,
            scale=magnification,
            output=output,
            turns=turns % 4,
        )

    def project(self, x: float, y: float) -> tuple[float, float]:
        """Image source point -> magnifier point (before any raster rounding)."""
        u, v = rotate_point((x - self.left, y - self.top), self.side, self.turns)
        return u * self.scale, v * self.scale

    def unproject(self, x: float, y: float) -> tuple[float, float]:
        """Magnifier point -> source image point, preserving subpixel fractions."""
        u, v = rotate_point((x / self.scale, y / self.scale), self.side, -self.turns)
        return self.left + u, self.top + v
