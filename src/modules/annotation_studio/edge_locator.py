"""Optional native-resolution, CPU-only outer-edge proposals for the Studio."""
from functools import lru_cache
import hashlib
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

CHECKPOINT = (Path(__file__).resolve().parents[3] / "models/trained" /
              "First_DualContour_20261214_100816_identity_20261214_105640__20261214_111128_927676" /
              "best_model.pth")
MODEL_SHA = "9f0d8abcdd17ef05e0e532756daebfd8251a218e77333f6c704c556769a8ee5d"
_lock = Lock()


@lru_cache(maxsize=1)
def _model():
    import torch
    from modules.phoenix_trainer.trainers.unet_trainer import UNet

    # This training checkpoint includes NumPy RNG state. Restrict loading to
    # this exact local artifact and keep the weights-only unpickler enabled.
    with CHECKPOINT.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("Unexpected dual-contour checkpoint digest")
        stream.seek(0)
        with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray,
                                               np.dtype, type(np.dtype(np.uint32))]):
            payload = torch.load(stream, map_location="cpu", weights_only=True)
    model = UNet(in_channels=3, num_classes=2)
    weights = payload["model_state_dict"]
    # THOP profiling counters in the training artifact are not U-Net layers.
    for counter in ("total_ops", "total_params"):
        weights.pop(counter, None)
    model.load_state_dict(weights, strict=True)
    return model.to(memory_format=torch.channels_last).eval()


PATCH = 320


def _tip(mask):
    """Intersect two straight margins instead of moving the tip to a chip."""
    # Rotate every patch so the card extends to the right and down.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    index = labels[-20, -20]
    if count < 2 or index == 0:
        raise ValueError("No clear card interior at a tip.")
    x, y, w, h, area = stats[index]
    if min(x, y) < 2 or min(w, h) < 96 or area < .8*w*h:
        raise ValueError("A tip is clipped or unclear. Place the four tips manually.")
    pixels = labels == index
    def fit(lines, start):
        # Omit the damaged tip and unreliable outermost patch pixels.
        rows = np.arange(start+24, PATCH-8)
        margin = lines[rows].argmax(axis=1)
        vx, vy, x0, y0 = cv2.fitLine(np.column_stack((rows, margin)).astype(np.float32),
                                      cv2.DIST_HUBER, 0, .01, .01).ravel()
        if abs(vx) < .95:
            raise ValueError("Check the card angle.")
        slope = float(vy / vx)
        intercept = float(y0 - slope*x0)
        if np.median(abs(margin - (slope*rows + intercept))) > 3:
            raise ValueError("Uncertain outer margin. Check the tips.")
        return slope, intercept

    a, b = fit(pixels, y)
    c, d = fit(pixels.T, x)
    u = (a*d+b)/(1-a*c)
    return u, c*u+d


def outline(masks, width, height):
    quad = []
    for i, mask in enumerate(masks):
        u, v = _tip(np.ascontiguousarray(np.rot90(mask, i)))
        quad.append([[u, v], [width-1-v, u], [width-1-u, height-1-v], [v, height-1-u]][i])
    return quad


def locate(scan, cancelled):
    """Run the fully convolutional outer channel at native pitch on four tips."""
    import torch
    h, w = scan.shape[:2]
    n = PATCH
    with _lock, torch.inference_mode():
        if cancelled.is_set():
            return None
        model = _model()
        tiles = np.stack((scan[:n, :n], scan[:n, -n:], scan[-n:, -n:], scan[-n:, :n]))
        rgb = torch.from_numpy(tiles[:, :, :, ::-1].copy()).permute(0, 3, 1, 2).float().div_(255)
        masks = (model(rgb)[:, 0] >= 0).numpy().astype(np.uint8)
    return outline(masks, w, h)
