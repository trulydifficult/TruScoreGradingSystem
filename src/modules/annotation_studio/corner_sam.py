"""Optional, offline SAM 2.1 Tiny inference. Does not initialize a GPU or download data."""
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock

import numpy as np

MODEL_DIR = Path(__file__).resolve().parents[3] / ".cache/truscore/sam2.1-hiera-tiny"
WEIGHTS_SHA256 = "48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7"


class CornerSAM:
    def __init__(self, path=MODEL_DIR):
        weights = path / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Missing SAM 2.1 Tiny weights at {path}")
        with weights.open("rb") as stream:
            fingerprint = sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                fingerprint.update(chunk)
        if fingerprint.hexdigest() != WEIGHTS_SHA256:
            raise ValueError("Unverified SAM 2.1 Tiny checkpoint")
        import torch
        from transformers import Sam2Config, Sam2Model, Sam2Processor

        # Meta distributes a video config. Use its image encoder and decoder
        # through the Transformers image-only class and verify the loaded keys.
        config = Sam2Config.from_dict(json.loads((path / "config.json").read_text()))
        self.processor = Sam2Processor.from_pretrained(path, local_files_only=True)
        model, info = Sam2Model.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True,
            output_loading_info=True, device_map=None)
        if any(info.values()):
            raise ValueError(f"Cannot load SAM 2.1 Tiny cleanly: {info}")
        self.model = model.to(torch.device("cpu")).eval()
        self.embedding = self.image_id = None

    def predict(self, rgb, prompts):
        masks = threshold_masks(self.scores(rgb, prompts), prompts, 0.0)
        if not masks:
            raise ValueError("No mask matched the clicks. Refine the prompts or use Brush.")
        return masks

    def scores(self, rgb, prompts):
        import torch

        if not prompts or not any(p[2] == 1 for p in prompts):
            raise ValueError("Left-click an example of the defect first.")
        token = (rgb.shape, sha256(rgb.tobytes()).digest())
        points = [[[[x, y] for x, y, _ in prompts]]]
        labels = [[[sign for _, _, sign in prompts]]]
        with torch.inference_mode():
            if self.image_id != token:
                inputs = self.processor(images=rgb, return_tensors="pt")
                self.embedding = self.model.get_image_embeddings(inputs["pixel_values"])
                self.image_id = token
            inputs = self.processor(original_sizes=[list(rgb.shape[:2])],
                                    input_points=points, input_labels=labels, return_tensors="pt")
            outputs = self.model(image_embeddings=self.embedding, **inputs, multimask_output=True)
            masks = self.processor.post_process_masks(
                outputs.pred_masks, inputs["original_sizes"], binarize=False)[0][0]
            indices = outputs.iou_scores[0, 0].argsort(descending=True)
            if masks.shape[-2:] != rgb.shape[:2]:
                raise ValueError("SAM mask dimensions do not match the active crop")
            return [masks[i].float().cpu().numpy() for i in indices]


def ranked_masks(scores, prompts, threshold):
    """Keep ranked, unique masks satisfying all positive and negative prompts."""
    candidates = {}
    for rank, score in enumerate(scores):
        mask = (score > threshold).astype(np.uint8)
        if (all(mask[y, x] == sign for x, y, sign in prompts)
                and not any(np.array_equal(mask, other) for other in candidates.values())):
            candidates[rank] = mask
    return candidates


def threshold_masks(scores, prompts, threshold):
    return list(ranked_masks(scores, prompts, threshold).values())


_lock = Lock()
_engine = None


def propose_scores(rgb, prompts):
    global _engine
    with _lock:
        if _engine is None:
            _engine = CornerSAM()
        height, width = rgb.shape[:2]
        if width <= 512 or width == height:
            return _engine.scores(rgb, prompts)
        # Do not shrink a long strip to SAM's square input. Keep a local
        # native patch around the prompts and return full-strip logits.
        xs = [x for x, _, _ in prompts]
        if max(xs) - min(xs) >= 512:
            raise ValueError("Use Brush or separate findings for marks spanning more than 512 px.")
        start = max(0, min(width - 512, (min(xs) + max(xs) + 1) // 2 - 256))
        local = [(x-start, y, sign) for x, y, sign in prompts]
        scores = _engine.scores(rgb[:, start:start+512].copy(), local)
        return [np.pad(m, ((0, 0), (start, width-start-512)), constant_values=-np.inf)
                for m in scores]
