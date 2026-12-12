"""Recover confirmed distinct legacy card fronts into a separate export."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from shared.dataset_tools.dual_contour_split import build_physical_card_split


def recover(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Destination must be a new directory outside the source")
    def read(name):
        return json.loads((source / name).read_text())
    coco = read("annotations.json")
    contract = read("dataset_contract.json")
    masks = read("mask_manifest.json")
    if contract.get("dataset_type") != "dual_contour_segmentation" or not contract.get("segmentation_ground_truth"):
        raise ValueError("Not a dual-contour ground-truth export")
    if contract.get("training_ready") or contract.get("split_ready"):
        raise ValueError("Export already has a split")
    images = coco["images"]
    by_id = {m["image_id"]: m for m in masks}
    if len(by_id) != len(masks) or len(masks) != len(images):
        raise ValueError("Mask membership mismatch")
    seen_hashes = set()
    mapping = []
    for image in images:
        name = image["file_name"]
        match = re.fullmatch(r"images/Test([0-9]{1,6})\.jpg", name)
        if not match or image.get("physical_card_id") is not None or image.get("face") != "unknown":
            raise ValueError(f"Unexpected legacy identity: {name}")
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        if digest != image["sha256"] or digest in seen_hashes:
            raise ValueError(f"Image hash mismatch or duplicate: {name}")
        seen_hashes.add(digest)
        mask = by_id[image["id"]]
        if mask["image_file"] != name or set(mask["masks"]) != {"outer_border", "graphic_border"}:
            raise ValueError(f"Mask mapping mismatch: {name}")
        for component, relative in mask["masks"].items():
            if relative != f"masks/{component}/{Path(name).name}.png":
                raise ValueError(f"Unexpected mask path: {relative}")
            from PIL import Image
            with Image.open(source / relative) as im:
                if im.mode != "L" or im.size != (image["width"], image["height"]):
                    raise ValueError(f"Invalid mask dimensions or mode: {relative}")
                colors = im.getcolors(maxcolors=2)
                if colors is None or any(value not in (0, 255) for _, value in colors):
                    raise ValueError(f"Nonbinary mask: {relative}")
        image["physical_card_id"] = match.group(1).zfill(6)
        image["face"] = "front"
        mapping.append({"file_name": name, "physical_card_id": image["physical_card_id"], "face": "front", "sha256": digest})
    split = build_physical_card_split(images)
    coco["info"]["training_ready"] = True
    contract.update(split_manifest="split_manifest.json", split_ready=True,
                    split_block_reason=None, training_ready=True,
                    training_readiness_reason="Confirmed distinct legacy card fronts; grouped split available")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "export"
        shutil.copytree(source, stage)
        for name, data in (("annotations.json", coco), ("dataset_contract.json", contract),
                           ("split_manifest.json", split),
                           ("legacy_identity_recovery.json", {"source": str(source), "confirmation": "operator confirmed distinct physical card fronts", "mapping": mapping})):
            (stage / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)
    return split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--confirm-distinct-fronts", action="store_true", required=True)
    args = parser.parse_args()
    split = recover(args.source, args.destination)
    print("Recovered:", args.destination)
    for name, group in split["splits"].items():
        print(name, group["image_count"])
