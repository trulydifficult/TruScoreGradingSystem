"""Create independent repeat jobs without copying historical run state."""
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4
from datetime import datetime


def validate_reviewed_payload(staging):
    from types import SimpleNamespace
    from modules.phoenix_trainer.trainers.dual_contour_unet_trainer import DualContourUNetTrainer
    validator = SimpleNamespace(dataset_path=staging)
    contract, split, coco = DualContourUNetTrainer._read_contract(validator)
    records = DualContourUNetTrainer._build_records(validator, contract, split, coco)
    return sum(map(len, records))


def clone_reviewed_job(source, pending):
    source, pending = Path(source), Path(pending)
    config = json.loads((source / "dataset_config.json").read_text())
    contract = json.loads((source / "dataset_contract.json").read_text())
    if config.get("model_key") != "dual_contour_unet" or not all(
        contract.get(key) for key in ("training_ready", "split_ready", "segmentation_ground_truth")
    ):
        raise ValueError("Repeat run requires a reviewed dual-contour dataset")
    job_id = uuid4().hex
    destination = pending / (source.name.split("__")[0] + "__" + job_id)
    pending.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".repeat-", dir=pending) as temp:
        staging = Path(temp) / "payload"
        staging.mkdir()
        for name in ("images", "masks"):
            shutil.copytree(source / name, staging / name)
        for name in ("dataset_contract.json", "annotations.json", "split_manifest.json", "mask_manifest.json"):
            shutil.copy2(source / name, staging / name)
        config["image_count"] = validate_reviewed_payload(staging)
        config.pop("approved_training_config", None)
        config.pop("training_configuration_draft", None)
        config["training_configuration_approved"] = False
        config["queue_job_id"] = job_id
        config["export_time"] = datetime.now().isoformat()
        config["repeat_source"] = str(source.resolve())
        (staging / "dataset_config.json").write_text(json.dumps(config, indent=2))
        if destination.exists():
            raise FileExistsError(destination)
        os.rename(staging, destination)
    return destination
