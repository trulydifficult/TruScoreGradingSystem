"""Safe immutable continuation staging for interrupted Phoenix runs.

This module is the queue-side recovery owner. It never edits the interrupted
parent run or source dataset; it stages a new reviewed dataset copy in pending.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
from uuid import uuid4

from .atomic_io import atomic_write_json
from .run_artifacts import dataset_structure_fingerprint
from .training_runtime import CHECKPOINT_SCHEMA_VERSION


RECOVERY_SCHEMA = "truscore_phoenix_recovery_request_v1"
_DATASET_FILES = (
    "dataset_contract.json",
    "annotations.json",
    "split_manifest.json",
    "mask_manifest.json",
)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not read recovery metadata {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Recovery metadata must be a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _required_file(path: Path, description: str) -> Path:
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Required {description} is missing: {path}")
    return path


def inspect_interrupted_run(dataset_path: Path, *, validate_payload: bool = False) -> dict[str, Any]:
    """Return verified parent-run metadata or raise an actionable error."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Interrupted dataset directory does not exist: {dataset_path}")

    dataset_config = _read_json(dataset_path / "dataset_config.json")
    if dataset_config.get("model_key") != "dual_contour_unet":
        raise ValueError("Checkpoint continuation is currently supported only for dual_contour_unet")
    if dataset_config.get("dataset_type") != "dual_contour_segmentation":
        raise ValueError("Interrupted dataset is not a dual-contour segmentation dataset")

    contract = _read_json(dataset_path / "dataset_contract.json")
    if not all(contract.get(key) is True for key in ("training_ready", "split_ready", "segmentation_ground_truth")):
        raise ValueError("Interrupted dataset no longer satisfies the reviewed training-ready contract")

    reference = _read_json(dataset_path / "training_run.json")
    run_dir_value = reference.get("run_dir")
    if not run_dir_value:
        raise ValueError("Interrupted dataset has no training run directory reference")
    run_dir = Path(run_dir_value).expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Parent Phoenix run directory is missing: {run_dir}")

    manifest_path = _required_file(run_dir / "run.json", "parent run manifest")
    training_config_path = _required_file(run_dir / "training_config.json", "resolved training config")
    dataset_manifest_path = _required_file(run_dir / "dataset_manifest.json", "parent dataset manifest")
    environment_path = _required_file(run_dir / "environment.json", "parent environment snapshot")

    if Path(reference.get("run_manifest", "")).expanduser().resolve() != manifest_path:
        raise ValueError("Dataset run reference does not point to the parent run's canonical manifest")
    if Path(reference.get("training_config", "")).expanduser().resolve() != training_config_path:
        raise ValueError("Dataset run reference does not point to the parent resolved config")

    manifest = _read_json(manifest_path)
    run_id = str(reference.get("run_id") or "")
    if not run_id or manifest.get("run_id") != run_id:
        raise ValueError("Parent run identity does not match its immutable run manifest")
    if Path(manifest.get("run_dir", "")).expanduser().resolve() != run_dir:
        raise ValueError("Parent run manifest points to a different run directory")
    if manifest.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Parent interruption checkpoint uses an unsupported schema; create a fresh run "
            "with the current Phoenix trainer before attempting continuation"
        )
    if manifest.get("status") != "interrupted":
        raise ValueError(
            f"Only interrupted runs can be continued; parent status is {manifest.get('status')!r}"
        )

    resolved_config = _read_json(training_config_path)
    if resolved_config.get("run_id") != run_id or Path(resolved_config.get("output_dir", "")).resolve() != run_dir:
        raise ValueError("Parent resolved training config does not match its run identity")
    if resolved_config.get("model_key") != "dual_contour_unet":
        raise ValueError("Parent run did not use the dedicated dual-contour trainer")
    if resolved_config.get("dataset_type") != "dual_contour_segmentation":
        raise ValueError("Parent run's resolved task contract is not dual-contour segmentation")
    if manifest.get("resolved_training_config") != resolved_config:
        raise ValueError("Parent run manifest and resolved training configuration disagree")
    if type(resolved_config.get("epochs")) is not int or resolved_config["epochs"] < 1:
        raise ValueError("Parent run has no valid fixed epoch schedule")

    dataset_manifest = _read_json(dataset_manifest_path)
    saved_fingerprint = dataset_manifest.get("fingerprint")
    if manifest.get("dataset_fingerprint") != saved_fingerprint:
        raise ValueError("Parent run manifest and dataset manifest fingerprints disagree")
    current_fingerprint = dataset_structure_fingerprint(dataset_path)
    if not isinstance(saved_fingerprint, dict) or saved_fingerprint != current_fingerprint:
        raise ValueError(
            "Interrupted dataset contents/metadata no longer match the fingerprint recorded at run start"
        )

    checkpoint = _required_file(run_dir / "interrupted_model.pth", "interruption checkpoint")
    best_checkpoint = _required_file(run_dir / "best_model.pth", "best validation checkpoint")
    artifact_paths = {
        item.get("path")
        for item in manifest.get("artifacts", {}).get("files", [])
        if isinstance(item, dict)
    }
    if not {"interrupted_model.pth", "best_model.pth"} <= artifact_paths:
        raise ValueError("Parent run manifest does not attest both required continuation checkpoints")
    early_checkpoint = run_dir / "best_model_early_stop.pth"
    if early_checkpoint.exists() and not early_checkpoint.is_file():
        raise ValueError("Parent early-stopping checkpoint path is not a regular file")

    if validate_payload:
        from .repeat_run import validate_reviewed_payload
        validate_reviewed_payload(dataset_path)

    environment = _read_json(environment_path)
    return {
        "dataset_path": dataset_path,
        "dataset_config": dataset_config,
        "run_id": run_id,
        "run_dir": run_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "resolved_config": resolved_config,
        "training_config_path": training_config_path,
        "training_config_sha256": _sha256(training_config_path),
        "dataset_fingerprint": saved_fingerprint,
        "environment": environment,
        "checkpoint_path": checkpoint,
        "checkpoint_sha256": _sha256(checkpoint),
        "best_checkpoint_path": best_checkpoint,
        "best_checkpoint_sha256": _sha256(best_checkpoint),
        "early_stopping_checkpoint_path": early_checkpoint if early_checkpoint.is_file() else None,
        "early_stopping_checkpoint_sha256": _sha256(early_checkpoint) if early_checkpoint.is_file() else None,
    }


def create_resume_job(source_dataset: Path, pending_dir: Path) -> Path:
    """Stage a new, separately identified pending job from an interrupted run."""
    source_dataset = Path(source_dataset).expanduser().resolve()
    pending_dir = Path(pending_dir).expanduser().resolve()
    parent = inspect_interrupted_run(source_dataset, validate_payload=True)
    pending_dir.mkdir(parents=True, exist_ok=True)

    job_id = uuid4().hex
    base_name = source_dataset.name.split("__", 1)[0]
    dataset_name = f"{base_name}__resume__{job_id}"
    destination = pending_dir / dataset_name
    if destination.exists():
        raise FileExistsError(f"Continuation destination already exists: {destination}")

    training_config = dict(parent["resolved_config"])
    for key in ("dataset_path", "run_id", "run_dir"):
        training_config.pop(key, None)
    training_config["dataset_name"] = dataset_name
    training_config["output_dir"] = str(parent["run_dir"].parent)
    training_config["resume_from"] = str(parent["checkpoint_path"])
    training_config["resume_checkpoint_sha256"] = parent["checkpoint_sha256"]
    training_config["resume_best_checkpoint_sha256"] = parent["best_checkpoint_sha256"]
    if parent["early_stopping_checkpoint_sha256"]:
        training_config["resume_early_stopping_checkpoint_sha256"] = parent["early_stopping_checkpoint_sha256"]
    else:
        training_config.pop("resume_early_stopping_checkpoint_sha256", None)
    training_config["resume_parent_run_id"] = parent["run_id"]
    training_config["resume_parent_run_dir"] = str(parent["run_dir"])
    training_config["resume_parent_dataset_path"] = str(source_dataset)
    training_config["monitor_metric"] = training_config.get("monitor_metric") or "mean_dice"
    training_config["monitor_mode"] = training_config.get("monitor_mode") or "max"

    dataset_config = dict(parent["dataset_config"])
    dataset_config["dataset_name"] = dataset_name
    dataset_config["pipeline"] = training_config.get("model_type", dataset_config.get("pipeline", "Dual-Contour U-Net"))
    dataset_config["model_type"] = training_config.get("model_type", dataset_config.get("model_type", "Dual-Contour U-Net"))
    dataset_config["training_config"] = training_config
    dataset_config["approved_training_config"] = dict(training_config)
    dataset_config["training_configuration_approved"] = True
    dataset_config.pop("training_configuration_draft", None)
    dataset_config["queue_job_id"] = job_id
    dataset_config["recovery_parent_run_id"] = parent["run_id"]
    dataset_config["recovery_schema"] = RECOVERY_SCHEMA
    dataset_config["export_time"] = datetime.now(timezone.utc).isoformat()
    dataset_config["image_count"] = int(dataset_config.get("image_count", 0))

    request = {
        "schema": RECOVERY_SCHEMA,
        "recovery_id": job_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "parent_run_id": parent["run_id"],
        "parent_run_dir": str(parent["run_dir"]),
        "parent_manifest": str(parent["manifest_path"]),
        "parent_dataset_path": str(source_dataset),
        "parent_training_config_sha256": parent["training_config_sha256"],
        "parent_dataset_fingerprint": parent["dataset_fingerprint"],
        "checkpoint_path": str(parent["checkpoint_path"]),
        "checkpoint_sha256": parent["checkpoint_sha256"],
        "best_checkpoint_path": str(parent["best_checkpoint_path"]),
        "best_checkpoint_sha256": parent["best_checkpoint_sha256"],
        "early_stopping_checkpoint_path": (
            str(parent["early_stopping_checkpoint_path"])
            if parent["early_stopping_checkpoint_path"] else None
        ),
        "early_stopping_checkpoint_sha256": parent["early_stopping_checkpoint_sha256"],
        "parent_source_revision": parent["environment"].get("source_revision", {}),
        "resolved_training_config": training_config,
    }

    with tempfile.TemporaryDirectory(prefix=".resume-", dir=pending_dir) as temporary:
        staging = Path(temporary) / "payload"
        staging.mkdir()
        shutil.copytree(source_dataset / "images", staging / "images")
        shutil.copytree(source_dataset / "masks", staging / "masks")
        for name in _DATASET_FILES:
            shutil.copy2(source_dataset / name, staging / name)
        atomic_write_json(staging / "dataset_config.json", dataset_config, indent=2, sort_keys=True)
        atomic_write_json(staging / "recovery_request.json", request, indent=2, sort_keys=True)

        from .repeat_run import validate_reviewed_payload
        dataset_config["image_count"] = validate_reviewed_payload(staging)
        atomic_write_json(staging / "dataset_config.json", dataset_config, indent=2, sort_keys=True)

        # Recheck the immutable parent after copying/validation, before publication.
        current = inspect_interrupted_run(source_dataset, validate_payload=False)
        for key in ("checkpoint_sha256", "best_checkpoint_sha256", "training_config_sha256"):
            if current[key] != parent[key]:
                raise ValueError(f"Parent {key} changed while the continuation was being staged")
        if current["dataset_fingerprint"] != parent["dataset_fingerprint"]:
            raise ValueError("Parent dataset changed while the continuation was being staged")
        os.rename(staging, destination)

    return destination


def validate_resume_request(dataset_path: Path) -> dict[str, Any]:
    """Revalidate the staged recovery request inside the isolated trainer worker."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    request = _read_json(dataset_path / "recovery_request.json")
    if request.get("schema") != RECOVERY_SCHEMA:
        raise ValueError("Unsupported Phoenix recovery request schema")
    if request.get("recovery_id") != dataset_path.name.rsplit("__", 1)[-1]:
        raise ValueError("Continuation directory identity does not match its recovery request")

    parent = inspect_interrupted_run(Path(request["parent_dataset_path"]), validate_payload=False)
    expected = {
        "parent_run_id": parent["run_id"],
        "parent_run_dir": str(parent["run_dir"]),
        "parent_manifest": str(parent["manifest_path"]),
        "parent_training_config_sha256": parent["training_config_sha256"],
        "parent_dataset_fingerprint": parent["dataset_fingerprint"],
        "checkpoint_path": str(parent["checkpoint_path"]),
        "checkpoint_sha256": parent["checkpoint_sha256"],
        "best_checkpoint_path": str(parent["best_checkpoint_path"]),
        "best_checkpoint_sha256": parent["best_checkpoint_sha256"],
        "early_stopping_checkpoint_sha256": parent["early_stopping_checkpoint_sha256"],
    }
    for key, value in expected.items():
        if request.get(key) != value:
            raise ValueError(f"Recovery request no longer matches parent provenance: {key}")

    config = _read_json(dataset_path / "dataset_config.json")
    if (
        config.get("model_key") != "dual_contour_unet"
        or config.get("dataset_type") != "dual_contour_segmentation"
        or config.get("recovery_schema") != RECOVERY_SCHEMA
        or config.get("dataset_name") != dataset_path.name
        or config.get("queue_job_id") != request.get("recovery_id")
    ):
        raise ValueError("Continuation dataset identity/task metadata does not match its recovery request")
    training = config.get("training_config")
    if not isinstance(training, dict):
        raise ValueError("Continuation dataset has no resolved training configuration")
    if training != request.get("resolved_training_config"):
        raise ValueError("Continuation training config differs from its immutable recovery request")
    if (
        training.get("model_key") != "dual_contour_unet"
        or training.get("dataset_type") != "dual_contour_segmentation"
        or training.get("dataset_name") != dataset_path.name
        or Path(training.get("output_dir", "")).expanduser().resolve() != parent["run_dir"].parent
        or training.get("resume_from") != str(parent["checkpoint_path"])
        or training.get("resume_checkpoint_sha256") != parent["checkpoint_sha256"]
        or training.get("resume_best_checkpoint_sha256") != parent["best_checkpoint_sha256"]
        or training.get("resume_parent_run_id") != parent["run_id"]
        or training.get("resume_parent_run_dir") != str(parent["run_dir"])
    ):
        raise ValueError("Continuation training config does not match the approved recovery request")
    if config.get("training_configuration_approved") is not True:
        raise ValueError("Continuation training configuration is not approved")
    if config.get("approved_training_config") != training:
        raise ValueError("Continuation approved config differs from the resolved recovery config")

    return {
        "request": request,
        "parent": parent,
        "lineage": {
            "kind": "interrupted_run_continuation",
            "recovery_id": request["recovery_id"],
            "parent_run_id": parent["run_id"],
            "parent_run_dir": str(parent["run_dir"]),
            "parent_manifest": str(parent["manifest_path"]),
            "parent_dataset_path": str(parent["dataset_path"]),
            "parent_dataset_fingerprint": parent["dataset_fingerprint"],
            "parent_training_config_sha256": parent["training_config_sha256"],
            "checkpoint_path": str(parent["checkpoint_path"]),
            "checkpoint_sha256": parent["checkpoint_sha256"],
            "best_checkpoint_path": str(parent["best_checkpoint_path"]),
            "best_checkpoint_sha256": parent["best_checkpoint_sha256"],
            "early_stopping_checkpoint_path": (
                str(parent["early_stopping_checkpoint_path"])
                if parent["early_stopping_checkpoint_path"] else None
            ),
            "early_stopping_checkpoint_sha256": parent["early_stopping_checkpoint_sha256"],
            "parent_source_revision": parent["environment"].get("source_revision", {}),
            "recovered_at": datetime.now(timezone.utc).isoformat(),
        },
    }


def copy_parent_best_checkpoints(recovery: dict[str, Any], child_run_dir: Path) -> dict[str, Path]:
    """Carry parent best-model artifacts into the new run without touching parent files."""
    parent = recovery["parent"]
    child_run_dir = Path(child_run_dir)
    copied = {}
    pairs = [
        (parent["best_checkpoint_path"], child_run_dir / "best_model.pth",
         parent["best_checkpoint_sha256"]),
    ]
    if parent["early_stopping_checkpoint_path"]:
        pairs.append((
            parent["early_stopping_checkpoint_path"],
            child_run_dir / "best_model_early_stop.pth",
            parent["early_stopping_checkpoint_sha256"],
        ))

    for source, destination, expected_digest in pairs:
        if destination.exists():
            raise FileExistsError(f"Refusing to overwrite child run artifact: {destination}")
        shutil.copy2(source, destination)
        if _sha256(destination) != expected_digest:
            destination.unlink(missing_ok=True)
            raise ValueError(f"Copied best-model artifact failed SHA-256 verification: {source.name}")
        copied[destination.name] = destination
    return copied
