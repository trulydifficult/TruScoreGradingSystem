"""Fail-closed independent accuracy-evidence contract for Phoenix.

This module defines the schema and validator for independently produced
accuracy-evidence records.  A record is *valid* only when every required
field is present, well-formed, and internally consistent.  Any missing,
malformed, or mismatched field causes validation to fail (fail-closed).

The contract enforces that evidence is **separate from native trainer
output**: the evidence source must not be the Ultralytics run directory
(``results.csv``, ``metrics/mAP50-95(B)`` callback, ``best.pt`` metadata,
or any other artifact produced by the trainer's own training loop).

This module does NOT launch training, modify datasets, or fabricate
metrics.  It is a pure validation layer.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .atomic_io import atomic_write_json

# ---------------------------------------------------------------------------
# Schema constants
# ---------------------------------------------------------------------------

EVIDENCE_SCHEMA_VERSION = "1.0"

#: Fields that must be present in every evidence record.
REQUIRED_FIELDS = (
    "evaluator_identity",
    "evaluator_version",
    "dataset_provenance",
    "split_provenance",
    "checkpoint_identity",
    "model_identity",
    "metric_name",
    "metric_value",
    "metric_direction",
    "evaluation_timestamp",
    "reproducible_configuration",
    "evidence_source",
)

#: Metric directions that are semantically valid.
VALID_DIRECTIONS = ("higher_is_better", "lower_is_better")

#: Sub-fields required inside ``dataset_provenance``.
DATASET_PROVENANCE_FIELDS = (
    "dataset_name",
    "dataset_fingerprint",
    "source_path",
)

#: Sub-fields required inside ``split_provenance``.
SPLIT_PROVENANCE_FIELDS = (
    "split_name",
    "split_seed",
    "split_ratio",
)

#: Sub-fields required inside ``checkpoint_identity``.
CHECKPOINT_FIELDS = (
    "checkpoint_path",
    "checkpoint_sha256",
)

#: Sub-fields required inside ``reproducible_configuration``.
CONFIG_FIELDS = (
    "seed",
    "device",
    "precision",
    "batch_size",
)

#: Patterns that indicate the evidence was sourced from the native trainer
#: output (Ultralytics run directory).  These must NOT appear in
#: ``evidence_source``.
_NATIVE_SOURCE_PATTERNS = (
    re.compile(r"results\.csv", re.IGNORECASE),
    re.compile(r"mAP50-95\(B\)", re.IGNORECASE),
    re.compile(r"best\.pt", re.IGNORECASE),
    re.compile(r"last\.pt", re.IGNORECASE),
    re.compile(r"runs/detect", re.IGNORECASE),
    re.compile(r"runs/segment", re.IGNORECASE),
    re.compile(r"runs/classify", re.IGNORECASE),
    re.compile(r"runs/pose", re.IGNORECASE),
    re.compile(r"runs/obb", re.IGNORECASE),
    re.compile(r"ultralytics.*run", re.IGNORECASE),
)

#: SHA-256 hex digest pattern (64 lowercase hex chars).
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class EvidenceValidationError(ValueError):
    """Raised when an accuracy-evidence record fails validation."""

    def __init__(self, errors: List[str]):
        self.errors = errors
        super().__init__(
            "Accuracy evidence validation failed:\n  - " + "\n  - ".join(errors)
        )


# ---------------------------------------------------------------------------
# Dataclass for a validated evidence record
# ---------------------------------------------------------------------------


@dataclass
class AccuracyEvidence:
    """A validated, independently produced accuracy-evidence record."""

    schema_version: str
    evaluator_identity: str
    evaluator_version: str
    dataset_provenance: Dict[str, Any]
    split_provenance: Dict[str, Any]
    checkpoint_identity: Dict[str, Any]
    model_identity: str
    metric_name: str
    metric_value: float
    metric_direction: str
    evaluation_timestamp: str
    reproducible_configuration: Dict[str, Any]
    evidence_source: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "evaluator_identity": self.evaluator_identity,
            "evaluator_version": self.evaluator_version,
            "dataset_provenance": self.dataset_provenance,
            "split_provenance": self.split_provenance,
            "checkpoint_identity": self.checkpoint_identity,
            "model_identity": self.model_identity,
            "metric_name": self.metric_name,
            "metric_value": self.metric_value,
            "metric_direction": self.metric_direction,
            "evaluation_timestamp": self.evaluation_timestamp,
            "reproducible_configuration": self.reproducible_configuration,
            "evidence_source": self.evidence_source,
            **self.extra,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AccuracyEvidence":
        known = {
            "schema_version",
            "evaluator_identity",
            "evaluator_version",
            "dataset_provenance",
            "split_provenance",
            "checkpoint_identity",
            "model_identity",
            "metric_name",
            "metric_value",
            "metric_direction",
            "evaluation_timestamp",
            "reproducible_configuration",
            "evidence_source",
        }
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            schema_version=data["schema_version"],
            evaluator_identity=data["evaluator_identity"],
            evaluator_version=data["evaluator_version"],
            dataset_provenance=data["dataset_provenance"],
            split_provenance=data["split_provenance"],
            checkpoint_identity=data["checkpoint_identity"],
            model_identity=data["model_identity"],
            metric_name=data["metric_name"],
            metric_value=data["metric_value"],
            metric_direction=data["metric_direction"],
            evaluation_timestamp=data["evaluation_timestamp"],
            reproducible_configuration=data["reproducible_configuration"],
            evidence_source=data["evidence_source"],
            extra=extra,
        )


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _validate_timestamp(value: Any) -> Optional[str]:
    """Return an error string if *value* is not a valid ISO-8601 timestamp."""
    if not isinstance(value, str) or not value.strip():
        return "evaluation_timestamp must be a non-empty ISO-8601 string"
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
    except (ValueError, TypeError):
        return f"evaluation_timestamp '{value}' is not a valid ISO-8601 timestamp"
    return None


def _validate_sha256(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        return (
            f"checkpoint_sha256 must be a 64-char lowercase hex string, "
            f"got {value!r}"
        )
    return None


def _check_native_source(source: str) -> Optional[str]:
    """Return an error if *source* matches a native-trainer-output pattern."""
    for pattern in _NATIVE_SOURCE_PATTERNS:
        if pattern.search(source):
            return (
                f"evidence_source '{source}' appears to be native trainer "
                "output; evidence must be independently produced"
            )
    return None


def _validate_sub_fields(
    data: Dict[str, Any],
    container_key: str,
    required: tuple,
    errors: List[str],
) -> Dict[str, Any]:
    """Validate that *data[container_key]* is a dict with all *required* keys."""
    container = data.get(container_key)
    if not isinstance(container, dict):
        errors.append(f"{container_key} must be a dict")
        return {}
    for sub in required:
        if sub not in container or container[sub] in (None, ""):
            errors.append(f"{container_key}.{sub} is missing or empty")
    return container


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_accuracy_evidence(data: Dict[str, Any]) -> AccuracyEvidence:
    """Validate an accuracy-evidence record (fail-closed).

    Raises :class:`EvidenceValidationError` with a list of all problems
    found.  Returns a populated :class:`AccuracyEvidence` on success.
    """
    errors: List[str] = []

    if not isinstance(data, dict):
        raise EvidenceValidationError(
            [f"evidence record must be a dict, got {type(data).__name__}"]
        )

    # -- schema version ----------------------------------------------------
    sv = data.get("schema_version")
    if sv is None or sv != EVIDENCE_SCHEMA_VERSION:
        errors.append(
            f"schema_version must be '{EVIDENCE_SCHEMA_VERSION}', got {sv!r}"
        )

    # -- top-level required fields -----------------------------------------
    for field_name in REQUIRED_FIELDS:
        if field_name not in data or data[field_name] in (None, ""):
            errors.append(f"required field '{field_name}' is missing or empty")

    # If any top-level field is missing, we cannot safely validate sub-fields
    # or other typed checks.  Collect the missing-field errors and raise.
    if errors:
        raise EvidenceValidationError(errors)

    # -- evaluator ---------------------------------------------------------
    if not isinstance(data["evaluator_identity"], str):
        errors.append("evaluator_identity must be a string")
    if not isinstance(data["evaluator_version"], str):
        errors.append("evaluator_version must be a string")

    # -- dataset provenance ------------------------------------------------
    dp = _validate_sub_fields(
        data, "dataset_provenance", DATASET_PROVENANCE_FIELDS, errors
    )
    if dp:
        fp = dp.get("dataset_fingerprint")
        if fp is not None and not isinstance(fp, str):
            errors.append("dataset_provenance.dataset_fingerprint must be a string")

    # -- split provenance --------------------------------------------------
    sp = _validate_sub_fields(
        data, "split_provenance", SPLIT_PROVENANCE_FIELDS, errors
    )
    if sp:
        seed = sp.get("split_seed")
        if seed is not None and not isinstance(seed, int):
            errors.append("split_provenance.split_seed must be an integer")
        ratio = sp.get("split_ratio")
        if ratio is not None and not _is_finite_number(ratio):
            errors.append("split_provenance.split_ratio must be a finite number")

    # -- checkpoint identity -----------------------------------------------
    ci = _validate_sub_fields(
        data, "checkpoint_identity", CHECKPOINT_FIELDS, errors
    )
    if ci:
        sha_err = _validate_sha256(ci.get("checkpoint_sha256"))
        if sha_err:
            errors.append(sha_err)

    # -- model identity ----------------------------------------------------
    if not isinstance(data["model_identity"], str):
        errors.append("model_identity must be a string")

    # -- metric ------------------------------------------------------------
    if not isinstance(data["metric_name"], str) or not data["metric_name"].strip():
        errors.append("metric_name must be a non-empty string")
    if not _is_finite_number(data["metric_value"]):
        errors.append(
            f"metric_value must be a finite number, got {data['metric_value']!r}"
        )
    if data["metric_direction"] not in VALID_DIRECTIONS:
        errors.append(
            f"metric_direction must be one of {VALID_DIRECTIONS}, "
            f"got {data['metric_direction']!r}"
        )

    # -- timestamp ---------------------------------------------------------
    ts_err = _validate_timestamp(data["evaluation_timestamp"])
    if ts_err:
        errors.append(ts_err)

    # -- reproducible configuration ----------------------------------------
    rc = _validate_sub_fields(
        data, "reproducible_configuration", CONFIG_FIELDS, errors
    )
    if rc:
        seed = rc.get("seed")
        if seed is not None and not isinstance(seed, int):
            errors.append("reproducible_configuration.seed must be an integer")

    # -- evidence source (separation from native trainer output) -----------
    src = data["evidence_source"]
    if not isinstance(src, str) or not src.strip():
        errors.append("evidence_source must be a non-empty string")
    else:
        native_err = _check_native_source(src)
        if native_err:
            errors.append(native_err)

    if errors:
        raise EvidenceValidationError(errors)

    return AccuracyEvidence.from_dict(data)


def write_evidence(
    evidence: AccuracyEvidence,
    output_path: Path,
) -> Path:
    """Atomically persist a validated evidence record as JSON.

    Returns the path written.
    """
    output_path = Path(output_path)
    atomic_write_json(output_path, evidence.to_dict())
    return output_path


def read_evidence(path: Path) -> AccuracyEvidence:
    """Read and validate an evidence record from a JSON file.

    Raises :class:`EvidenceValidationError` on any validation failure.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_accuracy_evidence(data)
