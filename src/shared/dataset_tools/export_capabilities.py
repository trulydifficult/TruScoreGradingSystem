"""Authoritative Dataset Studio -> Phoenix EXPORT-ELIGIBILITY registry.

This is a SEPARATE authority from ``phoenix_contract._CAPABILITIES``.

- ``phoenix_contract.resolve_handoff`` / ``supported_handoffs`` remain the
  authority for an *executable training combination* (a tested, registered
  trainer exists). A pair only lands there once a concrete trainer is tested.
- This registry is the authority for *export eligibility*: "a concrete, tested
  export adapter exists for this dataset/pipeline". Registering here proves
  that the dataset can be exported with a concrete format, required files and
  per-record metadata -- it says nothing about whether a trainer can consume it.
- *Publication* (the 4lq gate) is independently gated on runtime + evaluation
  + operator-approval evidence and is never inferred from either registry.

Extending this registry is done alongside a tested concrete export adapter.
Registration here must NOT depend on any trainer and must NOT import from
``phoenix_contract._CAPABILITIES``.
"""
from dataclasses import dataclass


class UnsupportedExport(ValueError):
    """A selected dataset/pipeline has no concrete, tested export adapter yet."""


@dataclass(frozen=True)
class ExportCapability:
    dataset_type: str
    pipeline: str
    export_format: str          # e.g. "corner_targets_v1"
    required_files: tuple       # file names a published dataset must contain
    metadata_fields: tuple      # fields every record must carry
    provenance_fields: tuple    # physical_card_id, revision, label_sha256, ...
    split_rule: str             # "disjoint physical-card IDs + recorded split manifest"
    source_reader: str          # qualified name of the blessed reader
    adapter: str                # qualified name of the publish function
    expected_trainer: str       # documentation only; NOT a registration


# Explicit pairs only. A concrete, tested export adapter backs each entry.
_EXPORT_CAPABILITIES = {
    (
        "corner_quality_classification", "ConvNext Classification",
    ): ExportCapability(
        dataset_type="corner_quality_classification",
        pipeline="ConvNext Classification",
        export_format="corner_targets_v1",
        required_files=("records.json", "split_manifest.json", "dataset_config.json"),
        metadata_fields=(
            "physical_card_id", "corner", "face", "revision", "defect_order",
            "severity", "presence", "tip_loss", "wear", "label_sha256",
            "coordinate_frame", "crop_xywh",
        ),
        provenance_fields=("physical_card_id", "revision", "label_sha256"),
        split_rule="disjoint physical-card IDs + recorded split manifest",
        source_reader="modules.annotation_studio.corner_targets.read_corner_targets",
        adapter="shared.dataset_tools.corner_export_adapter.publish_corner_export",
        # Documentation only: the intended consumer. NOT a registration and not a
        # handoff capability; it is absent from _CAPABILITIES until tested (9g2.4).
        expected_trainer="corner_convnext",
    ),
}


def resolve_export(config):
    """Return the export capability for ``(dataset_type, pipeline)``, else raise.

    Accepts the corner display pipeline ``"ConvNext Classification"``. This is
    export eligibility only: it never consults ``phoenix_contract`` and never
    implies a registered trainer or a published capability.
    """
    if not isinstance(config, dict):
        raise UnsupportedExport("A saved Dataset Studio project configuration is required")
    key = (config.get("dataset_type"), config.get("pipeline"))
    capability = _EXPORT_CAPABILITIES.get(key)
    if capability is None:
        raise UnsupportedExport(
            f"Dataset '{config.get('dataset_type') or 'unspecified'}' with pipeline "
            f"'{config.get('pipeline') or 'unspecified'}' has no concrete, tested "
            "export adapter yet. Export eligibility is independent of handoff "
            "registration and of publication."
        )
    return capability


def supported_exports():
    """The inventory of concrete, tested export adapters (export eligibility)."""
    return tuple(_EXPORT_CAPABILITIES.values())
