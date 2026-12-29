"""Read-only coordinator aid. Print inventory, a contract draft or one specialist brief."""
import argparse
import re
import sys
from dataclasses import asdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modules.dataset_studio.catalog import DATASETS, PIPELINES
from modules.phoenix_trainer.trainer_registry import resolve_trainer_kind
from modules.phoenix_trainer.training_configuration import get_trainer_capability
from shared.dataset_tools.phoenix_contract import resolve_handoff, supported_handoffs

# These are review questions and source anchors, never a second dispatch registry.
GATES = {
    "dataset-authoring": ("Annotation", "source_data", "ProjectConfig, ProjectManager.load_project",
                          "Create and reopen the exact pair, sources, exclusions and settings in a disposable project."),
    "annotation-schema": ("Contract", "annotation", "LabelPipelineCompatibility",
                          "Specify class IDs, units, coordinate frame, provenance, missing targets and rejection cases."),
    "label-conversion": ("Conversion", "conversion", "TruScoreDatasetFrame._process_label_files",
                         "Compare two conversions. Reject ambiguous matches, wrong image hashes and invented targets."),
    "visual-verification": ("Verification", "verification", "TruScoreDatasetFrame.show_verification_preview",
                            "Display the actual targets. Verify alignment and revoke approval after membership changes."),
    "dataset-export": ("Export", "export", "resolve_handoff, project_snapshot",
                       "Validate artifacts and grouped splits. Prove a failed publish leaves no visible partial job."),
    "queue-configuration": ("Queue", "queue", "PhoenixTrainingQueueApp._configuration_ready",
                            "Reopen, withdraw and reconcile. Reject drafts and prove approved and dispatched settings agree."),
    "training-execution": ("Trainer", "trainer", "resolve_trainer_kind, create_trainer, get_trainer_capability",
                           "Trace the exact adapter and effective settings. Record device, first epoch and recovery evidence separately."),
    "monitoring-evidence": ("Evidence", "evidence", "validate_accuracy_evidence",
                            "Link the independent evaluator to the held-out split, checkpoint, settings and command. Report failures."),
    "capability-publication": ("Reviewer", "publication_state", "supported_handoffs, resolve_handoff",
                               "Reconcile source, test, native UI, runtime and independent evidence before any promotion."),
}
STUDIO = "src/modules/dataset_studio/"
PHOENIX = "src/modules/phoenix_trainer/"
SHARED = "src/shared/dataset_tools/"
REFERENCE = "tests/dataset/test_studio_workflow.py"
INVENTORY_TEST = "tests/coordinator/test_dataset_pipeline_packet.py"


def inventory():
    """Join only explicit picker edges. A trainer class alone cannot register an edge."""
    keys = [model["key"] for model in PIPELINES.values()]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate picker model key")
    registered = {(c.dataset_type, c.pipeline): c for c in supported_handoffs()}
    pairs = {}
    for dataset, info in DATASETS.items():
        for name in info["pipelines"]:
            if name not in PIPELINES:
                raise ValueError(f"Unknown picker model for {dataset}: {name}")
            model = PIPELINES[name]
            key = dataset, model["key"]
            if key in pairs:
                raise ValueError(f"Duplicate picker pair {key}")
            cap = registered.pop((dataset, name), None)
            if cap:
                config = dict(dataset_type=dataset, pipeline=name, model_key=cap.model_key,
                              model_architecture=model["model_architecture"])
                if resolve_handoff(config) != cap:
                    raise ValueError(f"Conflicting handoff for {key}")
                # RGB exports use the canonical Phoenix wire name.
                wire = "Dual-Contour U-Net" if cap.model_key == "dual_contour_unet" else name
                kind = resolve_trainer_kind(wire, config)
                if kind.value != cap.trainer or get_trainer_capability(kind).kind != kind.value:
                    raise ValueError(f"Trainer mismatch for {key}")
            pairs[key] = (name, cap)
    if set(keys) != {key for _, key in pairs}:
        raise ValueError("Catalog model has no selectable dataset")
    if registered:
        raise ValueError(f"Registered handoffs absent from picker: {list(registered)}")
    return pairs


def draft(dataset, key, name, cap):
    """Start from the existing project-brain template. Empty entries require review."""
    document = (ROOT / "project_brain/DATASET_PIPELINE_CONTRACT.md").read_text(encoding="utf-8")
    template = document.split("```yaml", 1)[1].split("```", 1)[0]
    template = re.sub(r"\[<[^>\n]+>\]", "[]", template)
    contract = yaml.safe_load(re.sub(r"<[^>\n]+>", "null", template))
    model = PIPELINES[name]
    contract.update(capability_id=f"{dataset}--{key}".replace("_", "-"),
                    dataset_type=dataset, pipeline=name, picker_key=key,
                    publication_state=None if cap else "planned")
    contract["owner_modules"]["authoring"] = STUDIO + "project_management/project_creation_dialog.py"
    contract["source_data"]["identity_and_split_rule"] = (
        "Fronts alone are valid. Group any additional views, repeats, crops and augmentations by physical card.")
    contract["source_data"]["forbidden_shortcuts"] = ["fabricated targets", "model or modality substitution"]
    contract["queue"]["approval_rule"] = "Persist exact settings. Block drafts, changed settings and unapproved dispatch."
    contract["export"]["split_rule"] = "Require disjoint physical-card IDs and record the split manifest."
    contract["trainer"]["registry_key"] = cap.trainer if cap else None
    contract["evidence"].update(source_tests=[], queue_gui="pending", native_training="pending",
                                evaluation="pending", limitations=["Draft only. Reconcile Beads and actual artifacts."])
    if cap:
        contract["annotation"].update(label_types=[cap.annotation_type], required_labels=list(cap.class_names))
        contract["owner_modules"].update(verification=STUDIO + "dataset_studio.py",
                                         queue=PHOENIX + "phoenix_training_queue_standalone.py")
        contract["queue"]["handoff_directory"] = "exports/training_queue/pending"
        contract["trainer"]["architecture"] = model["model_architecture"]
    if cap and cap.model_key == "dual_contour_unet":
        contract["owner_modules"].update(conversion=SHARED + "dual_quad_dataset.py",
                                         export=SHARED + "dual_contour_mask_export.py",
                                         trainer=PHOENIX + "trainers/dual_contour_unet_trainer.py")
        contract["source_data"]["image_modalities"] = ["RGB"]
        contract["conversion"].update(input_schema="dual_contour_proposal_v1",
                                      output_schema="dual_contour_v1 → two independent binary masks",
                                      rejection_rules=["wrong JPEG SHA-256", "ambiguous or incomplete contours"])
        contract["verification"]["rendered_overlay"] = "Outer and graphic contours and their individual masks"
        contract["export"]["format"] = "dual_contour_masks"
        contract["trainer"]["metrics"] = ["per-mask Dice and IoU", "separate boundary and 24-station error in pixels"]
    elif cap and cap.model_key == "yolo11s":
        contract["owner_modules"].update(conversion=STUDIO + "dataset_studio.py",
                                         export=SHARED + "phoenix_handoff.py",
                                         trainer=PHOENIX + "trainers/yolo11_detection_trainer.py")
        contract["conversion"].update(input_schema="YOLO TXT, normalized class cx cy w h",
                                      output_schema="COCO detection → Phoenix YOLO detection labels",
                                      mapping_rules=["0 outer_border → COCO 1", "1 graphic_border → COCO 2"],
                                      rejection_rules=["missing or duplicate class", "non-finite or out-of-bounds box"])
        contract["verification"]["rendered_overlay"] = "Two class-labelled boxes scaled to the source image"
        contract["export"]["format"] = "COCO detection"
        contract["trainer"]["metrics"] = ["per-class box AP and recall on unseen physical cards"]
        contract["evidence"]["limitations"].append(
            "For future multi-view data, check prepare_yolo_detection_data. Beads m2u is a synthetic example only.")
    if dataset == "corner_quality_classification" and key == "convnext_classification":
        # Export eligibility is INDEPENDENT of handoff: the corner pair's cap is
        # None, so the ``cap.model_key == ...`` branches above never fire. A
        # concrete, tested export adapter exists (export_capabilities), but the
        # pair is NOT in _CAPABILITIES until a tested trainer exists (9g2.4) and
        # publication is independently gated (9g2.1). Keep publication_state
        # "planned" and trainer.registry_key None -- do NOT register a trainer.
        from shared.dataset_tools import export_capabilities as ec
        cap_exp = ec.resolve_export({"dataset_type": dataset, "pipeline": name})
        contract["export"]["format"] = cap_exp.export_format
        contract["export"]["required_files"] = list(cap_exp.required_files)
        contract["export"]["metadata_fields"] = list(cap_exp.metadata_fields)
        contract["owner_modules"]["export"] = SHARED + "corner_export_adapter.py"
        # Annotation-contract + label-conversion (gates 2+3). The corner is NOT
        # handoff-registered (cap is None); this only declares the annotation
        # format and the conversion contract, consuming the read-only
        # annotation-studio sources (SCHEMA/TARGET_SCHEMA). Publication stays
        # the 4lq gate / 9g2.1 evidence.
        from modules.annotation_studio.corner_document import SCHEMA as corner_in_schema
        from modules.annotation_studio.corner_targets import TARGET_SCHEMA as corner_out_schema
        contract["owner_modules"]["conversion"] = STUDIO + "dataset_studio.py"
        contract["conversion"].update(
            input_schema=corner_in_schema,
            output_schema=corner_out_schema,
            mapping_rules=[
                "severity[i] = 0..5 per DEFECTS[i]; None (UNKNOWN=-1) when unreviewed",
                "presence[i] = 1 iff severity[i] > 0, else None",
                "dense_valid[i] = severity[i] == 0 or field in complete_regions",
                "tip_loss 0..7, wear 0..5; UNKNOWN(-1) -> null in target vectors",
                "crop normalized once to the 300px TL-canonical CCW frame",
            ],
            rejection_rules=[
                "not a single exported image filename",
                "pending write (.stem.pending)",
                "missing or mixed TL/TR/BL/BR corner files",
                "empty or unreadable scan",
                "legacy schema or crop size != 300",
                "dirty or not confirmed in Studio",
                "missing physical_card_id (virtual operator ID)",
                "physical_card_id conflicts with the paired scan name",
                "saved bytes no longer verify (wrong image hash)",
                "invented targets: incomplete cards are rejected, never filled",
            ],
        )
    return {
        "draft_only": True,
        "handoff": asdict(cap) if cap else None,
        "catalog_intent": {
            "dataset": DATASETS[dataset]["description"],
            "requirements": model["requirements"] if cap and "requirements" in model else DATASETS[dataset]["requirements"],
            "expected_output": model["output_type"],
        },
        "contract": contract,
    }


def packet(record, gate):
    """Provide a bounded discovery assignment. Only the coordinator grants write scope."""
    c = record["contract"]
    role, section, symbols, check = GATES[gate]
    index = list(GATES).index(gate)
    dependencies = list(GATES)[:index]
    trainer = c["trainer"]["registry_key"]
    tests = INVENTORY_TEST
    if trainer in ("dual_contour_unet", "yolo11s"):
        handoff = ("tests/phoenix/test_dual_contour_handoff.py" if trainer == "dual_contour_unet"
                   else "tests/phoenix/test_yolo11_dataset_handoff.py")
        tests = {
            "dataset-export": ("tests/annotation/test_dual_contour_mask_export.py" if trainer == "dual_contour_unet" else handoff),
            "queue-configuration": "tests/phoenix/test_queue_reconciliation.py",
            "training-execution": "tests/phoenix/test_trainer_registry.py tests/phoenix/test_training_configuration.py",
            "monitoring-evidence": "tests/phoenix/test_accuracy_evidence.py",
            "capability-publication": handoff,
        }.get(gate, REFERENCE)
    return {
        "Objective": f"{role} agent, inspect {gate} for this pair. Return the first gap and a focused proof.",
        "Why this gate matters": record["catalog_intent"]["expected_output"],
        "Capability pair": {k: c[k] for k in ("dataset_type", "picker_key", "pipeline")} | {"trainer": trainer},
        "Allowed files": "Read only. No edits until the coordinator assigns an explicit file list in Beads.",
        "Named symbols": symbols,
        "Relevant contract sections": {section: c[section], "catalog_intent": record["catalog_intent"],
                                       "limitations": c["evidence"]["limitations"]},
        "Existing reference implementation": REFERENCE + " (workflow only)",
        "Dependencies already complete": {"verified_here": [], "confirm_in_beads_before_advancing": dependencies},
        "Acceptance criteria": check if trainer else (
            "Gap analysis only. No registered handoff. Specify the missing inputs and a failing test for this criterion. " + check),
        "Exact verification command": f"QT_QPA_PLATFORM=offscreen ~/Vanguard/vanguard/bin/python -B -m pytest -q {tests}",
        "Prohibited actions": "No substitutions, promotion, approvals, training, operator data changes, installs, uploads or Git writes.",
        "Return format": ["Changed files", "Capability pair", "Gate", "Commands", "Actual result",
                          "Evidence recorded", "Limitations", "Next unblocked child or blocker"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true", help="List exact picker pairs and registered trainers as TSV")
    mode.add_argument("--pair", nargs=2, metavar=("DATASET_TYPE", "PICKER_KEY"))
    parser.add_argument("--gate", choices=GATES, help="Print one review packet instead of the contract")
    args = parser.parse_args()
    pairs = inventory()
    if args.list:
        if args.gate:
            parser.error("--gate requires --pair")
        print("dataset_type\tpicker_key\tpipeline\tregistered_trainer")
        for (dataset, key), (name, cap) in pairs.items():
            print(dataset, key, name, cap.trainer if cap else "unregistered", sep="\t")
        return
    pair = tuple(args.pair)
    if pair not in pairs:
        parser.error("No such picker pair. Choose an exact row from --list.")
    record = draft(*pair, *pairs[pair])
    print(yaml.safe_dump(packet(record, args.gate) if args.gate else record,
                         sort_keys=False, allow_unicode=True, width=100), end="")


if __name__ == "__main__":
    main()
