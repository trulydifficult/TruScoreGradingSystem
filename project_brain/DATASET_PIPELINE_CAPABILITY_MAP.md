# TruScore Dataset-to-Training Capability Map

Status: Proposed operational specification  
Reference workflow: 524-card dual-contour border path  
Authority: ADR 0011, ADR 0026, ADR 0027, and verified current source

## Purpose

This map defines the stable capability boundaries for making every advertised
Dataset Studio option earn a truthful, repeatable path to Phoenix training.
The dual-contour workflow is the reference specimen for completeness. It is
not a code template to copy and it does not make other dataset/model pairs
supported by association.

## Stable capabilities and dependency order

| ID | Responsibility | Depends on | Completion evidence |
|---|---|---|---|
| `dataset-authoring` | Create a project, select an exact dataset/pipeline pair, add images and provenance | — | Project persists an explicit pair and source manifest |
| `annotation-schema` | Define the labels/targets required by the selected model | `dataset-authoring` | Schema is versioned and rejects incomplete labels |
| `label-conversion` | Convert reviewed annotations into the exact trainer representation | `annotation-schema` | Deterministic conversion tests and provenance |
| `visual-verification` | Render converted labels and block unreviewed export | `label-conversion` | Human-review state and visible overlays are persisted |
| `dataset-export` | Validate, split, and atomically publish images, labels, and metadata | `visual-verification` | Complete export contract and failure tests |
| `queue-configuration` | Discover the export, validate advanced settings, and persist approval | `dataset-export` | Save/reopen/dispatch tests with exact settings |
| `training-execution` | Construct and run the selected trainer without substitution | `queue-configuration` | Trainer-specific tests and real runtime evidence |
| `monitoring-evidence` | Track progress, checkpoints, metrics, logs, and recovery state | `training-execution` | Artifact inventory and monitoring/recovery evidence |
| `capability-publication` | Expose only combinations that pass the required gates | `monitoring-evidence` | Registry/UI status matches evidence |

Build order is the table order. Independent annotation plugins may be worked
on in parallel only after their shared schema and export contracts are fixed.
Queue and trainer work remain sequential for a given capability.

## Capability status rules

Use the existing `project_brain/MODEL_CAPABILITY_MATRIX.md` for the current
catalog and source links. Every pair has exactly one publication state:

- `verified`: source, automated tests, native GUI/queue behavior, and required
  training evidence all pass;
- `source-verified`: source and focused automated tests pass, but native or
  hardware evidence remains open;
- `planned`: the option is visible as a product intent but has no complete
  contract;
- `unsupported`: the combination is intentionally rejected with an actionable
  explanation;
- `historical`: useful archaeology only; never selectable as current support.

Menu presence, a trainer class, or a historical document never upgrades a
combination's state.

## Current reference and first expansion

The 524-card dual-contour path supplies the reference checklist:

`create -> annotate -> convert -> visually verify -> export -> queue -> approve -> train -> monitor -> record evidence`

The first expansion should be selected from the existing capability matrix,
not invented by the coordinator. It must produce a complete contract and pass
the same gates before the next pair begins.

## Non-negotiable boundaries

- A dataset type and pipeline are an exact pair; no family substitution.
- Labels are never silently fabricated, remapped, or downgraded.
- Unsupported settings fail before publication or launch.
- Source projects, datasets, scans, checkpoints, and run evidence are never
  modified by an agent unless the task explicitly authorizes a new export.
- CI, source inspection, GUI acceptance, GPU training, and accuracy evaluation
  are separate evidence classes.
