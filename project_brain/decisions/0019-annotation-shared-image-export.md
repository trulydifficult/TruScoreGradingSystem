# ADR 0019 — One shared Annotation Studio image export

Date: 2026-12-10
Status: IMPLEMENTED ON FEATURE BRANCH — CI PENDING
Traceability: FACT-01, FACT-02, ADR 0007, ADR 0014, ADR 0018

## Context

The border plugin's confirmed Space save wrote the same rotated JPEG into
three YOLO model folders: `outer_border_model/images`,
`graphic_border_model/images`, and `combined_dual_class/images`.
The three image copies are byte-identical by design; each model needs a
different label file, not a separate image copy. Quad proposal JSON also
binds its SHA-256 to the combined-target JPEG. Completed-card restore,
review candidate lookup, and the read-only audit depended on that old path.

## Decision

New Annotation Studio border exports use one shared image folder and four
annotation outputs:

```text
src/shared/annotations/
├── images/                         # one rotated JPEG per saved card
├── outer_border_model/labels/      # YOLO single-class (class 0)
├── graphic_border_model/labels/   # YOLO single-class (class 0)
├── combined_dual_class/labels/     # YOLO two-class (0 outer, 1 graphic)
└── dual_contour_proposals/         # dual_contour_proposal_v1 JSON
```

The shared JPEG is written once per Space save. The three YOLO label
semantics remain unchanged. The JSON's `image_file`, dimensions, exported
image SHA-256, source-image SHA-256, rotation, pixel coordinate frame and
negative segmentation-ground-truth status remain unchanged; its image digest
is now calculated from `images/<filename>`.

A shared path resolver prefers the canonical `images/` location. If no
canonical image exists, it accepts the legacy combined/outer/graphic image
paths only when all existing copies are byte-identical. Conflicting legacy
copies fail explicitly. If a canonical image exists, it is authoritative;
legacy copies are left untouched and are not silently rewritten or deleted.

Completed-card resume, Studio review candidate lookup and the read-only
quad export auditor use the resolver. Existing old datasets and committed
regression fixtures remain readable. Dataset Studio can import the shared
image folder with the corresponding label folder selected separately; its
quad JSON pairing continues to use image stems and exact image SHA.

## Compatibility and preservation

- No existing images, labels, proposals, review receipts, fixtures, or
  operator checkpoints are moved, renamed, overwritten or deleted by this
  change.
- Old three-copy exports remain supported.
- The audit still checks image SHA, dimensions, quad geometry and all three
  label variants; it no longer requires three physical JPEG copies.
- This change does not approve proposal_v1 as segmentation ground truth,
  create masks, implement a trainer, or claim workstation GUI acceptance.
- The old legacy `_export_yolo_format` helper remains untouched; the
  active Space-bar exporter is `BorderDetectionSettingsWidget.
  auto_create_training_labels`.

## Verification plan

- Focused source tests: one JPEG write, three unchanged YOLO label variants,
  canonical resume, canonical review candidate and shared-image inventory.
- Legacy tests: old three-copy fixture resume/audit still succeeds.
- GitHub CI must run on this branch; record actual workflow statuses.
- Workstation acceptance remains required: save one disposable card with
  nonzero rotation, confirm one JPEG plus three label files and one JSON,
  then use Back/Resume and Review Saved Annotation.
