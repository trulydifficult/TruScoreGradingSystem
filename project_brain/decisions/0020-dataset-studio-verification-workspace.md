# ADR 0020 — Dataset Studio verification workspace views

Date: 2026-12-10
Status: ITERATIVE OPERATOR VISUAL TUNING — LATEST GRID/SPACING/STROKE PATCH CI PENDING
Traceability: ADR 0012, ADR 0013, ADR 0018, ADR 0019

## Context

Dataset Studio already imports and validates saved `dual_contour_proposal_v1`
records against the exact exported JPEG hash, dimensions and native pixel
coordinates. Verification previously showed a single annotated preview and
a thumbnail grid with only a label-presence checkmark. The operator requested
one global thumbnail selector and a detailed side-by-side comparison area.

The proposal schema is not segmentation ground truth. There is no production
dense-contour approval contract or model-specific mask converter yet.

## Decision

Extend the existing Verification tab; do not replace Dataset Studio or alter
its import, project, pipeline, export or Phoenix architecture.

- Add one global grid selector with Original Annotations, Mask 1 — Physical
  Card Edge, and Mask 2 — Printed Graphic Border. One selection is shared by
  every thumbnail.
- Original Annotations renders the two independently saved source quads on
  the exact hash-matched exported JPEG for contour pipelines.
- The two grid mask choices remain disabled until real approved labels and a
  model-specific converter exist. They must not be filled with box-derived or
  synthetic geometry.
- Widen the detail panel and show Original Annotations beside Generated
  Segmentation Mask, preserving source aspect ratio.
- The detail preview has its own Mask 1 / Mask 2 selector, independent of the
  global grid selector. Until generated targets exist, it displays an explicit
  NOT GENERATED explanation rather than a fabricated mask.
- Existing non-contour COCO/YOLO preview paths remain in place.
- Use electric-cyan outer and vivid-magenta graphic strokes with a dark under-stroke. Compute native stroke width from final display scale so the visible line width is consistent in grid and detail preview.
- Verification thumbnail image area must fit within the true inner card width after frame borders and layout margins; render to QLabel.contentsRect().
- Verification FlowLayout spacing is zero: adjacent cells may touch as requested. Thumbnail image width fills the 57px usable interior of a 65px cell (65 minus 4px frame and 4px layout margins); image height is 81px.
- Keep cyan/magenta, but reduce visible contour widths to 1.0px in the grid and 1.25px in detail preview. Reduce the dark under-stroke to a subtle 0.35px display-equivalent addition.

## Scope and evidence

Implemented on `feature/dataset-studio-verification-views`, based on
`af9c3e2ea4694e3dbf3c64d74271cf2264b6803d`. Source changes are in
`src/modules/dataset_studio/dataset_studio.py`; source-contract regression
coverage is added to `tests/dataset/test_dual_quad_dataset_studio.py`.

Dataset Integrity run 48678002366, Phoenix Dataset Handoff run 48678002370,
and Project Memory Integrity run 48678002388 all PASSED on head
2fdfecde2ffce268c9e7899e383a477a54c4bd62. Native Qt workstation acceptance
has not been performed. This ADR records a source/UI implementation, not
approval of masks, training readiness, or pixel-level annotation accuracy.

No source images, labels, proposals, review receipts, checkpoints or local
files were modified or migrated. No conversion, model, trainer or Phoenix
handoff behavior was changed.


## Native workstation acceptance — 2026-12-10

Operator supplied a final screenshot and explicitly accepted the current
Verification appearance and behavior: compact adjacent grid cells, fitted
thumbnails, visible but restrained cyan/magenta source contours, working
side-by-side preview and correct original annotations. The operator had
previously confirmed 25/25 matching labels after restoring original image
basenames. This is native GUI visual acceptance of the Verification
workspace; it is not mask, segmentation-ground-truth, training or model
acceptance.

The follow-up visual source head
`0ef6f9860e7401ad2f28a40250f907aa75c6679a` passed Dataset Integrity
48686525879, Phoenix Dataset Handoff 48686525888 and Project Memory
Integrity 48686525870. See ADR 0021 for the next engineering gate.
