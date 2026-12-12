# ADR 0026 — Explicit Labels conversion and pre-review mask previews

Date: 2026-12-11
Status: IMPLEMENTED IN PR #6; ALL FIVE CI WORKFLOWS PASSED AT CODE HEAD 9c48f3b; NATIVE OPERATOR ACCEPTANCE PENDING
Supersedes: The automatic-preparation and export-only-mask workflow in ADR 0025
Follows: ADR 0020, ADR 0021, ADR 0023, ADR 0024 and ADR 0025
Traceability: BORDER-01, DATASET-SEG-01, FACT-01, FACT-02

## Context

The operator clarified that Labels and Verification have distinct, ordered
responsibilities. Conversion or mask generation must never happen silently
during import, project selection, pipeline selection, or background refresh.
Verification must compare the original borders against two already-generated
masks; it must not be the first place masks are created. The old export-only
mask path was too late because it required review receipts before producing
any mask preview.

## Decision

### Labels — action 1: convert labels to dual contours

- The Labels tab presents an explicit **CONVERT LABELS → DUAL CONTOURS**
  action. Clicking it presents a confirmation prompt before work begins.
- The operation converts matching imported quad proposal labels into
  dual_contour_v1 sidecars, preserving the source quad vertices exactly.
- Importing images, importing labels, changing project configuration, or
  selecting a pipeline never starts conversion. There is no queued
  background follow-up pass.
- Existing valid sidecars and all source images/labels are preserved.
- The operation reports generated, existing, skipped and invalid counts.
  Diagnostics go to dataset_studio.log, not the application CLI.

### Labels — action 2: generate outer and graphic masks

- The mask action starts disabled. It becomes available only after the
  conversion operation reports at least one generated or already-existing
  valid sidecar. The operator then explicitly clicks **GENERATE OUTER &
  GRAPHIC MASKS** and confirms a second prompt.
- The operation validates the exact image/sidecar pair, requires both
  contours to be complete, and rasterizes each contour independently into
  a native-resolution 8-bit grayscale PNG.
- Preview files live under
  src/shared/annotations/dual_contour_mask_previews/, separated by
  outer_border and graphic_border.
- Preview generation does not require a review receipt. It does not create
  receipts, mutate sidecars, set segmentation_ground_truth, set
  training_ready, or publish a dataset.
- Existing preview files are never overwritten. Invalid existing previews
  are reported and preserved for operator resolution. Writes use
  create-if-absent publication.
- The completion report distinguishes generated and existing masks from
  skipped images and failures. Details are logged to dataset_studio.log.

### Verification

- The global grid selector can show original annotations, the physical-card
  mask, or the printed-graphic mask. The selected mask is rendered from its
  saved preview file rather than inferred on demand from a YOLO box.
- The detail preview's independent mask selector loads the corresponding
  saved native-resolution preview mask next to the original source image.
- Missing previews are reported as **NOT GENERATED** with directions to
  the explicit Labels action.
- Visual mask previews are inspection artifacts only. The existing explicit
  Verification review action remains separate and still creates the
  SHA-bound annotation_review_v1 receipt only after human inspection.
- Final Export/Analysis continues to require current review receipts and
  produces the immutable training dataset defined by ADR 0024. Preview
  masks are not substituted for reviewed export output.

## Preservation and safety boundaries

No import, pipeline selection, or project selection performs conversion or
mask generation. Neither action runs without a direct operator click and
confirmation. No source annotation, image, valid sidecar, valid preview,
review receipt or prior dataset is overwritten. A four-point source quad
remains four points; conversion is not geometric refinement. A preview is
not approval and does not make a dataset training-ready.

## Verification and acceptance

Implementation is present on PR #6 branch. Automated tests cover native
resolution, binary masks, no review-receipt creation, idempotence and
preservation of existing masks. Dataset Studio source-contract tests cover
manual confirmation and the Verification mask-preview wiring. The Dataset
Integrity, Annotation Integrity, Phoenix Foundation, Phoenix Dataset Handoff
and Project Memory Integrity workflows all passed at code head
9c48f3ba817331a1e49daa00078e3fe50889f4ac.

Native Qt acceptance must still confirm both prompts, their cancel paths,
the two distinct operations, the two grid mask modes, the independent detail
selector, and dedicated log output. Real-corpus conversion and mask
generation remain operator-run actions; no claim is made that the user's
corpus has been processed.
