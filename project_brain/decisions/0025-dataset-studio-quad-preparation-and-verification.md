# ADR 0025 — Dataset Studio quad preparation and verification review

Date: 2026-12-11
Status: SUPERSEDED BY ADR 0026 (2026-12-11); retained as historical record of the initial automatic-preparation design
Follows: ADR 0020, ADR 0021, ADR 0023 and ADR 0024
Traceability: BORDER-01, DATASET-SEG-01, FACT-01, FACT-02

## Context

The operator's existing corpus contains reviewed/edited four-vertex dual-quad
proposals but no corresponding dense `dual_contour_v1` sidecars. Requiring
the operator to reopen and reprocess all existing cards in Annotation Studio
would duplicate work. Dataset Studio's Labels tab is the correct preparation
stage; Verification must inspect the prepared records and obtain explicit
human review before mask export.

## Decision

### Labels tab preparation

- Importing matching `dual_contour_proposal_v1` JSON labels triggers a
  background Dataset Studio worker for the currently loaded images. Importing
  images after labels, or selecting the contour pipeline after both data sets
  are loaded, also starts preparation. A new import during an active worker
  schedules a follow-up pass using the latest image/label set.
- The worker indexes imported proposal JSON once by case-folded image stem,
  rejects duplicate/ambiguous matches, and validates the exact exported image
  filename, dimensions, SHA-256 and both source quads before conversion.
- Conversion creates a `dual_contour_v1` sidecar under
  `src/shared/annotations/dual_contour_ground_truth/`.
- Both contours retain the original four vertices in native exported-image
  pixel coordinates. Semantic corners and side-arc ranges are populated
  consistently with the validated TL/TR/BR/BL quad order.
- The source annotation hash is retained as provenance. Physical-card ID and
  face are derived only from the strict six-digit `_a` / `_b` convention;
  other names remain unknown rather than guessed.
- Source files are never changed. Dense sidecars are written with an
  atomic create-if-absent operation. A valid existing dense sidecar is
  preserved and reused; multiple valid revisions are flagged for operator
  resolution. Re-import is idempotent.
- Preparation preserves source human-review flags but never creates a review
  receipt and never sets `segmentation_ground_truth` or `training_ready`
  true. Conversion diagnostics are written only to `dataset_studio.log`.

### Geometry limitation

This conversion is a format migration, not geometric refinement. A source
quad becomes a closed four-vertex contour with exactly the same coordinates.
It does not infer curved edges, intermediate points, corner rounding or
pixel-level boundary detail that was not present in the source. Cards with
unusual/irregular edges must be refined in Annotation Studio before approval.
Verification must make the four-vertex geometry visible so the operator can
reject or refine an inadequate approximation.

### Verification tab review

- Verification counts an image as prepared only when one valid
  `dual_contour_v1` sidecar matches its exact image bytes and dimensions.
- Grid thumbnails and the detail preview draw the canonical dense sidecar,
  not a YOLO box or a substitute annotation.
- The detail preview reports contour vertex counts and whether a current
  SHA-bound review receipt exists. Prepared and human-reviewed are distinct
  states.
- An explicit action asks the operator to confirm visual inspection of both
  outer and graphic contours and records reviewer identity.
- The action calls the shared `annotation_review_v1` service. The immutable
  receipt binds the exact sidecar bytes and image bytes. It does not mutate
  the sidecar or self-certify segmentation ground truth.
- The existing Export/Analysis action remains the only mask-export path.
  It consumes reviewed dense sidecars and current receipts, then produces
  native-resolution masks and COCO instances as defined by ADR 0024.

## Preservation and boundaries

No source quad, YOLO label, exported image, prior dense sidecar, review
receipt, checkpoint or user corpus file is modified or deleted. No
bbox-to-mask conversion is introduced. No annotation is automatically
approved by importing or converting it. The conversion does not improve
geometry beyond the four source vertices.

## Verification and acceptance still required

Added deterministic tests cover native-image pairing, exact vertex
preservation, unreviewed/non-training-ready state, source immutability,
idempotence, existing-sidecar preservation and the Labels/Verification
wiring. Dataset Integrity also needs the shared physical-card identity and
annotation-review modules in its sparse checkout.

At PR #6 head `2f0795b1e868232c3999680b7d4cfa553acb4841`, all five
required GitHub Actions workflows passed:

- Dataset Integrity — **83 passed** (run 48739909837).
- Annotation Integrity — passed (run 48739909720).
- Phoenix Foundation — passed (run 48739909553).
- Phoenix Dataset Handoff — passed (run 48739909699).
- Project Memory Integrity — passed (run 48739909620).

The suite includes source/image pairing, exact four-vertex preservation,
idempotence, source immutability, existing-sidecar preservation, physical-card
identity rejection, Labels worker wiring and explicit Verification review
receipt wiring. These are CI/source-contract results, not native Qt acceptance.

Native Qt acceptance and a real-corpus batch conversion of the operator's
existing annotations remain pending. No claim is made that the full corpus
has already been converted, visually reviewed or exported.
