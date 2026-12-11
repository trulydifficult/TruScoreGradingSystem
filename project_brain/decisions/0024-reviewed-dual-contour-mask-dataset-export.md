# ADR 0024 — Reviewed dual-contour mask dataset export

Date: 2026-12-11
Status: EXPORTER SOURCE/CI VERIFIED; LABELS/VERIFICATION INTEGRATION CI VERIFIED IN ADR 0025; NATIVE ACCEPTANCE PENDING
Follows: ADR 0021, ADR 0022 and ADR 0023
Traceability: BORDER-01, FACT-01, FACT-02, DATASET-SEG-01

## Context

The canonical dual_contour_v1 source validator and immutable
annotation_review_v1 receipts now provide exact image/sidecar provenance.
Dataset Studio's existing conversion path still exports YOLO axis-aligned
boxes and must not be repurposed as a contour-to-mask conversion.

## Decision

Add a separate model-independent reviewed-contour exporter:

- Accept only dual_contour_v1 sidecars paired with a current valid
  annotation_review_v1 receipt.
- Require both outer_border and graphic_border to be complete, closed,
  structurally valid contours. Partial, unavailable, ambiguous, stale or
  unsupported source records fail closed.
- Bind every output instance to the sidecar, exported-image and review
  receipt digests.
- Rasterize each contour independently at the exported image's native
  width and height into an 8-bit binary PNG mask (0 background, 255
  foreground). Source vertices are rounded to integer pixel coordinates
  for Pillow polygon fill.
- Verify the rasterized graphic mask is contained by the physical-card
  mask; reject rather than clip or silently alter geometry.
- Emit two COCO instance annotations per image, with independent polygon
  segmentation, category IDs 1/2, raster-derived pixel area and bounding
  box, and review/provenance attributes.
- Batch publication copies source images byte-for-byte, writes masks under
  masks/outer_border and masks/graphic_border, and emits annotations.json
  plus mask_manifest.json.
- Preflight the entire input set, reject duplicate image basenames, stage
  output in a hidden sibling directory and publish by one directory rename.
  Existing destination datasets are never intentionally overwritten.
- Mark generated masks as segmentation_ground_truth=true, but keep
  training_ready=false until Dataset Studio validation, card-grouped
  splitting and the real trainer handoff are separately implemented.

## Boundaries and preservation

The adapter does not consume YOLO boxes, dual_contour_proposal_v1 records,
or quad proposals. It does not mutate source images, annotations, receipts,
or existing datasets. The exporter is not yet connected to Dataset Studio's
GUI, verification preview, project persistence or Phoenix Queue.

## Verification and limits

At PR #6 head 1afbac8378f47a7426bac3dbd1ea465c3abd1df6:
- Annotation Integrity passed: 162 tests (run 48720715659).
- Dataset Integrity passed (run 48720715692).
- Phoenix Dataset Handoff passed (run 48720715590).
- Project Memory Integrity passed (run 48720715715).

Synthetic fixtures verify two full-resolution masks, independent COCO
polygons, provenance, image copying, manifest paths, duplicate-name
rejection and no-overwrite behavior. The Dataset Studio export action and
background worker are source-wired; native Qt acceptance and real
operator-reviewed corpus export remain pending.

A newly confirmed requirement for safe splitting: derive identity only from
the operator-confirmed exact six-digit `_a`/`_b` filename convention. The
strict parser and sidecar/export checks are implemented. A deterministic
physical-card split utility assigns whole six-digit card groups to
train/validation/test, permits front-only cards, rejects missing/conflicting
identity, duplicate sides and fewer than three distinct cards, and is
independent of input row order. The reviewed-mask exporter now invokes it and
persists split_manifest.json when its preconditions are met. It also writes
dataset_contract.json declaring native-resolution RGB input, two independent
binary mask targets, physical-card grouping, split readiness and the current
training-readiness blocker. If split preconditions fail, the export remains
available as ground truth but records the blocker and does not invent a split.
The contract deliberately remains training_ready=false until a compatible
Phoenix trainer and queue handoff are implemented. Verification-tab mask
display, the dedicated RGB two-output trainer, queue execution and held-out
boundary metrics remain pending.

## Physical-card identity follow-up

The operator confirmed filenames of exactly six digits plus `_a` (front) or
`_b` (back). PR #6 adds strict parsing and sidecar/export identity checks.
A front-only physical card is a valid dataset member; the presence of a back
is not required. Nonconforming legacy filenames remain supported for
annotation and export but have no derived identity, and therefore cannot be
included in a future leakage-safe split until identity is supplied. The
splitter must group by the six-digit physical-card ID, keep any available
front/back pair together, and reject unknown IDs rather than splitting by
image. Existing scans are not renamed or modified.


## 2026-12-11 — RGB dual-contour Phoenix trainer and queue handoff

PR #6 now has a dedicated `DualContourUNetTrainer`, registered only for the
exact `dual_contour_segmentation` dataset type plus model key
`dual_contour_unet`. It does not route through the existing photometric
surface-defect U-Net. The new adapter consumes three-channel RGB and two
independent binary masks with BCE-with-logits loss. It requires the persisted
`truscore_physical_card_split_v1` manifest and does not generate a random
image split. Source images and masks remain native resolution; the initial
training sampler uses 512x512 patches and masks padded edge pixels out of
loss/metrics. Validation reports separate outer and
graphic Dice/IoU plus their means. The trainer verifies source-image SHA-256
and rejects physical-card groups crossing split boundaries. After model
selection it restores the best validation checkpoint, evaluates the
untouched test split once, and writes test_metrics.json tied to that checkpoint.
Checkpoints are written atomically and contain the shared
resumable trainer state.

Dataset Studio exposes an explicit queue action after a split-ready export.
It copies the complete export into a staging directory under Phoenix
`pending/`, writes `dataset_config.json` with the exact model key and
conservative training defaults, then atomically renames the directory into
pending. The original export is not moved or modified. Phoenix now forwards
the queue model key and saved training defaults to the trainer factory.
Queue preflight also checks the exact model key, dataset contract, grouped
split schema and nonempty train/validation/test partitions.
The dataset contract marks a split-ready dataset training-ready because the
matching trainer is now registered; queue publication still requires the
operator's explicit action.

A disposable end-to-end one-epoch smoke script is available at
`scripts/verify_dual_contour_trainer.py`; it writes diagnostics to
`src/Logs/dual_contour_trainer_smoke.log` and checks best/final checkpoints
plus held-out metrics without touching project data.

This is implementation evidence, not a completed training result. Remaining
acceptance includes running the smoke script and queue on the operator's Arch/ROCm machine,
training on reviewed real cards and verifying exported masks visually in
Dataset Studio. The code now reports held-out test metrics after training; a
real-corpus result has not yet been produced. Photometric stereo
remains a distinct future multimodal task and is not silently mixed into this
RGB-only model.

## Superseding Dataset Studio integration note — 2026-12-11

The earlier boundary statement above records the state at the time this ADR
was first written. PR #6 now adds the Labels-tab quad-to-`dual_contour_v1`
preparation worker and Verification-tab dense-sidecar preview plus explicit
SHA-bound review receipt action. The conversion preserves the exact four
source vertices and never auto-approves them. See ADR 0025 for the workflow,
geometry limitations, tests and remaining acceptance. The Export/Analysis
worker documented here remains the mask-export implementation; it still
requires a current review receipt. Latest CI and native Qt acceptance must be
checked independently, and real-corpus conversion/export remains pending.


The Labels/Verification integration described in ADR 0025 passed all five CI
workflows at PR #6 head `2f0795b1e868232c3999680b7d4cfa553acb4841`, including
83 Dataset Integrity tests. This does not replace native Qt or real-corpus
acceptance of the exporter workflow.
