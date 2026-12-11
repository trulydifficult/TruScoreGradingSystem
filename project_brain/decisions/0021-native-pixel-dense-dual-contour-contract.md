# ADR 0021 — Native-pixel dense dual-contour source contract

Date: 2026-12-10
Status: GATE 1 SOURCE VALIDATOR IMPLEMENTED AND CI-PASSED; UI EDITOR AND REVIEW INTEGRATION PENDING
Follows: ADR 0012 and ADR 0013
Traceability: BORDER-01, BORDER-04, FACT-01, FACT-02

## Context

The operator has accepted the Dataset Studio Verification workspace in the
native Qt application: 25/25 source image/label pairs were recognized, both
saved contours appeared in the grid and detail preview, the card thumbnails
fit their cells, and the cyan/magenta overlays were visually accepted.

The current Annotation Studio `BorderAnnotation` remains a four-vertex
`quad_v1` object. It supports corner/side dragging and whole-quad movement,
but it has no intermediate-point insertion/removal or freehand edge tracing.
Its legacy `revolutionary_border_calibration.py` counterpart stores only
axis-aligned rectangle coordinates. The archived border-detection modules
are bbox-oriented; no reusable dense contour editor was found in the
relevant Checkplz/archive paths inspected for this slice.

The existing `dual_contour_proposal_v1` remains immutable proposal data.
It must not be reinterpreted or migrated automatically.

## Decision

Introduce a separate model-independent `dual_contour_v1` source record and
validator at `src/shared/dataset_tools/dual_contour_ground_truth.py`.
This is a new source format, not a change to YOLO labels or quad proposals.

### Geometry contract

- Exactly two independently identified components, ordered outer class 0
  (`outer_border`) then graphic class 1 (`graphic_border`).
- Ordered floating-point vertices in
  `exported_rotated_image_pixels`; coordinates are native pixels, not
  normalized or derived from bounding boxes.
- A complete contour is a closed, simple, nonzero-area path following
  clockwise image-coordinate order. It begins at semantic TL and continues
  TL → TR → BR → BL.
- `corners` maps those four semantic landmarks to vertex indices.
  `side_arcs` records the inclusive start/end vertex indices for top,
  right, bottom and left, joined in perimeter order. Intermediate vertices
  are retained; they are not collapsed to a quad.
- `partial` paths are open and preserve their observed points without
  invented closure. `unavailable` carries no geometry. `ambiguous`
  preserves a candidate path but is not complete.
- Complete graphic geometry must remain strictly inside the physical-card
  contour, including no boundary crossings.
- Validate finite in-bounds points, nonzero segments, winding, self
  intersections, corner/side-arc topology and nested component geometry.

### Provenance and approval

- Bind each record to exact exported image filename, SHA-256, dimensions,
  coordinate frame, rotation, face (front/back/unknown), optional original
  image SHA and optional physical-card identity.
- Record the initialization source (quad refinement, manual trace,
  assisted proposal or imported contour) and explicit per-component
  `human_reviewed` boolean.
- The source record must keep `segmentation_ground_truth=false` and
  `training_ready=false`. A source file cannot self-certify its approval.
  Future Dataset Studio adapters must also validate a current immutable,
  SHA-bound human review receipt before training conversion.
- Structural geometry completeness is not proof of visual edge fidelity.
  Human review, held-out accuracy and model acceptance remain separate gates.

## Implemented in Gate 1

- Added strict read-only validation and JSON loading for `dual_contour_v1`.
- Added deterministic synthetic tests for dense paths, partial/unavailable
  states, class/order semantics, native-image provenance, geometry validity,
  concave nesting, and rejection of self-certified training/masks.
- No Annotation Studio UI/editor, writer, receipt integration, mask
  conversion, Dataset Studio training adapter or Phoenix route is added yet.

## Compatibility and preservation

- Existing quad proposals, YOLO detection labels, review receipts, images
  and checkpoints are not rewritten, renamed, migrated or deleted.
- Existing quad imports and current Dataset Studio verification remain
  unchanged.
- This contract is not a bbox-to-mask converter. No mask is generated.

## Next gates

1. Gate 2: add intermediate vertex insertion/removal/movement and trace
   support to the existing Annotation Studio plugin without replacing its
   accepted quad/magnifier/drag workflow; save new `dual_contour_v1`
   records separately and preserve the old proposal/export path.
2. Extend the shared review service to attest the new schema, including
   complete component review and source/image hash freshness.
3. Gate 3: Dataset Studio imports, verifies and converts only reviewed
   complete contours into two true independent masks/COCO instances.
4. Gate 4: validated Phoenix model-specific training contracts and real
   workstation acceptance.

No segmentation mask, training-ready dataset or model accuracy is claimed
by this ADR.


## Gate 1 CI evidence

Head `391c0dad3a3eda51f7c5e1deabd7f93cdf896f97` passed Dataset Integrity run 48688001419
(70 tests passed) and Project Memory Integrity run 48688001625.
The initial CI attempts exposed a sparse-checkout omission and one
case-sensitive test assertion; both were corrected before the passing head.
No native GUI or segmentation/training acceptance is implied.
