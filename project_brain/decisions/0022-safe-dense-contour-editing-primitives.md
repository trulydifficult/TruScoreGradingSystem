# ADR 0022 — Safe dense contour editing primitives

Date: 2026-12-10
Status: PURE GEOMETRY EDITOR PRIMITIVES IMPLEMENTED AND CI-PASSED; QT CANVAS INTEGRATION PENDING
Follows: ADR 0021
Traceability: BORDER-01, FACT-01

## Context

ADR 0021 established a model-independent dense contour source contract.
The active Annotation Studio still owns a four-vertex quad editor. Before
wiring mouse events and Qt controls, the path-editing operations need an
isolated, deterministic implementation that cannot corrupt semantic corner
or side-arc identity.

## Decision

Add `EditableContourPath` in
`src/shared/dataset_tools/dual_contour_editor.py`, independent of Qt and
model formats.

- Initialize a dense path from the existing four-corner quad without
  modifying the original `BorderAnnotation` or its YOLO export geometry.
- Insert an intermediate vertex on a selected contour segment, including
  the closing left-side segment.
- Move any existing vertex while rejecting invalid geometry atomically.
- Remove intermediate vertices only; semantic TL/TR/BR/BL corners are
  protected, and a path may never fall below four vertices.
- Recompute/retain semantic corner indices and the four side-arc ranges
  after insertions/removals.
- Reject out-of-bounds points, too-distant insertions, self-intersections,
  invalid winding and degenerate paths.
- Any successful edit clears the in-memory `human_reviewed` flag.
- Serialization produces a `dual_contour_v1` component record with
  `human_reviewed=false` unless a separate review process later approves it.

## Scope boundary

This is the pure geometry/model layer only. It does not yet add Qt buttons,
canvas mouse handling, dense overlay rendering, sidecar writing, review
receipt creation or Dataset Studio import. Existing quad editing, magnifier,
YOLO exports and proposal files remain unchanged.

## Verification

Deterministic tests cover initialization, insertion, movement, removal,
semantic corner protection, closing-segment selection, failed-edit rollback,
review invalidation and component serialization. Head `6e3d5192907a83ff93de79f8ea3dfa163b1be70f` passed Dataset Integrity run 48688655794 (78 tests) and
Project Memory Integrity run 48688655817. This is source/test evidence only.

## Next

Wire these operations into the existing Annotation Studio canvas with an
explicit dense-contour edit mode, preserving the proven quad editor and
magnifier. Then add immutable sidecar writing and extend the shared review
service to attest complete, current, source-hash-bound contours.


Latest branch head `e299ac589a82755cc78706965f1a0c11bc7ea0c8` also passed Dataset Integrity 48688776939
(78 tests) and Project Memory Integrity 48688776999.
