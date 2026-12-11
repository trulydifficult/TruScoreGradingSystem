# ADR 0023 — Dense contour canvas editing and immutable sidecars

Date: 2026-12-10
Status: DENSE REVIEW PREFLIGHT IMPLEMENTED; CI AND NATIVE QT RETEST PENDING
Follows: ADR 0021 and ADR 0022
Traceability: BORDER-01, BORDER-04, FACT-01, FACT-02

## Context

The dense source contract (ADR 0021) and Qt-independent edit operations
(ADR 0022) exist. The active Annotation Studio must expose those operations
without replacing the accepted quad editor, magnifier, Space-bar export or
current review behavior.

## Decision

Add an explicit Dense Contour Editing section to the existing
BorderDetectionSettingsWidget:

- Default mode is Off — Original Quad. Existing quad controls remain the
  default and their source geometry/YOLO output is not mutated.
- Opt-in modes: Insert Vertex, Move Vertex, Remove Vertex.
- Dense paths initialize as separate EditableContourPath instances from
  the currently loaded outer/graphic quads.
- In dense mode, canvas and magnifier render the dense paths and editable
  vertex handles. Semantic corners are protected from removal.
- Front/Back/Unknown is explicit metadata; default is Front for the
  current front-side annotation workflow, but the operator can choose.
- Save Dense Contours is a separate explicit action. It requires a current
  saved Space-bar image/proposal pair and the existing exact-source check.
- It writes a new content-hash-versioned `dual_contour_v1` JSON sidecar
  under `src/shared/annotations/dual_contour_ground_truth/`.
- Publication uses a temporary file and atomic create-if-absent hard link.
  Existing revisions are never overwritten.
- Source and component records remain `human_reviewed=false`,
  `segmentation_ground_truth=false`, `training_ready=false`.

## Compatibility and preservation

- Dense mode is opt-in; default quad editing and magnifier rendering are
  unchanged.
- Space-bar three-target YOLO/proposal export remains unchanged.
- Existing quad proposal JSON, YOLO labels, images, review receipts and
  checkpoints are not modified.
- The sidecar is a separate source record, not a replacement or migration.

## Verification and limits

Annotation Integrity CI passed on head
`b904aec01d83a09c8acc130ea841852f329d8fc9`: 129 tests passed.
Source-level tests cover control modes, canvas operations, magnifier routing,
and atomic sidecar publication. Native Qt interaction and a real sidecar
save still require operator workstation acceptance.

No dense review receipt, Dataset Studio import/verification adapter, mask
generation, bbox-to-mask conversion, Phoenix training or 24-station changes
are included.



## 2026-12-11 — Dense mode redraw-cache defect and insertion refinement

Operator testing found that switching to Insert Vertex did not visibly
show dense handles. The generic Studio's quick-redraw cache compares image
rotation, selected annotation and annotation geometry version. It does not
know about the border plugin's `dense_edit_mode`, by design. The plugin's
mode change called the ordinary cached redraw, which could therefore reuse
the old quad-only overlay.

The correction belongs to the border plugin, not the generic Studio:
`update_visualization(force_redraw=False)` forwards the optional flag to
the Studio's existing `quick_redraw_with_rotation` method, and
`set_dense_edit_mode` requests `force_redraw=True`. This keeps all
border-specific state and rendering inside the Border Detection plugin.

Insertion is also made geometrically precise: the handler obtains the
nearest segment projection, rejects clicks more than 18 source-image
pixels from the selected contour, and inserts the projected point rather
than the raw mouse coordinate. Selected dense-path vertex handles are
enlarged and outlined with a dark halo for contrast.

Regression tests cover forced redraw on mode changes, the projected
insertion/hit-tolerance contract and selected-path handle rendering.
The prior 129-test CI run predates this correction. Updated CI and native
Qt end-to-end acceptance remain pending. The original quad editor, YOLO
labels, Space-bar proposal export and immutable unreviewed sidecar
semantics are unchanged.


## 2026-12-11 — Dedicated Border Detection interaction diagnostics

A dedicated file-only logger writes to
`src/Logs/border_detection_debug.log`. It disables propagation and uses
a `FileHandler`, with no console/stream handler. Studio mouse dispatch and
forced-redraw decisions, plus plugin mode changes, dense-path initialization,
overlay state and insertion decisions, are recorded in the same file. This is
diagnostic instrumentation only: the precision magnifier viewport, crop,
crosshair and live target behavior are not changed. The next native Qt run
should capture one mode switch and one attempted insertion before any further
behavioral correction is selected.


## 2026-12-11 — Completed-batch review and operator workflow constraint

The annotation completion handler now keeps the final card, plugin geometry
and magnifier active. The completion flag prevents a second Space-bar export
but no longer disables Previous. Completion is cleared only after a previous
card loads successfully. Three regression tests cover these paths; the
operator's focused local suite passed 34 tests (not CI). Native Qt acceptance
remains pending.

The normal operator workflow remains Original Quad: inspect the two detected
borders, adjust the four corner points of either border only when necessary,
then press Space to save/export and advance. Dense contours remain available
as an opt-in exception path for genuinely irregular boundaries. Do not add
mandatory keyboard modes, extra toolbar steps or a second save workflow.

## 2026-12-11 — SHA-bound dense contour review preflight

The shared `annotation_review_v1` registry now accepts `dual_contour_v1` as
well as the existing quad proposal format. Dense review preflight loads the
sidecar through the canonical validator and permits review only when both
`outer_border` and `graphic_border` are complete, closed and topologically
valid. The receipt stores the exact sidecar and exported-image SHA-256
values, requires explicit confirmation of both components, and remains
`segmentation_ground_truth=false` / `training_ready=false`. A geometry or
image byte change makes the receipt stale; same-content receipts remain
immutable. Focused tests cover receipt validation, partial-path rejection,
changed sidecar/image rejection and incomplete confirmation.

The Annotation Integrity workflow now includes these tests. CI has not yet
verified this update. This is shared review preflight only: no operator-facing
review dialog, Dataset Studio import adapter, mask conversion, bbox-to-mask
approximation, Phoenix training or 24-station changes are included.

The next engineering gate is the operator-facing review flow and Dataset
Studio adapters that generate two independent full-resolution segmentation
masks/COCO instances from approved contour geometry. Never infer masks from
YOLO boxes or treat unreviewed proposal JSON as segmentation ground truth.
