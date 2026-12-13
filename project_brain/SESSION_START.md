## 2026-12-13 — CURRENT PRIORITY: Phoenix monitoring and Codex transition

Read [CODEX_LOCAL_HANDOFF.md](CODEX_LOCAL_HANDOFF.md) first for the local startup and acceptance procedure. It supersedes older NEXT tasks below for this integration only. Branch integration/phoenix-monitoring, base e3e6cd1; last reported workstation HEAD 4d227fd. Reverify both. Monitoring implementation and initial tests committed; regression execution and native acceptance pending. Do not bulk pull PR #6 or adopt later recovery changes yet. Original Vanguard and operator data are protected. See latest HANDOFF entry for commit evidence. Preserve the operator's PROJECT_MISSION.md and architecture requirements.



**PR #6 active workflow:** Labels now has two separate confirmed actions:
convert imported quad labels to dense sidecars, then generate native-resolution
outer/graphic preview masks. Import and pipeline/project selection never start
either operation. Verification displays original contours and saved preview
masks; previews do not create review receipts or training-ready ground truth.
Final Export/Analysis still requires explicit SHA-bound review. See ADR 0026.
At head `9c48f3b`, Dataset Integrity, Annotation Integrity, Phoenix Dataset
Handoff and Project Memory Integrity passed; Phoenix Foundation was pending
at last check. Native Qt acceptance and real-corpus processing remain pending.
RGB/two-mask training and Phoenix queue work remain separate from
photometric-stereo training.

## 2026-12-11 — Batch-completion review navigation correction (PR #6)

The completion state now retains the final loaded card, plugin geometry and
magnifier state. Completion blocks duplicate Space-bar export but does not
disable Previous; returning to the prior card clears completion only after a
successful load. Three regression tests cover these behaviors. The operator's
focused local pytest run passed **34 tests**; this is not a CI result. Native
Qt acceptance of final-card review and saved-card revisit remains pending.

Operator workflow direction: keep Original Quad as the normal path—inspect
the two detected borders, adjust their four corners only when needed, then
press Space to save/export and advance. Dense contours remain opt-in for the
rare irregular boundary. No new shortcut/toolbar workflow is planned. Keep
engineering effort on valid dual-contour ground truth and Dataset Studio.
# NEW SESSION START HERE — TruScore active project state

**Snapshot: 2026-12-11.** Always fetch the latest remote HEAD and CI before work; historical SHAs below identify evidence, not permanent HEAD. PR #1 targets `main` and is not merged. This is the sole current session snapshot; older details live in [history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md](history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md) and [HANDOFF.md](HANDOFF.md). Follow this page over older next-step notes.

## 2026-12-11 — Active dense-contour interaction correction (PR #6)

Active branch: `feature/annotation-dense-contour-canvas`, PR #6.
Operator testing found that selecting Insert Vertex did not visibly change
the canvas and point insertion was not usable. The generic Studio redraw cache
does not include plugin-owned dense edit mode in its cache key. The border
plugin now requests a forced redraw when its mode changes, projects insertions
onto the nearest contour segment with an 18-image-pixel hit tolerance, and
draws larger high-contrast handles for the selected contour. The generic
Studio remains unchanged. CI and native Qt retest are pending; see ADR 0023.

## 2026-12-10 — Annotation Studio shared-image export

Active branch: `feature/annotation-shared-image-export`, based on `refactor/phoenix-foundation` at `5541cf7bd47e6af8dee11dfcd455be70caf31cae`. See [ADR 0019](decisions/0019-annotation-shared-image-export.md).

Implemented:
- Space-bar exporter writes one rotated JPEG to `src/shared/annotations/images/`.
- Three model-specific YOLO label outputs remain in `outer_border_model/labels/`, `graphic_border_model/labels/`, and `combined_dual_class/labels/`; class IDs and normalized geometry are unchanged.
- `dual_contour_proposals/` JSON records hash the shared JPEG bytes.
- Shared-image resolver prefers canonical `images/`; legacy image copies are accepted only when byte-identical.
- Restore, review-candidate lookup and read-only quad audit use the resolver. Legacy layouts and committed fixtures remain supported.
- No migration, deletion, rename, or checkpoint rewrite occurs.

This is a data-layout improvement only: it does not create dense segmentation ground truth or a trainer-ready dataset. The operator reported five new GUI exports; local focused tests passed (30), and the auditor accepted those five pairs. Historical proposal failures were not individually inspected. Operator GUI acceptance of the full workflow remains separate from CI.

The PR's first CI attempt exposed two workflow defects now being repaired: Annotation Integrity omitted the shared resolver from sparse checkout; Project Memory Integrity enforces a 185-line active snapshot limit.

## Product mission and non-negotiable requirements

TruScore is a high-precision sports-card grading/model factory, not a bounding-box detector. See [PROJECT_MISSION.md](PROJECT_MISSION.md) and [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md). Annotation Studio → Dataset Studio → Phoenix must produce truthful, task-compatible supervision and objective held-out acceptance metrics. Preserve working architecture and user data; prioritize tangible incremental progress and safeguards against irreversible loss.

**Required border output:** two independent native-resolution contours—physical card edge and printed graphic border—with ordered geometry. The 24 centering stations are 5 top, 5 bottom, 7 left, 7 right. Centering/skew must derive from measured contours, not boxes. YOLO AABBs are coarse detection only. Never fabricate masks from boxes or count proposal JSON as segmentation ground truth. High-resolution dual-contour segmentation is the required model direction; do not substitute a bbox baseline.

## Accepted evidence and existing behavior

The earlier data commit `20b5df6` includes card094 (1571×2174, 0°) with two finite convex independent quads and matching YOLO enclosing boxes; this is numeric serialization evidence, not pixel-level ground-truth accuracy. Its proposal image hash was not independently rechecked in the fixed four-card regression test.

- Operator GUI previously accepted independent 4-vertex quad editing with accurate magnifier overlays at 2×/4×; preserve the post-release free cursor behavior and other accepted annotation UX.
- Label-first existing-YOLO import was used for batches; class 0 is physical outer, Tab switches to class 1 printed graphic, Space saves/advances. Imported batches disable detector inference; fresh Load Cards retains inference.
- Approximately 550 earlier manually corrected YOLO boxes were operator-reported as coarse seeds; current paths and integrity are unaudited.
- Existing random trial exports are not the canonical full corpus. Operator confirmed the export convention of six decimal digits plus `_a` (front) or `_b` (back); the same six-digit prefix identifies both sides. The strict parser is implemented on PR #6. Existing corpus names have not been audited or renamed; never rename/delete scans, labels, checkpoints or fixtures without explicit scope and backup.
- Cards 065–067 are committed real export regression fixtures used by `tests/annotation/test_real_three_quad_exports.py`. Do not bulk-delete `src/shared/annotations/`; it is not blanket-ignored.
- Dataset Studio GUI was accepted (2026-10-20) for both 2-class border research pipelines: six image/quad pairs imported and both saved outlines displayed. This was import/preview acceptance, not mask or pixel-ground-truth acceptance.
- Annotation review implementation (2026-10-21) creates immutable SHA-bound `annotation_review_v1` receipts and rejects unsaved geometry. It was CI-tested (120 pass at commit `def63a5`); operator GUI acceptance was pending at that time.

## Explicitly not implemented or verified

- Current `dual_contour_proposal_v1` records remain proposals: `human_reviewed=false` and `segmentation_ground_truth=false`, even when `human_corrected=true`. Four vertices may be insufficient for irregular/curved boundaries. A standalone reviewed-sidecar exporter now creates two true masks and COCO instances; Dataset Studio integration and real-corpus acceptance remain pending.
- Dataset Studio currently imports/previews proposals but its existing conversion route is bbox/COCO detection (`bbox_only=True`), not true segmentation masks. Its two contour pipeline choices currently refuse conversion rather than falsely claiming support.
- The intended Dataset Studio → Phoenix high-resolution segmentation route, real RX 7900 XTX ROCm training, held-out boundary/station measurements and approved model acceptance are open.
- `src/shared/truscore_system/twentyfour_centering.py` needs independent audit: reported 48-perimeter sampling may select short side segments for 5/5/7/7 stations; ray failure may return zero/false 50:50. Inspect current code and historical/Checkplz implementations before changes; invalid geometry must fail explicitly.

## Source ownership map

- Annotation Studio UI, Qt layout, transforms and magnifier: `src/modules/annotation_studio/modular_annotation_studio.py`, `magnifier_geometry.py`.
- Border editor/export/proposals: `src/modules/annotation_studio/plugins/border_detection_plugin.py`.
- Batch pairing/resume: `src/modules/annotation_studio/existing_label_sessions.py` (local state at `$XDG_STATE_HOME/TruScore/annotation_batch_v1.json`, fallback `~/.local/state/TruScore/annotation_batch_v1.json`; unsaved drags are not checkpointed).
- Shared geometry/proposals/review/export/split: `src/shared/dataset_tools/{border_quad,dual_quad_dataset,dual_contour_ground_truth,dual_contour_editor,annotation_review,dual_contour_mask_export,physical_card_identity,dual_contour_split,annotation_export_paths}.py`.
- Dataset Studio: `src/modules/dataset_studio/dataset_studio.py`, `components/{professional_dataset_selector,pipeline_compatibility_engine}.py`.
- Phoenix handoff/trainer: `src/shared/dataset_tools/{phoenix_contract,phoenix_handoff}.py`, `src/modules/phoenix_trainer/trainer_registry.py`.
- 24-station geometry: `src/shared/truscore_system/twentyfour_centering.py`.

## NEXT tasks, in order

1. Dataset Studio Verification is now **operator-GUI accepted**: 25/25 labels recognized with original image basenames; source contours display in grid and detail preview; final screenshot accepted compact cells, thumbnail fit, cyan/magenta line weight and side-by-side preview. Visual source/test head `0ef6f9860e7401ad2f28a40250f907aa75c6679a` passed Dataset Integrity 48686525879, Phoenix Dataset Handoff 48686525888 and Project Memory Integrity 48686525870. See ADR 0020.
2. Gate 1 of the dense contour contract is implemented on `feature/dual-contour-ground-truth-contract`: read-only `dual_contour_v1` schema validator and deterministic tests for native-pixel provenance, ordered dense paths, semantic corners/side arcs, partial/unavailable/ambiguous states, self-intersection, nesting and non-self-certified training state. See ADR 0021. PR #4 is open draft; head `391c0dad3a3eda51f7c5e1deabd7f93cdf896f97` passed Dataset Integrity 48688001419 (70 tests) and Project Memory Integrity 48688001625.
3. Gate 2a is implemented on `feature/annotation-dense-contour-editor`: Qt-independent `EditableContourPath` supports safe insertion, movement and removal of intermediate vertices while preserving semantic corners and side arcs; invalid edits roll back and any successful edit clears human review. See ADR 0022. PR #5 is open draft; latest head `e299ac589a82755cc78706965f1a0c11bc7ea0c8` passed Dataset Integrity 48688776939 (78 tests) and Project Memory Integrity 48688776999.
4. Gate 2b includes the dense canvas, immutable sidecars, redraw/insertion correction and SHA-bound review preflight for complete `dual_contour_v1` records. The receipt binds exact sidecar and exported-image bytes; partial/unavailable contours are rejected. Focused tests and workflow integration are added; CI and native Qt acceptance remain pending. PR #6 remains draft; see ADR 0023.
5. Native Qt acceptance of ADR 0026: verify the two separate confirmation prompts and cancel paths, conversion-before-mask gating, saved masks in both grid modes and the independent detail preview. Then run the two explicit operations on the operator's real corpus and inspect counts/logs before review. Final Export/Analysis remains review-receipt gated.
6. Strict physical-card identity parsing and deterministic train/validation/test grouped assignment are implemented on PR #6. The reviewed dual-contour exporter now persists split_manifest.json when at least three distinct six-digit card IDs are present and writes dataset_contract.json describing RGB input, two independent mask targets, physical-card grouping, and split readiness. Missing/conflicting IDs or too few cards are recorded as a blocking reason; no split is fabricated.
7. Build and register a dedicated RGB dual-contour segmentation trainer, then connect the completed export to Phoenix's pending queue. Do not route this dataset to the existing U-Net unchanged: it expects RGB+normal (six input channels), one grayscale mask and an image-level split. Do not route this dataset to the existing U-Net unchanged: it expects RGB+normal (six input channels), one grayscale mask and performs an image-level 80/20 split. The required model needs RGB input and two independent contour outputs. Validate on real reviewed data and held-out boundary/station metrics. Audit 24-station geometry after source and historical review.

Operator may continue annotating during development. Future splits must group physical-card identity to prevent front/back leakage. Report eligible/excluded/train/validation/test counts by physical card; never assume a fixed 550-card dataset.

## Required startup references

Read [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md), [PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md), [PROJECT_MISSION.md](PROJECT_MISSION.md), [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md), [CURRENT_STATE.md](CURRENT_STATE.md), [REFACTOR_STATUS.md](REFACTOR_STATUS.md), relevant ADRs 0012–0024, and [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md). Use [HANDOFF.md](HANDOFF.md) and [CODE_ARCHAEOLOGY.md](CODE_ARCHAEOLOGY.md) for history. Inspect current source/tests and historical/Checkplz implementations before substantial replacements. A passing CI task does not verify an entire module.


## 2026-12-10 — Dataset Studio Verification workspace (feature branch)

Branch: `feature/dataset-studio-verification-views`, based on repaired
PR #2 head `af9c3e2ea4694e3dbf3c64d74271cf2264b6803d`. See
[ADR 0020](decisions/0020-dataset-studio-verification-workspace.md).

The existing Verification tab now has one global thumbnail selector
(Original Annotations / Mask 1 physical / Mask 2 graphic); original mode
renders the two saved source quads. Mask grid choices are disabled until
real approved masks exist. The widened detail preview is side-by-side:
source annotations and a generated-mask pane with an independent Mask 1/2
selector. The latter truthfully says NOT GENERATED; no synthetic masks,
bbox conversion, trainer or Phoenix changes were introduced. Source
regression test added. Native Qt GUI acceptance has now been confirmed by the operator; see ADR 0020. Masks remain NOT GENERATED.


### Latest operator visual feedback — 2026-12-10

Latest screenshot: remove gaps between verification cards, use the available
cell width rather than leaving extra internal padding, and reduce contour
weight further. Latest patch sets Verification FlowLayout spacing to zero,
fills the 57px usable width of each 65px cell, restores image height to 81px,
and reduces cyan/magenta strokes to 1.0px grid / 1.25px preview with a subtle
dark under-stroke. Native Qt visual acceptance confirmed by operator. See ADR 0020.


## 2026-12-10 — Dense dual-contour source contract (Gate 1)

Branch: `feature/dual-contour-ground-truth-contract`, based on the
operator-accepted Verification branch head
`0ef6f9860e7401ad2f28a40250f907aa75c6679a`. See ADR 0021.

Archaeology compared the active four-vertex BorderAnnotation editor with
legacy rectangle/bbox implementations; no reusable dense contour editor
was found. Added read-only `dual_contour_v1` validation in
`src/shared/dataset_tools/dual_contour_ground_truth.py` and deterministic
synthetic tests. This is structural validation only: no writer/UI, review
receipt integration, masks, conversion or Phoenix training. Existing
proposals and data remain untouched. Head `391c0dad3a3eda51f7c5e1deabd7f93cdf896f97` passed Dataset Integrity 48688001419 (70 tests) and Project Memory Integrity 48688001625.


## 2026-12-10 — Dense contour editing model (Gate 2a)

Branch: `feature/annotation-dense-contour-editor`, stacked on PR #4.
Added Qt-independent `EditableContourPath` operations for safe intermediate
vertex insertion, movement and removal; semantic corners and side-arc
ranges are retained, invalid edits roll back, and any successful edit
invalidates the human-reviewed flag. See ADR 0022. This does not yet wire
Qt canvas controls or write sidecars. PR #5 is open draft; head `6e3d5192907a83ff93de79f8ea3dfa163b1be70f` passed Dataset Integrity 48688655794 (78 tests) and Project Memory Integrity 48688655817.


## 2026-12-10 — Dense contour canvas and sidecar save (Gate 2b)

Branch: `feature/annotation-dense-contour-canvas`, stacked on PR #5.
Added opt-in Off/Insert/Move/Remove modes, separate dense path overlays and
vertex handles, magnifier support, front/back/unknown metadata and an
explicit atomic content-hash-versioned `dual_contour_v1` sidecar save. The
source quad, YOLO labels and Space-bar proposal export remain untouched.
Sidecars remain unreviewed and not training-ready. Annotation Integrity
48689740416 passed (129 tests); native Qt operator acceptance pending.
See ADR 0023. PR #6 is open draft.

## 2026-12-10 — Operator-confirmed physical-card filename identity

The operator confirmed the exact future export convention: six digits plus
`_a` for front and `_b` for back (same six-digit ID means the same physical
card). Front-only cards are valid for the initial dataset; later backs must
remain in the same split. PR #6 now has a strict parser, derives
`physical_card_id` when saving matching dense sidecars, checks the face
selector against the filename, and carries validated identity into reviewed
mask exports. Nonmatching legacy names remain supported with null identity;
there is no filename guessing or corpus rename. Next: grouped splitting that
rejects missing identity and assigns each physical card as one unit.
