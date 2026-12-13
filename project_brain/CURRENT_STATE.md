## 2026-12-12 — Active worktree and native acceptance checkpoint
- Active runtime: /home/dewster/Vanguard-pr6, intentional detached HEAD ec3ce2cb6b85bfcee53eacc28dfc85fc2f19cfdd. Original Vanguard is not the runtime target.
- Remote PR #6 feature/annotation-dense-contour-canvas at audit: 57e1507762785aec9c9a66f659640178e8b8e1c5, 99 commits ahead, zero behind (GitHub compare). refactor/phoenix-foundation is historical. Refresh actual refs/CI each session.
- Operator native run test5_Recovered__20261212_171358_535426 at ec3ce2c completed five FP16 epochs. Screenshot metrics: mean Dice 92.96%, IoU 86.93%; outer/graphic Dice 95.32%/90.60%, IoU 91.06%/82.81%; best validation Dice 92.14% epoch 4. Overview and hardware telemetry work; live Analytics empty at epoch 3, completed Results history populated.
- CLI: TensorBoard Protobuf gencode 6.33.6/runtime 6.33.2 monitoring initialization failure; training completed. Link to empty Analytics unproven. Available RAM reported 0.71 GB. No dependency changes authorized by this documentation update.
- Protected untracked paths: src/modules/dataset_studio/exports/dual-contour/, src/shared/annotations/annotation_reviews/, src/shared/annotations/dual_contour_ground_truth/, src/shared/annotations/dual_contour_mask_previews/. Also preserve all datasets, scans, logs and checkpoints.
- Before workstation update verify path, HEAD, ancestry, tracked/untracked status, backups and collision risk; obtain operator approval. Never clean/reset/delete/rename/overwrite operator data or automatically stage generated artifacts. No forced branch updates.
- Immediate engineering gate: safe synchronization then native schema-v2 interruption/restart/resume on separate test job; investigate live Analytics and monitoring. Delivery milestone remains first meaningful 524-front-card training.

## 2026-12-11 — Operator clarification: staged RGB model strategy and 524-card target

The operator confirmed that the current high-resolution RGB
`dual_contour_unet` is the intentional first model, not a premature final
architecture choice. The first full training target is 524 sports-card
images, fronts only. Its initial purpose is to establish the working
dataset-to-Phoenix-to-GPU training path and, after validated inference
integration, provide improved initial outer/graphic border proposals in
Annotation Studio.

This target count/scope is operator-confirmed; this entry does not claim the
524 samples have completed conversion, human review, mask export, split
validation or Phoenix preflight. Verify actual artifacts/counts before
training. Back-side/year/set coverage is later corpus expansion.

The separate 24-station measurement model/component will consume the two
contours and measure top 5, bottom 5, left 7, right 7 positions. It is not
part of the first segmentation trainer. Detectron2/PointRend and other
architectures remain future benchmark candidates; no final winner is
preselected. Guru is a multi-model orchestration layer, and the grading
pipeline is intended to use replaceable, versioned specialist stages.
See ADR 0028. Immediate delivery is the 524 front-only dataset readiness
and first meaningful RGB training run; do not expand scope into candidate
trainers or later specialist models.

## 2026-12-12 — Phoenix interrupted-run continuation source implementation (PR #6)

Queue-driven checkpoint continuation is now implemented in source for the
dedicated `dual_contour_unet` route. It is **not yet accepted on native ROCm**.

- Queue UI exposes a separate **Resume Interrupted Run** action only for
  eligible interrupted dual-contour jobs. Fresh **Create New Training Run**
  remains a separate clone-without-checkpoint workflow.
- New `src/modules/phoenix_trainer/resume_run.py` validates parent run
  identity/status, run-manifest and resolved-config agreement, dataset
  structure fingerprint, training-ready dual-contour contract, required
  artifact inventory, checkpoint schema and checkpoint/best-model SHA-256.
- It stages a new UUID-backed pending dataset copy through a hidden sibling
  directory and atomically publishes it. Parent dataset/run/checkpoints are
  never moved, overwritten or edited.
- The continuation inherits exact resolved settings and is read-only/locked
  in the queue. The isolated worker independently revalidates the recovery
  request, copies parent best-validation and optional early-stop weights to
  the new run, and persists parent/child lineage and resolved-config digest
  in `recovery.json` and the child run manifest.
- Checkpoint schema v2 records scheduler class, scaler/runtime, global RNG,
  metrics history and trainer-specific state. BaseTrainer validates model
  tensor shapes, optimizer groups/state tensor shapes, scheduler, runtime,
  RNG, early stopping and trainer-specific state before restoring mutable
  training state. Checkpoint SHA-256 is checked before deserialization.
- DualContourUNetTrainer saves/restores its DataLoader generator state,
  preserving the next epoch's shuffle and worker-seed sequence. The parent's
  best checkpoint remains distinct from the latest interruption checkpoint.
- Old/unknown checkpoint schema is rejected explicitly. Schema-1/legacy
  interrupted runs are not eligible; use a fresh current-code run for the
  native recovery acceptance test.

Regression coverage:
`tests/phoenix/test_resume_run.py`,
`tests/phoenix/test_checkpoint_resume_policy.py`, and
`tests/phoenix/test_run_artifacts.py`. At source head
`dc963cca25f36df194be74d9ecfdb893eabd7290`, all five required CI workflows
passed: Annotation Integrity 721, Dataset Integrity 566, Phoenix Dataset
Handoff 438, Phoenix Foundation 806, Project Memory Integrity 600.

Remaining acceptance: fresh schema-v2 dual-contour run → stop after a
completed epoch → application/queue restart → queue Resume action → new child
run continues at next epoch → parent artifact hashes unchanged → completion,
best-model/test metrics and parent/child results inspected. CI is not native
ROCm evidence. See ADR 0027 and SESSION_START.md.
## 2026-12-11 — Dataset Studio Labels → Verification integration (PR #6)

Labels import now prepares missing `dual_contour_v1` sidecars from matching
`dual_contour_proposal_v1` records in a background worker. Conversion
preserves the exact four source vertices, native image hash/dimensions and
provenance; it is idempotent and never overwrites existing valid dense
sidecars or source annotations. It does not invent curved-edge detail or
approve the geometry. The strict physical-card filename parser is used for
identity; nonconforming names remain unknown.

Verification now checks the prepared dense sidecar, displays its contours,
distinguishes prepared from human-reviewed, and offers explicit two-contour
review using immutable SHA-bound `annotation_review_v1` receipts. Export/
Analysis remains the mask-export path. See ADR 0025.

At PR #6 head `2f0795b1e868232c3999680b7d4cfa553acb4841`, all five CI
workflows passed: Dataset Integrity (83 tests), Annotation Integrity, Phoenix
Foundation, Phoenix Dataset Handoff and Project Memory Integrity. See ADR
0025 for run IDs and scope. Native Qt acceptance and batch conversion of the
operator's real corpus remain pending. Do not claim the 524-item corpus is
converted until the operator runs the workflow and the resulting counts/logs
are inspected.

## 2026-12-11 — Reviewed dual-contour export integration (PR #6)

The shared review workflow now supports both quad proposals and complete
dual_contour_v1 sidecars. Annotation Studio's generic saved-annotation
review dialog records immutable receipts bound to exact sidecar and exported
image SHA-256 values. Dataset Studio's Export/Analysis tab now has an
"Export Reviewed Dual-Contour Masks" action backed by a worker that refuses
missing, stale, ambiguous or incomplete review candidates.

The exporter creates two independent native-resolution binary PNG masks
(physical outer card and printed graphic), two COCO polygon instances per
image, copies the source JPEGs, and writes annotations.json plus
mask_manifest.json. It verifies rasterized graphic-mask containment and
never overwrites an existing destination. Outputs are segmentation ground
truth, but remain training_ready=false.

At PR #6 head
1afbac8378f47a7426bac3dbd1ea465c3abd1df6, Annotation Integrity passed
162 tests; Dataset Integrity, Phoenix Dataset Handoff and Project Memory
Integrity also passed (workflow runs 48720715659, 48720715692,
48720715590 and 48720715715). This is source/CI evidence only: native Qt
review/export acceptance and real-corpus export are pending.

PR #6 now registers a dedicated RGB dual-contour U-Net: 3 input channels,
two independent binary outputs, grouped split consumption, 512px training
patches from native-resolution images/masks, separate outer/graphic Dice and
IoU, and atomic resumable checkpoints. Dataset Studio can publish a separate
copy of a split-ready reviewed export into Phoenix pending with an explicit
model key and training defaults; the original export remains unchanged.
Phoenix passes the model key through to the exact trainer registry route.
The trainer verifies source-image SHA-256 values and card-group split
integrity, then evaluates the untouched test split once after training and
writes test_metrics.json without using it for model selection. Queue preflight
rejects mismatched model keys, invalid contracts or empty splits. Remaining
acceptance: actual queue launch on the operator machine, reviewed-corpus
training, and verification-tab mask inspection.
Photometric-stereo training remains a separate modality/task. See ADR 0024.

## 2026-12-11 — Completed-batch review navigation correction (PR #6)

The annotation completion handler retains the final card's loaded image and
plugin/magnifier geometry. The completion flag still prevents duplicate
Space-bar exports, while Previous remains enabled. A successful previous
card load clears completion state; failed loads do not. Three regression
tests cover the behavior. Operator-reported focused local suite: 34 passed;
this is not CI evidence. Native Qt final-card review/revisit acceptance is
pending.

Workflow direction: Original Quad remains the everyday default (inspect,
adjust four corners per border only when needed, Space to save/export and
advance). Dense contour editing remains opt-in for exceptional boundaries.
No additional shortcut/toolbar workflow is planned. Dataset Studio's true
dual-contour segmentation output is the next major engineering objective.

## 2026-12-10 — Automatic dense contour initialization correction (PR #6)

The operator log showed that mouse dispatch and Insert mode worked, but the
active auto-detection path left `dense_paths` empty. Root cause: the
production `run_detection()` routine populated quad annotations but did
not call `initialize_dense_paths()`; the legacy detection and saved-label
paths already did. The Border Detection plugin now initializes independent
editable paths from the detected quads before redraw/publication. Detection
activity, per-detection details and exceptions now go only to the dedicated
file-backed `src/Logs/border_detection_debug.log` logger; detection prints
and the extra AnnotationStudio exception route were removed. The generic
Studio and magnifier code were not changed. Regression test added; CI status
and native Qt retest must be checked separately.

## 2026-12-11 — Border Detection interaction diagnostics (PR #6)

The repeated Insert Vertex failure is not yet explained by existing logs.
A file-only diagnostic logger writes to
`src/Logs/border_detection_debug.log`. It records Studio mouse dispatch
and forced-redraw decisions, plus plugin mode changes, dense-path
initialization, overlay state and insertion decisions. It does not attach a
console handler. The magnifier viewport, pixel crop, crosshair and live
precision-target behavior are deliberately untouched. Native Qt retest must
capture a mode switch and a click before a behavioral fix is selected.

## 2026-12-11 — Dense contour redraw and insertion correction (PR #6)

Operator testing found that switching to Insert Vertex did not make the
dense vertices appear. The generic Studio's quick-redraw cache is keyed to
rotation, selection and annotation geometry version; plugin-owned
`dense_edit_mode` is not part of that key. The border plugin's mode change
called the cached redraw without invalidating it. The plugin now requests
`quick_redraw_with_rotation(force_redraw=True)` through its existing Studio
reference when the mode changes. Dense insertion also uses the nearest point
projected onto the selected edge, rejects clicks more than 18 source-image
pixels from that edge, and draws larger high-contrast handles. The generic
Studio remains unchanged. New source integration tests added; CI and native
Qt retest pending. See ADR 0023.

# TruScoreGradingSystem — Current State

Last base implementation review: 2026-10-15
Latest continuity audit / dataset acceptance: 2026-10-16 CDT / 2026-10-17 UTC

> For the current engineering objective, read
> [SESSION_START.md](SESSION_START.md). Older dated continuation paragraphs
> further down are retained only as historical snapshots.


## 2026-12-10 — Annotation Studio export layout update (feature branch)

The active Space-bar border exporter is being changed to write one rotated
JPEG under `src/shared/annotations/images/`, while retaining the three
YOLO label folders and separate dual-contour proposal JSON folder. Completed
quad restore, review candidate lookup and the read-only export audit now use
a shared resolver that supports both the new layout and legacy three-copy
exports. See ADR 0019 and the 2026-12-10 entry in SESSION_START.md.

This is source implementation in progress on
`feature/annotation-shared-image-export`; CI and native workstation
acceptance are pending. Existing files are not migrated or deleted.
## 2026-10-20 — REAL GUI acceptance: both contour model choices, six card pairs

Operator confirmed Dataset Studio project configuration and native
Labels/Verification workflow on the workstation. Both new options,
`High-Resolution RGB Dual-Contour Segmentation` and
`Detectron2 PointRend + Mask R-CNN`, were selectable and each accepted
six imported images plus matching quad JSON labels; the two saved
border outlines were visible for both pipeline choices. This is a
**user-reported real GUI import/visualization acceptance**, not simply
source-only or CI acceptance. No independently measured pixel-edge
precision, full ~100-card integrity audit, or 550-card corpus acceptance
is implied. No tested COCO mask importer, reviewed dense segmentation
truth, actual RGB/PointRend trainer or ROCm benchmark exists yet.

Prior source tests and CI: head a02d0df, five GitHub workflow families
PASSED; Dataset Integrity 55 tests passed. The source/workstation
evidence tiers remain distinct, and the older next-step paragraphs
below are historical. Authoritative next actions: SESSION_START.md.

## 2026-10-20 — Native Dataset Studio quad verification (source/CI slice)

Enterprise project startup now lists High-Resolution RGB Dual-Contour
Segmentation and Detectron2 PointRend + Mask R-CNN under Border
Detection (2-Class), alongside prior choices. Labels import
disambiguates saved dual-quad JSON from COCO/other JSON by schema;
paired exported JPEGs must match the recorded SHA-256, dimensions,
class ordering and polygons. Verification draws actual independent
quads instead of axis-aligned YOLO AABBs, with a visible failure
message and without falsifying mask ground truth. Selector metadata
reports unmeasured accuracy and unimplemented model-specific trainer
routes; Phoenix rejects those routes explicitly. Source tests
include real card094. Six-image GUI acceptance for both choices is
recorded above; COCO mask adapter, RGB trainer and PointRend pending.

## 2026-10-19 late annotation revisit incident (source-level repaired)

Operator has annotated roughly 100 cards with independent quads. In
completed imported-label batch navigation, Studio formerly searched
the original image but the sidecar SHA/coordinates represented the
re-exported JPEG; a failure could leave stale annotation UI state.
Current branch now validates the saved JPEG/quad pair, restores
geometry on its true exported pixel frame and rolls back failed
Back/Forward transitions. New exports additionally bind the source
scan hash. tools/audit_dual_quad_exports.py checks the three exported
JPEG+YOLO sets against quad JSON and optionally renders overlays.
Annotation Integrity: 110 PASS at 8ef770e1; five workflow families
PASS. Workstation revisit GUI acceptance and the user's ~100-card
corpus audit remain PENDING. No operator data were renamed or deleted.
Five-field YOLO labels are expected axis-aligned envelopes rather
than faithful tilted quads; separate rectified detection export and
Dataset Studio quad preview have NOT been implemented.

## Latest verified Annotation Studio slice — 2026-10-19

This is a short current addendum, **not a claim that older subsystems
were completed**. The operator confirmed in the real Studio GUI:
independent editable physical outer/printed graphic quad borders,
label-first existing-YOLO import with disabled auto inference,
5-card uninterrupted and another interrupted/resumed batch,
stable accurate 2×/4× magnifier, free cursor inspection after
release, comfortable 2px lines and expanded left plugin area.
Branch `refactor/phoenix-foundation` commit `20b5df6` includes
card094 unreviewed quad proposal plus three JPEG/YOLO exports;
five relevant CI workflows PASS; Annotation Integrity 100 tests.
`segmentation_ground_truth=false`, no accepted dense masks, no
benchmarked ROCm precision contour model, and the 24-station
geometry solver is unaccepted. Operator proposes 8-digit plus A/B
unique future scan names and later *trial* export cleanup;
no rename/deletion has happened. Read
[SESSION_START.md](SESSION_START.md) for the **live** next work,
not historical acceptance paragraphs below.

## Current accepted integration checkpoint

- User accepted the seven-image Dataset Studio verification and improved
  Export/Analysis presentation in the real application, then committed
  a manual COCO detection export under
  src/modules/dataset_studio/exports/Dataset_20261016_230734/.
- GitHub commit 8eee8ff contains 7 exported JPEGs + annotations.json.
  JPEGs exactly match the Annotation Studio originals by content hash;
  7 COCO images and 14 detection bboxes exactly match the original
  five-field YOLO labels. Dataset Integrity CI run 39002287868 PASSED
  43 tests. This is **export geometry/file fidelity**, not evidence of
  pixel-precise card edge accuracy or trained model quality.
- The Dataset Studio Export to Trainer button is disconnected from
  the current worker. Export to Queue reaches the real pending
  directory but its legacy launcher and fixed Detectron2 training
  configuration are unsuitable for the current bbox-only labels.
  Current Phoenix Mask R-CNN correctly rejects missing masks.
- Current priority is the explicit supported model/annotation contract
  and a safe, validated handoff to the **existing** separate-process
  Phoenix Queue/Trainer, not another queue or improvised mask generator.
  See DATASET_SEVEN_CARD_EXPORT_AUDIT.md,
  DATASET_TO_PHOENIX_HANDOFF_AUDIT.md and ADR 0010.
- Several model training implementation slices passed prior CI/GPU
  smoke tests; full Dataset Studio integration, multi-job unattended
  Queue acceptance, and independently measured model accuracy remain
  separate pending gates.

## Current Implementation

The current working implementation is under:

`src/`

Primary desktop launcher:

`run_truscore.py`

Primary desktop window:

`src/modules/main_window/main_window.py`

## Currently Identified Major Systems

### Main Application

`src/modules/main_window/`

Provides the main desktop interface and launches major TruScore subsystems.

### Card Manager

`src/modules/card_manager/`

Current card workflow interface and integration point for grading operations.

### TruScore Grading

`src/modules/truscore_grading/`

and

`src/shared/truscore_system/`

Contain current grading, photometric, border, centering, corner, and related analysis logic.

### Dataset Studio

`src/modules/dataset_studio/`

Contains dataset management, conversion, project management, pipeline compatibility, and trainer export functionality.

**2026-10-16 incremental correction (ADR 0008):** The active manual
COCO exporter and background conversion worker now produce truthful
COCO **detection boxes** using original image dimensions and correct
outer/graphic class semantics. Background conversion writes the actual
COCO top-level object rather than the previous wrapper. The Verification
tab no longer treats unimported global labels as project annotations,
invalidates stale conversion caches when imports change, and describes
matched filenames as unverified geometry.

Current five-field YOLO annotations are NOT instance-segmentation masks
or rotated polygons. Phoenix Detectron2 Mask R-CNN rejects absent or
known synthetic instance masks. Dataset Integrity CI exercises 19
tests including six real exports and active method bodies. Full Qt
workstation preview/export acceptance remains pending. See ADR 0008.

### Annotation Studio

`src/modules/annotation_studio/`

Contains the current modular annotation system and annotation plugins.

### Phoenix Trainer

`src/modules/phoenix_trainer/`

Phoenix received its first formal subsystem audit on 2026-10-13. See
`project_brain/PHOENIX_TRAINER_AUDIT.md`.

Verified real trainer implementations currently include:

- timm Vision Transformer classification
- U-Net semantic segmentation with RGB + normal-map inputs
- Detectron2 / Mask R-CNN training when Detectron2 is available
- standalone queue/process infrastructure
- monitoring/checkpoint infrastructure

The audit confirmed substantial integration defects around the real trainers,
including DPG/BaseTrainer API mismatches, contradictory trainer-routing ownership,
fail-open dataset validation, unwired advanced controls, invalid SUCCESS logging,
Detectron2 lifecycle/split problems, simulated fallback code, and silent
substitution of unrelated model families.

The active refactor branch is:

`refactor/phoenix-foundation`

Verified production checkpoints now include the ROCm backend, main-app-to-Queue
launch, Queue-to-Trainer worker dispatch, and a real ViT GPU training smoke run.

Phoenix now also contains:
- shared conventional PyTorch runtime for precision/accumulation/clipping/resume
- immutable per-run provenance artifacts
- persistent Queue Operations Monitor with cross-job lifecycle history
- sparse operator CLI separated from detailed monitor/run logging
- atomic cross-process JSON publication for Queue/Trainer state

Production acceptance has now verified the single-job path for:
- Queue monitoring and completed-run visibility
- immutable run/provenance records
- sparse CLI behavior
- atomic status IPC without the prior JSON read-race traceback

Phoenix remains IN PROGRESS rather than fully VERIFIED because sequential
multi-job unattended operation and additional trainer/model families still
require production acceptance.

### Continuous Learning / The Guru

Current code exists under:

`src/modules/continuous_learning/`

and

`src/shared/guru_system/`

The current implementation includes event collection and persistence infrastructure.

The complete intended continuous-learning intelligence system has not yet been fully audited.

### Mobile API

`src/mobile_api/server.py`

Provides a FastAPI bridge to the current TruScore grading pipeline.

### Mobile Application

`src/mobile/TruScoreApp/`

Contains the current Flutter/mobile work.

Its implementation status has not yet been fully audited.

## Photometric Stereo

Current runtime photometric implementation exists under:

`src/shared/truscore_system/photometric/`

The repository also contains older advanced photometric-training work under:

`Checkplz/phoenix_tensorzero_training/`

A preliminary inspection found significant potentially reusable work involving:

- multi-light image sets
- lighting directions
- surface-normal targets
- depth targets
- albedo targets
- photometric-specific losses
- neural photometric training

This historical implementation must be evaluated before new photometric training functionality is written.

## Current Architecture Condition

The application works from a historically evolved codebase containing:

- oversized scripts
- duplicate responsibilities
- duplicate or replaced implementations
- fallback code
- partially completed features
- experimental systems
- historical TruGrade naming
- research concepts mixed with implementation documentation
- code that may have been lost during later rewrites

The enterprise refactor exists to resolve these issues without discarding valuable working logic.

## Current Unknowns

The following have NOT yet received a complete repository-wide audit:

- Main Window
- Card Manager
- grading engine
- Dataset Studio
- Annotation Studio
- Guru / continuous learning
- Mobile API
- mobile application
- all historical scripts
- all duplicates
- all backup implementations
- complete Git history
- model ownership and deployment paths

Do not assume these areas are clean or fully understood until their audit is recorded.


## Immediate Continuation Point — 2026-10-15

The next Phoenix production gate is sequential multi-job Queue processing through
the normal `run_truscore.py` entrypoint.

Verify:
- multiple pending datasets dispatch sequentially without manual intervention
- every dataset receives its own immutable run record
- the Queue Operations Monitor retains one chronological timeline across workers
- terminal output remains sparse and error-focused
- completed datasets retain copyable run/config/log provenance
- Queue state remains coherent after the full sequence completes

After the sequential Queue test, perform a real checkpoint-resume acceptance test.
Detectron2 lifecycle/split repair remains a later foundation task before broad
model-family expansion.


### Dataset Studio live dashboard continuation (2026-10-16)

User workstation confirmed seven matched labels visually in Verification,
but Export/Analysis used wrong global annotation totals (216/230) and
stale initial 0 coverage. Pre-export nested status rows were unreadable.

ADR 0009 introduces one shared project-scoped dataset analyzer, automatic
analysis on tab activation, correct separation of images / matched YOLO
files / actual bbox instances, and a readable pre-export report with
mask-readiness constraints. CI exercises the source and committed cards;
real Qt workstation acceptance is next.


## 2026-12-10 — Dataset Studio Verification workspace (source implementation)

On `feature/dataset-studio-verification-views`, the existing Verification
tab has a global thumbnail view selector and a wider side-by-side detail
workspace. Original Annotations draws the two hash-validated source quads.
Mask 1/Mask 2 grid options remain disabled; the detail pane has an independent
mask selector and explicitly reports NOT GENERATED. This is UI/source work
only: no approved dense contour labels, mask adapter, training route or
Phoenix changes. Dataset Integrity 48678002366, Phoenix Dataset Handoff 48678002370, and Project Memory Integrity 48678002388 PASSED on head `2fdfecde2ffce268c9e7899e383a477a54c4bd62`. Native Qt GUI acceptance remains pending. See ADR 0020.


### Dataset Studio Verification follow-up — operator feedback

Operator loaded 25 images and label JSON. Renaming images away from their
source basenames caused zero matches; restoring original filenames produced
25/25 recognized labels and restored source quad overlays in grid and preview.
Latest follow-up patch changes contour rendering to display-scale widths with
high-contrast cyan/magenta and dark outline, and reduces the verification
thumbnail child dimensions to fit inside the card's actual inner area. CI and
operator retest of this patch are pending. See ADR 0020.


Latest contour-legibility/cell-fit source and regression-test head
`8fd7c1d7ac0464766a47161176d17da1e899153e` passed:
- Dataset Integrity — 48684064789.
- Phoenix Dataset Handoff — 48684064662.
- Project Memory Integrity — 48684064708.

The updated display-scale stroke and thumbnail sizing still require operator
visual retest in native Qt.


### Dataset Studio verification visual tuning — 2026-12-10

Latest operator screenshot confirmed labels and source contours display, but
showed too much inter-cell spacing, too much internal cell padding, and
contour strokes still too heavy. Latest patch:
- Verification FlowLayout spacing set to 0; adjacent cells may touch.
- Thumbnail image width set to the 57px usable interior of a 65px cell
  (frame and layout margins accounted for); image height restored to 81px.
- Preserve cyan/magenta, reduce visible stroke to 1.0px grid and 1.25px
  preview; dark under-stroke reduced to a subtle display-equivalent 0.35px.
- No source images, labels, or annotation coordinates changed.
CI and operator retest pending.


## 2026-12-10 — Dataset Studio Verification accepted; dense contour Gate 1

Operator supplied a final native Qt screenshot and explicitly accepted the
Verification workspace: 25/25 labels matched when original image basenames
were preserved; both source quads displayed; compact adjacent grid cells,
thumbnail fit, cyan/magenta contour weight and side-by-side preview looked
correct. This is GUI acceptance of import/verification presentation only,
not mask GT or training.

The next feature branch, `feature/dual-contour-ground-truth-contract`,
adds a read-only model-independent `dual_contour_v1` validator and tests.
See ADR 0021. It validates exact exported image hash/dimensions, front/back
face metadata, class semantics, ordered native-pixel dense paths, semantic
corner indices, side-arc ranges, complete/partial/unavailable/ambiguous
states, path topology and nested contour relationship. Source records cannot
self-certify masks or training readiness.

Gate 1 is structural validation only. No dense Annotation Studio editor or
writer, review receipt integration, mask conversion, Phoenix training or
24-station measurement changes are implemented. Existing quad proposals,
images, labels and checkpoints remain untouched. Head `391c0dad3a3eda51f7c5e1deabd7f93cdf896f97` passed Dataset Integrity 48688001419 (70 tests) and Project Memory Integrity 48688001625.


## 2026-12-10 — Dense contour editing model (Gate 2a)

Stacked branch `feature/annotation-dense-contour-editor` adds a
Qt-independent `EditableContourPath` model. It initializes from existing
quads, inserts intermediate points on selected segments, moves points with
atomic validation/rollback, removes only non-corner points, preserves named
corner indices and four side-arc ranges, and invalidates human review after
every successful edit. Deterministic tests cover the operations.

This is not yet wired to the Annotation Studio canvas. No UI controls,
overlay changes, sidecar writer, review receipt integration, masks, Dataset
Studio adapter or Phoenix trainer are included. See ADR 0022. Head `6e3d5192907a83ff93de79f8ea3dfa163b1be70f` passed Dataset Integrity 48688655794 (78 tests) and Project Memory Integrity 48688655817.


## 2026-12-10 — Dense contour canvas and sidecar save (Gate 2b)

Stacked branch `feature/annotation-dense-contour-canvas` adds opt-in
Off/Insert/Move/Remove modes to Annotation Studio. Dense paths initialize
separately from quad proposals, render with vertex handles on the canvas and
magnifier when enabled, and support insertion/movement/removal through the
tested geometry model. Front/Back/Unknown is recorded explicitly.

The separate Save Dense Contours action requires a current saved image and
quad proposal pair, validates the exported image hash/dimensions and path
geometry, and atomically creates a content-hash-versioned immutable
`dual_contour_v1` sidecar. Sidecars remain `human_reviewed=false`,
`segmentation_ground_truth=false`, `training_ready=false`. Original quad,
YOLO and Space-bar proposal exports remain separate. Annotation Integrity
48689740416 passed (129 tests); native Qt acceptance pending. See ADR 0023.

## Physical-card identity convention (operator-confirmed)

The operator's export naming convention is exactly six decimal digits plus
`_a` for a front scan or `_b` for a back scan (for example, `000123_a.jpg`
and `000123_b.jpg`). The shared parser in
`src/shared/dataset_tools/physical_card_identity.py` accepts only that exact
stem and returns the six-digit physical-card ID plus side/face. Dense sidecar
save derives the ID for matching names and refuses a filename/face-selector
conflict. Legacy/nonmatching names remain usable and retain a null ID; no
identity is guessed. Reviewed-mask export also derives the ID for matching
legacy sidecars and rejects conflicting stored IDs/faces. Front-only cards
are valid; no back is required. The deterministic splitter is now integrated
into reviewed dual-contour export. When split preconditions are met, the
export includes split_manifest.json and dataset_contract.json; otherwise the
contract records the exact blocking reason and the export remains useful as
ground truth but is not training-ready. Existing corpus filenames have not
been renamed or assumed to match this convention.

 
## 2026-12-11 — Phoenix trainer, dataset handoff and interruption recovery synchronization

Reviewed against PR #6 head `36f6851e60864e36300fa521d65e8ef98012fcbc`.

### Phoenix trainer/dashboard implementation

The current source now contains a dedicated `DualContourUNetTrainer`, registered under exact model key `dual_contour_unet`. It is distinct from the existing RGB+normal photometric U-Net: input is RGB (3 channels), target is two independent binary masks (physical outer card and printed graphic). The trainer validates the dual-contour dataset contract, source-image hashes and physical-card split integrity; consumes native-resolution images/masks with 512px training patches; reports separate outer/graphic Dice and IoU; selects using validation metrics; and evaluates the held-out test split after training, without using test data for model selection. Queue preflight requires the exact model key, valid contract and nonempty splits. Unsupported pairings remain explicit errors.

Phoenix's operator workspace has dedicated Overview, Analytics, Hardware, Console and Results tabs. Current source provides live phase and batch reporting, loss/throughput, overall progress and approximate training ETA, AMD sensor tiles, per-run hardware telemetry history, detailed trainer logs and an independent read-only results viewer. Queue owns scheduling/lifecycle; trainer owns execution and detailed monitoring.

Operator native ROCm evidence already recorded in HANDOFF:
- BF16 five-epoch dual-contour run completed on RX 7900 XTX / ROCm 7.2. Held-out mean Dice 0.8897429 (outer 0.9181353, graphic 0.8613505), five test images.
- Separate FP16 five-epoch repeat run completed; held-out mean Dice 0.9295736 (outer 0.9531970, graphic 0.9059502), five test images.
These are different non-controlled runs; no precision-only conclusion is supported. Operator inspected the redesigned Monitor and Results views and reported the Monitor looked good and Results was useful. An earlier Analytics view had an empty graph after three epochs; chart population remains a focused native verification item.

### Dataset Studio dual-contour workflow

The active PR #6 source now separates preparation, preview, review, final export and Phoenix publication:
1. Labels import/conversion prepares immutable `dual_contour_v1` sidecars from matching proposals/images, preserving exact source vertices and provenance.
2. A separate explicit action generates native-resolution preview masks. These are visual aids only and do not attest ground truth.
3. Verification presents prepared contours and preview masks; explicit review of both contours creates immutable SHA-bound `annotation_review_v1` receipts.
4. Export/Analysis produces the final reviewed dataset: two native-resolution binary masks per image, two COCO polygon instances, image copies and provenance. A deterministic physical-card grouped train/validation/test split is included only when identity and minimum-card requirements are met.
5. Dataset Studio stages a separate dataset copy to Phoenix pending only when the contract is training-ready.

The six-digit physical-card identity convention is `NNNNNN_a` (front) / `NNNNNN_b` (back); sides of one card remain grouped. Front-only cards are valid. Missing/ambiguous identity or fewer than three physical cards blocks a three-way split. No source corpus rename or deletion is authorized.

Importing 50 images and 50 proposals does not automatically create the two masks: the preview action is explicit, and preview masks are not the final reviewed training export. The operator's real-corpus processing remains unverified until the explicit workflow is run and counts/logs/artifacts are inspected.

### Interruption and recovery state

Cooperative pause/stop, epoch-boundary interruption checkpoint creation, history persistence, interrupted terminal directory publication and queue startup reconciliation are implemented. Interrupted dual-contour runs skip held-out evaluation. At commits `1e14fb8` and `ce17a1e`, resume compatibility validation was added before state restoration, with AST tests for restore ordering and rejection of checkpoints lacking saved config. Critical checks include optimizer/schedule, dimensions, precision/channels, model identity, accumulation/clipping, seed/determinism and epoch schedule.

Still not implemented: queue-driven continuation creation from an interrupted run, original best-checkpoint carry-forward into the new run, recovery lineage/provenance, and end-to-end/native ROCm resume acceptance. See ADR 0027. Do not label resume ready.

### Latest CI checkpoint

At PR #6 head `36f6851`, all five required workflow families passed: Annotation Integrity (48926303323), Dataset Integrity (48926303234), Phoenix Dataset Handoff (48926303232), Phoenix Foundation (48926303235), and Project Memory Integrity (48926303242). This is CI/source evidence, not native GUI or real-corpus acceptance.
