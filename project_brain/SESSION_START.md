# NEW SESSION START HERE — TruScore active project state
**Reviewed: 2026-12-12.**
Repository: `trulydifficult/TruScoreGradingSystem`
Active work: **PR #6**, draft/open, branch `feature/annotation-dense-contour-canvas`.
Latest fully verified source checkpoint: `dc963cca25f36df194be74d9ecfdb893eabd7290` (subsequent commits synchronize project memory).
PR: https://github.com/trulydifficult/TruScoreGradingSystem/pull/6
This is the sole live continuation snapshot. Read it before older dated
notes. Current source and latest CI on the active PR branch override stale
implementation-status statements in historical audits. Do not merge old
plans into the current backlog without checking source first.

## Operator-confirmed model strategy and immediate scope — 2026-12-11

This section records the operator's clarification and supersedes any reading of
older candidate-model research as a reason to pause the current implementation
or jump directly to a presumed final architecture.

### Initial model: High-Resolution RGB Dual-Contour U-Net

The immediate model is the existing dedicated high-resolution RGB
`dual_contour_unet` trainer: three-channel RGB input and two independent
outer-card / printed-graphic binary mask outputs. It is deliberately the
first foundation model, not a claim that U-Net is the eventual best model.

The first full-corpus training target is **524 sports-card images, fronts
only**. This is the operator-confirmed target corpus and scope. It is not a
claim that all 524 records have already passed conversion, human review,
mask export, split validation or Phoenix preflight. Those steps must be
verified from actual artifacts and counts before dispatch.

The initial model has two practical jobs:
1. Establish a real end-to-end dataset → Phoenix queue → GPU training →
   checkpoints/results workflow using a meaningful corpus.
2. Once validated and integrated, provide better initial outer/graphic
   border proposals in Annotation Studio, reducing manual annotation effort
   as the reviewed corpus grows.

It is an introductory/bootstrap model whose value is measured by actual
training, useful proposal quality and a repeatable foundation. It is not the
final model-selection decision. Detectron2/PointRend remains a likely
candidate for later comparison, alongside other suitable model families.
No architecture is preselected as the winner; compare candidates on the same
reviewed held-out data and task-relevant boundary/geometry metrics.

Front-only is intentional for this first training milestone. Back-side
coverage and year/set diversity are later data-expansion requirements; do
not block the initial front-only model by silently broadening this milestone.

### Separate 24-station measurement model

Border segmentation and centering measurement are separate model
responsibilities and separate pipeline stages.

- The border model predicts the two independent contours.
- A second, separately trained/modelled measurement component will consume
  those contours and measure border-to-border distances at 24 stations:
  top 5, bottom 5, left 7, right 7. It will report the measurements and
  derived centering/skew evidence.
- Do not fold measurement into the first segmentation trainer or claim that
  two mask outputs alone provide validated 24-station accuracy.
- Full-side station geometry, physical reference tests and approved error
  thresholds remain their own acceptance work.

### Modular pipeline and Guru direction

Each grading function is a specialized, independently versioned component
with explicit inputs/outputs and provenance. The grading pipeline must allow
individual models/stages to be replaced, reordered where contract-compatible,
and compared without rewriting the entire pipeline. Annotation, dataset and
Phoenix support must be added deliberately for each new model/task; model
families are not automatically supported because they appear in a picker or
research document.

Guru is a multi-model orchestration/reasoning layer that synthesizes
specialized outputs and other evidence, not one monolithic model. The
operator supplied [R-Zero](https://github.com/Chengsong-Huang/R-Zero) as an
architectural inspiration/reference for this direction. This is inspiration,
not a specification to clone and not evidence of any R-Zero implementation
inside TruScore.

### Focus rule

Make progress through verified deliverables, not speculative expansion.
For the current milestone, keep work focused on preparing the 524 front-only
samples through the existing reviewed dual-contour workflow, publishing a
valid training-ready export to Phoenix, and completing the first meaningful
RGB dual-contour training run. Do not introduce Detectron2/PointRend,
measurement-model implementation, photometric-stereo integration, Guru
orchestration or additional model families into this milestone.

The queue-driven recovery implementation already exists in source and has
its own remaining native acceptance gate (below). Do not confuse recovery
source implementation with native acceptance, and do not jeopardize the
first full-corpus training job merely to demonstrate recovery; use a
deliberately selected fresh schema-v2 run for that test when appropriate.

## Immediate objective — first full 524-card front-only RGB dual-contour training

The current delivery objective is the first meaningful full-corpus run, not
another model-family design exercise. Follow ADR 0028. First establish the
actual 524-image front-only corpus counts and readiness through Labels,
Verification, Export/Analysis and Phoenix preflight; then run the existing
`dual_contour_unet` on the native RX 7900 XTX/ROCm workstation. Do not call
the target corpus ready until reviewed records, both masks, split manifests,
source hashes and the pending job are inspected. Preserve the existing
recovery source implementation; its native acceptance remains a separate
gate and should use a deliberately selected fresh schema-v2 run.

## Immediate objective — native Phoenix checkpoint recovery acceptance
The queue-driven continuation workflow is now **implemented in source** for the dedicated RGB dual-contour trainer. The next task is native RX 7900 XTX / ROCm acceptance, not recreating it.
The current code provides:
- Queue-owned **Resume Interrupted Run**, distinct from fresh
  **Create New Training Run**. It is offered only for eligible interrupted
  `dual_contour_unet` jobs.
- `resume_run.py` validates the interrupted parent run/manifest, resolved
  config, dataset structure fingerprint, reviewed dual-contour contract,
  checkpoint/best-checkpoint presence and SHA-256, then atomically stages a
  separate UUID-backed pending dataset copy.
- The original interrupted dataset, run directory and checkpoints are never
  moved, overwritten or edited by continuation preparation.
- The continuation inherits and locks the parent's resolved/approved settings.
  Unsupported or modified provenance fails explicitly.
- The isolated trainer worker revalidates the request, copies the parent's
  best validation checkpoint and optional early-stopping best weights into
  the new run, and writes parent/child lineage in `recovery.json` and the
  child `run.json`, including checkpoint/config digests and source revision.
- Shared checkpoint schema version 2 includes scheduler type, scaler/runtime,
  RNG, metric history and trainer-specific state. BaseTrainer validates
  compatibility and checkpoint structure before restoring mutable state.
- DualContourUNetTrainer persists/restores its DataLoader generator state so
  next-epoch shuffling and worker seeds continue from the saved sequence.
- Model, optimizer parameter groups/state tensor shapes, scheduler, runtime
  scaler, RNG, early-stopping settings/state and trainer-specific state are
  preflighted. CPU checkpoint deserialization preserves CPU RNG tensors.
- Old checkpoint schemas are rejected explicitly. A schema-1/legacy
  interrupted checkpoint is not eligible; generate a fresh schema-2 run
  before testing resume.
Key source owners:
- `src/modules/phoenix_trainer/resume_run.py`
- `src/modules/phoenix_trainer/trainers/base_trainer.py`
- `src/modules/phoenix_trainer/trainers/dual_contour_unet_trainer.py`
- `src/modules/phoenix_trainer/training_runtime.py`
- `src/modules/phoenix_trainer/phoenix_training_queue_standalone.py`
- `src/modules/phoenix_trainer/phoenix_trainer_dpg.py`
- `src/modules/phoenix_trainer/run_artifacts.py`

### Next native acceptance sequence
1. Start a fresh, approved dual-contour training job under current code
   (schema version 2). Do not use an old interrupted checkpoint.
2. Request Stop after at least one completed epoch. Verify parent
   `interrupted_model.pth`, `best_model.pth`, `training_history.json`,
   optional `best_model_early_stop.pth`, `run.json` and
   `training_run.json`.
3. Close/restart the application. Confirm queue reconciliation restores the
   parent as interrupted and its Resume action remains available.
4. Select **Resume Interrupted Run**. Confirm a new UUID-backed pending job
   appears with inherited locked settings. Start it through the normal queue.
5. Confirm child run has a new run ID and `lineage.parent_run_id` references
   the parent. Verify parent dataset/run/checkpoint hashes are unchanged.
6. Confirm training resumes at the next epoch, with optimizer, scheduler,
   FP16 scaler when applicable, RNG, DataLoader generator, metrics history,
   early-stopping patience and best-model continuity.
7. Let the continuation finish. Inspect child best/final checkpoints,
   combined `training_history.json`, held-out test metrics, both parent and
   child results, and queue lifecycle. Repeat an interruption on a child if
   practical to verify multi-generation lineage.
Do not claim native resume is accepted until this end-to-end test passes.
CI/headless tests are not native ROCm recovery evidence.
See [ADR 0027](decisions/0027-phoenix-interrupted-run-recovery.md).

## Current verified project state
### PR #6 and CI
PR #6 remains open/draft, stacked on PR #5, PR #4 and the accepted Dataset
Studio Verification work. Latest reviewed head `dc963cc` has all five
required GitHub Actions workflow families green:
- Annotation Integrity — run 721
- Dataset Integrity — run 566
- Phoenix Dataset Handoff — run 438
- Phoenix Foundation — run 806
- Project Memory Integrity — run 600
Phoenix Foundation covers compile, unit tests and application smoke launches.
The new recovery tests cover immutable staging, parent preservation, digest
mismatch, unsupported parent state/schema, queue action ownership, worker
preflight, checkpoint restore ordering, DataLoader generator state and
run-manifest lineage. This is source/CI evidence, not native ROCm acceptance.

### Dataset Studio / dual-contour workflow
The operator workflow remains deliberately simple:
- Original Quad is the normal Annotation Studio path: inspect two borders,
  adjust four corners when needed, press Space to save/export and advance.
  Dense vertex editing is opt-in for exceptional/irregular borders.
- Labels import/conversion prepares immutable `dual_contour_v1` sidecars;
  it preserves original vertices and does not invent curvature or approve.
- Native-resolution outer/graphic mask previews are a separate explicit
  Labels action. Preview masks are visual aids, not reviewed ground truth.
- Verification explicitly reviews both contours and creates SHA-bound
  immutable `annotation_review_v1` receipts.
- Export/Analysis creates the actual reviewed dataset: two native-resolution
  binary masks, two COCO polygon instances per image, provenance and a
  physical-card-grouped train/validation/test split when eligible.
- Dataset Studio stages a separate copy to Phoenix only when training-ready.
Six-digit physical-card identity is `NNNNNN_a` front / `NNNNNN_b` back.
Both sides stay in one split; front-only is valid. Ambiguous identity or fewer
than three distinct physical cards blocks a three-way split. No corpus rename,
cleanup or data deletion is authorized.
**Real-corpus caveat:** the imported 50-image/50-proposal batch is unverified until explicit conversion, preview, review and export are run and counts/logs/artifacts inspected.

### Dedicated dual-contour trainer and native run evidence
`DualContourUNetTrainer` is registered under exact key `dual_contour_unet`.
It consumes RGB (3 channels) and predicts two independent binary masks.
It validates contract, physical-card split and image hashes; trains on
native-resolution data using 512px patches; reports per-contour Dice/IoU;
selects by validation and evaluates held-out test data after training.
It is separate from the RGB+normal photometric U-Net. Unsupported task/model
pairings fail explicitly.
Prior native RX 7900 XTX / ROCm 7.2 runs recorded in HANDOFF:
- BF16, five epochs: held-out mean Dice 0.8897429.
- Separate FP16 repeat, five epochs: held-out mean Dice 0.9295736.
These are separate non-controlled runs, not a precision comparison or
production quality acceptance. The Monitor and Results workspace were
operator-reviewed; Analytics chart population still needs focused checking.

### Phoenix queue, dashboard and interruption
Queue owns scheduling/lifecycle; isolated trainer worker owns execution.
Source includes approved job configuration, run manifests, live batch/loss/
throughput/progress/phase/ETA, AMD telemetry, per-run telemetry history,
Overview/Analytics/Hardware/Console/Results tabs and a read-only results view.
Cooperative pause/stop occurs at epoch boundaries; interrupted runs are
published separately and reconciled on queue startup. Interrupted dual-
contour jobs skip held-out test evaluation.
Checkpoint schema v2 is the only eligible recovery format. Compatibility
checks include optimizer/scheduler, batch/image size, precision/channels,
model/task identity, accumulation/clipping, deterministic seed/epoch
schedule, device/worker count, early-stopping policy and monitor metric.
Best validation and early-stop weights are carried into the child run;
latest interruption state remains separate. Full native recovery is pending.

## Historical evidence retained
Earlier Phoenix foundation work began on `refactor/phoenix-foundation`;
that branch name is historical, not the current PR #6 branch. Earlier
snapshots are archived in
[history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md](history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md).
The card094 fixture (`20b5df6`) is serialization evidence, not pixel-level
truth; proposal records with `segmentation_ground_truth=false` are not masks.
See [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md)
for the dated handoff audit and current PR #6 superseding addendum.

## Annotation Studio operator workflow
Keep the simple quad-first workflow. Preserve four-corner editing, magnifier,
Space-bar export, label-first import and saved-card revisit. Dense editing
remains optional. Completion retains the final card/magnifier; duplicate
Space export is blocked while Previous remains available. Border Detection
diagnostics stay in their own log file, never the application CLI.

## NEXT tasks / current open gates
1. Native ROCm interruption → application restart → queue continuation test
   using a fresh schema-v2 dual-contour run (ADR 0027).
2. Native Qt acceptance of Labels → Verification → Export/Analysis and the
   operator's real-corpus conversion/review/export; inspect counts and logs.
3. Confirm Analytics charts populate from actual live and historical metrics.
4. Confirm queue/trainer process handoff, telemetry, historical results and
   sequential unattended queue lifecycle on the native workstation.
5. Continue 24-station geometry and held-out boundary/station benchmark before
   making precision/centering quality claims.
6. Keep photometric stereo a separate modality and trainer/data contract.

## Required startup and engineering protocol
Read [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md), [PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md), [PROJECT_MISSION.md](PROJECT_MISSION.md), [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md), [CURRENT_STATE.md](CURRENT_STATE.md), [REFACTOR_STATUS.md](REFACTOR_STATUS.md), relevant ADRs and owner audits.
Use HANDOFF.md as append-only history and CODE_ARCHAEOLOGY.md before replacing
behavior. Inspect current `src/`, tests, duplicate/legacy/Checkplz
implementations and Git history before substantial code changes. Current
source and verified runtime outrank stale documentation.
Preserve user data and artifacts. Do not rename/delete existing datasets or
checkpoints. No fabricated metrics or success. CI, headless tests, native Qt,
native ROCm execution and model-quality acceptance are separate evidence
tiers. Update project brain after every substantial development slice; keep
this file the single bounded active handoff.
