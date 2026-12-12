# NEW SESSION START HERE — TruScore active project state
**Reviewed: 2026-12-12.**
Repository: `trulydifficult/TruScoreGradingSystem`
Active work: **PR #6**, draft/open, branch `feature/annotation-dense-contour-canvas`.
Latest reviewed head: `7ca5e24a06d8bc65a09cec3c639186018e76956d`.
PR: https://github.com/trulydifficult/TruScoreGradingSystem/pull/6
This is the sole live continuation snapshot. Read it before older dated
notes. Current source and latest CI on the active PR branch override stale
implementation-status statements in historical audits. Do not merge old
plans into the current backlog without checking source first.

## Immediate objective — native Phoenix checkpoint recovery acceptance

The queue-driven continuation workflow is now **implemented in source** for
the dedicated RGB dual-contour trainer. The next task is to validate it on the
operator's native RX 7900 XTX / ROCm workstation, not to recreate it.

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
Studio Verification work. Latest reviewed head `7ca5e24` has all five
required GitHub Actions workflow families green:
- Annotation Integrity — run 708
- Dataset Integrity — run 553
- Phoenix Dataset Handoff — run 425
- Phoenix Foundation — run 793
- Project Memory Integrity — run 587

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
**Real-corpus caveat:** the operator's imported 50-image/50-proposal batch is
not verified as converted, previewed, reviewed or exported until the explicit
actions are run and generated counts, logs and artifacts are inspected.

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
Read [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md),
[PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md), [PROJECT_MISSION.md](PROJECT_MISSION.md),
[PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md), [CURRENT_STATE.md](CURRENT_STATE.md),
[REFACTOR_STATUS.md](REFACTOR_STATUS.md), relevant ADRs and owner audits.
Use HANDOFF.md as append-only history and CODE_ARCHAEOLOGY.md before replacing
behavior. Inspect current `src/`, tests, duplicate/legacy/Checkplz
implementations and Git history before substantial code changes. Current
source and verified runtime outrank stale documentation.

Preserve user data and artifacts. Do not rename/delete existing datasets or
checkpoints. No fabricated metrics or success. CI, headless tests, native Qt,
native ROCm execution and model-quality acceptance are separate evidence
tiers. Update project brain after every substantial development slice; keep
this file the single bounded active handoff.
