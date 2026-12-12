# NEW SESSION START HERE — TruScore active project state
**Reviewed: 2026-12-11 (UTC evidence through 2026-12-12 03:39).**
Repository: `trulydifficult/TruScoreGradingSystem`
Active work: **PR #6**, draft/open, branch `feature/annotation-dense-contour-canvas`.
Latest reviewed head: `36f6851e60864e36300fa521d65e8ef98012fcbc`.
PR: https://github.com/trulydifficult/TruScoreGradingSystem/pull/6
This is the sole live continuation snapshot. Read it before older dated
notes. The latest source and CI on the active PR branch override older
statements in audit histories. Do not merge historical plans into the
current backlog without checking whether they have since been implemented.

## Immediate objective — Phoenix safe checkpoint continuation
The current next milestone is **queue-driven recovery of interrupted Phoenix
training**, not initial trainer creation and not generic "start over".
The current source already supports cooperative pause/stop, epoch-boundary
interruption, writing `interrupted_model.pth` and `training_history.json`,
publishing an interrupted run separately from completed/failed runs, and
recovering interrupted terminal jobs during queue startup reconciliation.
The latest source also rejects unsafe checkpoint resumes before state restore:
`BaseTrainer.validate_resume_compatibility()` compares saved training
configuration and rejects checkpoints without a saved config. The checkpoint
is deserialized on CPU before model/optimizer/scheduler state restoration.
**Not implemented / not accepted yet:** a queue action that creates an
independent continuation from an interrupted run; safe copying/preservation of
the original best validation checkpoint into the continuation; explicit
recovery lineage/provenance; end-to-end interruption → application/queue
restart → continuation; and native ROCm resume acceptance. Do not describe
Resume as ready. Do not confuse the existing "Create New Training Run" action
(which clones a dataset/config for a fresh run) with checkpoint continuation.
Next implementation sequence:
1. Audit checkpoint contents, epoch semantics, early-stopping state, history,
   original best checkpoint and recorder manifest as one recovery contract.
2. Add a queue-owned "Resume Interrupted Run" action only for compatible
   interrupted runs with a valid interruption checkpoint and complete
   provenance. Keep "Create New Training Run" separate.
3. Create a new UUID-backed continuation run directory; never mutate or move
   the original interrupted run, source dataset, checkpoints or results.
4. Carry the original best validation checkpoint forward safely, keeping
   "best so far" distinct from "latest interruption state".
5. Restore model, optimizer, scheduler, scaler/precision, RNG, epoch/history
   and early-stopping state. Validate before restoring any mutable state.
6. Record original run ID, continuation run ID, checkpoint path/hash,
   resolved configuration, parent lineage and recovery timestamp.
7. Test failure paths and duplicate/repeated recovery; then perform a real
   ROCm interruption/restart/continuation test and inspect both run records.
See [ADR 0027](decisions/0027-phoenix-interrupted-run-recovery.md).

## Current verified project state

### PR #6 / dual-contour dataset workflow
PR #6 remains open and draft on `feature/annotation-dense-contour-canvas`.
It is stacked on PR #5, PR #4 and the accepted Dataset Studio Verification
work. Latest head `36f6851` has all five required GitHub Actions workflow
families green:
- Annotation Integrity — run 48926303323
- Dataset Integrity — run 48926303234
- Phoenix Dataset Handoff — run 48926303232
- Phoenix Foundation — run 48926303235
- Project Memory Integrity — run 48926303242
CI proves the covered source contracts, not native Qt acceptance or
processing of the operator's full real corpus.
The intended operator path is deliberately simple:
- **Original Quad** remains the normal Annotation Studio path: inspect two
  borders, adjust four corners when needed, press Space to save/export and
  advance. Dense vertex editing is opt-in for exceptional/irregular borders.
- Labels import and matching proposal conversion prepare immutable
  `dual_contour_v1` sidecars. The four original vertices are preserved;
  conversion does not invent curvature or mark the sidecar reviewed.
- Generating native-resolution outer/graphic mask **previews** is a separate,
  explicit Labels action. Preview masks are visual aids only: they do not
  create review receipts, segmentation ground truth or training readiness.
- Verification displays source contours and saved previews. Explicit review
  of both contours creates a SHA-bound immutable `annotation_review_v1`
  receipt.
- Export/Analysis creates the actual reviewed segmentation dataset: two
  native-resolution binary masks, two COCO polygon instances per image,
  source image copies, provenance manifests and (when eligible) a
  physical-card-grouped train/validation/test split.
- Dataset Studio publishes a separate staged copy to Phoenix pending only
  when the export contract is genuinely training-ready. Existing source
  annotations and reviewed export remain untouched.
The six-digit physical-card filename convention is `NNNNNN_a` for front
and `NNNNNN_b` for back. Front-only cards are valid; both sides of one card
must remain in one split. Missing/ambiguous identity or fewer than three
distinct physical cards blocks a valid three-way split. No corpus rename,
cleanup or data deletion is authorized.
**Real-corpus caveat:** do not claim the operator's imported 50-image /
50-proposal batch has been converted, previewed, reviewed or exported until
the operator runs the explicit actions and the generated counts, logs and
artifacts are inspected. Import alone does not create the two masks.

### Dedicated dual-contour trainer
A concrete `DualContourUNetTrainer` is registered under the exact
`dual_contour_unet` model key. It is not the existing photometric U-Net:
it consumes RGB (3 channels) and predicts two independent binary masks
(outer card and graphic border). It validates the dataset contract, split,
image identity and source hashes; trains from native-resolution images/masks
using 512px patches; reports per-contour Dice/IoU; selects by validation;
and evaluates the held-out test split after training without using test
metrics for model selection. Queue preflight requires the exact model key,
contract and nonempty splits. Unsupported model/task pairings still fail
explicitly; no silent trainer substitution.

### Phoenix queue, trainer UI and results
Implemented source includes GPU capability/precision probing, saved approved
job configuration, separate queue and trainer responsibilities, isolated
worker execution, immutable run identity/provenance, live batch/loss/
throughput/progress/phase reporting, approximate training ETA, AMD telemetry,
per-run telemetry history, dedicated Overview/Analytics/Hardware/Console/
Results tabs and an independent read-only results viewer. Queue owns
scheduling and lifecycle; the trainer owns detailed live execution and logs.
Operator workstation evidence includes actual RX 7900 XTX / ROCm 7.2
dual-contour runs and visual inspection of the redesigned monitor/results
workspace. A five-epoch BF16 run completed with held-out mean Dice
0.8897429 (outer 0.9181353, graphic 0.8613505); a separate five-epoch FP16
repeat run completed with held-out mean Dice 0.9295736 (outer 0.9531970,
graphic 0.9059502). These are distinct non-controlled runs; do not attribute
their metric difference to precision alone. Historical details and run IDs
are in HANDOFF.md. The operator reported the Monitor looked good and the
Results page was useful; an earlier Analytics view showed an empty graph
after three epochs. Do not claim every chart is proven populated by those
screenshots.

### Phoenix interruption and checkpoint safety
Cooperative Pause waits at an epoch boundary; Stop requests interruption
without advancing another epoch. The base trainer writes an interruption
checkpoint only after at least one completed epoch and saves history.
Interrupted runs are moved to a separate terminal directory and are
reconciled after queue restart. Dual-contour training skips held-out test
evaluation on interruption.
At head `1e14fb8`, resume compatibility checks were added before restoring
model/optimizer/scheduler state. Checks include optimizer, learning rate,
weight decay, scheduler, batch/image size, precision, input/target channels,
model identity, accumulation, clipping, deterministic seed and epoch
schedule. Missing saved config is rejected. `ce17a1e` adds AST regression
coverage for restore ordering and missing-config rejection; the current
Phoenix Foundation workflow passes. This is a safety gate, not a complete
resume feature.

## Historical evidence retained
The earlier Phoenix foundation work began on `refactor/phoenix-foundation`;
that branch name is historical, not the current PR #6 branch; earlier snapshots are archived in [history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md](history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md). The card094
fixture (`20b5df6`) remains serialization evidence, not pixel-level truth;
proposal records with `segmentation_ground_truth=false` are not masks.
See [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md)
for the dated handoff audit and its current PR #6 superseding addendum.
## Annotation Studio operator workflow
Keep the simple quad-first workflow. Existing four-corner editing, magnifier,
Space-bar export, label-first import and saved-card revisit are preservation
requirements. Dense editing remains optional. The completion state retains
the final card/magnifier; duplicate Space export is blocked while Previous
remains available. Dedicated Border Detection diagnostics must stay in their
own log file; do not send debug noise to the application CLI.

## NEXT tasks / current open gates (do not silently mark complete)
1. Queue-driven checkpoint continuation and native ROCm resume (highest
   priority; ADR 0027).
2. Native Qt acceptance of PR #6's complete Labels → Verification →
   Export/Analysis flow and conversion/review/export on the operator's real
   corpus; inspect counts and logs.
3. Confirm analytics charts populate from actual live and historical metric
   records; retain honest empty/unavailable states when data is absent.
4. Confirm trainer/queue process handoff, historical results, telemetry and
   sequential queue lifecycle on the native workstation after latest UI
   changes.
5. Continue 24-station geometry audit and held-out boundary/station benchmark
   before any precision/centering quality claim.
6. Photometric stereo remains a separate modality and trainer/data contract;
   do not conflate it with RGB dual-contour segmentation.

## Required startup and engineering protocol
Read [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md),
[PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md), [PROJECT_MISSION.md](PROJECT_MISSION.md),
[PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md), [CURRENT_STATE.md](CURRENT_STATE.md),
[REFACTOR_STATUS.md](REFACTOR_STATUS.md), relevant ADRs and owner audits.
Use HANDOFF.md as append-only history and CODE_ARCHAEOLOGY.md before replacing
existing behavior. Inspect current `src/`, tests, all duplicate/legacy/
Checkplz implementations and Git history before substantial code changes.
Current source and verified runtime outrank stale documentation.
Preserve user data and artifacts. Do not rename/delete existing datasets or
checkpoints. No fabricated metrics or success. CI, headless tests, native Qt
acceptance, native ROCm execution and model-quality acceptance are separate
evidence tiers. Update this project brain immediately after each substantial
development slice; keep this file the single bounded active handoff.
