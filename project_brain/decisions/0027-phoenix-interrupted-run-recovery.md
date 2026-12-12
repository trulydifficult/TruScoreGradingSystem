# ADR 0027 — Phoenix interrupted-run recovery and immutable continuation

- **Status:** Accepted direction; implementation in progress
- **Date:** 2026-12-11
- **Scope:** Phoenix Queue, BaseTrainer checkpoint restore, run provenance
- **Active branch:** `feature/annotation-dense-contour-canvas` (PR #6)
- **Related:** ADR 0001 (Phoenix foundation), ADR 0002 (common runtime),
  ADR 0003 (run provenance), ADR 0004 (queue operations), ADR 0005
  (observability/atomic IPC), ADR 0010 (authoritative memory/evidence)

## Context

Phoenix now supports cooperative pause/stop at safe epoch boundaries,
persists an interruption checkpoint and training history, publishes an
interrupted run separately from completed/failed runs, and reconciles
interrupted terminal jobs when the queue restarts.

The base trainer also has a strict resume compatibility gate. It loads a
checkpoint on CPU, validates its saved training configuration before
restoring model/optimizer/scheduler state, and rejects checkpoints without
saved configuration. Regression tests guard validation-before-restore and
missing-config rejection.

These changes make interruption observable and establish a safety preflight.
They do **not** yet provide queue-driven continuation. The existing
"Create New Training Run" action creates a fresh run from dataset/config; it
must not be presented as checkpoint resume.

## Decision

Implement resume as a **new immutable continuation run** owned and dispatched
by the existing Phoenix Queue. The interrupted run is the parent record and
remains unchanged. Recovery must never overwrite, rename, move, or delete the
parent run, its checkpoints, its history, its logs, or its dataset.

A continuation is eligible only when all required source artifacts and
provenance can be validated. If any required element is missing, ambiguous,
corrupt, or incompatible, fail explicitly and leave the original run intact.

## Required invariants

1. **Distinct run identity.** Every continuation receives a new UUID-backed
   run directory and new run ID. Never reuse the parent output directory.
2. **Parent preservation.** The interrupted parent remains readable and
   byte-for-byte unchanged by continuation preparation/dispatch.
3. **Checkpoint identity.** Record the exact parent checkpoint path and
   SHA-256 digest used for recovery. Reject a digest mismatch.
4. **Compatibility before mutation.** Validate the complete saved/resolved
   training contract before loading model, optimizer, scheduler, scaler or
   other mutable training state.
5. **Complete state.** Restore model weights, optimizer, scheduler, precision
   scaler/runtime state, RNG state, completed epoch, metric history and
   early-stopping state when present and required by the trainer contract.
   Do not silently reset unavailable state.
6. **Best-model continuity.** The parent's best validation checkpoint is
   distinct from its latest interruption checkpoint. Preserve the best
   checkpoint in the continuation's artifact lineage and initialize best
   metric/model-selection state consistently. Never replace a better parent
   best model with the interruption checkpoint merely because it is newer.
7. **Epoch semantics.** Resume at the first epoch not completed by the parent.
   Do not repeat or skip an epoch. Preserve history and ensure the next
   scheduler/early-stopping transition is consistent with saved state.
8. **Provenance lineage.** The child manifest records parent run ID, parent
   run directory, checkpoint relative path and digest, continuation run ID,
   recovery timestamp, saved and resolved config identity, and software/Git
   provenance. The parent is not rewritten to add child state; lineage can
   be discovered from child records or a separate append-only queue event.
9. **Atomic publication.** Stage continuation files in a hidden sibling
   directory, validate the staged job, then atomically publish to pending.
   Failed staging is cleaned up without modifying the parent or dataset.
10. **Queue ownership.** Queue owns eligibility, UI action, approval,
    staging, lifecycle and lineage events. The trainer owns checkpoint
    deserialization and state restoration. Do not create a second queue or
    duplicate restore implementation.
11. **Explicit failure.** Unsupported trainer types, legacy checkpoints
    without config, missing optimizer/scheduler/RNG state where required,
    incompatible settings, invalid hashes and missing artifacts must produce
    actionable errors. No silent fresh-run fallback.
12. **Data safety.** Never mutate the source training dataset, reviewed masks,
    annotations, or original run artifacts during recovery.

## Compatibility contract

The current `BaseTrainer.validate_resume_compatibility()` checks optimizer,
learning rate, weight decay, scheduler, batch/image size, precision,
input/target channels, model identity, gradient accumulation/clipping,
deterministic seed and epoch schedule. Keep this as the single shared
compatibility owner and extend it only when a concrete trainer requires
additional state. Trainer-specific state must be validated through an
explicit extension point rather than a second unrelated policy.

A compatibility decision must include both the saved checkpoint config and
the exact resolved child configuration. Any permitted difference (for
example, an explicitly supported extension to the target epoch count) must
be documented and tested; do not weaken comparisons by omitting a field
without a deliberate decision.

## User experience

Interrupted jobs should expose a dedicated **Resume Interrupted Run**
action only when the checkpoint and manifest pass preflight. It is distinct
from **Create New Training Run** and **Open Training Results**. Show the
parent run identity and the checkpoint/epoch to be continued. Require the
same explicit configuration approval used for normal queue dispatch when
any continuation settings are operator-editable. Do not offer resume for
completed/failed runs unless a separate, deliberate policy is adopted.

## Verification gates

### Source/CI
- Compatibility tests for every critical field and missing/corrupt state.
- Validation is proven to happen before any mutable state restore.
- Parent directory and all parent artifact hashes are unchanged after
  successful and failed staging.
- New child ID/path is unique under repeated clicks and retries.
- Best checkpoint remains preserved and model-selection state is continuous.
- Epoch/history/scheduler/RNG/early-stopping continuity is covered.
- Queue startup reconciliation and interrupted-job actions remain correct.
- All five required CI workflow families pass.

### Native ROCm acceptance
Using the normal TruScore entrypoint and existing operator workstation:
1. Start a real supported dual-contour training run.
2. Request cooperative stop after a completed epoch and verify interrupted
   checkpoint/history/manifest are persisted.
3. Close/restart the application and confirm the queue reconciles the parent.
4. Resume through the queue action into a new child run.
5. Confirm the parent remains intact and child lineage/checkpoint hash match.
6. Confirm epoch, optimizer/scheduler/scaler, RNG and history continue.
7. Complete training, inspect validation-selected best model and held-out
   test report, and open both parent and child results independently.

A native smoke test that merely loads model weights is not sufficient.

## Current implementation status at adoption

Implemented in source:
- Cooperative epoch-boundary pause/stop.
- Interruption checkpoint and history publication.
- Separate interrupted terminal state and queue startup reconciliation.
- No held-out test evaluation on interrupted dual-contour runs.
- CPU checkpoint deserialization.
- Strict compatibility validation before state restore.
- AST regression tests for restore ordering and missing saved config.

Not yet implemented or verified:
- Queue-driven continuation creation and approval.
- Immutable child staging/publication.
- Parent best-checkpoint preservation in child lineage.
- Full recovery manifest/lineage and checkpoint digest.
- Complete state/epoch/history continuity tests.
- End-to-end restart-and-resume on native ROCm.

Until every relevant gate passes, Phoenix checkpoint resume remains
**IN PROGRESS / NOT RESUME-READY**.


## 2026-12-12 — Implementation progress update (PR #6)

The accepted direction now has a substantial source implementation for the
dedicated `dual_contour_unet` route:

- Queue-owned **Resume Interrupted Run** action, distinct from fresh-run
  cloning; only eligible interrupted dual-contour runs are offered.
- `resume_run.py` validates parent run identity/status, manifest and resolved
  config agreement, dataset fingerprint, reviewed training-ready contract,
  required artifact inventory, checkpoint schema v2 and SHA-256 digests.
- Continuation dataset is staged under a new UUID in a hidden sibling folder,
  validated, then atomically published to pending. Parent dataset/run/checkpoints
  remain unchanged. Inherited resolved settings are locked in the UI.
- Isolated worker revalidates the request and copies parent best-validation
  and optional early-stop artifacts into the child run.
- RunRecorder stores parent/child lineage, checkpoint digest, parent source
  revision, recovery timestamp and child resolved-config digest in
  `recovery.json` and the child `run.json`.
- Checkpoint schema v2 and BaseTrainer preflight validate model shapes,
  optimizer groups/state tensor shapes, scheduler, runtime scaler, RNG,
  metric history, early stopping and trainer-specific state before mutation.
- DualContourUNetTrainer persists/restores the DataLoader generator state.
  Old checkpoint schemas are rejected explicitly.

Tests cover immutable staging, parent preservation, digest/schema rejection,
unique child IDs, queue/worker integration, restore ordering, DataLoader
generator state and manifest lineage. All five required PR #6 CI workflows
passed at source head `7ca5e24` (see SESSION_START.md).

**Status remains IN PROGRESS / NOT NATIVE-ACCEPTED.** The next required gate
is a fresh schema-v2 native ROCm run interrupted after a completed epoch,
application/queue restart, queue-driven continuation, parent artifact hash
comparison, state/epoch continuity and successful completion/held-out test.
Do not claim resume ready until that full test passes.
