# TruScoreGradingSystem — Handoff Chronology

> **CURRENT NEW-SESSION START:** Read
> [SESSION_START.md](SESSION_START.md) (bounded active snapshot),
> [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md), and
> [PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md) before old dated entries.
> This file preserves dated evidence and superseded next steps.
> The active continuation is **only** in SESSION_START.md.
> As of 2026-10-19, collision-safe card identity and preservation of
> real annotation fixtures precede final dual-contour supervision,
> Dataset Studio segmentation and Phoenix ROCm training. Older
> Trainer/Queue paragraphs below are retained as dated evidence,
> not necessarily still the next step.

# TruScoreGradingSystem — Historical handoff originally begun 2026-10-13

> The following early "Current Objective" is historical. For current
> status read [SESSION_START.md](SESSION_START.md) before proceeding.

Historical initial entry: 2026-10-13

## Current Objective

Stabilize and refactor Phoenix Trainer first, then align Dataset Studio so production model training can begin while the wider enterprise refactor continues.

## Completed

- Created a ChatGPT Project dedicated to TruScore refactoring.
- Connected the authoritative GitHub repository.
- Established that `src/` is the current working implementation.
- Confirmed that `project_brain/` describes the intended enterprise refactor architecture.
- Clarified that `Checkplz/` contains intentionally retained older code that may include valuable functionality lost during later rewrites.
- Identified that historical/backup code exists outside `Checkplz/` as well.
- Reviewed the separate `Memoryengine` project and confirmed its core project-state-reconstruction philosophy applies directly to TruScore.
- Performed a preliminary Phoenix Trainer inspection.
- Discovered significant historical photometric-training functionality under `Checkplz/phoenix_tensorzero_training/`.
- Established the need for repository-wide code archaeology before substantial replacement work.

## Important Findings

### Project Memory

The repository must be understandable without relying solely on conversational memory.

Persistent project state should record:

- current implementation
- target architecture
- decisions
- refactor status
- historical-code discoveries
- current handoff state

### Phoenix Trainer

Current Phoenix contains real training implementations but also partial or placeholder behavior.

Known preliminary issues include:

- disconnected advanced-training controls
- inconsistent mixed-precision integration
- inappropriate model substitution/fallback paths
- simulated Detectron2 fallback metrics
- training lifecycle concerns requiring deeper review

No Phoenix refactor has yet been performed.

### Photometric Training

Historical code under `Checkplz/phoenix_tensorzero_training/` contains potentially valuable multi-light photometric training logic.

This must be fully compared with the current implementation before designing replacement functionality.

## No Major Refactor Has Begun Yet

The current work has been architectural/project-memory setup and preliminary repository investigation.

Do not assume existing production behavior has been changed.

## Immediate Next Step

Perform the first formal subsystem audit using the new workflow.

For the selected subsystem:

1. Read relevant `project_brain` documents.
2. Inspect current `src/` implementation.
3. Search the entire repository for duplicates and historical versions.
4. Inspect relevant `Checkplz/` and backup code.
5. Review Git history where useful.
6. Compare implementations.
7. Document findings.
8. Produce a consolidation/refactor plan.
9. Only then begin implementation.

## Recommended First Audit

Phoenix Trainer is a strong candidate because preliminary investigation has already exposed:

- real working training code
- hidden historical functionality
- placeholders
- backend portability requirements
- photometric-training opportunities

However, the final refactoring order should be deliberately chosen before implementation begins.


## Phoenix Work Started — 2026-10-13

The first formal Phoenix audit is complete and recorded in:

`project_brain/PHOENIX_TRAINER_AUDIT.md`

Architecture decision:

`project_brain/decisions/0001-phoenix-trainer-foundation.md`

Active branch:

`refactor/phoenix-foundation`

### First foundation slice

Implemented on the branch:

- one trainer registry/factory for DPG and QueueManager
- explicit unsupported errors instead of unrelated-model substitution
- repaired `epochs` configuration key
- repaired BaseTrainer callback usage from DPG
- repaired invalid SUCCESS logging
- rejection of configuration-only/empty queue entries
- removal of the DPG fail-open placeholder-validation path
- safe completion handling for direct-launch jobs
- Detectron class count aligned to COCO categories
- trainer registry tests
- real accelerator capability probe (ROCm/CUDA identification, real FP32 compute,
  backward/optimizer step, FP16/BF16 capability checks)
- DPG manual callback management and worker-to-main-thread UI event queue
- Phoenix foundation GitHub Actions compile/unit-test workflow

### Verification state

Registry resolution behavior and backend-family identification were independently
exercised.

GitHub Actions run `38490732331` completed successfully, including syntax
compilation of every touched Phoenix module and the Phoenix foundation unit tests.

The remote verification container itself has no outbound DNS, and the GitHub
runner has no RX 7900 XTX/ROCm device. Do not mark the slice VERIFIED until the
runtime smoke test is executed on the production workstation.

### Immediate next work

1. Expand the new hardware probe into the Phoenix training-runtime/backend policy
   with ROCm as the primary production backend.
2. Wire real precision, gradient accumulation/clipping, optimizers, schedulers,
   seeds, checkpoint resume, and metric direction into the common training engine.
3. Add an explicit cancellation/pause job-state contract before enabling the
   existing Pause/Stop controls.
4. Repair ViT, U-Net, then Detectron2 against that engine.
5. Define one versioned Dataset Studio -> Phoenix dataset manifest and validator
   contract.
6. Begin real smoke training on the RX 7900 XTX before expanding experimental
   trainers.


## Runtime Integration Finding — 2026-10-14

End-to-end testing from `run_truscore.py` exposed a regression that isolated
compile/unit tests did not catch: `phoenix_trainer_dpg.py` had lost its top-level
`main()` entrypoint during the first refactor slice, so the spawned trainer
process exited immediately while the queue remained visible.

The entrypoint has been restored and CI now contains an explicit entrypoint test
plus real GUI-process startup smoke tests.

The same investigation confirmed a second architectural regression: the current
standalone queue had stopped launching a separate trainer and was instead
executing training inside `QueueManager` in the queue process. That contradicts
the intended unattended workflow.

The active branch now restores the intended boundary:

```text
run_truscore.py
    -> Phoenix Training Queue process
        -> Phoenix Trainer worker process (one active dataset)
        -> worker exits on terminal result
        -> queue dispatches next pending dataset
```

Queued trainer workers receive `--auto-start --auto-exit`, allowing sequential
AFK training without manual Start clicks between datasets.

User runtime acceptance must always begin from the normal activated environment
and `run_truscore.py`, then navigate through the real UI to the test point.


### Latest verification checkpoint

GitHub Actions run `38518806418` completed successfully after the process-boundary
repairs.

It verifies:

- syntax compilation of touched Phoenix/main-window modules
- Phoenix foundation unit/regression tests
- executable trainer entrypoint
- executable queue entrypoint
- trainer process remains alive through GUI startup under Xvfb
- queue process remains alive through GUI startup under Xvfb

Production acceptance still requires the user's normal end-to-end path:
activated TruScore environment -> `run_truscore.py` -> Phoenix UI -> queue/job
dispatch on the RX 7900 XTX workstation.


## Production Python / GPU Environment — 2026-10-14

The user's actual TruScore environment is Python 3.11.17.

The TruScore environment does not yet contain the AMD/ROCm PyTorch GPU packages.
The working Unsloth ROCm stack is in a separate environment and must not be treated
as proof that Phoenix can currently train on the GPU from the TruScore environment.

Phoenix CI has been changed from Python 3.13 to Python 3.11.17 so the foundation
suite tracks the real application runtime.

Queued workers now return a failed start state and auto-exit if the requested GPU
runtime is unavailable, preventing an unattended queue from hanging forever on an
idle worker.


## End-to-End Runtime Acceptance — 2026-10-14

Verified on the user's normal production path:

```text
activate TruScore environment
-> run_truscore.py
-> navigate to Phoenix Trainer page
-> launch Phoenix Training System
-> Phoenix Training Queue opens successfully
```

This verifies the main-app-to-queue subprocess integration on the production
workstation.

It does NOT yet verify GPU training, queue-to-trainer job dispatch, or model
training. The TruScore Python 3.11.17 environment does not yet contain its own
ROCm/PyTorch GPU stack.


## Phoenix ROCm Backend Verified — 2026-10-14

Verified inside the user's actual TruScore Python 3.11.17 environment:

- PyTorch: 2.13.0+rocm7.2
- torchvision: 0.28.0+rocm7.2
- HIP/ROCm runtime: 7.2.53211
- GPU: AMD Radeon RX 7900 XTX
- VRAM detected: 23.98 GB
- FP32 compute: PASS
- FP16 compute: PASS
- BF16 compute: PASS
- backward pass + optimizer step: PASS
- Phoenix backend probe: READY

The previous `libcaffe2_nvrtc.so` failure was a dynamic-loader path issue, not
a broken ROCm/PyTorch installation. Phoenix now constructs the required loader
environment before launching Trainer workers, and the standalone verifier
re-execs itself with the same runtime environment.

This checkpoint verifies the production accelerator backend itself. It does not
yet verify queue -> trainer dispatch or a real model-training epoch.


## Phoenix ROCm Backend Verified — 2026-10-14

Verified inside the user's actual TruScore Python 3.11.17 environment:

- PyTorch: 2.13.0+rocm7.2
- torchvision: 0.28.0+rocm7.2
- HIP/ROCm runtime: 7.2.53211
- GPU: AMD Radeon RX 7900 XTX
- VRAM detected: 23.98 GB
- FP32 compute: PASS
- FP16 compute: PASS
- BF16 compute: PASS
- backward pass + optimizer step: PASS
- Phoenix backend probe: READY

The previous native-library load failure was a dynamic-loader path issue, not a
broken ROCm/PyTorch installation. Phoenix now constructs the required runtime
library path before launching Trainer workers, and the standalone verifier uses
the same bootstrap behavior.

This checkpoint verifies the production accelerator backend itself. It does not
yet verify queue -> Trainer worker dispatch or a real model-training epoch.


## Phoenix End-to-End GPU Training Accepted — 2026-10-14

The user verified the complete production path from the normal application entrypoint:

```text
run_truscore.py
-> Phoenix Training Queue
-> queued smoke dataset
-> separate Phoenix Trainer worker
-> Vision Transformer training on ROCm / RX 7900 XTX
-> epoch completed
-> checkpoint saved
-> training completed
-> dataset moved to exports/training_queue/completed/
```

Observed runtime messages confirmed:
- Phoenix started Vision Transformer training.
- Guru received epoch/checkpoint/training completion events.
- Phoenix reported training completion for the smoke dataset.
- Phoenix moved the dataset into the completed queue directory.

This is a real training-path acceptance test. The synthetic smoke dataset is only
for pipeline verification; its accuracy is not model-quality evidence.

A non-blocking `Enterprise features not available` warning was traced to an
incorrect `src.modules...` package import in `trainers/base_trainer.py`.
The import was corrected to package-relative Phoenix utility imports so this
warning does not mask actual optional dependency state.


## Phoenix Common Training Runtime — 2026-10-15

Decision: `project_brain/decisions/0002-phoenix-common-training-runtime.md`

A shared conventional PyTorch runtime now owns:

- FP32 / FP16 / BF16 precision selection
- autocast and FP16 GradScaler behavior
- gradient accumulation and final partial-group stepping
- gradient clipping
- deterministic seed setup
- DataLoader worker/generator seeding
- RNG capture/restore
- runtime state serialization and resume compatibility checks

`BaseTrainer` now owns common resumable checkpoint orchestration and metric
direction. Checkpoints preserve model, optimizer, scheduler, scaler/runtime
state, RNG state, metric history, monitored metric/direction, best metric, and
early-stopping counters.

ViT and U-Net are wired to the shared runtime. Detectron2 intentionally remains
outside this conventional epoch runtime until its lifecycle/split repair.

The Phoenix DPG now exposes explicit precision, seed, deterministic mode,
checkpoint interval, and resume checkpoint fields. Old queue manifests that only
contain `mixed_precision` remain compatible.

The next workstation acceptance job is the updated synthetic ViT smoke dataset:
BF16, accumulation=4 over six training batches (forcing a final partial group),
gradient clipping, deterministic seed, and checkpoint_interval=1. A successful
run will validate the new runtime mechanics together. A separate checkpoint
resume acceptance should follow.


### Common-runtime automated verification

GitHub Actions run `38786467474` completed successfully after the common-runtime
changes. It passed:

- Python 3.11.17 setup
- syntax compilation including training_runtime.py, ViT, U-Net, BaseTrainer
- Phoenix foundation/unit/regression tests
- Phoenix Trainer GUI-process smoke launch
- Phoenix Training Queue GUI-process smoke launch

Production verification of the new BF16/accumulation/clipping/checkpoint behavior
remains pending on the RX 7900 XTX.


### Deterministic attention correction — 2026-10-15

During the BF16/common-runtime smoke run, PyTorch emitted a warning that ROCm
Flash Attention backward was using a nondeterministic algorithm. The run could
still validate BF16, accumulation, clipping, and checkpoint plumbing, but it
cannot count as deterministic verification.

Phoenix deterministic mode is now strict:
- fused Flash SDPA disabled
- memory-efficient SDPA disabled
- cuDNN SDPA disabled when exposed
- math SDPA enabled
- torch.use_deterministic_algorithms(True, warn_only=False)

A deterministic run must now use deterministic kernels or fail explicitly.


## Phoenix Training Run Provenance — 2026-10-15

Decision: `project_brain/decisions/0003-phoenix-training-run-provenance.md`

The latest workstation smoke run completed too quickly to provide useful operator
visibility. The user also could not copy the Queue's rendered training config.
This exposed an observability/provenance gap even though the underlying GPU
training path was real.

Implemented:

- unique run ID and unique run directory for every training attempt
- resolved config persisted to `training_config.json`
- dataset provenance persisted to `dataset_manifest.json`
- Python/platform/PyTorch/ROCm/GPU/source-revision snapshot in `environment.json`
- trainer/model identity in `model_config.json`
- epoch metrics appended to `metrics.jsonl`
- readable `run.log`
- terminal `run.json` with status, timestamps, final metrics, artifacts, errors
- `training_run.json` reference travels with completed/failed datasets
- BaseTrainer log callback is now routed into Phoenix CLI/UI and run.log
- batch progress logs include final batch as well as configured intervals
- epoch duration is recorded as a metric
- Queue shows requested config as copyable JSON
- Queue shows completed run summary and resolved config as copyable JSON
- Queue exposes/open/copy run directory

Runs created before this change do not gain these artifacts retroactively.


## Phoenix Persistent Operations Console — 2026-10-15

Decision: `project_brain/decisions/0004-phoenix-queue-operations-console.md`

Production feedback showed that even with immutable per-run provenance, the Queue
still did not provide a persistent operator narrative. Fast workers appeared for
less than a second, exited, and left only a Pending -> Completed status change.
This is insufficient for unattended multi-hour queues.

Implemented:

- Queue is now the persistent operations console across all Trainer workers.
- New durable event stream:
  `exports/training_queue/monitor/queue_events.jsonl`
- Queue window now includes a persistent Operations Monitor with:
  - current state
  - current dataset
  - progress bar
  - epoch/total epochs
  - live metrics
  - chronological event/worker timeline
- Monitor history survives Queue restarts.
- Trainer writes `training_run.json` at run start so Queue can tail the active
  `run.log`, not only inspect a completed run.
- Queue records lifecycle events for:
  - session open/close
  - queue start/stop
  - dataset dispatch
  - worker launch
  - active status/epoch/metrics
  - worker run.log lines
  - completion/failure/unresolved exits
  - queue becoming idle
- Selected dataset details automatically refresh when its status/path changes, so
  a selected Pending job becomes its completed Run Summary without re-selection.
- Trainer and Queue INFO lifecycle output is allowed through their own console
  handlers without weakening global TruScore console filtering.
- Clearing completed jobs from the visible list does not delete monitor history.

Historical monitor concepts were reviewed in:
- Checkplz/phoenix_tensorzero_training/training/phoenix_training_queue.py
- Checkplz/phoenix_tensorzero_training/phoenix_training_queue.py
- training/components/training_panel.py
- training/components/metrics_panel.py
- training/phoenix_training_studio.py

Only the useful persistent-status/progress/metrics concepts were recovered.
Historical simulated training and duplicate Queue-side training ownership remain
rejected.

Automated verification:
GitHub Actions run `38796016470` completed successfully:
- compile: PASS
- Phoenix tests/regressions: PASS
- Trainer GUI-process smoke: PASS
- Queue GUI-process smoke with Operations Monitor: PASS

Production acceptance still required:
`run_truscore.py -> Phoenix Queue -> dispatch smoke dataset`, then verify that
the Queue Operations Monitor visibly preserves start, training details, completion,
and final run details after the Trainer worker exits. A multi-job sequential
acceptance test should follow after the single-job monitor path is verified.


## Phoenix Production Feedback — Sparse CLI + Atomic Monitor IPC — 2026-10-15

Latest production workstation run through `run_truscore.py` provided important
acceptance feedback.

Verified from the run:
- Queue Operations Monitor is visible and useful.
- copyable dataset training details / run-location workflow is useful.
- ViT smoke job completed on ROCm with resolved:
  - BF16
  - gradient accumulation = 4
  - gradient clipping = true
  - deterministic seed = 20261015
- no prior ROCm Flash Attention nondeterminism warning appeared in this run.
- best/checkpoint/final model artifacts were written.
- training history was written.
- dataset moved to completed successfully.

Observed defect:
The Queue raised `JSONDecodeError: Expecting value` while polling
`training_status.json`. Training continued and completed successfully. This was
a cross-process read/write race: the Queue observed the status file while the
Trainer had truncated/reopened it but had not finished writing the next JSON
document.

Operator feedback also established the desired terminal contract:
- CLI must remain intentionally sparse so errors are visually obvious.
- acceptable CLI information includes accelerator/VRAM, available RAM, disk,
  dataset start/completion, Run ID, direct run-log path, warnings/errors.
- dataset discovery, class lists, splits, batches, metrics, checkpoint chatter,
  resolved config, and repeated milestones belong in the Queue Operations Monitor
  and immutable run record instead of the CLI.
- CLI errors should provide a concise message plus an exact diagnostic log path;
  full traceback belongs in that log.

Implemented response:
- Decision 0005: observability channels + atomic IPC.
- `atomic_io.py` publishes cross-process JSON through temp+flush+fsync+os.replace.
- `training_status.json`, run metadata, and Queue state use atomic publication.
- Queue monitor reads treat absent/legacy partial JSON as "no update this frame",
  not as a training failure.
- `operator_logging.py` owns an explicit `phoenix_cli` allowlist filter.
- Trainer/Queue detailed INFO remains in file/run logs and monitor.
- sparse CLI now emits only selected operational events.
- Trainer preflight adds available system RAM to accelerator/VRAM/disk summary.
- Trainer exposes Run ID and exact run.log path.
- Phoenix CLI failures point directly to run.log or the Queue log.

Next production acceptance:
pull the latest branch and run one new smoke dataset. Confirm the terminal remains
sparse, the Operations Monitor retains full detail, no monitor JSON traceback
occurs, and any failure is shown as concise CLI error + direct log path.


### Sparse CLI / atomic IPC automated verification

GitHub Actions run `38800987215` completed successfully after the production
feedback fixes:

- Python 3.11.17: PASS
- compilation including atomic_io.py / operator_logging.py: PASS
- Phoenix regression suite: 43 passed
- Trainer GUI-process smoke: PASS
- Queue GUI-process smoke: PASS

Next workstation acceptance criteria:
1. CLI remains sparse.
2. Accelerator/VRAM, available RAM, disk, Run ID, and run.log path are visible.
3. Dataset start/completion are visible.
4. Detailed class/split/batch/checkpoint telemetry remains in Operations Monitor/run.log.
5. No JSONDecodeError/partial training_status traceback occurs.
6. If an error occurs, CLI shows concise error + exact diagnostic log path.


## Sparse CLI / Atomic IPC Production Acceptance — VERIFIED — 2026-10-15

The user reran the normal production path through `run_truscore.py` after the
sparse-CLI and atomic-IPC fixes.

Observed CLI was intentionally concise and contained only:
- Queue monitor path
- dataset training start
- ROCm / RX 7900 XTX accelerator + 23.98 GB VRAM
- FP32 / FP16 / BF16 capability
- free disk space
- available system RAM
- Run ID
- exact immutable run.log path
- dataset training completion

No JSONDecodeError or partial `training_status.json` traceback appeared.

The user explicitly confirmed the CLI is now "simple and straight to the point"
and matches the desired operational behavior.

Production verification status:
- sparse Phoenix CLI: VERIFIED
- atomic training-status IPC behavior: VERIFIED
- single-job Queue Operations Monitor + completed-run visibility: VERIFIED
- immutable run/provenance workflow: VERIFIED for this smoke path

Next acceptance gate:
sequential multi-job unattended Queue processing, proving lifecycle handoff and
persistent monitoring across multiple datasets/workers.


# NEW SESSION START HERE — 2026-10-15 15:40 CDT

This block is the authoritative continuation point for the next TruScore session.
Read the surrounding project-brain documents for context, but use this block to
determine what is currently proven and what should happen next.

## Repository / branch

- Repository: `trulydifficult/TruScoreGradingSystem`
- Active branch: `refactor/phoenix-foundation`
- Draft PR: #1 — `Phoenix foundation: formal audit and truthful trainer contract`
- Last code-changing commit verified by CI: `ad8a01c5ea283cc43390184922151392137e3585`
- CI run: `38800987215` — SUCCESS
  - Python 3.11.17
  - compilation PASS
  - 43 Phoenix tests PASS
  - Phoenix Trainer GUI-process smoke PASS
  - Phoenix Queue GUI-process smoke PASS
- Commits after that verified code commit are project-brain/documentation updates.

## Production workstation — verified

Normal acceptance path is always:

`activate TruScore environment -> python run_truscore.py -> navigate through real UI`

Direct module launches are diagnostics only.

Verified on the user's production workstation:

- PyTorch `2.13.0+rocm7.2`
- ROCm/HIP `7.2.53211`
- AMD Radeon RX 7900 XTX
- 23.98 GB VRAM
- FP32 / FP16 / BF16 compute
- backward + optimizer step
- main app -> Phoenix Queue
- Queue -> isolated Phoenix Trainer worker
- real ViT GPU training
- BF16 common-runtime path
- gradient accumulation
- gradient clipping
- deterministic attention policy with no recurrence of the prior Flash Attention
  nondeterminism warning
- best/checkpoint/final model writes
- completed dataset transition
- immutable per-run provenance
- copyable requested/resolved training config
- persistent Queue Operations Monitor
- sparse operator CLI
- atomic Queue/Trainer JSON status IPC with no recurrence of the prior
  `JSONDecodeError` monitor race

## Operator observability contract — preserve this

The user intentionally keeps the CLI sparse so real errors remain obvious.

The CLI should contain only high-signal operational information such as:
- Queue monitor path
- dataset training started
- accelerator/backend + VRAM
- available system RAM
- free disk
- Run ID
- exact run.log path
- dataset training completed
- concise warnings/errors
- exact diagnostic log path after an error

Do NOT move class discovery, train/val splits, per-batch loss, checkpoint chatter,
resolved config dumps, or detailed metrics back into the CLI.

Detailed information belongs in:
1. Queue Operations Monitor — persistent cross-job operational timeline
2. immutable per-run record — full forensic model history

Decision record:
`project_brain/decisions/0005-phoenix-observability-and-atomic-ipc.md`

## Current Phoenix ownership

- `trainer_registry.py` — truthful trainer resolution; unsupported means explicit failure
- `training_runtime.py` — conventional PyTorch precision/autocast/scaler,
  accumulation, clipping, deterministic seeding, RNG/runtime state
- `base_trainer.py` — orchestration, monitored metric direction, best-model logic,
  early stopping, common resume/checkpoint state
- `run_artifacts.py` — immutable per-training-run provenance
- `queue_monitor.py` — durable cross-job operational event history/log tailing
- `atomic_io.py` — atomic cross-process JSON publication
- `operator_logging.py` — sparse Phoenix CLI allowlist
- `phoenix_training_queue_standalone.py` — Queue control plane + persistent
  Operations Monitor
- `phoenix_trainer_dpg.py` — isolated Trainer worker/UI
- ViT and U-Net use the shared conventional runtime
- Detectron2 remains outside that conventional runtime until its lifecycle/split
  contract is repaired

## Architecture decisions now in force

- 0001 — Phoenix Trainer Foundation
- 0002 — Phoenix Common Training Runtime
- 0003 — Phoenix Training Run Provenance
- 0004 — Phoenix Queue as Persistent Operations Console
- 0005 — Phoenix Observability Channels and Atomic IPC

Do not bypass these decisions by introducing a second queue, second monitoring
console, second AMP/checkpoint implementation, or silent trainer/model fallback.

## NEXT ACTION — do this first in the new chat

Run the **sequential multi-job unattended Queue acceptance test**.

Goal:
prove Phoenix can be trusted when the user queues several datasets and leaves the
machine unattended.

Test from `run_truscore.py` with multiple pending smoke datasets and use
**Start Queue**, not individual Train Now dispatches.

Verify:
1. dataset A dispatches and trains
2. A reaches completed before B dispatches
3. B dispatches automatically and completes
4. subsequent jobs continue the same way
5. every job receives a unique Run ID/run directory
6. Operations Monitor preserves one chronological A -> B -> C timeline
7. CLI stays sparse across every worker
8. no duplicate/partial JSON monitor errors
9. completed datasets retain copyable requested/resolved config and run/log paths
10. Queue ends idle with coherent state after the final job

Do not mark sequential Queue operation VERIFIED until the user performs this from
the normal application entrypoint.

## After the multi-job Queue test

Next foundation gates, in order:

1. real checkpoint-resume acceptance test
   - prove model/optimizer/scheduler/runtime scaler/RNG state restore
   - prove resumed epoch numbering and metric history are correct
   - prove incompatible precision/accumulation settings fail explicitly
2. repair Detectron2 lifecycle and actual train/validation split behavior
3. validate Detectron2 on the production path before calling that trainer reliable
4. continue ViT/U-Net configuration fidelity and artifact/run-manifest hardening
5. expand trainer/task support only through explicit adapters/contracts; do not
   restore historical silent model substitutions

## Important known limitations — do not forget

- Phoenix as a whole is still IN PROGRESS.
- Checkpoint resume is implemented but not yet production-accepted.
- Detectron2 lifecycle/split behavior remains unresolved.
- ViT still has configuration-fidelity work beyond the verified smoke path.
- U-Net shared-runtime wiring is automated-test covered but not yet production
  GPU accepted.
- Dataset fingerprint is currently structure/size/mtime-based, not a full
  content-addressed dataset hash.
- Historical photometric material remains REFERENCE/SALVAGE material and must be
  evaluated before new photometric-training functionality is created.
- Synthetic smoke accuracy is never model-quality evidence.

## Session-close result

The purpose of this handoff is to test whether a fresh ChatGPT session can recover
the project without asking the user to repeat this conversation.

A successful new session should independently identify the first task as:
**sequential multi-job unattended Phoenix Queue acceptance testing**, explain why
that is the next gate, and continue from the existing branch/project brain rather
than restarting the Phoenix audit.


## Phoenix Checkpoint Resume Acceptance — 2026-10-15

User workstation acceptance confirmed a one-epoch ViT checkpoint was restored in a fresh ROCm/BF16 training run configured for two total epochs. Run log showed "Checkpoint restored; resuming at epoch 2", executed only epoch 2/2, saved checkpoint_epoch_2.pth and final_model.pth, and finalized completed. The prior failure ("RNG state must be a torch.ByteTensor") came from loading CPU RNG tensors using GPU map_location; checkpoint deserialization was changed to map_location="cpu". This verifies the resume path executed without error; bit-for-bit continuation was not independently compared.

A three-dataset unattended ViT smoke queue previously completed sequentially with unique Run IDs and separate output paths. Observed CLI showed each job's completion followed by the next job's start, with no traceback. Final Idle state and persisted timeline after restart were not independently confirmed by that CLI extract.

Duplicate generic lifecycle messages were traced to both BaseTrainer and concrete ViT/U-Net trainers emitting "Dataset loaded successfully" and "Model built successfully". The concrete copies were removed; BaseTrainer retains ownership. A regression test was added. Code changes await CI and workstation verification before being marked fully verified.

Next: confirm CI for lifecycle deduplication, then test completed run's single lifecycle messages. Continue broader Phoenix trainer contract work (especially Detectron2), and dataset manifest handoff after completing resume and queue gates.


## Detectron2 Truthfulness Guard — 2026-10-15

Latest Phoenix foundation CI before this slice passed (run 38816375234), including the checkpoint resume policy and duplicate lifecycle logging checks. Production ROCm checkpoint resume independently passed on a 1 -> 2 total-epoch ViT training job.

Detected two still-unrepaired correctness defects in real Detectron2Trainer: (1) train_epoch invokes DefaultTrainer.train() for the full native lifecycle inside the BaseTrainer epoch loop, and (2) the intended 80/20 Python train/val split is not the dataset actually registered in Detectron2's cfg train/evaluation fields. These must be fixed together with truthful evaluation and native checkpoint semantics before production Detectron2 acceptance. Do not treat current Detectron2 runtime as verified.

Removed fabricated placeholder results in legacy Detectron2TrainerSimple: its model construction, training, validation, and checkpoint functions now fail explicitly with NotImplementedError instead of reporting fake training/validation values or model success. No change to real Detectron2Trainer behavior in this slice. Added AST regression test to CI. Production Detectron2 training remains unverified.

Next: audit native Detectron2 iteration/checkpoint/COCOEvaluator contracts and historical alternatives in detail; implement correct disjoint COCO train/val registration, native single-owner training lifecycle and real metrics as a cohesive subsystem slice; test on a genuine annotated dataset with Detectron2 installed.


## Detectron2 COCO Split Contract — 2026-10-15

The preceding truthfulness guard passed GitHub Actions run 38816720079. The next bounded Detectron2 change replaces the inert Python-only 80/20 split with a deterministic seed-based partition of COCO image IDs. It writes disjoint COCO train/validation subsets to the per-run output directory and registers both in Detectron2; cfg.DATASETS.TRAIN selects train, cfg.DATASETS.TEST and COCOEvaluator/build_detection_test_loader select validation. Duplicate image IDs, unknown annotation image IDs, undersized datasets, and empty categories fail explicitly. AST regression coverage was added to Phoenix CI.

This is structural/configuration verification only, not proof that Detectron2 is installed or native training/evaluation succeeds on the production workstation. The existing DefaultTrainer.train() invocation inside BaseTrainer's epoch loop remains a correctness defect and is next. Do not mark real Detectron2 training VERIFIED until the complete iteration lifecycle, checkpoint contract, validation metrics, and annotated-dataset GPU smoke test pass.


## Detectron2 Native Iteration Lifecycle — 2026-10-15

The previous COCO train/validation split CI initially failed solely because the AST regression test asserted double-quoted literals while ast.unparse emitted single-quoted strings (46 others passed). Corrected the assertion; no corresponding production-code error was identified in that CI output.

Detectron2Trainer now overrides train() with one DefaultTrainer.train() invocation rather than running Detectron2's complete iteration lifecycle inside BaseTrainer.train()'s epoch loop. It invokes the actual COCO validation on the previously registered holdout set, requires bbox AP instead of substituting 0.0, reports the resulting metrics through the common Phoenix callbacks, persists training history, and uses the Detectron2 native checkpointer for final output. Iterations use ceil(train_images/batch_size), and a premature iteration exit raises an explicit error. Unsupported native resume, early stopping, BF16, and gradient accumulation configurations reject explicitly. A new regression test checks ownership, checkpoint path, evaluation and absence of silent AP fabrication.

IMPORTANT: This slice is code/CI-level work only. Detectron2 itself is not installed in the lightweight GitHub CI and no true annotated COCO dataset has been run on RX 7900 XTX. Native trainer hooks, snapshot contents, callback cadence and ROCm behavior still require workstation integration testing. Do not mark Detectron2 VERIFIED, nor treat iteration-as-epoch telemetry as a true per-epoch metric. CI for the newest test was in progress when recorded.

Next: inspect the latest CI outcome, validate Detectron2 support/installation and availability on the production workstation, run a small genuinely annotated COCO Mask R-CNN smoke dataset, then correct runtime integration issues before advancing Dataset Studio's versioned manifest contract.


## Annotation Integrity Gate / Real Dataset Fixture — 2026-10-15

User synchronized root 24-point reference images and the `detectron2test.json` project config to the active branch in commit ce8e8b3. The reference images were inspected directly: side sampling markers depict the intended precise centering geometry. They are not numerical validation data. The project JSON reports image_count=0, label_count=0, data_path=null despite the separate exported dataset; reconcile metadata later.

Inspected both Dataset Studio export implementations, the common YOLO-to-MaskRCNN converter, original `20image/yolo/TestNNN.txt` source files, and Annotation Studio's border plugin. The manual `_export_coco_format` hard-codes dimensions 640x480, outputs COCO bbox records without segmentation, and misnames categories as border/surface instead of authoritative outer/inner. Standard source YOLO five-field boxes do not encode rotation/corner geometry. The other `_convert_yolo_to_coco` path generates polygons, but its constructed polygons are not guaranteed actual human-labeled rotated mask geometry. Border plugin's 3-format export uses five-field YOLO and retains a hardcoded old workstation directory path; audit future repair. Do not assume the two conversion routes are equivalent.

The ZIP's COCO file_name values omit images/ because Detectron2 uses the images/ image root; the first fixture regression test incorrectly asserted against ZIP root. Corrected this. CI now tests original YOLO→COCO per-image class/box correspondence, real image dimensions, and known negative fixture semantics (missing 40/40 segmentation records and at least one metadata dimension mismatch). The 20-image fixture is explicitly NOT approved for precision or Mask R-CNN segmentation training. GitHub Actions runs 38822223789 and 38822219622 PASSED: 51 tests and both GUI smoke launches. Numeric original YOLO association passed, but visual pairing and ground-truth geometry were not established.

Audit recorded in `project_brain/ANNOTATION_INTEGRITY_AUDIT.md`. Next: inspect historical polygon/rotation export implementations and dataset validator contracts, fix source annotation format to preserve rotated quadrilaterals, then correct Dataset Studio image dimensions, category mapping, and validation. Re-export a new positive fixture and overlay-check all 20 images before resuming Phoenix Detectron2 training.


## Annotation Studio Space-bar / Triple Export — 2026-10-16

User confirmed `src/modules/annotation_studio/modular_annotation_studio.py`
and `plugins/border_detection_plugin.py` are current working code.
The single two-class border detector and existing edit/rotation/Space
workflow must be preserved. Space outputs 3 image+label pairs under
`src/shared/annotations/`: combined dual class (outer 0, inner 1),
outer-only single class 0, graphic-only single class 0.

Committed guarded fixes: active plugin's real settings-widget export now
derives `src/shared/annotations` from the plugin file instead of the
obsolete absolute path and remaps graphic-only output to class 0. Active
studio Space save now navigates without a second auto-save after rotation
reset (ordinary Next still autosaves). See
`project_brain/ANNOTATION_INTEGRITY_AUDIT.md`.

New `.github/workflows/annotation-integrity.yml` run
38976427040 PASSED all 4 source-body behavior regression tests and
py_compile of both active modules. Runtime application acceptance remains
PENDING. No independent claim that any user's rotation geometry is now
correct or that two-class inference was executed. Do not train the
existing 20-image COCO export until its known invalid dimensions,
semantic names, and absent masks are resolved.

Next: have user pull branch, exercise full GUI launched via
`run_truscore.py` on a copied test image at nonzero rotation; inspect
combined/outer/graphic output image pixels and matching class labels,
then verify single detector prefill on next card. Investigate
Annotation Studio image/annotation coordinate transforms and export
failure propagation before broader geometry or dataset refactor.

## Annotation Studio missing YOLO boxes — 2026-10-16

User reported the first of three cards showed no predicted boxes and
manual Run Detection also did nothing. Traced active plugin:
obsolete /home/dewster/Projects/Vanguard checkpoint path,
a simulated model-loaded dictionary in main plugin, independent
main/settings model ownership, an initial-card timing gap, and missing
explicit canvas wiring for the plugin-panel activation path.

Implemented repo-derived real checkpoint resolution (tracked under
src/models/revolutionary_border_detector.pt), removed fake model loader,
synchronized real model instance/loaded state across UI and plugin,
made manual run load genuine YOLO if necessary (configured confidence
0.25), scheduled automatic detection with stale-card protection,
and ensured both plugin selection paths attach the Studio canvas and
forward an already-loaded image for detection.

Annotation Integrity CI 38977937318 PASSED all source-body tests
including synthetic two-box predictions and plugin selection. End-to-end
runtime detection from run_truscore.py and actual model inference
on production workstation are NOT yet verified. User needs to pull
refactor/phoenix-foundation and test GUI: model status, auto detect
on first and subsequent cards, Run Detection button, Space triple exports.
No masks/rotation coordinate-fidelity claim made.

## Lost plugin controls after model-path fix — 2026-10-16

User observed a real GUI regression: Border Detection Plugin selected and
reported "Loaded Successfully!", but the left plugin controls region was
empty (screenshot 2026-10-16_17-56.jpg, card counter 0/0). This was a
separate problem from missing bounding boxes; there was not yet an image
loaded in that screenshot.

**Verified active-code cause:**
`BorderDetectionPlugin.create_settings_panel()` (last of two duplicate
definitions within that class) conditionally called
`self.settings_widget.apply_settings(self.settings)` when main-plugin
settings were populated. The existing `BorderDetectionSettingsWidget`
has NO `apply_settings` method. After the real model path repair,
`_load_default_model()` sets `self.settings['model_path']`, turning on
this otherwise dormant AttributeError. Its catch block returned an EMPTY
`QWidget(parent)` instead of the original full controls widget; the
caller considered this success. This explains why fixing checkpoint
loading exposed a blank settings panel.

**Bounded repair:** The active settings widget already owns a `settings`
dictionary, so the panel creation merges the main plugin's config into it
rather than calling the nonexistent method. Panel constructor errors now
log and re-raise, so the Studio reports failed plugin loading rather than
claiming success with a blank widget. No rotation, exports, drawing,
model family, or inference algorithm was changed in this slice.

**Tests:** `tests/annotation/test_border_plugin_panel.py` compiles the
actual effective (last-definition) `create_settings_panel` method
against minimal GUI doubles and asserts the real-model-loaded case
preserves controls, propagates constructor failure, and retains all
existing UI sections. Annotation Integrity GitHub Actions run
`38979071929` passed **15 tests**. This is source-level regression
verification only, not full Qt GUI acceptance.

**NEXT:** Pull latest branch and launch from `run_truscore.py`.
Select Border Detection Plugin; first confirm visible model controls,
Run Detection, outer/graphic selection, confidence, export, and status.
Then load a card and inspect the genuine detection count and rendered boxes.
If still empty, get the actual log traceback rather than adding another
unverified fallback. Current Studio contains duplicate method definitions
in the border plugin; consolidate only after working runtime behavior is
recorded and verified.


## Real Annotation Studio inference RuntimeError — 2026-10-16

User supplied full traceback from the REAL workstation (`/home/dewster/Vanguard/vanguard` virtual environment, Python 3.11). The checkpoint `revolutionary_border_detector.pt` loads and displays green. Manual and auto detection fail before producing annotations, during Ultralytics `model.predict()` device setup: `torch.cuda.get_device_properties(0)` -> `torch._C._cuda_init()` -> `RuntimeError: Error in dlopen: libcaffe2_nvrtc.so: cannot open shared object file: No such file or directory`. This is a PyTorch/ROCm shared-library installation or runtime loader issue, NOT evidence of a missing Studio overlay callback or zero predicted boxes. ROCm uses torch.cuda APIs, so that call is expected.

Before changing code or adding CPU fallbacks, diagnose the exact torch installation in `/home/dewster/Vanguard/vanguard`: inspect `torch.__version__`, `torch.version.hip`, `torch.version.cuda`, `torch.__file__`, presence of `torch/lib/libcaffe2_nvrtc.so`, the shared-object dependencies if present, and `torch.cuda.get_device_properties(0)` under a clean process with LD_PRELOAD and LD_LIBRARY_PATH unset. Do NOT blindly symlink an unrelated CUDA/ROCm library, reuse a library from a different PyTorch build or silently route inference to CPU. Repair packaging / loader after evidence.

Separate Studio initialization issue from user log: pre-load canvas events raised `'ModularAnnotationStudio' object has no attribute 'original_image'`. Source fix explicitly initializes `original_image=None`, ignores unloaded-canvas coordinate events, and persists full detection exceptions to the existing Annotation Studio logfile. Commits 9a19f0a and 5054616; regression tests fa767ba. Annotation Integrity and Phoenix CI passed for that slice, but the ACTUAL GPU inference still fails until workstation runtime is fixed.


## Annotation Studio REAL GPU inference succeeds; startup-order repair — 2026-10-16

Critical production milestone: through `run_truscore.py`, launched with
`env -u LD_LIBRARY_PATH -u LD_PRELOAD ./vanguard/bin/python run_truscore.py`,
the Radeon RX 7900 XTX/ROCm runtime successfully performed
`revolutionary_border_detector.pt` inference. User screenshot shows
both true prediction overlays, class 0 outer (~0.97) and class 1 inner
(~0.95); the UI reports 1 outer / 1 graphic. Model, plugin widget and
Studio canvas communication is VERIFIED in that observed interaction.
No CPU fallback or replacement model was used.

The user annotated and saved four cards; actual three-folder image/YOLO
outputs are NOT yet in GitHub for audit and cannot be considered verified.
The first card required a manual Run Detection. Source audit found
`ModularAnnotationStudio.load_plugin_from_file()` lacked notification
of an already-loaded card when a plugin was selected after loading
images; alternate `on_plugin_selected()` already handled this. A
bounded fix forwards a preexisting card once to the existing plugin
on_image_changed() after widget/canvas wiring. It changes no model,
rotation, export, or save behavior. GitHub Annotation Integrity CI run
38981656677 PASSED 20 tests, including both orderings of plugin
selection and first image load. Workstation retest of first-card auto
inference is PENDING; do not assert this is definitely the user's
original ordering.

Next ask user to (1) pull branch, restart clean-env and load a card
both ways to check automatic first-card boxes, and (2) inspect
`git status --short -- src/shared/annotations/` so the four intended
images and their 12 image/label pairs (up to 24 files) can be staged
and pushed selectively. Do not bulk commit runtime data/venv.
After sync, inspect the 4 real exports across combined/outer/graphic
folders for class remapping, rotation and image-label fidelity.


## Four real Annotation Studio card outputs accepted at export-contract level — 2026-10-16

Commit `c582a44` contains real image001F..image004F exports and
28 source application logs. All 24 image/label file outputs were
audited: each card's three JPG blobs are identical across
combined/outer/graphic targets, all are valid 1632x2284 JPEG,
the combined labels contain outer class 0 and graphic class 1,
outer-only 0 exactly matches outer combined coordinates, and
graphic-only 0 exactly matches inner combined coordinates.
All normalized boxes are in bounds and inner bbox is contained
by outer bbox. A CI-generated two-column visual contact sheet
showed plausible border alignments at reduced resolution. Real
manual annotation/subpixel accuracy NOT proven. Log records
`image003F` saved at -0.150 degrees.

Verified runtime log sequence on Oct 16: plugin selected
18:18:24 BEFORE images loaded 18:18:36. First-card completion
messages occurred THREE times at 18:18:44 (~8 sec lag),
subsequent cards displayed two predicted boxes at ~0.52s
after loading. The earlier card-before-plugin activation-order
fix is not an explanation of the user's observed first-card
startup problem. First-time Ultralytics/ROCm initialization or
repeated auto/manual requests could explain, not yet established.
Four Space save operations 18:20:44, 18:21:28, 18:22:13, 18:22:49,
consistent with user's 4-card workflow.

Added real dataset regression and contact-sheet diagnostic:
`tests/annotation/test_real_four_card_exports.py`; expanded
`.github/workflows/annotation-integrity.yml` sparse checkout and
Pillow install. GitHub Actions 38982467645 PASS 24 tests,
38982472140 PASS, Phoenix Foundation 38982472153 PASS.
This validates source-level exported content, not exact fine-rotation
pixel fidelity or unattended first-image inference behavior.
See `project_brain/ANNOTATION_INTEGRITY_AUDIT.md`.

Next: user should pull latest branch, start with
`env -u LD_LIBRARY_PATH -u LD_PRELOAD ./vanguard/bin/python run_truscore.py`,
load a fresh first card with plugin already active, WAIT ~10-15 sec
without clicking Run Detection, observe the initial result.
Compare timestamps to known delayed first-frame model warmup,
and only then decide whether to add a busy indicator / deduplicate
queued inference requests. Continue monitoring source image export
and coordinate frame validation; Detectron2 segmentation ground truth
is still blocked pending an appropriate geometry contract.

## Annotation Studio repeated detection log clarified — 2026-10-16

Full 1.27 MB `src/Logs/modular_annotation.log` Git blob analyzed.
Successful four-card session shows 6 true YOLO calls, 4 card-load
notifications and **671** overlay redraw events plus **1,348** detail
logs. Thus log growth was primarily normal per-frame canvas redraw
logging, NOT hundreds of real inference runs. First card:
on_image_changed at 18:18:36.457, **automatic first inference**
at 18:18:36.958, completion at 18:18:44.393 (~7.435 sec).
Two more first-card requests returned at 18:18:44.468 / 44.527;
origin uncertain, possibly user clicks queued while the first call
blocked UI. Cards 2–4: 1 YOLO call each, returned promptly after
the existing half-second timer. CPU first-card behavior historically
felt immediate per user, but the GPU first-inference delay is
OBSERVED without specifying its low-level cause.

The existing activation-order repair is still useful for loading
cards before selecting the plugin, but does not address this session,
which already fired auto-detect correctly. Do not ask user to wait
15 seconds merely to verify auto scheduling: logs show it.

Minimal safe source change: remove 2,019-per-session noisy per-frame
INFO messages from the active widget's draw_overlay, without changing
drawing, inference, or Space workflow. Regression test in
`tests/annotation/test_overlay_log_noise.py` checks two class colors,
labels, handles and zero per-frame INFO logging.

NEXT (if user requests responsiveness improvement): expose busy
status before first GPU inference, trace auto vs manual source,
and prevent duplicate queuing without blocking intentional manual
re-detection. Avoid invasive GPU threading changes without a plan.

## Next slice: Annotation Studio inference lifecycle and busy feedback — 2026-10-16

From the fully inspected real Oct 16 production log, confirmed
4 image-load requests and 6 YOLO model calls (3 for first card),
versus 671 overlay redraws, which are REQUIRED for precise editing.
First automatic GPU detection DID start at 500ms but first model call
took ~7.4 seconds. Do not misdiagnose this as a failed timer.

New active plugin source patch:
- status reports `Detection queued (automatic)` and then
  `Detecting... (auto/manual)`, painted via guarded Qt events before
  synchronous GPU inference;
- real Run Detection is disabled while busy; in-flight duplicate
  requests are rejected; finally resets state even on error;
- per-image-load token rejects stale 500 ms timers, including repeated
  same filename; successful manual detection consumes pending auto
  request; explicit later manual redetection still allowed;
- automatic and manual model calls logged with origin, actual image
  size, duration, and prediction counts;
- single real `revolutionary_border_detector.pt`, editing, rotation,
  render/update cadence, Space and triple export unchanged.

Decision `project_brain/decisions/0006-annotation-inference-request-lifecycle.md`.
New regression `tests/annotation/test_detection_request_lifecycle.py`
covers busy, overlap, error cleanup/retry and same-path delayed callback.
CI 38983844204 PASSED 30 tests. Real GUI/ROCm acceptance of the busy
indicator not yet obtained.

Operator: pull `refactor/phoenix-foundation`, close any existing TruScore,
and launch with `env -u LD_LIBRARY_PATH -u LD_PRELOAD
./vanguard/bin/python run_truscore.py`. On a spare test card,
verify pre-inference Detecting indicator and automatic outer/inner boxes,
then deliberate manual Run Detection and Space→next behavior.
Inspect new log source tags if unexpected duplicates persist.
Historical code outside src is reference only. Mask R-CNN dataset
geometry remains separate blocked gate.

## Final Space-bar card completion — 2026-10-16

User observed that pressing Space on the final (third) card returned
the displayed image to unrotated state rather than advancing, and asked
for a visible success summary. In the previous active code, save of
rotated pixels and annotation export occurred BEFORE unconditional
`reset_rotation()`; `_advance_to_next_image` then returned on last
card, leaving the last card displayed straightened. This is a screen
state defect; it is NOT evidence that the rotated export itself was
saved straightened. The actual latest 3-card user exports have NOT yet
been inspected, so actual image/label integrity of that batch remains
unverified.

Implemented in authoritative `src/`:
- `ModularAnnotationStudio.save_and_next_image` confirms successful
  rotated source image write (when applicable) and three-target export
  before crediting a saved card; failed save stays on current card.
- `auto_save_current_annotations()` returns an explicit boolean;
  border settings widget requires both classes and checks all three
  output image writes and all label exports before success.
- Track successfully saved current-batch indices through Space and
  normal Previous/Next saved navigation; loading new image batch
  resets count and completion state.
- On final Space after a successful export, leave rotation UNCHANGED
  until the card is cleared and replace canvas pixmap with centered
  `Annotation complete!\nN/N successfully annotated`. If earlier
  saves were missing, show truthful partial progress instead.
  Clear magnifier/current image/target widget path, disable navigation,
  and ignore repeated Space on the completed batch.
- Non-final save, reset-rotation, next image and single-model auto
  detection behavior remain intact.

Tests: `tests/annotation/test_annotation_session_completion.py`
checks last rotated card save before completion, no visible straighten,
false-save handling, repeated Space, partial counts, nonfinal
navigation and fresh-batch resets. Export contract tests cover missing
graphic class and imwrite failures. Annotation Integrity GitHub Actions
38985208841 passed 38 tests, including current real four-card export
fixture checks. Decision in `project_brain/decisions/0007-annotation-session-completion-and-save-integrity.md`.

NEXT: user pull the latest branch, test 3-card workflow through
`run_truscore.py` under ROCm-clean library environment, slight fine
rotation on final, Space → canvas completion summary. Examine the
actual new three-card saved image/labels to confirm physical alignment.
Other historical archive scripts remain reference only.


## Final-card completion — REAL GUI ACCEPTANCE (user confirmed, 2026-10-16)

After pulling the implementation of ADR 0007 and testing through the normal application, the user explicitly confirmed that the interface displayed **"Annotations Complete 3/3 successfully annotated"** after finishing the third/final card. This is user-observed GUI acceptance of the final-card completion message, replacing the previous behavior that left a straightened final card visible. **Do not conflate the completion UI with independent verification of the actual three-card export image bytes, labels, image rotations, or precision alignment.** Next, selectively obtain the new image/label outputs from all three training folders and relevant Annotation Studio logs for an independent export audit. Existing three-format structure and last-card save regression coverage remain as recorded in ADR 0007.

## Six committed real annotation exports + last-card fix validated — 2026-10-16

User pushed commit `fe3f248` with new image092F–image094F and
card094–card096 samples, each saved in combined/outer/graphic training
targets (36 files), plus 9 amended logs. The app's visible final
`3/3 successfully annotated` screen had already been user-confirmed.

Audited all 18 new JPEG paths via Git blobs, all 18 source YOLO label
files by GitHub connector; for each of 6 cards its three encoded
JPEG copies are *identical*, combined class 0 outer and class 1
inner graphic map exactly to respective single-class class 0
targets. CI checked actual JPEG decode/dimensions, normalized bbox
containment and pixel-independent correspondence. A 6-up contact
sheet with true combined JPEG/YOLO overlays was rendered and visually
reviewed: no obvious swapped files, misplaced label geometry or
lost fine rotation at preview scale. `card096` printed artwork is
sideways within a portrait physical card, but annotation borders
enclose the portrait card normally.

Log rotation provenance: first batch +0.650°, +0.460° and
image094F final +0.320° (after an earlier +0.350° save on same
last card); second post-fix batch card094 −0.200°, card095 +0.130°,
card096 +0.110°. Runtime log confirms last card is exported once
before `Annotation session finished: 3/3 saved`. Initial YOLO
auto-predictions returned 1 outer + 1 inner for all 3 card094–096.
This validates normal saving at export-contract level, not exact
human labeling accuracy, 24-point corner precision, or independently
measured rotation transform.

New `tests/annotation/test_real_six_card_exports.py` plus
`.github/workflows/annotation-integrity.yml` six-card contact sheet.
Run 38986486752 PASS 45 tests; 38986490725 Phoenix PASS. The
mutable application-log excerpt in the diagnostic is intentionally
not a permanent pytest requirement (logs may be rotated).

One non-blocking note from latest application log:
`Failed to import PluginSettingsPanel: No module named
'modules.annotation_studio.plugins.plugin_panel'` is still logged
at launch, yet the actual plugin and its controls subsequently load.
Audit that optional/legacy import in a future structural cleanup,
not before finishing current functional integrity checks.

NEXT: user may pull after docs/test updates if continuing; no change
to active production Annotation Studio code in this six-card audit.
Resume Dataset Studio pipeline audit: original YOLO 5-field axis-aligned
boxes, rotation-frame provenance, accurate image metadata and COCO
segmentation contract. Existing Detectron2 dataset fixture has known
wrong dimensions/missing segmentation; do not train from it.


## Active handoff — Dataset Studio geometry, preview, and export integrity (2026-10-16)

**Priority:** Build usable, accurate model-training datasets for Phoenix,
without breaking the verified Annotation Studio three-folder image/YOLO
export. Whole-app enterprise refactor is the larger objective; reliable
training data and genuine hardware training are the near-term bottlenecks.

**Previous handoff accepted:** Six real cards from fe3f248 passed matching
three-format JPEG hashes, two-class labels and plausible border overlay
inspection. Final-card GUI completion was observed as 3/3. These tests
did not prove original pre-rotation corner coordinates or segmentation masks.

**New work (ADR 0008, active refactor/phoenix-foundation):**
- Inspected the two real Dataset Studio COCO paths. Fixed manual
  hardcoded 640x480 and wrong border/surface categories; its conversion
  now uses real image dimensions and common bbox-only converter.
- Fixed ConversionWorker writing conversion wrapper instead of true
  top-level COCO; it now reports correct counts/classes and refuses
  incomplete conversion. Five-field YOLO annotations remain accurate
  **axis-aligned boxes**, never fabricated instance masks.
- Strict Mask R-CNN/Detectron2 safety: conversion/trainer fail explicitly
  on absent masks or known synthetic YOLO-derived approximation polygons.
  No fallback model substitution.
- Preview no longer claims unimported same-stem global annotations as
  current labels. New imports invalidate COCO/label caches; current source
  imported labels take precedence over older conversion. Preview flags
  mismatched COCO image dimensions, reports filename-matched rather than
  geometrically verified. Unsupported export options/inert split flag fail.
- Reference archaeology: Checkplz/claude_fix/data_management.py COCO
  export is TODO stub, not superior executable code.
- New CI workflow .github/workflows/dataset-integrity.yml and tests in
  tests/dataset. Dataset Integrity run 38998658381: **19 PASSED**.
  Annotation Integrity + Phoenix Foundation also passed on commit
  31b5d317. CI compiled active source. These are source-method, not
  complete Qt GUI tests.

**User-facing next acceptance:**
1. From working workstation refactor branch, launch TruScore with known
   clean ROCm environment; open Dataset Studio on a *copy* of two to six
   saved images from combined_dual_class/images and matching
   combined_dual_class/labels.
2. Verify overlay source YOLO coordinates per card before conversion.
   Convert and confirm new JSON has \`images\`, \`annotations\`,
   \`categories\` top-level; source dimensions and IDs 1=outer_border,
   2=graphic_border; no segmentation field for bbox-only.
3. Verify same boxes after conversion, compare image pairing and
   warn/error paths. The user's originally incorrect borders and UI
   verification alignment are not established accurate by CI alone.
4. Investigate actual 24-point borders/corners and image-rotation
   provenance, then implement real polygon/mask labeling (or target a
   detection model explicitly) before native Detectron2 Mask R-CNN
   training. Existing 20-image fixture remains NOT ACCEPTABLE for
   segmentation training.
5. Resume Phoenix real GPU checkpoint and sequential multi-job Queue
   acceptance with a newly validated dataset; never simulate metrics.

**Known remaining implementation risks:**
- Legacy shared converter defaults still contain approximate polygon
  paths; all alternate call sites require a later audit. The corrected
  Dataset Studio paths opt in to bbox_only=True.
- Current app's COCO conversion popup is not a complete training-ready
  manifest; images are not automatically bundled by background worker.
- Guru event publication is now after reported successful file writes;
  cancellation/error cases are covered by source-method tests. Optional
  photometric export behavior still needs a runtime and historical audit.
- Qt GUI user workflow, image-reference/human edit accuracy, precise
  rotation geometry and Detectron2 GPU runtime remain unverified.
- Do not merge into main or label the full subsystem VERIFIED yet.

**Proceed in small verified slices.** See ADR 0008 and updated
ANNOTATION_INTEGRITY_AUDIT.md, REFACTOR_STATUS.md, CURRENT_STATE.md,
CODE_ARCHAEOLOGY.md. Do not silently substitute any model or mask.


### 2026-10-16 incremental continuation — readiness validation and truthful events

After the first 14 passing tests, current \`dataset_validator.py\` was
also found to claim automatic YOLO→Mask R-CNN conversion for boxes lacking
masks, and to pair Test1 with Test10 via substring matching. Both were
corrected (Mask R-CNN rejects YOLO bbox-only source; labels require exact
file stems). COCO/dual-border class naming is outer_border/graphic_border.

The manual \`export_dataset()\` was posting a Guru "dataset_exported"
event before confirmation or any writing. That event now publishes only
after writers report nonzero output, with actual export destination and
file count. Cancelled/failed paths do not publish; zero-output requested
photometric generation also fails explicitly rather than claiming success.

Dataset Integrity **run 38998658381 PASSED all 19 tests**, including
three actual-source entrypoint cases (cancel, real successful export, and
simulated filesystem failure). No new model training has occurred; next
gate remains workstation preview/COCO export acceptance, followed by
real corner/polygon masks and actual GPU training. Code checkpoint
\`63e1254e\` (docs are later commits).

## Active 2026-10-16 handoff — Export/Analysis GUI counts and preflight

**Latest user GUI evidence:** seven project images had 7/7 visual label
matches in Verification, but Export/Analysis displayed 216 "labels", zero
labeled images until manual Refresh; after Refresh, 230 "labels" and 7/7
labeled images. The Pre-Export Verification panel displayed unreadable dark
bars rather than usable text. Operator requested automatic on-tab refresh,
accurate project-only counts and a practical pre-export report.

**Implemented (ADR 0009):**
- Added shared.dataset_tools.dataset_analysis.analyze_project_dataset() to
  count only selected images and exact-stem-matched imported YOLO labels or
  current COCO annotations. Prefer source YOLO when both exist, no duplicate
  accounting. Expose actual bounding-box annotation instance totals,
  matched label-file totals, invalid/missing pairs, class counts and coverage.
- Export/Analysis calls update_analysis_dashboard() every time tab opens.
  Manual Refresh remains. Quality count only counts cards in the active
  image list, and the selected high-quality filter constrains readiness.
- Replaced nested unreadable status-frame labels with one contrasting
  read-only QPlainTextEdit containing image/label pairs, annotations,
  classes, selection/filter, problematic files and explicit detection
  versus Mask R-CNN segmentation readiness. The former incorrect
  >=10 image claim was not retained as a hard export gate.
- Existing Annotation Studio three-target exports and COCO writer paths
  are unchanged in this slice. Pre-export report is not proof that
  physical card edges or masks are correctly labeled.

**Next acceptance:**
1. Pull the latest refactor/phoenix-foundation branch and run TruScore
   through the established run_truscore.py entrypoint.
2. Open a seven-image project, go Verification → Export/Analysis.
   Expect immediate recalculation without Refresh: 7 images, actual
   annotation rows (for seven 2-class YOLO files, 14), 7 labeled
   images, 100% coverage, and no global annotation count.
3. Confirm the Pre-Export Verification text is legible and details
   class distribution, quality-filter selection, and truthful Mask R-CNN
   mask limitation. Return to Images or Labels, change source data,
   re-enter Export/Analysis and confirm automatic refresh. Manual
   Refresh is preserved for operator troubleshooting.
4. Next, perform one actual manual COCO export to an isolated temp
   destination; inspect JSON dimensions, IDs, image files and mapped
   bbox coordinates. Do not feed box-only COCO to Mask R-CNN.

GUI screenshots verify the observed defect only; workstation acceptance
of the replacement rendering remains pending.

## Latest operator update — seven-card COCO export and Phoenix handoff (2026-10-16)

The user reports the repaired Dataset Studio Export/Analysis UI now looks
good and successfully clicked manual export for seven card images at:

`/home/dewster/Vanguard/src/modules/dataset_studio/exports/Dataset_20261016_230734/`

**The local exported contents were not supplied or read.** Do not mark
the actual annotations.json and images as independently accepted yet.
Do not change the working Dataset Studio UI without a new requirement.

Source-only audit of the extra buttons:
- Export to Trainer targets a non-existent legacy Phoenix Training
  Studio launcher and sends only temporary descriptive metadata.
  NOT CONNECTED to the current Trainer.
- Export to Queue points at the real Phoenix pending folder and writes
  COCO plus dataset_config.json, but has an absent launcher, fabricated
  default training options and an omitted GPU hint. The chosen border
  dataset routes to Mask R-CNN, which correctly rejects five-field
  YOLO detection boxes lacking true segmentation masks.
- Main Window → Phoenix Training System launches the REAL standalone
  Queue; a real ROCm ViT smoke job previously succeeded through it.

**Next step:** validate this exact seven-card export's JSON and JPEGs,
then deliberately choose a box detector or real segmentation masks
before repairing and verifying the Trainer/Queue buttons. DO NOT
click Export to Queue to initiate training for this dataset yet.
Source classification and future acceptance in
`project_brain/DATASET_TO_PHOENIX_HANDOFF_AUDIT.md`.

No application source files were changed in this audit.


## Real seven-card Dataset Studio COCO export — ACCEPTED (2026-10-16 GUI / 2026-10-17 CI)

User pushed commit 8eee8ff with the actual manually exported seven-card
dataset under src/modules/dataset_studio/exports/Dataset_20261016_230734/.
This supersedes the earlier handoff note saying output contents were
unavailable.

Verified against GitHub source originals and new automated real-byte
tests:
- seven distinct exported JPEGs; Git blob SHA matches originals for
  all seven; Pillow decodes all seven JPEGs at correct native pixel size;
- seven COCO image records, fourteen annotations, 2 classes,
  1=outer_border and 2=graphic_border, exactly one class of each
  per image, valid unique references and pixel-space geometry;
- every pixel-space COCO bbox exactly equals the corresponding
  combined_dual_class source YOLO bbox transform (max delta 0 px);
- all 14 boxes fit inside source images, all seven inner/graphic
  boxes lie inside their associated outer boxes;
- COCO declares bbox-only and false segmentation_ground_truth.
- Dataset Integrity GitHub Actions run 39002287868: **43 PASSED**,
  including real-image byte fidelity/decoding and source YOLO matching.

Full detail: project_brain/DATASET_SEVEN_CARD_EXPORT_AUDIT.md.
This ACCEPTS the manual COCO DETECTION FILE EXPORT, not pixel-precision
edge labeling or real instance-segmentation ground truth.

**NEXT:** repair the intentionally untrusted Dataset Studio-to-Phoenix
Trainer / Queue handoff only after an explicit model/annotation-format
choice. Current Mask R-CNN needs real segmentation; don't queue these
bbox-only labels as Mask R-CNN training or silently invent masks.
Main Window Phoenix Queue and ViT ROCm smoke workflow remain the
previously verified reusable training foundation.


# NEW SESSION START HERE — 2026-10-16 23:30 CDT (memory audit)

Latest active session handoff lives in [SESSION_START.md](SESSION_START.md).
The older October 15 marker above is historical, not a competing
instruction. The complete memory map is
[PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md).

Continuity audit: reviewed 22 existing project_brain docs (including
nine ADRs), nine attached baseline snapshots, AGENTS and README;
inventoried historical research and alternate generated IDE context.
Gaps fixed: stale entrypoint, inaccurate current-state heading,
partially verified status distinctions, and misleading README metrics.
See ADR 0010. No app-runtime, training, or annotation logic was changed.

The seven actual exported JPEGs and 14 real-source-equivalent COCO
bboxes remain accepted for file fidelity (43 CI tests); precise
physical card-edge ground truth/instance segmentation is not proven.
Export to Trainer is disconnected and Export to Queue is not a valid
Mask R-CNN route. Next engineering work must reuse the existing
Queue worker architecture after explicitly resolving model/label
geometry. Do not train until the contract is chosen and validated.

## NEW SESSION START HERE — 2026-10-17 (Phoenix YOLO11s source integration)

Read SESSION_START.md, MODEL_CAPABILITY_MATRIX.md, ADR 0011 and
DATASET_TO_PHOENIX_HANDOFF_AUDIT.md. New code implements an explicitly
selected 2-class COCO-box→YOLO11s supervised route and repairs both
Dataset Studio handoff buttons through a single atomic publisher.
No different algorithm substitutes for a selected Mask R-CNN model.
The new model is a real Ultralytics adapter, but **no RX 7900 XTX
training/real model checkpoint has been executed by this session**.
The native Qt and GPU acceptance gates are NEXT. Remaining picker
options have no implicit training guarantee; see matrix.
Do not use last month's project snapshots as current implementation.

## Newest 2026-10-17 handoff continuation — atomic Queue watcher verified

ADR 0011 + MODEL_CAPABILITY_MATRIX.md remain current.
The correct standalone Queue now watches both created and moved-in
whole dataset directories. This is required because the new
publisher moves a complete validated directory atomically into
pending. New 19-test source contract (CI 39061414150) passes.

NEXT: real user workstation GUI click and ROCm Ultralytics YOLO11s
smoke verification, while avoiding any claim of real precision
metrics before training. SESSION_START.md is the current bounded
snapshot. Other advertised model families remain future annotation
and trainer integration gates.


# NEW SESSION START HERE — 2026-10-17 precision-border requirement correction

**Read SESSION_START.md and ADR 0012 first.** The last handoff's
"run YOLO11s on the 7-image dataset" is NOT the user's desired
main 24-point border precision model. Real requirement: two
independent physical outer / printed graphic contours sampled
5+5+7+7 across whole edges, preserving skew and border geometry.
Root 24pointside.jpg and 24pointside (1).jpg document it.
New audit DUAL_BORDER_PRECISION_GEOMETRY_AUDIT.md records model
research (Detectron2 PointRend / Mask2Former / high-res segmentation,
SAM-assisted masks, weak box-supervised candidates), source flaws
in twentyfour_centering.py, and stub segmentation risk.

Seven-card COCO export and optional YOLO11s bbox training still
have legitimate *coarse ROI* use but are NOT the final precision
supervision/24-point contour solution. No real precision model
has been trained. Current Detectron2 Mask R-CNN needs genuine
segmentation labels; simply serializing boxes as COCO does not
create them. Do not silently substitute YOLO detection again.
No application source code was changed in the research audit.


## 2026-10-18 — operator restated model-factory priority and precision requirement

Reconfirmed product priority: build *usable* Annotation Studio →
Dataset Studio → Phoenix dataset/training loops while independently
refactoring the app's overgrown, duplicated grading pipelines. The
currently proven annotation workflow is YOLO 2-class outer/graphic
rectangle prediction plus manual editing; other annotation plugin
paths do not yet provide accepted task-correct labels. Detection-box
COCO conversion is legitimate for detection, not 24-station geometry.

Source review and proposed implementation/benchmark sequencing recorded
in decisions/0013-dual-contour-annotation-and-training-plan.md. Proposed
`dual_contour_v1` reviewed source contours, canonical full-side arcs,
separate mask/COCO exports, native PyTorch high-res RGB baseline and
Detectron2+PointRend comparison. The next task is **schema/geometry
tests** before disruptive UI/trainer changes. No production code change,
new model support, or accuracy acceptance is asserted here.

## 2026-10-18 — Quad editing implemented, CI verified; GUI acceptance pending

**Operator request:** independently drag a graphic-border upper-right
corner without changing top-left or bottom corners, preserving model
inference, Tab/Space, old YOLO exports and the modular Studio boundary.

Commits on refactor/phoenix-foundation:
- 2856a27: new `shared/dataset_tools/border_quad.py` plus pure geometry tests;
- db81572: quad-aware `BorderAnnotation`, actual widget drag and overlay
  integration, same Studio controls, Studio magnifier and distinct proposal
  JSON export;
- 6247d71: isolated plugin class/IO tests and annotation CI sparse-checkout;
- 5043205: repaired accidental duplicate class-header syntax, discovered
  promptly by CI compile stage;
- 56d83c6: plugin magnifier consistency and preflight quad image bounds.

Annotation Integrity workflow PASSED at 56d83c6 (compile + contract
tests). Existing YOLO three-dataset output remains detection bounding
boxes computed from the quadrilateral's AABB. New
`src/shared/annotations/dual_contour_proposals/<stem>.json`
records edited quad geometry, image hash and applied rotation, and is
intentionally marked unreviewed/not segmentation-GT. No new trained
model or verified 24-point quality. **Do not instruct bulk reannotation
of ~550 cards until real GUI acceptance.** Changes are committed to
GitHub only; operator still needs to pull and run workstation checks.

Next queued feature after GUI acceptance: restore importing existing
images WITH their annotations into active modular Studio so editing
does not get overwritten by automatic new YOLO inference. Inspect
old `src/revolutionary_border_calibration.py` and all related archived
implementations; source check found repeated Dataset Studio JSON
prediction import methods (approx. 790,1470), not yet proved as the
actual paired-image/YOLO-label import. Compare before reusing.

Continue Gate 1/2 of ADR 0013 by defining verified review/approval,
round-trip open/reopen and optional advanced edge vertices. The current
four-point quad is an accurate editable quadrilateral, **not** by itself
a densely sampled measured physical contour. True 24-station contour
evaluation and Phoenix segmentation remain future gates.

## 2026-10-18 — first 3 real independent-quad cards accepted at source/CI level

User pushed `103bea7`: card065, card066, card067, 21 artifacts.
Code review verified six 4-vertex border polygons, correct nesting,
normalized bbox-legacy YOLO class mapping and no applied image
rotation. Confirmed actual JPEG SHA256/dimensions and three-folder
byte-identity through new regression test under `tests/annotation/`
and GitHub Actions Annotation Integrity PASS at `9ef217f`,
run 39156894354. The tests use *actual committed JPEG bytes*, not
generated mock images. All six quads are explicitly unreviewed
segmentation proposals, despite human-correction flags. No automated
pixel alignment judgment or physically measured 24-point accuracy
has yet been performed; user visual acceptance is separate.

**Immediate next work:** recover original-image + saved-label import
(and eventually quad-proposal reopening), preserving auto inference,
existing tools, Space/export and Studio’s transform ownership. Old
`src/revolutionary_border_calibration.py` contains related import
methods but must be compared thoroughly with current modular Studio
and other historical versions before integration. User's ~550 old
YOLO bbox labels are initialization/provenance assets, not reviewed
precision masks. Plan to review final editable 4-point polygons
and mark them approved via explicit workflow, rather than infer GT
from the `human_corrected` flag.

## 2026-10-18 source/CI milestone: imported YOLO labels and durable batch resume

**Operator intent:** recover the old fast workflow: choose combined 2-class
YOLO labels FIRST; choose individual matching photos SECOND; create editable
outer-first / graphic-second quads with automatic YOLO inference DISABLED;
Tab switches borders, Space exports and advances. Work through ~550
previously labeled cards without losing place after interruption.

Implemented:
- Separate `Previously Annotated Cards` group in Modular Studio:
  `1. Select YOLO Label Files`, `2. Select Matching Images`,
  `Resume Interrupted Batch`, and a confirmed-save count.
- `src/modules/annotation_studio/existing_label_sessions.py`:
  strict case-insensitive basename matching but duplicate-stem rejection,
  required 5-column YOLO detection classes 0 and 1, explicit missing/invalid
  input failures; local atomic checkpoint in XDG state (NOT Git).
- Active border plugin imports both labels into independently adjustable
  four-point quads and selects class 0. Suppresses delayed/manual AI
  inference and deferred YOLO model loading for this mode; legacy
  fresh YOLO Load Cards path remains separate.
- Only successfully written three-target exports advance persistent
  progress. Crash after 100 confirmed exports from 550 resumes on card
  101 (first unconfirmed) without guessing. Unsaved current-card edits
  are NOT guaranteed restored.

Tests: Headless Annotation Integrity run 39159287317 PASSED 79 tests
at 60b735b, including simulated 550/100 resume. Further source guard
changes on active branch await final CI confirmation. **Actual live PyQt
file-picker, card import, edit/export and restart/resume acceptance pending**.
No claim of verified image-level segmentation masks or physical edge
accuracy. First try two or three *copied* cards, not the full 550.

See decisions/0014-existing-annotations-and-batch-resume.md.
Next acceptance: small operator import/Space/restart/Resume test; then
repair any live UI issues; then teach Dataset Studio to consume explicitly
reviewed quad/contour truth, without corrupting old YOLO data.


## 2026-10-19 — Annotation Studio UI and pointer-release regression fix

OPERATOR WORKSTATION ACCEPTANCE (preceded these UI fixes):
The operator successfully corrected **5 imported-label cards uninterrupted**,
then another 5-card batch with a deliberate quit after the first card and
successful Resume at the next card. Thus paired import, Tab/Space and
interrupted-batch recovery are now operator-verified working paths, not
merely source/CI-only assertions. No claim of all 550 cards completed.

Operator supplied screenshot (1485x1024). The Detection group visibly
crowded its Run Detection and Clear controls into Export & Batch. The
operator also reported the selected border would move after releasing
the mouse and attempting to reposition the cursor, interfering with
accurate corner and side editing.

SOURCE CAUSE/REPAIR (branch commits eaef4d4, c8c3c6d, b48e676):
- `BorderDetectionSettingsWidget` set `mouse_pressed=True` on handle
  grab but `handle_release` did NOT reset that flag; the Studio also
  skipped forwarding release when cursor coordinates were outside the
  image and trusted its own stale `_mouse_pressed` marker during hover.
- Plugin `handle_release` now resets both mouse and drag states,
  cancels its pending throttle timer and leaves last edited vertices
  unchanged. Corner/side drag requires an actual active grab.
- Studio mouse motion checks Qt's physical left-button bit before
  forwarding drag; a missed release is canceled on the next hover.
  Valid active presses forward releases even when position is outside
  the image. Pre-load/outside-image presses remain unable to trigger
  release callbacks. Pointer-to-handle grab offsets eliminate snapping
  when picking up handles within their interaction tolerance.
- Existing plugin sections now live inside a vertically scrollable
  `QScrollArea` so reduced height cannot crush groups into each
  other. Detection's four buttons are a contained 2×2 `QGridLayout`.
  Model and export settings, outer/graphic selection, Tab and Space
  behavior were intentionally preserved.
- Inference confidence stays 0.25 by default for unannotated fresh-YOLO
  mode. Existing-label mode disables YOLO entirely; no claimed
  empirically optimal confidence is inferred.

VERIFIED: Annotation Integrity CI run 39220200300 at b48e676,
**84 tests PASSED**, including actual extracted click/drag/release
source methods, corner/side no-snap/grab-offset and hover-after-release
immutability, edge-of-image release and no-image startup negative test,
the original YOLO model/export/Studio tests, and source structure of
scrollable Detection controls. Checked other annotation plugin sources
for the same drag flags; this specific duplicated mouse_pressed defect
was not found in the inspected corner/surface/prompt plugins.
NOT VERIFIED: physical workstation GUI rendering at different window
sizes or practical accuracy of drag/release fix. Need operator to pull
and test on ~2 disposable cards in existing-label mode and one fresh
AI-inferred card. The magnifier remains pointer-following by design;
its changing viewport is not an edit to image-space vertices.

Immediate next step: user-run GUI acceptance: drag outer/graphic
corners/sides, release and move mouse without any actual card-overlay
movement; ensure all 4 Detection buttons are visibly inside their
group, with a scrollbar rather than overlap at smaller height.
Confirm ordinary fresh YOLO detection and imported-label Tab/Space/
Resume still operate. Only then resume bulk 550-card refinement.


## 2026-10-19 PRECISION MAGNIFIER CORRECTION — 97 TESTS GREEN

OPERATOR CLARIFICATION: Magnifier is the annotation source of truth;
operator uses main image mostly to GRAB corner/side handles. Merely
telling the operator that the zoom viewport moves is inadequate. User
requires magnified edges to show EXACT currently placed quad geometry
against the CORRESPONDING source image pixels, including after release.

Confirmed prior defect in active `modular_annotation_studio.py`:
`on_image_mouse_move` called `update_magnifier` BEFORE passing the
new mouse coordinates through `current_plugin.handle_drag`, leaving
magnifier rendered from one event behind the actual annotation. It
also recomputed cursor-to-image geometry manually from the displayed
pixmap instead of sharing the canonical Studio transform. Release
did not always repaint the final annotation in magnifier. No
evidence the old magnifier was a reliable frozen source of truth.

CODE IMPLEMENTED on `refactor/phoenix-foundation`:
- `src/modules/annotation_studio/magnifier_geometry.py` owns a pure
  `MagnifierViewport` affine source-image crop and polygon projection
  at exact original source-pixel scale 2× or 4×. Both the actual source
  crop and quad overlay pass through the SAME viewport; no re-derived
  zoom/origin from Qt's already-scaled pixmap.
- `ModularAnnotationStudio.update_magnifier` uses the current source
  pixels, shared Studio `canvas_to_image_coords`, exact crop padding,
  `cv2.INTER_NEAREST` display of raw original pixels (not
  interpolated fictional pixels), and thin live quads. A short yellow
  crosshair shows the LIVE corner/side location. The same clean image
  rotation transform is used as in the main display. The old
  crosshair anchored to the mouse no longer obscures the whole view.
- On click, the Studio locks the magnifier around the grabbed handle
  returned by the existing border plugin's `precision_target_point`
  method. During drag, geometry is modified FIRST, then the magnifier
  repaints the edited polygon over the locked photo crop. Small
  adjustments keep the viewport stationary; as a moved handle
  approaches the crop edge, it pans only enough to keep it visible.
  On release, a final repaint records the actual last position and
  the view stays locked as the cursor moves elsewhere.
- A small `Follow Cursor` button on the magnifier unlocks cursor
  tracking for manual exploration. Clicking another handle relocks
  around the new exact feature. Existing 2×/4× remain.
- New card load / completed batch clears the anchor; source card
  change clears cached rotated-image pixels (and the rotation cache
  refuses None). The plugin controls which feature is edited; Studio
  owns Qt events and image/magnifier coordinates.
- Existing approved functionality: independent corner/side editing,
  YOLO inference for fresh cards, imported-label disabled YOLO,
  Tab/Space, three legacy YOLO exports, rotated image export,
  quad-proposal JSON and confirmed-save Resume were not replaced.

VERIFICATION: GitHub Actions Annotation Integrity run
`39227192988` on commit `069c87c`: **97 tests PASS**.
Tests include real numpy/OpenCV source-pixel-nearest rendering
with a source-pixel signature, actual polygon overlay pixel
coordinates, real extracted Studio press→drag→render→release
ordering, retained lock across hover, pan guard, viewport affine
round-trip, image-edge padding, and all prior label import/export
contracts. IMPORTANT: This is headless source/runtime test of
extracted methods, **not yet operator acceptance** in PyQt/Wayland
workstation. Visual source-edge precision is bounded by scanned
image resolution and operator labels, not measured model accuracy.

NEXT: user pull branch and test with 2-3 disposable imported-label
cards at 4×. Grab a graphic corner, adjust it while observing the
magnifier, release and move mouse. Photo crop and border geometry
should remain frozen and accurately aligned; crosshair marks the
saved corner. Click another handle to recenter; click Follow Cursor
to unlock. Test a second card and a rotation, plus 2×. If the
magnifier shifts or geometry lags, request screenshot/video and
actual runtime details. Do NOT start bulk 550 reannotation until
this precision GUI gate passes. See ADR 0016.


## 2026-10-19 — User GUI feedback: free-follow after release and taller plugin frame

Operator tested the ADR 0016 magnifier on workstation and confirmed its
live border-line coordinates were accurate and did not shift after
release. But pinning the viewport AFTER release impeded inspecting
other portions of the printed graphic boundary. Operator supplied a
second Studio screenshot (window on 2560×1440 display) showing the left
plugin controls frame stopped well above the bottom of its column.
Also requested slightly stronger, but still precise, zoom-overlay lines.

Changes to active Studio `src/modules/annotation_studio/modular_annotation_studio.py`:
- The fallback modular left plugin panel gives its `controls_frame`
  all remaining VERTICAL layout stretch (1) and expanding size policy,
  instead of reserving a large empty `left_layout.addStretch()` region.
  The plugin's own independent scroll area is retained and used only
  when window height requires overflow. Other plugins' code unchanged.
- Corner/side dragging keeps the shared source-pixel magnifier viewport
  anchored and repainting AFTER each geometry modification, as
  previously implemented. On genuine release, redraw final geometry
  in the anchored view BEFORE unpinning the viewport. The very next
  mouse hover follows the cursor via the Studio canonical transform,
  without editing vertices or invoking border drag. Missed-release
  recovery also unlocks the magnifier. This reconciles live fine
  positioning with freedom to audit the entire graphic line.
- Magnifier border `cv2.polylines` thickness increased from **1 to 2
  output pixels** at 2× and 4×; source coordinates, polygon centerline,
  raw image pixels, and YOLO/quad labels remain untouched.
- `Follow Cursor` remains available as an explicit manual unlock
  while working, but is no longer required after mouse release.

Verification: GitHub Annotation Integrity workflow run
`39230520209` on commit `86c44e2`, **100 passed**.
New tests assert real-method release→hover cursor-follow behavior,
missed mouse-release recovery, absence of stale drag mutations,
tall plugin frame plus scroll fallback, and 2-pixel OpenCV overlay
legibility without changing source-geometry alignment. Also
preserved older inference, real export, Tab/Space and paired import/
Resume tests. CI is NOT a GUI size/Wayland pointer-interaction claim.
Operator acceptance pending: pull, use a disposable card, grab/edit
at 4×, release, move pointer around image *without pressing* and
confirm view tracks card while polygon remains fixed; try 2×; check
left plugin frame reaches lower window boundary and shows all
controls without scroll at 2560×1440, scroll still works when small.


## 2026-10-19 — Durable handoff after operator accepted precision annotation

The operator expressed renewed confidence in ongoing TruScore development
and explicitly requested accurate new-session reconstruction so they
do not need to re-explain previous work. Reviewed latest branch HEAD
20b5df6, active Studio/plugin source ownership, ADRs 0012–0016,
five workflow statuses, actual card094 quad/YOLO rows and prior 3-card
regression fixtures. Source and CI results agree: accepted GUI
annotation controls; no accepted true-contour segmentation training.

New data commit 20b5df6:
`src/shared/annotations/dual_contour_proposals/card094.json`
with 1571×2174 zero-rotation image, two corrected convex TL/TR/BR/BL
quads and legacy enclosing YOLO rows, plus 3 images and 3 YOLO
labels. Outer and graphic corners differ independently; combined
bboxes equal quad AABBs. JSON approval fields remain FALSE.
There is no source-backed measured per-pixel border accuracy or
actual ROI benchmark for this card. Same image Git blob SHA in all
3 exports; independent JPEG/JSON SHA256 check still to be made
for this card. Commit 20b5df6 CI: Annotation Integrity (100 tests),
Dataset Integrity, Phoenix Dataset Handoff, Phoenix Foundation,
Project Memory Integrity all PASS.

Operator's newest plan: current randomly sampled card outputs
are trials; clear trial annotations/labels when ready to start
formal dataset work, but first use a bulk renamer to assign
unique 8-digit IDs with A/B for fronts/backs because source
scan filenames may collide. This is an **unimplemented operator
plan**, not approval to delete anything. Source current pairing
rejects duplicate case-insensitive stems and saves absolute
session paths. Do a dry-run, verify backups/manifest, preserve
existing user GT, checkpoint and currently committed
card065–067 export fixtures + card094 review evidence.
The current 3-card real regression test would fail if its
files are blindly erased. See ADR 0017.

Continuity improvement: superseded 668-line SESSION_START
moved verbatim into project_brain/history/, and the active
snapshot reduced to one bounded page with reliable evidence
tiers/next tasks. [SESSION_START.md](SESSION_START.md)
is authoritative; this HANDOFF entry is chronological evidence.
`;

## 2026-10-19 — Late annotation session issue: ~100 saved quads, Back and bbox preview

The operator reported approximately 100 quadrilateral annotations.
An accidental Space followed by Back sometimes left borders
uneditable or apparently shifted. Source inspection found the
completed-card restore attempted to verify the JSON's exported-JPEG
hash against the original input JPEG; it could return failure after
partially loading another card. This is a real source defect;
the exact GUI symptom still needs native acceptance.

Changes on active refactor/phoenix-foundation: image+JSON sidecar
resolver with SHA/dimension/quad checks, exported-image frame loading,
original selected-label/checkpoint association preserved, explicit
failure and Back/Forward rollback, source image hash on future exports.
New read-only tools/audit_dual_quad_exports.py audits saved quads
against the triple-export JPEG/YOLO rows and optionally renders PNG
images with both actual polygons. No existing user files were mutated
or deleted.

Annotation Integrity **110 tests PASS** at commit 8ef770e1; all five
CI families PASS. GUI acceptance PENDING. Old records without a
source-image hash have weaker scan identity verification; confirm
preview overlays before batch renaming or merging datasets.
YOLO five-field AABB labels are necessarily axis-aligned on tilted
cards and MUST NOT be used to judge quad vertex alignment.
Straightened/rectified auxiliary detection exports and Dataset
Studio true-quad loading remain pending separate, explicit designs.

Immediate operator acceptance: pull branch after finished annotating,
copy/backup annotation outputs + batch checkpoint, run read-only quad
audit and preview, then revisit a completed card using Back,
adjust one vertex and save; verify the saved quad remains aligned and
that next/back does not substitute coarse YOLO rectangles.

## 2026-10-20 — Native Back-navigation accepted for one completed card

The operator continued annotating, then navigated Back one card in
the real desktop UI. Previously adjusted quadrilateral borders stayed
in their correct positions and remained interactive/editable. This
satisfies the immediate one-step Back-navigation acceptance for the
2026-10-19 exported-JPEG/quad restore repair.

Do not extrapolate to a full validation of roughly 100 saved cards,
all Forward/Back/restart/re-save sequences, physical edge accuracy or
mask supervision. Existing YOLO detection bboxes still do not preserve
quad tilt. Next useful engineering work is Dataset Studio native-quad
import/preview and an independently sampled read-only corpus audit;
keep original scans, JSONs and export JPEGs intact.

## 2026-10-20 — Dataset Studio enterprise project creation and native quad verification

The operator shared the actual two-column Dataset Studio Project
Configuration screenshot and explained the create/open/recent project
flow plus five downstream tabs. Rather than create a parallel editor,
we extended the existing Dataset Studio configuration selectors with
two explicit under-`border_detection_2class` model candidates:
`High-Resolution RGB Dual-Contour Segmentation` and
`Detectron2 PointRend + Mask R-CNN`. They show honest NOT
BENCHMARKED/RESEARCH status rather than fabricated accuracy figures.

A pure shared dual-quad importer verifies the original
`dual_contour_proposal_v1` against the exact exported JPEG and
validates class 0 outer/class 1 graphic pixel quads. Import label
classification distinguishes source quad JSON from COCO detection,
COCO instance segmentation and arbitrary JSON. Dataset Studio
Verification draws the actual quads with aspect preserved; unmatched
hashes and geometry fail instead of showing YOLO boxes. The new
pipeline format checker labels imports as inspection only, and
rejects PointRend COCO masks until that distinct importer is built.

Preserved existing YOLO bbox tools, other dataset/pipeline choices
and sole currently supported YOLO11s Phoenix publication contract.
No COCO masks were fabricated, no actual RGB/PointRend trainer built
and no hardware acceptance claimed. Follow-up: operator must verify
Create Project → Images → Labels (card094.json) → Verification
for one real pair on the workstation. Next engineering gates:
canonical human-approved contours, real model-specific mask/COCO
export, separate trainer adapters/ROCm acceptance and shared 24
station evaluation. Compare older source converters and Checkplz
before touching existing export/architecture.

## 2026-10-20 evening — Six-card, BOTH contour model options accepted in real Dataset Studio GUI

**Operator report (real workstation acceptance):** They used *both*
new model/pipeline choices in Dataset Studio, imported six JPEG card
images and their matching saved quadrilateral JSON labels, and saw
the saved border outlines for all imported examples under both
choices. Model choices:
1. `High-Resolution RGB Dual-Contour Segmentation`.
2. `Detectron2 PointRend + Mask R-CNN`.
The five-tab Dataset Studio flow was previously described as Images,
Labels, Predictions, Verification, Export/Analysis; this GUI acceptance
covers model selection, image+quad import and visible border overlays,
not testing Predictions inference or Export/Analysis handoff. It is
a real-GUI acceptance upgrade beyond the source-only test assertions
in the previous entry. Exact file names of the operator's six-image
sample are unspecified; do not invent them or treat card094 as all six.

**Source and CI checkpoint:** code/continuity snapshot before this
report was commit `a02d0dfc471cc6c5d731da1b6873d3589a921854`
on `refactor/phoenix-foundation`. All five workflow families PASSED;
Dataset Integrity reported 55 passed. The native quad validator checks
exported-image SHA, class order, pixel bounds and geometry, while the
Verification view draws the true four-vertex outlines. The new model
choices are *preview-only* and not registered as Phoenix training
handoffs. No model results, genuine COCO masks or ROCm PointRend/U-Net
training were produced. The recently reported one-card Annotation
Studio Back/restoration also had operator GUI acceptance. Approximately
100 newly edited local quads and approximately 550 coarse historic
YOLO labels exist by report but have no completed bulk audit.

**Authoritative follow-up in the next session** (read this and current
SESSION_START.md, never follow stale dated backlog):
1. Preserve operator data; no bulk rename/reset/delete of trial
   annotations, checkpoints or required 065–067 regression fixtures.
   Proposed unique eight-decimal-digit ID + A/B face mapping is not
   yet approved; handle physical-card/face grouping, hashes/backups.
2. Sample-audit visually precise outer/graphic quad placement and
   exercise negative image-hash/mismatched JSON GUI behavior. Determine
   whether four straight segments suffice or editable intermediate
   contour vertices/mask tracing is necessary; distinguish
   `human_corrected` from explicit `human_reviewed`/
   `segmentation_ground_truth` approval.
3. Build one approved model-neutral `dual_contour_v1` contract;
   image+geometry validators and Dataset Studio verified export
   adapters: (a) native-resolution two-class masks/edges for an RGB
   boundary-aware network, (b) genuine COCO instance polygons/masks
   for PointRend + Mask R-CNN. No conversion from unreviewed boxes
   may be labeled real segmentation truth.
4. Extend exact Dataset Studio → Phoenix capability registration,
   preserving the existing bbox-only YOLO11s path; implement only
   real model-specific trainers, check PointRend compiled ops on AMD
   ROCm 7900 XTX and real train/validation/checkpoints.
5. Compare both models on identical physical-card-held-out splits;
   boundary distance and the correct **24 full-side centering stations**
   (top5, bottom5, left7, right7), skew and failure handling matter
   more than a fabricated accuracy percentage. Audit current
   twentyfour_centering.py and historical/Checkplz code before fixes.

No source files, user training samples or local project files were
modified as part of recording this operator acceptance. Maintain
`project_brain` as continuity source of truth; GitHub active
development branch is `refactor/phoenix-foundation`, not main.


## 2026-10-21 — Continued annotation alongside inventory preflight

Operator confirmed they will keep annotating during engineering. At each
future training test, use the actual number of reviewed/eligible saved cards
then available, not a fixed 550-card target. Report excluded cards and
physical-card-held-out split counts; do not count unreviewed quad proposals
as segmentation ground truth. No local image count was independently audited.

Implemented a narrow read-only preflight in the existing
`tools/audit_dual_quad_exports.py`: `build_inventory` plus optional
`--report-json /outside/annotation/root/inventory.json` supports
pair integrity, exact JPEG hashes, duplicate case-folded stems, possible
same-image bytes across stems, leftover bbox exports and claimed source
hash provenance. JSON output is exclusive-create outside annotation source;
it neither renames nor removes cards, labels, checkpoint state, or QA fixtures.
Current proposals report `segmentation_training_ready: 0` regardless of
corrected/reviewed flags because source contract is proposal_v1, not approved
dual_contour_v1. No reviewed masks/trainer adapter has been implemented.

Verification: Annotation Integrity 114 tests PASS, workflow 39551139211;
Dataset Integrity, Phoenix Dataset Handoff and Phoenix Foundation PASS on
commit 7016ef2. Earlier Project Memory Integrity failed its 185-line
SESSION_START bound due to the prior session's dynamic-dataset note;
compressed that note and run 39551288792 passed. Subsequent GitHub
CI statuses must be checked at the actual development branch HEAD.

Next: ask operator only for still-open A/B naming and approval semantics
when they become necessary for a destructive migration/review workflow;
otherwise advance human-reviewable contour approval and true mask adapters
by reusing current `dual_quad_dataset` and model-specific training contracts.
Preserve actual operator annotation work throughout. This was a source/CI
slice only, not workstation execution or a certified precision baseline.


## 2026-10-21 — Modular Studio-wide review receipts, border plugin opt-in

Operator reiterated the crucial modular boundary: Studio-global options
should be implemented once, not repeated within each plugin. Plugin-specific
controls/data stay with their plugin, shared validators remain independent.

Implemented:
- `src/shared/dataset_tools/annotation_review.py`: plugin-neutral review
  candidate registry/preflight using the existing dual-quad source validator,
  explicit per-component reviewer confirmations, immutable
  `annotation_review_v1` SHA-bound receipts outside the quad proposals.
- `src/modules/annotation_studio/plugins/base_plugin.py`: optional
  `get_review_candidate()` interface, returning None by default.
- `src/modules/annotation_studio/plugins/border_detection_plugin.py`:
  review-candidate adapter for exact saved rotated image + two-border JSON,
  rejecting unsaved live vertices AND wrong original source-image hashes
  (even when the filename matches); no review dialog/file writing.
- `src/modules/annotation_studio/modular_annotation_studio.py`: Studio-wide
  Review Saved Annotation control with reviewer input and per-component
  visual confirmation, cancellation, warnings and status. No plugin-specific
  branching in the Studio UI.
- New tests cover source changes, no-clobber, incomplete approval, source
  pairing, plugin/studio split, cancellation and explicit negative GT flags.
- `project_brain/decisions/0018-studio-plugin-review-ownership.md` adopted;
  corresponding index entry and refactor status updated.

Verification on code checkpoint `def63a5`: Annotation Integrity run
39561074914 **120 passed**, all five workflow families PASS. CI is not
operator GUI acceptance; no local corpus bulk audit or ROCm mask training.
Actual saved quad proposal fields remain unreviewed/not segmentation-GT;
the separate receipt explicitly says `training_ready=false` and must never
be treated as a mask or human-measured accuracy.

Next: operator spot-check new Studio review button on an already-saved
card; approve only when four straight segments visually fit the true
outer and printed border. No need to stop concurrent annotation.
Engineering: define/load/validate `dual_contour_v1` using attested source
identity and explicit full-boundary adequacy, including intermediate
vertices where four points are insufficient. Then Dataset Studio adapters
and real Phoenix segmentation, grouped evaluation and 24-station geometry.


## 2026-12-10 — Shared-image Annotation Studio export implementation

The operator asked to accelerate delivery and begin obtaining real results,
while retaining protection against irreversible data loss. This is an
explicit priority adjustment: work in small, useful slices, avoid repeated
broad planning/audits, and move toward the first valid training run. Preserve
the mission's accuracy requirements and truthful evidence; speed is not
permission to fabricate masks, trainer support, metrics or acceptance.

For the immediate Annotation Studio request, the active border plugin was
confirmed to write the same rotated JPEG three times, once into each YOLO
target. The combined JPEG was also the image source for the quad JSON,
completed-card restore and review. The operator's desired structure was
interpreted as one image folder and four annotation folders:
three YOLO label outputs (outer-only, graphic-only, combined two-class) and
one dual-contour proposal JSON folder.

Implemented on `feature/annotation-shared-image-export`, branched from
`5541cf7bd47e6af8dee11dfcd455be70caf31cae`:
- Active Space-bar exporter writes one shared rotated JPEG to
  `src/shared/annotations/images/`.
- Writes the three existing YOLO label variants without changing class IDs
  or coordinate serialization.
- Writes proposal JSON with SHA-256 of the shared exported JPEG.
- Adds `annotation_export_paths.py`; canonical shared image is preferred.
  Legacy three-copy exports remain readable when their extant copies match.
  Conflicting legacy copies fail explicitly. Existing legacy copies are not
  deleted or overwritten.
- Completed-card restore, review candidate lookup and read-only quad audit
  resolve the shared or legacy image location.
- Regression tests updated for one image write and canonical path cases;
  legacy fixtures and tests remain intact.

No original scans, source labels, exports, proposals, review receipts,
checkpoints or committed QA fixtures were moved, renamed or deleted.
No local filesystem was accessed. No trainer, dense mask adapter, or
segmentation ground-truth approval was introduced.

At the time this entry was written, CI and operator GUI acceptance were
still pending. Record actual outcomes in the follow-up entry; do not label
the subsystem fully verified based only on source changes or CI.
See [ADR 0019](decisions/0019-annotation-shared-image-export.md).


## 2026-12-10 — Dataset Studio Verification workspace implementation

The operator confirmed the repaired Annotation Studio shared-image branch
was pulled. Continued on a separate feature branch,
`feature/dataset-studio-verification-views`, based on PR #2 head
`af9c3e2ea4694e3dbf3c64d74271cf2264b6803d`.

Extended the existing Dataset Studio Verification tab with a single global
thumbnail selector. Original Annotations draws the saved outer and graphic
quads; Mask 1 and Mask 2 grid options are present but disabled until actual
approved mask targets exist. The detail preview is wider and side-by-side,
with an independent Mask 1/2 selector and an explicit NOT GENERATED pane.
The source annotations and generated targets are never conflated.

Added source-level regression assertions. At this handoff point, CI and
native Qt GUI acceptance are pending. No mask conversion, model/trainer
implementation, Phoenix handoff, dataset mutation or local filesystem
operation was performed. See ADR 0020.


## 2026-12-10 — Dataset Studio Verification CI result

On head `2fdfecde2ffce268c9e7899e383a477a54c4bd62`, all three PR #3
workflows passed:
- Dataset Integrity — 48678002366.
- Phoenix Dataset Handoff — 48678002370.
- Project Memory Integrity — 48678002388.

The earlier Dataset Integrity failure was on the prior head
`6a97b04`; its source assertion was corrected and the newer run passed.
CI verifies source contracts and integration integrity only. Native Qt
layout/interaction acceptance is still required. PR #3 remains draft.


## 2026-12-10 — Dataset Studio operator feedback and legibility patch

Operator confirmed that renaming exported images away from their original
basenames broke source JSON pairing; restoring original names yielded 25/25
recognized labels and restored contours in both Verification grid and detail
preview. This is consistent with the immutable source-image hash/basename
matching contract; preserve source pairs.

Operator then reported both contours were too thin and verification
thumbnails touched/overran the right cell edge. On
`feature/dataset-studio-verification-views`, the follow-up patch introduces
one shared native-source overlay renderer that computes stroke widths for
the final display size (2.5 px grid, 3.5 px detail), adds dark under-strokes,
and uses electric cyan (physical edge) plus vivid magenta (graphic border).
The verification image child is reduced to fit the true inner card width
after frame borders and margins and scales to the label's contents rectangle.

No source geometry, image, JSON, proposal, or label was modified. CI and
operator retest of this latest patch are pending.


Latest visual patch/test head
`8fd7c1d7ac0464766a47161176d17da1e899153e` passed all three workflows:
Dataset Integrity 48684064789, Phoenix Dataset Handoff 48684064662, and
Project Memory Integrity 48684064708. The first test run caught an obsolete
source-string assertion after consolidating polygon drawing into a shared
renderer; the assertion was updated to test the shared method, and the latest
run is green. Operator must retest the visual change in Qt.


## 2026-12-10 — Dataset Studio grid spacing and contour weight refinement

Operator supplied a new screenshot. The cards no longer overflowed their
cells, but there was too much space between cells and too much unused padding
inside each card; contour strokes were still too heavy. Latest patch:
- Set verification FlowLayout spacing to zero so cards can sit directly
  adjacent.
- Expand thumbnail image to 57px usable width inside the 65px card and
  restore image height to 81px.
- Preserve electric cyan / vivid magenta while reducing visible stroke to
  1.0px grid and 1.25px preview; dark under-stroke reduced to a subtle
  0.35px display-equivalent addition.
- No annotation source, image, label, or geometry changes.
CI and operator retest pending.


## 2026-12-10 — Operator acceptance and dense contour Gate 1

The operator supplied a final Dataset Studio screenshot and accepted the
Verification workspace appearance and behavior. Their preceding test
confirmed 25/25 image/label matches when original image basenames were
preserved, with both original contours visible in grid and detail preview.
The final screenshot accepted the compact adjacent cells, fitted thumbnails,
cyan/magenta contour visibility and side-by-side preview. This is native Qt
GUI acceptance of the Verification UI, not mask or training acceptance.
See ADR 0020.

Started the next engineering gate on
`feature/dual-contour-ground-truth-contract`, stacked on the accepted
Verification branch. Archaeology compared active four-point quad editing
with legacy rectangle calibration and bbox-oriented detection modules; no
reusable dense contour editor was found. Added the separate read-only
`dual_contour_v1` source validator and synthetic regression tests (ADR 0021).
It validates native-pixel ordered dense paths, semantic corner and side-arc
topology, partial/unavailable/ambiguous status, exact image hash/dimensions,
face/rotation metadata, simple path geometry and nested outer/graphic
relationship. It always leaves training readiness and segmentation GT
false pending separate review attestation and model-specific conversion.
No current quad proposal, YOLO label, image or checkpoint was modified.
Head `391c0dad3a3eda51f7c5e1deabd7f93cdf896f97` passed Dataset Integrity 48688001419 (70 tests) and Project
Memory Integrity 48688001625. The first attempts caught a sparse-checkout
omission and a case-sensitive test assertion; both were corrected before
the passing run.


## 2026-12-10 — Dense contour editing model (Gate 2a)

On `feature/annotation-dense-contour-editor`, added the Qt-independent
`EditableContourPath` model (ADR 0022). It starts from the existing quad,
supports intermediate point insertion/movement/removal, retains semantic
corners and side-arc ranges, rejects invalid geometry atomically and resets
the in-memory review flag after edits. Regression tests cover these rules.
This is not yet the visible Qt editor and does not write sidecars or masks.
PR #5 / CI pending.


Gate 2a CI evidence: head `6e3d5192907a83ff93de79f8ea3dfa163b1be70f` passed Dataset Integrity 48688655794
(78 tests) and Project Memory Integrity 48688655817. An initial assertion
tested corner removal on a four-vertex path, where the minimum-size guard
correctly fired first; the test was corrected to test protected-corner
removal on a five-vertex path. Production geometry code was unchanged by
that test correction. Qt canvas integration remains the next step.


## 2026-12-10 — Dense contour canvas and sidecar save (Gate 2b)

PR #6 adds opt-in dense contour modes (Off / Insert / Move / Remove),
separate dense overlays and vertex handles in the main canvas and magnifier,
and an explicit face selector. The Save Dense Contours action requires the
existing current saved image/quad pair, validates the new dual_contour_v1
record against exported image bytes/dimensions, and publishes a content-
hash-versioned sidecar atomically without overwriting prior revisions.
Sidecars remain unreviewed and not training-ready. Existing quad, YOLO and
Space-bar exports are unchanged. Annotation Integrity run 48689740416
passed (129 tests). Native Qt acceptance and real sidecar-save retest remain
pending. See ADR 0023.



## 2026-12-11 — Dense contour mode redraw/cache defect and correction

Operator testing found that selecting Insert Vertex did not visibly expose
the dense vertices and that insertion was not usable. Source inspection
showed that the Studio's generic quick-redraw cache is keyed to rotation,
selection and annotation geometry version, but not to plugin-owned
`dense_edit_mode`. The border plugin changed modes and called the cached
redraw, so the old overlay could be reused. The click interface itself
already existed; the earlier hypothesis that the widget lacked
`handle_click` was incorrect and was not implemented.

The correction remains in the border plugin. Its
`update_visualization(force_redraw=False)` now forwards the force flag to
the Studio's existing redraw method, and `set_dense_edit_mode` requests a
forced redraw. Insert Vertex uses the nearest projected point on the active
contour segment and enforces an 18-source-pixel hit tolerance. Selected-path
vertex handles are enlarged and receive a dark contrast halo. The generic
`modular_annotation_studio.py` is unchanged.

New regression tests cover cache-bypassing mode changes, nearest-segment
projection and visible selected-path handles. CI and native Qt operator
retest remain pending; previous 129-test CI does not verify this correction.
See ADR 0023.


## 2026-12-11 — Completed-batch review navigation correction

The final card remains loaded after the annotation batch reports completion.
The completion state blocks duplicate Space-bar export without disabling
Previous navigation. A successful previous-card load clears completion state;
failed loads preserve it. Three regression tests were added, and the operator
reported 34 passing tests in the focused local suite (not CI). Native Qt
acceptance remains pending.

The operator reaffirmed the intended workflow: keep the four-corner Original
Quad editor as the simple default, inspect/adjust the two detected borders,
press Space to save/export and advance. Dense contours stay available but
opt-in for the rare irregular card. No additional shortcut/toolbar workflow
is planned. The next major objective is valid dual-contour segmentation data
through Dataset Studio, not further annotation UI expansion.


## 2026-12-11 — Explicit dual-contour conversion and pre-review mask previews

Operator clarified that Labels must expose two ordered, separately confirmed
actions: first convert imported quad labels to dual-contour sidecars; only
after that operation completes, generate the outer and graphic masks. Neither
operation may run on import, project selection, pipeline selection or other
background triggers. Verification compares the original contours with the
saved masks; it is not the first mask-generation stage.

PR #6 now implements this workflow. Conversion is manual and preserves valid
sidecars. The second action is disabled until conversion reports at least one
generated or existing valid sidecar. The preview-mask service validates the
exact source image and sidecar, requires both complete contours, writes
native-resolution grayscale PNGs to a separate preview directory, and uses
create-if-absent publication. It does not create review receipts, certify
segmentation ground truth, or mark a dataset training-ready. Verification's
grid and independent detail selector load the saved preview files. The final
reviewed exporter remains separately gated by current SHA-bound receipts.

Added tests for binary native-resolution masks, absence of review receipts,
idempotence and preservation of existing masks; updated Dataset Studio source
contract tests and the sparse-checkout Dataset Integrity workflow. Project
brain decision ADR 0026 records the new contract and supersedes ADR 0025's
automatic-preparation/export-only-preview workflow.

At head `9c48f3b`, Dataset Integrity, Annotation Integrity, Phoenix Dataset
Handoff and Project Memory Integrity passed. Phoenix Foundation was still
running at the last check. Native Qt acceptance and real-corpus processing
remain pending. No corpus annotations or images were changed.


### Verification overlay follow-up — 2026-12-11
Operator confirmed explicit Labels conversion and mask generation succeeded. Native Verification showed disabled grid mask modes and unequal preview scale. Screenshot supported the padding discrepancy. Commit c591464 enables available mask modes, adds independent 0–100% opacity controls (50% default), removes unequal padding and caches display-sized mask/source layers. No dataset files changed. Shared Images-tab thumbnail reuse, cache lifecycle, missing-mask behavior, regression tests and native GUI acceptance remain to be verified; do not claim training readiness or completed training from this change alone.


### Native Verification acceptance — 2026-12-11
Operator tested 50 images and labels, confirmed existing masks rediscovered after restart without conversion or generation, detail opacity and preview working, grid mask overlays visible at default 50%. Initial grid slider was compressed by header layout. Commit 2973010 moved opacity to a separate row within the header; operator confirmed the fix worked. Native visual acceptance of the requested controls is complete. Pixel-level alignment regression, stale-mask hash binding and latest CI evidence remain outstanding. Next priority: review/approval and dataset export to Phoenix, followed by actual corpus training. No corpus training claimed.


### Dataset-wide approval and exclusion — 2026-12-11
Operator requested one approval for all included prepared cards, with opt-in exclusion in the Verification header. Commits fe8af46, 2463897 and 79c302f implement batch approval, membership-bound export gating, non-destructive exclusion, project exclusion-path serialization, restore-all and stale queue guards. All five CI workflows passed at 79c302f. Native GUI behavior, project reload through the enterprise loader, mask content freshness and actual corpus export remain unverified. Approval is session-local; original images, sidecars and masks are retained. Next: native acceptance on a small subset, including exclusion, restore, restart and export. No training claimed.


### Pipeline-aware export dashboard — 2026-12-11
Operator confirmed native exclusion and restoration of two cards, batch approval of 50 images, and successful export reporting 50 RGB images, 100 masks and 100 COCO instances. Split manifest and training-ready contract have not yet been inspected; no training claimed. Operator screenshot revealed detection-only metrics on the contour pipeline and clipped export panel labels. Commit bcde2b0 switches analysis and visible export controls by contour pipeline, scopes frame styles to named panels, and distinguishes contour validity, mask file presence, approval and export readiness. All five CI workflows passed at bcde2b0. Commit 38cccfa adds pipeline switching and scoped-style regression checks; latest CI and native layout acceptance pending. Preserve exported corpus. Future architecture should use an extensible capability registry with modality-specific requirements including photometric stereo, rather than proliferating UI conditionals.


### Restoration failure and native legacy export recovery — 2026-12-11
Native loading of test5 aborted in a Qt timer callback calling a missing load_project_data method. Earlier initialization saved empty progress before restoration. Commits ed2704e, 758dd30 and bf05087 guard the callback, persist explicit image/label membership and exclusions, suppress premature saves and atomically publish progress. Commit 632a984 adds exact-membership, missing-file and legacy rejection tests. All five CI workflows passed at bf05087 and 632a984. Native reload remains unverified; legacy project metadata may already have been overwritten. Do not infer membership from the source directory.

Original export test5_DualContour_20261211_165248 contains 50 RGB images, 100 masks and 100 COCO instances, but contract split_ready/training_ready were false because TestNNN.jpg names had no physical card identity. Operator explicitly confirmed all 50 are distinct physical card fronts. Commit b9f43bc adds scripts/recover_legacy_dual_contour.py, requiring explicit confirmation, verifying image hashes and binary native-size masks, assigning six-digit IDs, using the existing deterministic grouped splitter, and publishing a separate copy with identity provenance. Operator successfully ran it: test5_Recovered, train 40, validation 5, test 5. Original export preserved. All five CI workflows passed at b9f43bc; recovery-specific automated tests remain outstanding. Commit 4e459ea replaces deprecated Pillow getdata with getcolors; latest CI/native verification pending. No actual corpus training yet.

Operator explicitly prioritizes Load Existing Project and Export tab as vital production workflow. Next acceptance gates: restore exact membership and exclusions without premature writes; safely recover legacy membership from verified export evidence; rediscover prepared masks and current SHA-bound reviews; display correct pipeline metrics and readiness; validate and reopen existing exports independently of session-local approval state; publish separate Phoenix queue copy and train. Do not require reannotation, re-export or manual metadata edits merely because the app restarted. Preserve original source and export files. Native dashboard layout, failure-state UI, recovery regression tests, trainer queue handoff and actual ROCm training remain outstanding. Default 512 training resolution is a smoke-oriented setting, not proof of high-resolution training.

### Existing-export queue and worker lifecycle — 2026-12-11
Full annotated corpus is 524 cards; test5 is only a 50-card subset. Preserve all original annotations. Commits 939a727 and 2f436dd add Queue Existing Reviewed Export to the contour Export tab, independent of session-local approval, with trainer contract/record preflight on a separate staged copy. Commit 1c1e3a7 moves copying and validation into QThread with phase status, failure logging and staging cleanup. Commit 88f39b8 guards duplicate destination names within the process and waits for active queue workers at Qt shutdown. Native GUI, shutdown and queue acceptance, cross-process publication safety, dedicated regression coverage, and current CI remain unverified. Existing project restoration and legacy membership recovery remain outstanding. No actual training yet. Test test5_Recovered first, then scale to the full 524-card corpus after acceptance.

### Native restoration acceptance — 2026-12-11
All five CI workflows passed at fcd0784. Legacy test5 initially reopened empty without crashing: its saved JSON had zero counts, null data_path, and no membership lists. User confirmed 524 original images and proposals in /home/dewster/Vanguard, with 50 prepared contours and 100 preview masks in Vanguard-pr6. Read-only checks matched all 50 exported image hashes, proposals, revision-qualified prepared contours (using the actual lookup helper), and both preview mask paths. With explicit user permission, local project JSON membership was recovered atomically with timestamped backup test5.json.backup_20261211_181202_683869. User confirmed restoration worked; screenshot shows 50 images, 50 valid contours, 50 masks per component, 50 approved images, 100% coverage and current batch approval. Existing export location is still not automatically restored; panel says no export created. Next native gate: Queue Existing Reviewed Export -> test5_Recovered -> Phoenix. Permanent in-app legacy recovery and automatic export pointer restoration remain outstanding. No source annotations changed.

### Native queue acceptance — 2026-12-11
User confirmed Queue Existing Reviewed Export succeeded and published /home/dewster/Vanguard-pr6/exports/training_queue/pending/test5_Recovered. Native existing-export handoff passed for the 50-card recovered subset. Next gate: Phoenix queue discovery, job configuration and actual ROCm training. Default queue configuration uses 512-pixel inputs, batch 1, 50 epochs; this is a baseline, not final high-resolution training. Failure and shutdown cases remain untested.

### First real training acceptance — 2026-12-11
Native test5_Recovered run completed successfully on user's ROCm workstation. Run ID test5_Recovered__20261211_190133_147370. 40 train images/800 patches, 5 validation, 5 held-out test; 31,043,586 parameters; FP16, AdamW, lr 0.0001, batch 1, 50 requested epochs. Early stopping at epoch 14 restored epoch 4 best validation mean Dice 0.9290. Held-out outer Dice 0.9644753, graphic Dice 0.9097744, mean Dice 0.9371249, mean IoU 0.8829354. Logs confirm best/final checkpoints, periodic checkpoints 5/10, resolved config, history, test metrics, completed queue lifecycle. Five test cards are insufficient for grading-level accuracy claims. Boundary displacement/corner/centering metrics and visual inference acceptance outstanding.
User reported queue launched separate trainer GUI which displayed stale defaults, epoch 0/0, no useful live metrics and closed automatically at completion. Source inspection confirmed subprocess --dataset --auto-start --auto-exit. Preserve independent queue process and allow new submissions/configuration while worker trains. User requires control of epochs, LR, batch, scheduler and other supported hyperparameters; defaults must be editable, unsupported settings disabled with explanation. Queue jobs must persist resolved configuration, lock active configuration, and trainer GUI must show actual worker vitals/metrics, graphs and retained completion results. Audit existing backend capabilities before wiring controls; no fake settings. Dedicated logs, fault isolation and checkpoint safety remain required. No GUI fix implemented yet.

### Phoenix responsibility separation — user direction 2026-12-11
User proposes the independent Phoenix Queue GUI own model selection and training configuration, allowing configuration of future datasets while the trainer executes an active job. Phoenix Trainer should execute the configured job and provide accurate live monitoring and retained results, not a second conflicting configuration UI. Dataset Studio publishes validated dataset contracts; queue owns editable per-job settings and scheduling; trainer consumes a locked resolved job configuration. Proposed acceptance criteria: explicit unconfigured/ready states, reusable presets, multiple independent runs against the same dataset, supported-only settings with explanations, immutable active configuration, independent process lifecycle, persistent metrics and completion view, safe checkpoints and concurrent submissions. Audit actual backend capabilities and existing queue/trainer wiring before implementation. These are design requirements, not implemented features.

### Queue configuration and trainer monitoring implementation
Commits 3647405, c9b73c2, 84fac3c, 8bb76d2: pending dual-contour jobs now expose epochs, batch size, patch size, LR, Adam/AdamW, weight decay and checkpoint interval; cosine scheduler remains fixed. Explicit approval is bound to saved settings, invalidated on edits, and required for dispatch. Trainer callbacks populate loss series, contour metrics and resolved config; queue-managed mode hides standalone controls. Completion status uses actual epoch rather than requested total. All five existing CI workflows passed on c9b73c2 and 84fac3c; latest presentation commit and native GUI remain unverified. Outstanding: targeted regression tests, draft preservation on queue refresh, full backend configuration coverage, persistent completion viewer independent of worker exit, hardware telemetry, multi-run dataset reuse, and safe recovery. No native pull requested yet.

### GPU-first queue configuration
User explicitly requires actual RX 7900 XTX/ROCm capabilities to drive offered training options. 220dbe5 persists unapproved drafts; 33c5d8d adds regression tests (all five CI workflows passed). 241c367 exposes precision, early stopping, accumulation, clipping, seed, deterministic mode and loader workers. 52d1480 adds mixed precision convolution/autocast/backward/AdamW probes. 16cb268 runs capability probe in isolated child process, filters queue precision options and blocks unverified dispatch before moving dataset; f846657 adds capability selection tests. Latest changes await CI/native verification. Probe is a small workload, not a guarantee of full model compatibility. Outstanding: worker-side precision enforcement audit, refresh/reprobe controls, telemetry, persistent completion monitor, scheduler choices, full configuration validation and recovery. Preserve all user datasets and completed artifacts.

### Native AMD telemetry
Primary native environment: CachyOS (Arch Linux), fish shell, RX 7900 XTX 24 GiB, ROCm 7.2, PyTorch 2.13.0+rocm7.2. Preserve portability across Arch-based distributions. 5079c86 validates resolved precision in trainer preflight. aa8f626 adds read-only sysfs telemetry; 8c6e606 tests sensor units and ambiguous device discovery; 28c045f integrates two-second sampling into trainer UI. Missing sensors display N/A; multiple AMD devices require explicit PCI mapping. Sampling currently runs on GUI thread, not training thread; persistent telemetry history and worker-independent completion view remain outstanding. CI and native verification required before declaring ready.

### Native queue usability feedback
All five CI workflows passed at 1229ef3. User opened updated queue on CachyOS and reported FP32, FP16 and BF16 available in pending-job editor. Completed job retained; reviewed export queued again. f2b29ed increases cards to 110px and adds Copy Dataset Details including accelerator report and drafts. 37f05ee/f1cbd72 default operations monitor to current session with optional recent history (350 events); full JSONL retained. c07fb99 tests fresh session and preserved historical errors. New changes await CI and native visual verification. Next native gate: short approved run, verify live trainer metrics and GPU sensors, preserve prior artifacts. Completed-job reuse and searchable history remain outstanding.

### Native BF16 training gate — 2026-12-11
CachyOS RX 7900 XTX, ROCm 7.2.53211, PyTorch 2.13.0+rocm7.2: queue capability report ready, fp32/fp16/bf16/backward_step true, no precision errors. Approved config matched requested settings; BF16 run test5_Recovered__20261211_200653_875243 completed 5/5 epochs, batch1, patch512, AdamW lr0.0001, accumulation1, seed42, deterministic, early stopping disabled, checkpoint interval1. Queue start 20:06:50, completed 20:12:14. Epoch times 98.04/53.16/51.78/51.85/53.48s. Best validation mean Dice .8890 epoch4; held-out test outer Dice .9181353, graphic Dice .8613505, mean Dice .8897429, mean IoU .8025633, five test images. All five periodic checkpoints plus best/final and history reported saved. User confirmed native AMD telemetry functioning, GPU ~100%, VRAM ~4.8 GiB. User explicitly wants detailed training logs and live metrics in trainer, queue limited to scheduling/lifecycle. 2506e99 adds throttled batch reporting; 85aba4c adds trainer batch UI and log height; these post-run changes need verification. BF16 slower than previous FP16 baseline in these noncontrolled runs; do not infer precision-only accuracy difference. Outstanding: queue log separation, live validation phase, elapsed/ETA, persistent completion view, controlled benchmark, native batch UI verification.

### Trainer tabs and independent results viewer
User requested dedicated tabs and results remaining open after training. 4e53d42 separates overview, analytics, hardware and console; 35fc792 adds results tab; 2f6c9c6 reads actual held-out metrics artifact. 79d77d2 adds standalone read-only results viewer (no torch imports); 8b64892 launches viewer before worker exits, preserving queue process-based dispatch. Viewer currently presents JSON reports, not graphical historical dashboard. Native process handoff, CI, report filename verification and regression coverage required. Important unresolved issue: repeated dataset names may collide in completed/failed directories; queue poll currently checks directory existence rather than unique run identity. Fix before next repeated native run. Do not move or delete existing user artifacts. Queue log ownership, ETA and hardware graphs remain outstanding.

### Queue identity safeguards
32521b2 assigns UUID-backed directory names and queue_job_id to newly submitted reviewed exports, retaining dataset_name. f870014 excludes hidden staging directories from pending reconciliation, allocates numeric UI IDs above current maximum, and blocks dispatch when a terminal directory already exists with the same basename. Existing legacy entries are not migrated. Remaining: test these guards, audit other discovery paths and worker-side terminal publication, implement repeat-run and historical viewer actions, verify CI/native lifecycle. No existing artifacts modified.

### Repeat training and historical results
3d9ab9f adds terminal-job Create New Training Run and Open Training Results actions. eb4d984 stages independent UUID jobs, copies only reviewed payload and requested configuration, clears approval and excludes historical run references. 16c8089 validates staged payload using actual trainer contract/record preflight. 4be572d tests unique copies, approval reset, original preservation and rejection cleanup (mocked validator). 63e97b5 reports copying/ready/failure through queue main-thread events and explicitly registers the published job. Four CI workflows passed at 4be572d; Phoenix Foundation was still running when checked. Latest CI and native verification outstanding. Verify real export filenames and approval gate, watcher ignores hidden staging, viewer artifact filenames and independent process handoff. No native data changed.

### Native repeat run and dashboard redesign
Native aa510be: phantom .repeat staging entry gone after restart; two completed and one unconfigured job preserved. Repeat job FP16 5 epochs, 512 patch, batch1, checkpoint every epoch, no early stopping completed; live batch 645/800 at 22.1 patches/s confirmed. Run test5_Recovered__20261211_204548_587879: held-out mean Dice .9295736082, mean IoU .8693247735, outer Dice .9531970447, graphic Dice .9059501717, five test images; best validation epoch4 mean Dice .9214169394; epoch durations 40.53/38.96/39.94/39.90/38.31 seconds. Independent results viewer opened, but manifest filename incorrect; 2dc03e0 fixes to run.json. User wants full-height queue config, analytics without nested scroll, graphical hardware and results. 22487a9 expands analytics and GPU/VRAM bars; a28113a moves diagnostics to separate tab; fd89b7b adds rolling hardware history; 1802e7e adds results summary; 9a50541 adds batch-based overall progress and estimated remaining time. Native verification and latest CI pending. ETA excludes independent phase estimates; hardware history session-only; dedicated sensor cards and config grouping outstanding. No existing datasets or checkpoints modified.

### Live phase reporting
f4f598d/481086c/1856264 connect actual base trainer and held-out test execution phases to Overview via worker UI events. All five CI workflows passed at 1856264. eea16b3 adds profiling/final checkpoint/history phases; 372e0a7 reports actual validation/test patch counts at first, every tenth, and final patch. Latest CI/native verification pending. Phase text is implemented, not a graphical timeline. No training math or existing artifacts changed. Overall progress remains training-epoch-based, not a full-job time estimate.

### Dashboard integration gate
f388793 adds AMD sensor tiles; 4f23ff5 groups queue settings into Training & Optimizer and Stability & Reproducibility with shared approval; 7f61fdb records per-run hardware_telemetry.jsonl; b63bd86 displays historical utilization, temperatures and power in independent results viewer; b77cf0c adds missing/interrupted sample regression. All five CI workflows passed at b77cf0c. Next native gate: existing reviewed 50-card dataset, repeat job, approve config, dispatch, inspect all trainer tabs and phase progress, complete held-out evaluation, inspect independent results and hardware history, verify next queued job dispatch while viewer remains open. No native GUI verification yet; historical telemetry is unavailable for old runs. Preserve all existing datasets and artifacts.

### Checkpoint recovery safeguards
1e14fb8 adds strict resume compatibility validation before restoring model/optimizer/scheduler state. It checks optimizer, LR, weight decay, scheduler, batch/image size, precision, channel counts, model identity, accumulation, clipping, deterministic seed and epoch schedule; checkpoints without saved config are rejected. ce17a1e adds AST regression coverage for validation-before-restore and missing-config rejection. This is a safety gate only: queue-driven resume job creation, original best_model preservation into continuation output, recovery provenance and end-to-end resume testing remain unimplemented. CI on 1e14fb8 was still running when last checked; no native test performed. Do not describe queue resume as ready.


## 2026-12-11 — PR #6 Phoenix observability, dual-contour training and recovery safety

Active branch `feature/annotation-dense-contour-canvas`, PR #6 (open/draft).
Reviewed head `36f6851e60864e36300fa521d65e8ef98012fcbc`. This is the
current evidence checkpoint; SESSION_START.md owns the active next objective.

### Dashboard and trainer experience

The queue/trainer presentation has matured into separate operational views:
Overview, Analytics, Hardware, Console and Results. Source includes live
training phase events from actual execution boundaries, batch progress,
batch/running loss, throughput, elapsed/approximate remaining training time,
per-contour metrics, AMD telemetry and persistent per-run
`hardware_telemetry.jsonl`. Results can be opened in an independent
read-only viewer after worker completion; it reads saved run artifacts
without importing torch. Queue remains responsible for scheduling and
lifecycle; detailed execution and logs belong to the trainer.

Operator reviewed screenshots and reported the Monitor looked good and the
Results page was much more useful. An Analytics graph was observed empty
after three epochs in an earlier view; do not claim every chart is populated
without a focused run with actual metric history.

### Dual-contour native training evidence

The dedicated `DualContourUNetTrainer` is registered for exact
`dual_contour_unet` model identity, RGB 3-channel input and two independent
binary contour outputs. It validates contract/split/image provenance,
trains using 512px patches from native-resolution images and masks, reports
outer/graphic Dice and IoU, selects on validation and evaluates held-out test
data after training.

Native operator runs on RX 7900 XTX / ROCm 7.2:
- BF16, five epochs, batch 1, patch 512, AdamW, learning rate 0.0001,
  checkpoint interval 1. Run `test5_Recovered__20261211_200653_875243`.
  Held-out outer Dice 0.9181353, graphic Dice 0.8613505, mean Dice
  0.8897429, mean IoU 0.8025633, five test images. Best validation mean
  Dice 0.8890 at epoch 4.
- Separate FP16 five-epoch repeat run
  `test5_Recovered__20261211_204548_587879`. Held-out outer Dice
  0.9531970, graphic Dice 0.9059502, mean Dice 0.9295736, mean IoU
  0.8693248, five test images. Best validation mean Dice 0.9214169 at
  epoch 4.

These are two separate non-controlled runs; do not claim the difference is
caused by FP16/BF16. They demonstrate real execution and held-out metric
publication, not approved production model quality or 24-station precision.
The user reported the RX 7900 XTX reached approximately full utilization
with about 4.8 GiB VRAM during the BF16 run.

### Cooperative interruption and queue reconciliation

Recent source commits:
- `8eb3352`: stop/pause boundary semantics and interruption guard.
- `4476c83`: preserve completed-epoch checkpoint/history on interruption.
- `33136cf`: skip held-out evaluation for interrupted dual-contour runs.
- `a594951`: publish interrupted runs separately and retain artifacts.
- `ded5746`: recognize interrupted terminal jobs and actions.
- `4546799`: reconcile interrupted terminal jobs after queue restart.
- `0a08263`: connect pause/stop controls and main-thread UI feedback.
- `1e14fb8`: validate saved training config before restoring mutable state.
- `ce17a1e`: AST tests for resume compatibility and restore ordering.
- `36f6851`: document safety gate and remaining recovery work.

Checkpoint compatibility validation compares optimizer, learning rate,
weight decay, scheduler, batch/image dimensions, precision, input/target
channels, model identity, accumulation, clipping, deterministic seed and
epoch schedule. A checkpoint with no saved config is rejected. Loading maps
to CPU before restoring state, protecting CPU RNG tensor restoration.

This is deliberately only the safety foundation. A queue-driven continuation
from an interrupted run is not implemented. Best checkpoint carry-forward,
immutable continuation output, parent/child lineage, checkpoint digest and
end-to-end/native ROCm resume acceptance remain open. "Create New Training
Run" clones a fresh job; it is not resume.

### Dataset Studio dual-contour workflow clarification

Labels import/conversion prepares immutable dense sidecars; it does not
create final approved training masks. An explicit preview action writes
native-resolution outer/graphic masks for visual comparison only. Explicit
two-contour review produces SHA-bound receipts. Export/Analysis then creates
the actual reviewed masks/COCO instances and physical-card-grouped split.
Only a training-ready export is staged to Phoenix. The user's imported
50-image/50-proposal batch has not been verified as processed; inspect
generated counts, logs and artifacts after the operator runs the explicit
actions.

### CI checkpoint

At head `36f6851`, all five PR-required workflow families passed:
- Annotation Integrity — 48926303323
- Dataset Integrity — 48926303234
- Phoenix Dataset Handoff — 48926303232
- Phoenix Foundation — 48926303235
- Project Memory Integrity — 48926303242

These are CI/source checks. Native Qt, real-corpus conversion/export and
native checkpoint continuation remain distinct gates.


# NEW SESSION START HERE — 2026-12-11 PR #6 continuity pointer

The current authoritative continuation is [SESSION_START.md](SESSION_START.md).
This pointer does not create a second backlog; the active objective,
verified evidence and next tasks live only in that bounded snapshot.
The older October 15 marker and all intervening dated markers below/above
are retained as historical evidence, not current instructions. Use
[PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md) for the current document
authority map and ADR 0027 for the checkpoint-recovery contract.


## 2026-12-12 — Phoenix checkpoint continuation source slice (PR #6)

Implemented the first queue-owned continuation path for interrupted
`dual_contour_unet` runs. This supersedes the earlier handoff note that
queue-driven resume was still unimplemented; native ROCm acceptance remains
open.

The queue now distinguishes **Resume Interrupted Run** from **Create New
Training Run**. The new `resume_run.py` owner validates parent run status,
run-reference and manifest identity, resolved-config agreement, dataset
fingerprint, training-ready reviewed dual-contour contract, required artifact
inventory, schema version and checkpoint/best-checkpoint digests. It stages
an independent UUID-backed pending dataset copy and atomically publishes it.
No parent dataset, run, checkpoint or history is moved or modified.

The isolated worker validates the recovery request again, copies the parent's
best validation checkpoint and optional early-stopping best weights into the
child run, and records parent/child lineage in `recovery.json` and the run
manifest. The lineage includes parent source revision, run/checkpoint paths,
checkpoint hashes, parent dataset fingerprint, parent and child config
identity, recovery timestamp and continuation run identity.

BaseTrainer now requires checkpoint schema v2 and preflights model parameter
shapes, optimizer groups/state tensor shapes, scheduler type/state, runtime
scaler, CPU/CUDA RNG, metrics history, early-stopping state and trainer
extension state before mutating live training state. It verifies the
interruption checkpoint SHA-256 before loading. DualContourUNetTrainer
persists/restores the DataLoader generator so the next epoch's shuffle and
worker seed sequence continue correctly. The original best checkpoint is
carried separately from the latest interruption checkpoint.

Historical Checkplz enterprise trainer/queue code was inspected. It contains
no equivalent complete recovery contract; its reduced checkpoint payload
does not replace current work. The current `repeat_run.py` remains a fresh
dataset/config clone, not a resume implementation.

Regression tests cover immutable staging/parent preservation, repeated
unique children, invalid parent status, changed dataset/checkpoint digests,
unsupported checkpoint schema, queue action separation, worker preflight,
checkpoint restore ordering, DataLoader generator state and run lineage.
All five required CI workflows passed at source head `dc963cc`; see
SESSION_START.md for run IDs. No native ROCm resume test has been run.

**Next:** create a fresh schema-v2 dual-contour run on the operator workstation,
interrupt after a completed epoch, restart the app, resume through the queue,
verify parent hashes/child lineage and state continuity, then complete and
inspect held-out results. Old schema checkpoints must fail explicitly.


## 2026-12-11 — Operator clarification and next delivery milestone (ADR 0028)

The operator clarified why the existing high-resolution RGB
`dual_contour_unet` is the intentional first model: make practical progress
with a real foundation rather than delay delivery for a presumed final
architecture. The first full training target is 524 sports-card images,
fronts only. This is a target scope, not proof that all 524 are reviewed,
exported or Phoenix-ready. Verify conversion/review/export counts and actual
artifacts before dispatch.

The first model is expected to establish the meaningful end-to-end training
workflow and, after validated inference integration, supply improved initial
outer/graphic border proposals to Annotation Studio. It is not the final
architecture decision. Detectron2/PointRend and other candidate models are
future comparison candidates, not current blockers. The separate 24-station
measurement model/component consumes contours and evaluates top 5, bottom 5,
left 7 and right 7 stations; it is not part of this first segmentation model.
The grading pipeline is intended to use specialized, versioned, replaceable
stages. Guru is a multi-model orchestration/reasoning layer, with R-Zero
provided as inspiration only, not as a clone specification or implemented
dependency.

**Next delivery:** verify and prepare the 524 front-only samples through the
existing Labels → Verification → Export/Analysis workflow, publish a valid
training-ready Phoenix job, and complete the first meaningful RGB
dual-contour training run on the RX 7900 XTX/ROCm workstation. Keep backs,
additional model families, the 24-station measurement model, photometric
specialists and Guru orchestration out of this milestone. Queue-driven
checkpoint continuation is already source-implemented under ADR 0027;
native ROCm acceptance remains a separate open gate. No new model-family
implementation is authorized by this clarification.

## 2026-12-12 — Active worktree and native acceptance checkpoint
- Active runtime: /home/dewster/Vanguard-pr6, intentional detached HEAD ec3ce2cb6b85bfcee53eacc28dfc85fc2f19cfdd. Original Vanguard is not the runtime target.
- Remote PR #6 feature/annotation-dense-contour-canvas at audit: 57e1507762785aec9c9a66f659640178e8b8e1c5, 99 commits ahead, zero behind (GitHub compare). refactor/phoenix-foundation is historical. Refresh actual refs/CI each session.
- Operator native run test5_Recovered__20261212_171358_535426 at ec3ce2c completed five FP16 epochs. Screenshot metrics: mean Dice 92.96%, IoU 86.93%; outer/graphic Dice 95.32%/90.60%, IoU 91.06%/82.81%; best validation Dice 92.14% epoch 4. Overview and hardware telemetry work; live Analytics empty at epoch 3, completed Results history populated.
- CLI: TensorBoard Protobuf gencode 6.33.6/runtime 6.33.2 monitoring initialization failure; training completed. Link to empty Analytics unproven. Available RAM reported 0.71 GB. No dependency changes authorized by this documentation update.
- Protected untracked paths: src/modules/dataset_studio/exports/dual-contour/, src/shared/annotations/annotation_reviews/, src/shared/annotations/dual_contour_ground_truth/, src/shared/annotations/dual_contour_mask_previews/. Also preserve all datasets, scans, logs and checkpoints.
- Before workstation update verify path, HEAD, ancestry, tracked/untracked status, backups and collision risk; obtain operator approval. Never clean/reset/delete/rename/overwrite operator data or automatically stage generated artifacts. No forced branch updates.
- Immediate engineering gate: safe synchronization then native schema-v2 interruption/restart/resume on separate test job; investigate live Analytics and monitoring. Delivery milestone remains first meaningful 524-front-card training.

# NEW SESSION START HERE — 2026-12-12 continuity checkpoint

Read [SESSION_START.md](SESSION_START.md) for current worktree identity and next gates.
