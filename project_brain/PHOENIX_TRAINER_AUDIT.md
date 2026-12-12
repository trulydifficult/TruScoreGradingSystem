# TruScoreGradingSystem — Phoenix Trainer Formal Audit

Last updated: 2026-12-12 (dated PR #6 addenda supersede the original audit status)

## Status at original audit baseline (2026-10-13)

- Current implementation: AUDITED
- Relevant historical implementations: AUDITED
- Consolidation plan: PLANNED
- Implementation: IN PROGRESS on `refactor/phoenix-foundation`
- Runtime verification: NOT YET COMPLETE

This audit covers the current Phoenix Trainer, its queue/runtime integration,
relevant Dataset Studio contracts, historical Phoenix/Tesla training code under
`Checkplz/`, and known duplicate/simulated implementations.

## Scope Reviewed

### Current Phoenix

- `src/modules/phoenix_trainer/phoenix_trainer_dpg.py`
- `src/modules/phoenix_trainer/phoenix_training_queue_standalone.py`
- `src/modules/phoenix_trainer/queue_manager.py`
- `src/modules/phoenix_trainer/trainers/base_trainer.py`
- `src/modules/phoenix_trainer/trainers/detectron2_trainer.py`
- `src/modules/phoenix_trainer/trainers/fusion_trainer.py`
- `src/modules/phoenix_trainer/trainers/unet_trainer.py`
- `src/modules/phoenix_trainer/trainers/vit_trainer.py`
- `src/modules/phoenix_trainer/utils/advanced_monitoring.py`
- `src/modules/phoenix_trainer/utils/advanced_training_features.py`

### Dataset/queue contract

- `src/modules/dataset_studio/components/professional_dataset_selector.py`
- `src/modules/dataset_studio/components/pipeline_compatibility_engine.py`
- `src/modules/dataset_studio/enterprise_dataset_studio.py`
- `src/shared/dataset_tools/dataset_validator.py`

### Historical/code-archeology sources

Reviewed the Phoenix training tree under
`Checkplz/phoenix_tensorzero_training/`, including:

- `config_schemas.py`
- `enterprise_trainer.py`
- `enterprise_training_interface.py`
- `model_architectures.py`
- `photometric_dataset.py`
- `photometric_training.py`
- `revolutionary_training_engine.py`
- `revolutionary_llm_meta_learning.py`
- `tensorzero_service.py`
- `trugrade_ai_trainer.py`
- both historical queue implementations
- historical Phoenix Training Studio and training components

Also inspected overlapping training material in:

- `Checkplz/claude_fix/ai_development.py`
- `Checkplz/claude_fix/ai_development_enhanced.py`

Repository-wide filename search found no additional Phoenix/trainer implementation
outside the sources recorded above. Git commit-message search did not provide useful
additional Phoenix history.

## Current Working Assets

The current source contains real training implementations that should be retained
and repaired rather than replaced:

### Vision Transformer

`ViTTrainer` performs real timm-based image classification with real gradient
descent, validation, optimizer state, scheduler state, and checkpoints.

### U-Net

`UNetTrainer` performs real semantic segmentation with RGB + normal-map inputs,
pixel metrics, IoU validation, and checkpoints.

### Detectron2

`Detectron2Trainer` creates and trains a real Detectron2 Mask R-CNN when
Detectron2 is available. Detectron2-native AMP can be enabled.

### Queue and process separation

The intended architecture is a separate queue/control process and a separate
Phoenix Trainer worker process. The queue should serialize queued datasets,
launch one trainer worker for the active dataset, wait for its terminal result,
and then launch the next worker.

During runtime integration testing on 2026-10-14, the current standalone queue was
confirmed to have drifted from that architecture: its legacy subprocess launch
was commented out and training was dispatched into `QueueManager` inside the
queue process. This has now been corrected on the active refactor branch.

## Confirmed Correctness Defects

### 1. DPG-to-trainer API mismatch

The DPG worker called:

`trainer.train(progress_callback=...)`

but `BaseTrainer.train()` accepts no such argument. The supported BaseTrainer
integration is callback registration through `register_callback()`.

This prevented the current DPG execution path from correctly invoking the current
concrete trainers.

### 2. Epoch configuration mismatch

The DPG configuration emitted `num_epochs`, while `BaseTrainer` requires
`config["epochs"]`.

### 3. Invalid SUCCESS logging level

Both Phoenix UI and BaseTrainer used:

`getattr(logging, "SUCCESS")`

but TruScore does not register a Python logging level named `SUCCESS`.
Successful execution could therefore raise while attempting to log success.

### 4. Training queue removal after direct launch

The DPG trainer attempted to remove a completed direct-launch job from its
deprecated internal queue even when that job had never been inserted there.
A successful training run could therefore be converted into an exception during
completion handling.

### 5. Validator integration is currently invalid

The current `TruScoreDatasetValidator.validate_dataset()` contract requires
images, labels, and project configuration.

Phoenix called it with incompatible arguments during queue loading and later
called it with empty images/labels. Exceptions were caught and training was
explicitly allowed to continue.

This is fail-open validation and cannot be treated as real dataset validation.

### 6. Duplicate trainer-routing ownership

Trainer selection existed independently in:

- `PhoenixTrainer.create_trainer()`
- `QueueManager._create_trainer()`
- `FusionTrainer._create_member_trainer()`

These mappings disagree. The same dataset can select different trainers depending
on the entrypoint.

### 7. Silent unrelated model substitution

Confirmed examples include:

- YOLO requests routed to Detectron2
- EventPS / PS-FCN requests routed to U-Net
- vision-language requests routed to ViT or U-Net
- LLM meta-learning requests routed to ViT
- centering/keypoint requests routed to an unmodified Mask R-CNN trainer

This violates the project rule that unavailable functionality must fail explicitly.

### 8. Advanced UI controls are not wired to concrete loops

Current controls include mixed precision, gradient accumulation, gradient clipping,
multiple schedulers, multiple optimizers, augmentation options, dropout, and label
smoothing.

The current ViT and U-Net loops ignore many of these settings. Their training loops
remain ordinary FP32 backward/step loops even when mixed precision is selected.

### 9. Detectron2 epoch lifecycle is incompatible with BaseTrainer

`Detectron2Trainer.train_epoch()` calculates an epoch iteration range but calls
`DefaultTrainer.train()`, which owns the complete Detectron2 iteration lifecycle.
The calculated end iteration is not used.

The BaseTrainer outer epoch loop therefore does not correctly own Detectron2
training.

### 10. Detectron2 train/validation split is not actually applied

The trainer creates Python train/validation lists, but Detectron2 is configured
with the original registered dataset name for training and validation. The
intended split is therefore not the dataset contract used by Detectron2.

### 11. Simulated Detectron fallback exists

`Detectron2TrainerSimple` returns fixed training and validation losses without
performing real training.

It must not be reachable as a production fallback.

### 12. Metric direction is not modeled

BaseTrainer chooses a best metric from mAP/accuracy/IoU/val_loss but always treats
larger values as better. A loss-only task would therefore select checkpoints in
the wrong direction. Early stopping is also hard-coded to `mode="max"`.

### 13. Model profiling assumes 3x224 input

BaseTrainer invokes the monitor with a fixed `(3, 224, 224)` dummy input. The
current U-Net uses six input channels and future tasks will have other contracts.

### 14. Data splits are not reproducible

ViT and U-Net shuffle with NumPy global randomness without a recorded seed or
stratified split. Reproducing an experiment is therefore not guaranteed.

### 15. Dataset Studio advertises pipelines beyond current implementation

Dataset Studio currently defines numerous production/research pipelines such as
YOLO variants, Sub-Pixel Detectron2, Swin, FPN, EventPS, FusionSAM, Bayesian
ensembles, and an LLM meta-learner.

Those definitions are design/configuration choices; they are not proof that
Phoenix currently implements those trainers.

### 16. Pause/Stop lifecycle is not implemented

The current DPG training panel displays Pause and Stop controls, but they are
disabled and have no callbacks. BaseTrainer also currently treats a user stop
inside its epoch loop as a normal path to final-model saving/completion.

These controls must remain disabled until Phoenix has an explicit cancellation
state and job outcome contract.

### 17. Executable trainer entrypoint regression

End-to-end launch from `run_truscore.py` exposed that an earlier refactor edit
accidentally removed the top-level `main()` and `if __name__ == "__main__"`
entrypoint from `phoenix_trainer_dpg.py`. The subprocess therefore started,
loaded the module, and exited without creating Phoenix.

This was not detected by syntax compilation or the initial unit suite. The
entrypoint is restored and an explicit regression test plus GUI-process smoke
launch has been added to CI.

### 18. Queue process boundary had regressed

The standalone queue retained a `launch_trainer()` subprocess function, but the
active `train_selected()` path had that call commented out and instead used
`QueueManager` to execute training inside the queue process.

This violated the intended queue/trainer process isolation and prevented the
unattended queue from being the sole orchestration layer. The active refactor
restores subprocess dispatch, automatic worker start/exit, and sequential queue
processing.

## Dataset Contract Findings

The current professional Dataset Studio defines more dataset types than the
Phoenix routing documentation claims.

Important semantic mismatches include:

- `corner_damage_detection` is described as localized damage/bounding-box
  detection; it must not be silently treated as ViT classification.
- `surface_quality_rating` is a numerical quality assessment; it must not be
  silently treated as segmentation.
- photometric depth/reflectance/normals require dedicated multi-light or aligned
  modality contracts.
- `border_ultra_precision` requires sub-pixel behavior not supplied by the
  ordinary current Mask R-CNN trainer.

Dataset Studio can also export a configuration-only queue item. Such an item
contains a `dataset_config.json` but explicitly does not contain a completed
training dataset. Phoenix must reject it as non-trainable.

## Code Archaeology Classification

| Historical source | Classification | Finding |
|---|---|---|
| `photometric_dataset.py` | REFERENCE / SALVAGE CONCEPTS | Real multi-light preparation design and lighting metadata. Needs data-format repair before reuse. |
| `photometric_training.py` | BROKEN / REFERENCE | Valuable photometric losses and target design, but metadata and tensor-shape contracts conflict with the paired dataset/model code. |
| `model_architectures.py` | REFERENCE | Contains useful border/corner/surface/photometric/multimodal architecture ideas. Requires shape and interface validation before any salvage. |
| `config_schemas.py` | REFERENCE / SALVAGE CONCEPTS | Strong typed configuration concepts for optimizers, schedulers, hardware, photometric, multimodal, and experimental settings. Hardware assumptions need modernization. |
| `revolutionary_training_engine.py` | REFERENCE | Contains real AMP, accumulation, checkpoint and architecture ideas, but also silent fallbacks and inconsistent model-output handling. |
| `enterprise_trainer.py` | BROKEN / REFERENCE | Architecture shell with monitoring/distributed ideas; optimizer/loss/model creation remain incomplete. |
| historical Phoenix Training Studio | BROKEN / REFERENCE | UI concept is simulation-based, not real training. |
| historical Phoenix queues | DUPLICATE / BROKEN | Duplicate queue implementations include simulated training. Do not restore. |
| `revolutionary_llm_meta_learning.py` | REFERENCE / FUTURE AUDIT | Ambitious multimodal/meta-learning concepts; not ready to classify as production salvage. |
| `claude_fix/ai_development.py` | BROKEN / REFERENCE | Explicitly simulation/foundation code with fabricated completion metrics. |
| `claude_fix/ai_development_enhanced.py` | BROKEN / REFERENCE | Uses dummy random datasets and simulated progress before invoking training. |
| `trugrade_ai_trainer.py` | REFERENCE | Older orchestration ideas; not a replacement for the current trainer core. |

## Target Architecture

Phoenix should evolve toward:

```text
Phoenix DPG UI
    |
    v
Training service / job controller
    |
    +-- trainer registry
    +-- typed run configuration
    +-- dataset/task contract
    +-- experiment/run manifest
    |
    v
Task adapters
    +-- classification
    +-- semantic segmentation
    +-- instance segmentation
    +-- detection
    +-- regression
    +-- keypoints
    +-- metric learning
    +-- anomaly detection
    +-- photometric / multi-light
    +-- multimodal
    +-- experimental plugins
    |
    v
Hardware backend
    +-- ROCm (primary production target)
    +-- CPU
    +-- future CUDA
```

Dear PyGui remains the Phoenix interface. Training logic must not depend on DPG.

## Hardware Direction

The primary production workstation is AMD Radeon RX 7900 XTX / ROCm. PyTorch on
ROCm intentionally uses the `torch.cuda` Python API and the `cuda` device
string, so code must distinguish backend identity through capabilities such as
`torch.version.hip`, not by renaming PyTorch devices to `rocm`.

Phoenix should perform a real accelerator acceptance test before declaring the
backend ready:

1. identify PyTorch build/backend
2. enumerate the GPU
3. read device properties/VRAM
4. allocate tensors
5. execute representative compute
6. synchronize
7. test required precision modes
8. verify backward/optimizer step
9. expose memory telemetry

## Implementation Plan

### Phase 1 — truthful execution contract

- central trainer registry
- explicit unsupported-model errors
- repair DPG/BaseTrainer callback and configuration contracts
- reject configuration-only/empty queue entries
- repair logging and completion handling
- preserve separate-process workflow

### Phase 2 — runtime/backend layer

- ROCm-aware backend capability object
- actual GPU compute preflight
- precision capability selection
- memory telemetry
- OOM/NaN/Inf handling
- deterministic environment/run metadata

### Phase 3 — common training engine

- typed run configuration
- optimizer/scheduler factories
- AMP/BF16/FP16/FP32 policy
- gradient accumulation/clipping
- checkpoint/resume with optimizer/scheduler/scaler/RNG state
- metric direction and early stopping contracts
- experiment manifest

### Phase 4 — concrete trainer repair

- ViT wiring and reproducible splits
- U-Net wiring and channel/data contracts
- Detectron2 lifecycle and real train/validation split
- remove simulated Detectron fallback
- task-appropriate metrics

### Phase 5 — Dataset Studio contract

- one versioned dataset manifest
- model/task requirements expressed explicitly
- queue accepts completed datasets only
- validation uses the same manifest consumed by Phoenix
- compatibility engine distinguishes IMPLEMENTED vs RESEARCH/PLANNED pipelines

### Phase 6 — recovered/experimental capability

Evaluate and selectively recover historical concepts only after the common engine
is stable:

- photometric multi-light training
- advanced architecture registry
- multimodal fusion
- uncertainty/calibration
- meta-learning
- experimental model plugins

## First Refactor Slice

Branch: `refactor/phoenix-foundation`

Implemented:

- added `trainer_registry.py` as the single current trainer resolver
- unsupported model families now fail explicitly
- DPG and QueueManager use the same trainer factory
- repaired DPG `epochs` configuration contract
- repaired BaseTrainer callback integration
- rejected configuration-only/empty queue entries
- removed fail-open placeholder validation from the DPG execution path
- repaired invalid `SUCCESS` logging
- prevented direct-launch completion from removing a nonexistent internal-queue job
- aligned Detectron class count with COCO category metadata
- added focused trainer-registry tests
- added a ROCm/CUDA-aware hardware probe that verifies real FP32 compute and
  backward/optimizer behavior, then probes FP16/BF16 capability
- moved DPG callback execution to the main render loop and marshals training-worker
  UI changes through an event queue
- added focused backend-identification tests
- added a lightweight GitHub Actions workflow for syntax compilation and Phoenix
  foundation unit tests
- restored the executable Phoenix Trainer entrypoint
- restored queue -> separate trainer-worker process isolation
- added unattended sequential queue dispatch
- queued trainer workers now auto-start and auto-exit
- added regression tests for process entrypoints and queue/trainer ownership
- added Xvfb GUI-process startup smoke tests to CI

## Verification

Completed:

- repository-wide code archaeology described above
- independent trainer-registry resolution checks for supported and unsupported
  cases
- independent backend-family identification checks for ROCm/CUDA/unknown GPU
- GitHub Actions syntax compilation for every touched Phoenix module
- GitHub Actions Phoenix foundation unit tests

GitHub Actions run `38490732331` completed successfully for the initial
foundation suite.

After end-to-end testing exposed executable-entrypoint and process-boundary
regressions, GitHub Actions run `38518806418` also completed successfully with
expanded entrypoint regression tests and Xvfb GUI-process smoke launches for both
Phoenix Trainer and Phoenix Training Queue.

Not yet completed:

- full repository pytest run
- Detectron2 runtime verification
- common-engine work for deterministic seeds, precision policy, gradient
  accumulation/clipping, resumable checkpoints, metric direction, and explicit
  cancellation semantics

The remote execution environment used for this audit cannot reach GitHub from its
verification container, so full branch checkout/runtime tests were not fabricated.
Those checks remain required before this slice can be marked VERIFIED.


## Production End-to-End Training Verification — 2026-10-14

The user verified the normal production application path through
`run_truscore.py` using a deliberately tiny synthetic ViT smoke dataset.

Verified runtime chain:

- Phoenix Training Queue discovered the pending dataset.
- Queue launched a separate Phoenix Trainer worker.
- Trainer performed real Vision Transformer training on the AMD Radeon RX 7900 XTX.
- Guru received epoch-completed and checkpoint-saved events.
- Trainer reported successful completion.
- Dataset was moved to `exports/training_queue/completed/`.

This validates process isolation, queue dispatch, ROCm model execution, backward
training work, checkpoint flow, worker completion, and queue terminal-state
handling together. Smoke-dataset metrics are not model-quality evidence.

The warning `Enterprise features not available` observed during the run was
traced to an incorrect package import in `trainers/base_trainer.py` and was
corrected to package-relative Phoenix utility imports.


## Common Training Runtime Implementation — 2026-10-15

The Phase 3 common-engine work has begun with a new owned runtime layer rather
than copying the historical revolutionary trainer.

Implemented for conventional PyTorch trainers:

- explicit FP32 / FP16 / BF16 precision
- FP16 gradient scaling
- BF16 autocast without a scaler
- gradient accumulation
- correct optimizer stepping and loss division for final partial accumulation groups
- gradient clipping
- non-finite loss rejection
- deterministic global seeding
- deterministic ViT/U-Net train/validation splits
- DataLoader worker/generator seeding
- common checkpoint payloads
- model/optimizer/scheduler/runtime/scaler/RNG restore
- resume compatibility checks
- min/max metric direction
- metric-aware early stopping
- ViT accuracy monitor
- U-Net IoU monitor

Historical `revolutionary_training_engine.py` was used as a reference for AMP,
accumulation, and checkpoint concepts. Its defective partial-accumulation
behavior, incomplete resume state, and hardcoded metric maximization were not
retained.

`MixedPrecisionManager` is no longer an active BaseTrainer owner of precision;
the shared runtime owns this behavior. The historical utility remains in the
utility module for archaeology/other callers until repository-wide ownership is
audited.

Production verification of this new runtime slice is still pending. The prior
successful ViT smoke run verified the older FP32 path before these common-runtime
changes.


## Deterministic Attention Finding — 2026-10-15

The first common-runtime workstation attempt exposed a ROCm Flash Attention
warning during backward: PyTorch used a nondeterministic attention kernel because
Phoenix had deterministic algorithms enabled with warn_only=True.

That behavior was rejected as too weak for a run advertised as deterministic.
Phoenix now forces the math SDPA backend for deterministic runs and enables strict
deterministic-algorithm enforcement. Performance-oriented nondeterministic/fused
attention remains available when deterministic mode is disabled.


## Training Observability / Provenance Finding — 2026-10-15

A successful common-runtime smoke run exposed a major professional-operability gap:
the trainer could finish in roughly one second while the CLI displayed almost no
training detail, and Queue training config text could not be copied.

Root causes:
- BaseTrainer/ViT/U-Net used module loggers whose INFO messages were not routed
  through the Phoenix console/UI logger.
- `_train_job()` registered metrics/progress callbacks but omitted the existing
  `on_log_message` callback contract.
- repeated jobs could target a shared output directory, weakening provenance.
- there was no mandatory self-contained local run record.
- Queue rendered config as static text.

The repair adds `run_artifacts.py`, unique run directories, resolved config,
environment/source revision, dataset metadata fingerprint, model config,
metrics.jsonl, run.log, terminal run manifest, dataset run reference, live log
routing, and copyable requested/resolved config UI.

The dataset fingerprint is explicitly structure/size/mtime-based, not a full
content hash. A content-addressed dataset manifest belongs in the future versioned
Dataset Studio/Phoenix contract and is not claimed as implemented here.


## Persistent Queue Operations Monitor — 2026-10-15

Production testing exposed a distinction between run provenance and operator
observability. Per-run artifacts were present, but a short-lived Trainer worker
could still disappear before the operator could inspect its UI. The Queue then
showed little more than a terminal Completed status.

Root cause:
- process isolation was correct, but persistent operator monitoring was not owned
  by the Queue.
- Trainer worker UI lifetime was incorrectly acting as the practical live view.
- Queue did not poll `training_status.json` or active `run.log` into a durable
  cross-job timeline.
- selected dataset details were not automatically refreshed after a worker moved
  the dataset to completed/failed.

Repair:
- new `queue_monitor.py` owns append-only operational event history and
  incremental worker-log tailing.
- Queue now provides the persistent Operations Monitor.
- Trainer publishes active `training_run.json` immediately after creating the
  immutable run record.
- Queue mirrors active status, epochs, metrics, worker logs, state transitions,
  completion/failure, and dispatch of subsequent jobs.
- selected run details refresh automatically after status/path changes.
- Phoenix-specific CLI INFO output is no longer hidden by the application-wide
  positive/emergency console filter.

Historical recovery:
The current design salvages persistent current-job/progress/metrics concepts from
older Phoenix Queue/Training Panel code while explicitly rejecting their simulated
training loops and duplicate training ownership.

Automated verification:
GitHub Actions run `38796016470` passed compilation, Phoenix tests, Trainer GUI
smoke, and Queue GUI smoke.

Production workstation verification remains pending for the Operations Monitor
itself. The worker process architecture remains unchanged: Queue controls and
observes; Trainer workers train.


## Monitor IPC Race / CLI Channel Separation — 2026-10-15

A production workstation run exposed a Queue-side JSONDecodeError while polling
`training_status.json`. The Trainer subsequently saved final artifacts,
completed normally, and moved the dataset to `completed/`, proving the error was
not a model-training failure.

Root cause:
- Trainer rewrote `training_status.json` with direct truncating file writes.
- Queue polled the same file concurrently.
- Queue could observe the file after truncation but before complete JSON was
  written.

Repair:
- new `atomic_io.py` writes JSON to a same-directory temporary file, flushes,
  fsyncs, and publishes with `os.replace()`.
- run metadata and Queue state use the same atomic helper where appropriate.
- Queue monitor reads treat transient absence or legacy partial JSON as a skipped
  poll, not as an error traceback.

The same production run also showed that opening all Phoenix INFO records to the
terminal was operationally harmful. It made genuine errors easy to lose among
class discovery, split, batch, metric, and checkpoint detail.

Repair:
- new `operator_logging.py` defines an explicit sparse CLI allowlist.
- only records marked `phoenix_cli=True` reach Phoenix console handlers.
- detailed INFO remains in run/file logs and the Queue Operations Monitor.
- warnings/errors are summarized in CLI with direct diagnostic log path.
- full traceback remains in file/run logs.
- Trainer preflight CLI now intentionally summarizes accelerator/VRAM, available
  system RAM, and disk.
- Run ID and run.log path are terminal-visible.

This separation is formalized in Decision 0005.

## External trainer research — Unsloth AMD/VLM evaluation (2026-10-17)

User asked whether https://github.com/unslothai/unsloth and
https://unsloth.ai could improve efficiency of the Phoenix training
platform. This is a **research finding / deferred adapter proposal**,
NOT a verified integration or committed algorithm change.

Official Unsloth README and AMD documentation (checked 2026-10-17):
- AMD RX 7000 / RDNA 3 ROCm supported, with dedicated AMD install
  guidance and separate ROCm Docker image; likely applicable to the
  workstation RX 7900 XTX, but NOT locally benchmarked for TruScore.
- Unsloth optimizes fine-tuning for supported LLM/VLM, diffusion,
  embedding and related model families. VLM recipes include
  Qwen multimodal and model-specific vision LoRA methods.
- Advertised 2x speed / ~70% VRAM improvement is vendor-reported for
  selected supported workloads; it MUST NOT be attributed to the
  Phoenix YOLO11, Detectron2 Mask R-CNN, U-Net or ordinary timm ViT
  training without independent same-model benchmarks.
- No official Unsloth drop-in accelerator for Phoenix's specific
  YOLO bbox detector / Detectron2 instance mask model was verified.
  Fine-tuning a multimodal chat VLM is NOT equivalent to training a
  precision bbox or mask detector; VLM example data and model outputs
  require distinct labeling contracts.
- Official AMD install warns a naive Python installation can replace
  the ROCm-specific PyTorch with CUDA wheels. Future Unsloth evaluation
  must run in a separate isolated environment/process and preserve
  Phoenix's currently verified ROCm wheel versions. Never auto-upgrade
  the active Phoenix venv.
- Licensing: the public Unsloth README describes Apache 2.0 for core
  and AGPL-3.0 for optional Studio; review component-level obligations
  before copying/integrating any frontend or distribution.

Recommended architecture: optional *future* Phoenix VLM/LLM adapter
with explicit task/annotation schema, separate environment, provenance
and a reproducible same-model RX 7900 XTX memory/speed/accuracy
benchmark. Preserve existing Phoenix Queue/worker and dataset gates.
Do not install or invoke Unsloth as part of today's bbox detection
handoff. Source: unslothai/unsloth README; unsloth.ai/docs/basics/amd;
unsloth.ai/docs/get-started/install/amd;
unsloth.ai/docs/basics/vision-fine-tuning.

### Work-in-progress source warning (same date)

Following the seven-card export checkpoint, initial exploratory commits
on refactor/phoenix-foundation added an explicit YOLO11s capability
contract, COCO->YOLO dataset adapter, model trainer, registry mapping,
and staging publisher. As of this note the Dataset Studio UI entrypoints
are NOT yet connected to that publisher, and the new path has not passed
dedicated end-to-end GPU training acceptance or new adapter-specific
regression testing. The existing green CI suites are NOT evidence of
that new path's completeness. Do not tell the operator to export-to-
queue or train the new type until integration, tests and local ROCm
acceptance are completed.

## 2026-10-17 source-verified YOLO11s dataset and Queue handoff

After original native ViT ROCm smoke evidence, the first explicitly
selected **detection** route is
border_detection_2class + YOLO11s Optimized (ADR 0011).
The current 24 dataset types and 15 pipeline labels are inventoried
in MODEL_CAPABILITY_MATRIX.md. No other pairing gains support merely
because its menu label exists.

The source now includes actual Ultralytics YOLO11s optimizer/epoch
callbacks, deterministic source-equivalent 7-card COCO-to-YOLO
train/val labeling, GPU hint honoring, no CPU substitution for an
unavailable GPU, real checkpoint-file checks, and strict unsupported
feature rejection. The Dataset Studio buttons publish through the
same atomic validator and the actual current Trainer path; Queue
uses the existing pending/watcher/worker architecture, not a new Queue.

Found an integration bug in existing Queue: DatasetWatcher only
handled on_created, whereas staging->pending os.replace emits
on_moved under Linux. on_moved now notifies the existing Queue UI
event handler. Dedicated source regression checks cover this.

**Evidence:** Phoenix Dataset Handoff workflow 39061414150,
19 tests PASSED on f61ab486. Previous Source/Annotation/Dataset
Integrity workflows continued to pass; no native GPU training was
executed in GitHub CI. Full Qt operator acceptance and actual ROCm
Ultralytics model training/checkpoint verification remain PENDING.
There are NO measured YOLO precision/recall or performance numbers.

 
## 2026-12-11 — Current PR #6 Phoenix implementation audit

This dated section supersedes the 2026-10-13 status header for the current
Phoenix code path. Historical audit findings above remain valuable evidence
about prior implementations and must not be read as today's live status.

Reviewed active PR #6 branch `feature/annotation-dense-contour-canvas`,
head `36f6851e60864e36300fa521d65e8ef98012fcbc`.

### Current source ownership inspected

- `src/modules/phoenix_trainer/trainers/base_trainer.py`
- `src/modules/phoenix_trainer/trainers/dual_contour_unet_trainer.py`
- `src/modules/phoenix_trainer/trainer_registry.py`
- `src/modules/phoenix_trainer/phoenix_training_queue_standalone.py`
- `src/modules/phoenix_trainer/phoenix_trainer_dpg.py`
- `src/shared/dataset_tools/dual_contour_split.py`
- `src/shared/dataset_tools/dual_contour_mask_export.py`
- `src/shared/dataset_tools/phoenix_contract.py`
- `tests/phoenix/test_checkpoint_resume_policy.py`

### Concrete dual-contour route

The registry has a dedicated `DUAL_CONTOUR_UNET` kind and exact
`dual_contour_segmentation` + `Dual-Contour U-Net` + `dual_contour_unet`
dispatch. It does not route through the photometric six-channel U-Net or
generic detection. The trainer requires `dataset_contract.json`,
`split_manifest.json` and `annotations.json`; validates task/channel
contract, physical-card split and image provenance; uses RGB inputs and two
independent mask targets; trains with 512px patches; reports separate
outer/graphic Dice and IoU; and evaluates the held-out test split after
validation-based checkpoint selection. Test data is not used for model
selection. Dataset Studio publishes a staged copy into the existing pending
queue only after reviewed export and training-readiness validation.

### Current Queue and trainer workspace

The existing queue remains the scheduling/lifecycle owner and dispatches
the concrete trainer in an isolated worker. Source now includes saved
per-job settings and explicit approval, run identity/provenance, interrupted
terminal reconciliation, live phase/batch/loss/throughput/progress/ETA,
AMD sensor telemetry, per-run `hardware_telemetry.jsonl`, and an independent
read-only results viewer. Trainer workspace has Overview, Analytics,
Hardware, Console and Results tabs. This is not a second queue or a
second training implementation.

Operator workstation evidence recorded in HANDOFF includes actual
RX 7900 XTX / ROCm 7.2 five-epoch BF16 and FP16 dual-contour training runs.
BF16 held-out mean Dice was 0.8897429; the separate FP16 run was 0.9295736.
These non-controlled runs must not be compared as an isolated precision
experiment. Operator reviewed the Monitor and Results presentation; an
earlier Analytics graph was empty after three epochs, so chart population
requires explicit follow-up. No approved boundary/station accuracy target
or 24-station model acceptance is established by Dice scores.

### Interruption and checkpoint state

The base trainer now has cooperative epoch-boundary pause/stop, saves
`interrupted_model.pth` and `training_history.json` after a completed
epoch, and marks interrupted runs distinctly. Queue reconciliation restores
interrupted terminal jobs after restart. The dual-contour trainer avoids
held-out test evaluation when interrupted.

Commits `1e14fb8` and `ce17a1e` add strict saved-config compatibility
checks before model/optimizer/scheduler restoration and AST regression tests
for validation ordering and rejection of missing config. Checkpoint loading
uses CPU map-location so CPU RNG snapshots remain CPU tensors before state
restoration.

**Recovery remains incomplete:** no queue-driven continuation action, no
best-checkpoint carry-forward into a distinct continuation output, no
recovery lineage/digest record, and no end-to-end or native ROCm resume test.
See ADR 0027. The current fresh-run cloning action is not checkpoint resume.

### Latest source CI

At PR #6 head `36f6851`, the five required workflow families passed:
Annotation Integrity, Dataset Integrity, Phoenix Dataset Handoff, Phoenix
Foundation and Project Memory Integrity. CI does not replace native GUI,
real-corpus, or ROCm recovery acceptance.

### Current Phoenix status

- Existing ViT, U-Net, Detectron2 and YOLO11s routes: retain their separate
  task contracts and prior acceptance evidence; no global trainer support
  claim.
- Dedicated RGB dual-contour trainer: source route implemented and native
  five-epoch ROCm training demonstrated; full real-corpus/model-quality
  acceptance remains partial.
- Queue/dashboard/telemetry: implemented source, operator-reviewed visual
  slices; sequential and complete lifecycle acceptance remains partial.
- Interrupted checkpoint: interruption persistence and compatibility gate
  implemented; queue-driven resume remains in progress.


## 2026-12-12 — Phoenix checkpoint continuation implementation audit

Reviewed PR #6 source at `dc963cca25f36df194be74d9ecfdb893eabd7290`.
This addendum supersedes the 2026-12-11 statement that queue-driven resume
was not implemented. Native ROCm acceptance is still pending.

### New ownership boundaries

- Queue eligibility, immutable child staging and recovery provenance:
  `src/modules/phoenix_trainer/resume_run.py`.
- Queue UI and pending-job ownership:
  `phoenix_training_queue_standalone.py`.
- Worker revalidation, best-artifact carry-forward and run dispatch:
  `phoenix_trainer_dpg.py`.
- Checkpoint schema, compatibility and state restore:
  `trainers/base_trainer.py` and `training_runtime.py`.
- Dual-contour DataLoader generator state and best-checkpoint validation:
  `trainers/dual_contour_unet_trainer.py`.
- Child run lineage and resolved-config digest:
  `run_artifacts.py`.

### Current recovery guarantees in source

The queue action is restricted to interrupted `dual_contour_unet` runs.
Eligibility validates canonical run references, interrupted run status,
resolved config and manifest agreement, dataset structure fingerprint,
reviewed dual-contour training contract, checkpoint schema v2, manifest
artifact inventory and SHA-256 for interruption/best checkpoints. A hidden
sibling staging directory is validated and atomically renamed into pending.
The source parent is not changed.

The child inherits the parent's resolved training configuration and is
locked against UI edits. The worker revalidates the request after queue
dispatch, copies the parent best validation checkpoint and optional
early-stopping weights into the new run directory, and writes recovery
lineage with parent/child IDs, checkpoint/config digests, timestamps and
parent source revision. RunRecorder stores lineage in both `recovery.json`
and `run.json`.

Checkpoint schema v2 contains scheduler class, runtime/scaler state, RNG,
metrics history and a trainer-specific state extension. Before restore,
BaseTrainer validates configuration, model key/shape compatibility,
optimizer parameter groups and tensor shapes, scheduler state, runtime
scaler, RNG, early-stopping state and trainer-specific state. The checkpoint
digest is verified before torch deserialization. DualContourUNetTrainer
persists/restores the DataLoader generator state. Best validation weights
remain separate from the latest interruption weights.

### Archaeology comparison

The historical `Checkplz/phoenix_tensorzero_training/enterprise_trainer.py`
checkpoint path persisted a much smaller subset (epoch/model/optimizer/
metrics/config) and does not provide the current scheduler, RNG, scaler,
early-stopping, DataLoader-generator and lineage contract. The historical
queue files do not contain a safe immutable continuation action. The current
`repeat_run.py` remains a fresh-run dataset clone and is intentionally not
reused as checkpoint resume.

### Evidence and open gate

Tests: `test_checkpoint_resume_policy.py`, `test_resume_run.py`, and
`test_run_artifacts.py`. All five required CI workflows passed at head
`dc963cc` (run IDs in SESSION_START.md). This proves covered source
contracts only. Native ROCm interruption → application restart → queue
continuation, optimizer/scheduler/scaler/RNG/data-order continuity, parent
hash preservation and final held-out test evaluation remain unverified.
