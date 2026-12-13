# TruScore Project Memory — Document Index and Authority Map

Reviewed: 2026-12-11 operator-scope clarification; PR #6 branch snapshot `dc963cc`; first full-corpus target clarified
Repository: trulydifficult/TruScoreGradingSystem
Active development branch: feature/annotation-dense-contour-canvas (stacked on PR #5, PR #4 and operator-accepted Dataset Studio Verification PR #3)
Protocol: decisions/0010-authoritative-memory-and-session-recovery.md

## Worktree safety — read first
See [SESSION_START.md](SESSION_START.md) for active Vanguard-pr6 detached worktree, tested ec3ce2c versus remote PR #6, protected paths and immediate recovery gate. Historical Phoenix branch is not a checkout instruction.
[ADR 0028](decisions/0028-bootstrap-rgb-dual-contour-model-and-staged-strategy.md) defines staged model strategy.

## Current active checkpoint (2026-12-12)

PR #6 remains open/draft on `feature/annotation-dense-contour-canvas`; reviewed source head `dc963cc`. All five required CI workflow families pass at this head. Queue-driven checkpoint continuation for the dedicated RGB dual-contour trainer is now source-implemented under [ADR 0027](decisions/0027-phoenix-interrupted-run-recovery.md). The next gate is native ROCm interruption → application restart → queue continuation and parent/child artifact verification. Real-corpus Qt acceptance and 24-station quality benchmarking remain separate. Read [SESSION_START.md](SESSION_START.md) for exact state and next steps.

## Current operator-confirmed delivery scope (2026-12-11)

ADR 0028 records the current model strategy: first train the existing
high-resolution RGB `dual_contour_unet` on the operator's 524-card,
front-only target corpus; use it as a foundation and later as an Annotation
Studio initial-border proposal source. This does not assert the corpus is
already reviewed or training-ready. The 24-station measurement model is a
separate component (5/5/7/7 stations). Detectron2/PointRend remains a future
candidate for evidence-based comparison, not a current blocker. Guru is a
multi-model orchestration layer. The immediate objective is first full-corpus
training, not architecture expansion. See SESSION_START.md and ADR 0028.

## One active entrypoint

[SESSION_START.md](SESSION_START.md) is kept intentionally bounded;
dated formerly-active snapshots were archived under
[history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md](history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md).
`HANDOFF.md` is append-only chronology, **not** a second live
backlog. The 2026-10-20 evening entry records operator-GUI acceptance
of **both new contour pipeline choices with six image/quad-label pairs**.
This is a preview/import milestone, NOT mask-GT or trainer acceptance.
Current operator's A/B naming and fixture-safe trial cleanup
are **plans, not authorized changes**.

## Start here

**Every new substantial development session should open these in order:**

1. [AGENTS.md](../AGENTS.md) — high-level agent instructions.
2. [PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md) — authority, workflow,
   archaeology and runtime-acceptance requirements.
3. [PROJECT_MISSION.md](PROJECT_MISSION.md) — unaltered operator vision,
   purpose and finished-product expectations.
4. [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md) — traceable capability
   contracts, accuracy/quality acceptance tests and explicit open thresholds.
5. [SESSION_START.md](SESSION_START.md) — **the one current active snapshot**,
   explicit verified/unverified claims, immediate next objective.
6. [CURRENT_STATE.md](CURRENT_STATE.md) — current subsystem architecture
   and observed implementation, distinguishing acceptance scope.
7. [REFACTOR_STATUS.md](REFACTOR_STATUS.md) — subsystem completion matrix,
   partial verification and open gates.
8. Relevant decisions below and current subsystem audit(s).
9. [HANDOFF.md](HANDOFF.md) — historical chronological account, including
   superseded interim next steps; consult the current tail and relevant
   earlier evidence, not its initial 2026-09-28 paragraph as current state.
10. Current actual source, tests, CI results, Checkplz/backups/old names
   and Git history before changing implementation.

**Current code is authoritative over documentation implementation claims.**
Source behavior, user GUI acceptance and GitHub CI may disagree; surface
the conflict instead of merging claims silently.

## Product mission and measurable requirements

- [PROJECT_MISSION.md](PROJECT_MISSION.md): the operator's statement,
  preserved unchanged. Authority for **why** TruScore exists.
- [PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md): requirements IDs,
  input/output expectations, downstream consumers, metrics and acceptance.
  Requirements are targets, not proof of implemented functionality.
- A functioning model/handoff that misses the needed output (e.g.,
  bounding boxes instead of true contours) is a requirement gap.

## Architectural baseline (intent, NOT full implemented structure)

- [TruScore_Project_Brain_v1.md](TruScore_Project_Brain_v1.md):
  overall identify -> grade -> market -> decision concept.
- [TruScore_Modules_v1.md](TruScore_Modules_v1.md):
  idealized responsibilities and ownership boundaries.
- [TruScore_Pipeline_v1.md](TruScore_Pipeline_v1.md):
  intended basic data flow and failure policy.
- [TruScore_Refactor_Plan_v1.md](TruScore_Refactor_Plan_v1.md):
  preservation-oriented first refactor plan, particularly no gratuitous
  algorithm rewrite. Its unconditional "never change working logic"
  and "one file at a time" wording describes the original extraction
  plan, not a ban on expressly decided, tested bug fixes.
  Source and later adopted ADRs must be checked for applicability.

## Current continuity and provenance

- [PROJECT_BOOTSTRAP.md](PROJECT_BOOTSTRAP.md): required steps for new AI work.
- [SESSION_START.md](SESSION_START.md): living top-level current handoff.
- [CURRENT_STATE.md](CURRENT_STATE.md): overview of actual main systems.
- [REFACTOR_STATUS.md](REFACTOR_STATUS.md): status matrix + dated findings.
- [HANDOFF.md](HANDOFF.md): append-only historical sequence.
- [CODE_ARCHAEOLOGY.md](CODE_ARCHAEOLOGY.md): recovered candidate,
  classification, source, ownership and integration decision.

## Specialized audits — scope-bound technical evidence

- [PHOENIX_TRAINER_AUDIT.md](PHOENIX_TRAINER_AUDIT.md):
  current training implementation, model routing, old implementations,
  hardware acceptance and remaining tests.
- [ANNOTATION_INTEGRITY_AUDIT.md](ANNOTATION_INTEGRITY_AUDIT.md):
  annotation geometry and exporter, actual fixes and limitations.
- [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md):
  currently broken Trainer button, partially connected Queue button,
  remaining model-format incompatibility.
- [MODEL_CAPABILITY_MATRIX.md](MODEL_CAPABILITY_MATRIX.md):
  exhaustive status inventory of the 24 dataset types, 15 named pipelines,
  source annotation requirements, and supported/unsupported handoffs.
- [DUAL_BORDER_PRECISION_GEOMETRY_AUDIT.md](DUAL_BORDER_PRECISION_GEOMETRY_AUDIT.md):
  root-image 24-point geometric requirements, current measurement defects,
  real contour/segmentation ground truth and benchmark candidates.
- [DATASET_SEVEN_CARD_EXPORT_AUDIT.md](DATASET_SEVEN_CARD_EXPORT_AUDIT.md):
  actual saved seven-image dataset and source-equivalence proof; detection
  fidelity only, not physical pixel-edge precision.

## Architecture decisions — cumulative, not replacements

- [0001 — Phoenix foundation](decisions/0001-phoenix-trainer-foundation.md):
  separate Queue/Trainer processes, truthful model registry, ROCm backend.
- [0002 — Common runtime](decisions/0002-phoenix-common-training-runtime.md):
  AMP, accumulation, checkpoints/resume, metric semantics.
- [0003 — Training provenance](decisions/0003-phoenix-training-run-provenance.md):
  immutable per-run record, environment and dataset fingerprints.
- [0004 — Queue console](decisions/0004-phoenix-queue-operations-console.md):
  persistent operator history, independent worker lifecycle.
- [0005 — Observability and atomic IPC](decisions/0005-phoenix-observability-and-atomic-ipc.md):
  sparse CLI, detailed monitor/run logs, atomic JSON.
- [0006 — Annotation inference lifecycle](decisions/0006-annotation-inference-request-lifecycle.md):
  guarded real GPU inference, UI busy feedback, stale request rejection.
- [0007 — Annotation save/completion](decisions/0007-annotation-session-completion-and-save-integrity.md):
  three-target export and last-card truthful success.
- [0008 — COCO geometry](decisions/0008-dataset-coco-detection-integrity.md):
  real image dimensions and detection-vs-instance-mask provenance.
- [0009 — Project-scoped analysis](decisions/0009-dataset-analysis-and-preexport-ui.md):
  accurate dashboard, visible preflight, on-tab refresh.
- [0010 — Memory and recovery](decisions/0010-authoritative-memory-and-session-recovery.md):
  this authority map, bounded active snapshot, acceptance categories.
- [0011 — Dataset-to-Phoenix capabilities](decisions/0011-trainable-dataset-capabilities-and-phoenix-handoff.md):
  exact model+dataset registry, atomic publication, truthful YOLO detection pilot, future plugin gates.

- [0012 — Dual-border precision contours](decisions/0012-dual-border-precision-contour-contract.md):
  supersedes YOLO11s-as-primary implication; 24-point true contour
  measurements require separately reviewed geometric ground truth.
- [0013 — Dual-contour source contract and staged training](decisions/0013-dual-contour-annotation-and-training-plan.md):
  **proposed** model-independent two-contour labels, separate COCO/mask
  export adapters, baseline/PointRend benchmark and quality acceptance.
  Not a claim that any new plugin or trainer has been implemented.


- [0019 — One shared Annotation Studio image export](decisions/0019-annotation-shared-image-export.md):
  one canonical rotated JPEG with three YOLO label outputs and one quad
  proposal JSON; legacy three-copy exports remain readable.

- [0020 — Dataset Studio Verification workspace](decisions/0020-dataset-studio-verification-workspace.md):
  global source-annotation thumbnail view and side-by-side original/mask
  detail preview; unavailable masks are explicitly not generated. Native GUI
  appearance and 25/25 source-pair verification were operator-accepted.

- [0023 — Dense contour canvas and sidecar save](decisions/0023-dense-contour-canvas-and-sidecar-save.md):
  opt-in insert/move/remove canvas modes, immutable sidecars, redraw/insertion
  correction and SHA-bound preflight for complete dense-contour review receipts.
  CI and native Qt retest pending.
- [0024 — Reviewed dual-contour mask dataset export](decisions/0024-reviewed-dual-contour-mask-dataset-export.md):
  validated review receipts gate two native-resolution binary masks and true
  COCO polygon instances; batch export is immutable and used by Export/Analysis.
- [0025 — Dataset Studio quad preparation and verification review](decisions/0025-dataset-studio-quad-preparation-and-verification.md):
  Labels converts matching quads to immutable dense sidecars; Verification
  displays them and creates explicit SHA-bound review receipts. Four source
  vertices are preserved exactly; irregular edges still require refinement.
- [0026 — Explicit dual-contour preparation and mask previews](decisions/0026-explicit-dual-contour-preparation-and-mask-previews.md):
  conversion and mask generation are two separately confirmed Labels actions;
  saved preview masks are visible in Verification before human review and do
  not create receipts or training-ready data. ADR 0026 supersedes ADR 0025's
  automatic preparation and export-only mask-preview workflow.
- [0022 — Safe dense contour editing primitives](decisions/0022-safe-dense-contour-editing-primitives.md):
  Qt-independent insertion/movement/removal operations preserve semantic
  corners and side arcs; canvas integration remains pending.
- [0021 — Native-pixel dense dual-contour source contract](decisions/0021-native-pixel-dense-dual-contour-contract.md):
  ordered dense paths, semantic corners/side arcs, partial/missing states,
  source-image provenance and non-self-certifying review/training status.
  Gate 1 validator/tests are implemented; editor, review and mask adapters
  remain future gates.

## Other repository documentation: classify before using

- [README.md](../README.md) is an older promotional overview and has
  historical/unverified performance claims; never treat them as measured
  model accuracy or working feature assertions.
- src/Docs/ contains 47 mixed research/design/documentation
  assets, including research about possible model families and
  dataset/training systems. These are NOT proofs of runtime support.
  Examples: src/Docs/dataset_models/DATASET_STUDIO_PLAN.md is
  aspirational; src/Docs/documentation_context/ contains an older
  Claude Code Kit 3-tier documentation template with references to
  non-existent root CLAUDE.md and /docs/ai-context/. Do not use
  this separate template to replace the repository's project_brain.
- Generated .brainsync/, .agents/, .cursor/ and older .agent*
  context may include generic boilerplate, stale working-tree notes
  and unrelated instructions. Treat them as historical/IDE aids, not
  the repository's refactor authority. Still inspect relevant useful
  code/style conventions when the task specifically warrants them.
- Checkplz/, backups, replaced modules, Git history are code-archeology
  sources; do not discard as obsolete without comparing them.

## Attached ChatGPT Project reference copies

The nine attached Markdown documents (four TruScore_*_v1.md and five
PROJECT_BOOTSTRAP/CURRENT_STATE/REFACTOR_STATUS/HANDOFF/
CODE_ARCHAEOLOGY.md) were created during initial project setup.
Their dated versions differ from the current GitHub records. They
preserve historical context but **must not override GitHub HEAD**.

## Maintenance contract

For each substantive development slice:
- mission/feature acceptance trace -> PROJECT_MISSION and PROJECT_REQUIREMENTS;
- source/architecture decisions -> relevant ADR and owner audit;
- newly recovered historical code -> CODE_ARCHAEOLOGY;
- verification evidence (actual files/CI/real GUI/ROCm) -> owner audit
  and accurately scoped REFACTOR_STATUS row;
- next objective, blockers and exact continuation -> SESSION_START;
- relevant historical narrative -> append HANDOFF without dropping
  or silently rewriting proven older work.

No false "VERIFIED" when only partial/CI-only evidence exists.
The accuracy of a serialized bbox, geometric correctness of actual
card edges, and actual trained-model performance are separate claims.

- [ADR 0014 — Existing YOLO labels and durable batch resume](decisions/0014-existing-annotations-and-batch-resume.md):
  operator GUI tested label-first import, a five-card batch and
  quit/resume on another batch; full-volume verification pending.

- [ADR 0015 — Stable border mouse-release and responsive Detection controls](decisions/0015-annotation-pointer-release-and-layout.md):
  scroll-contained plugin UI, 2×2 Detection controls and press/drag/release
  ownership; real operator GUI behavior accepted for sampled cards.

- [ADR 0016 — Magnifier as precision annotation source of truth](decisions/0016-locked-source-pixel-precision-magnifier.md):
  exact source-pixel crop and live quad, drag-time stability,
  post-release cursor-follow inspection; GUI interaction operator-accepted
  and source/CV rendering tested, NOT ground-truth model acceptance.

- [ADR 0017 — Card/face identity and safe trial-corpus reset](decisions/0017-card-identity-and-safe-corpus-reset.md):
  eight-digit+A/B operator intent, collision/paired-label safeguards,
  QA fixture retention and open migration/cleanup questions.

- [ADR 0018 — Modular Studio/plugin review ownership](decisions/0018-studio-plugin-review-ownership.md):
  single shared review action with optional plugin capability, source-bound
  attestation (not mask ground truth), CI verification and GUI gate.


## Current 2026-12-11 owner-document synchronization

The current PR #6 state is recorded in:
- [SESSION_START.md](SESSION_START.md) — single active objective and evidence boundary.
- [CURRENT_STATE.md](CURRENT_STATE.md) — observed Dataset Studio/Phoenix implementation.
- [REFACTOR_STATUS.md](REFACTOR_STATUS.md) — current implementation and verification gates.
- [HANDOFF.md](HANDOFF.md) — append-only native run, UI and recovery chronology.
- [PHOENIX_TRAINER_AUDIT.md](PHOENIX_TRAINER_AUDIT.md) — current Phoenix source/runtime audit.
- [MODEL_CAPABILITY_MATRIX.md](MODEL_CAPABILITY_MATRIX.md) — correction to the earlier dual-contour preview-only status.
- [ANNOTATION_INTEGRITY_AUDIT.md](ANNOTATION_INTEGRITY_AUDIT.md) and
  [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md) —
  dated addenda superseding earlier blockers where current PR #6 source has advanced.

[ADR 0027](decisions/0027-phoenix-interrupted-run-recovery.md) defines the
accepted recovery invariants and explicit verification gates. Historical
October audits and v1 architecture documents remain historical/target
references; their old implementation-status statements are not current
status when superseded by newer dated addenda.


## Current Phoenix recovery checkpoint

The queue-owned continuation action, immutable staging, checkpoint schema v2,
DataLoader generator restoration, best-checkpoint carry-forward and run
lineage are implemented in source with regression tests. Native ROCm recovery
is not yet accepted. Old checkpoint schemas are rejected. The current next
step is the native interruption/restart/continuation sequence in SESSION_START.
