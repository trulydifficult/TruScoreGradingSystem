# TruScore Master Dataset-to-Training Mission

Status: Accepted operational specification  
Approved: 2026-12-22  
Authority: `AGENTS.md`, `SESSION_START.md`, `CODEX_LOCAL_HANDOFF.md`, ADR 0027, `DATASET_PIPELINE_CAPABILITY_MAP.md`, and `DATASET_PIPELINE_CONTRACT.md`

## Mission

Make every dataset/pipeline pair advertised by Dataset Studio either:

1. a complete, truthful, repeatable, evidence-backed path from project creation through training and evaluation; or
2. explicitly marked unsupported with an actionable explanation.

The coordinator must never treat menu presence, a trainer class, a historical document, or a passing unit test as proof that a pair is trainable.

The 524-card dual-contour workflow is the reference for completeness. It is a behavioral acceptance pattern, not code to copy. The operator-reported baseline (Dice 0.9942, IoU 0.9886, 50 epochs) is provenance context only until independently reproduced.

## Exact unit of work

The unit is an exact `dataset_type + pipeline + trainer` capability pair. Never generalize from a model family. Each pair gets its own Beads parent, contract, fresh agent sessions, tests, evidence, and publication state.

## Source-of-truth discovery

Before implementation, the coordinator must enumerate the actual current catalog from source, in this order:

1. Dataset Studio's dataset/pipeline picker and `DatasetTypeInfo` records.
2. Pipeline and conversion registries.
3. `phoenix_contract` capability registrations.
4. Trainer registry and trainer capability declarations.
5. Existing tests and verified runtime behavior.

The coordinator must distinguish:

- visible picker options;
- source-implemented options;
- contract-registered handoffs;
- automated-test coverage;
- native GUI/queue evidence;
- GPU training evidence;
- independent evaluation evidence.

Every discovered pair becomes one of `verified`, `source-verified`, `planned`, `unsupported`, or `historical`. Unsupported pairs fail explicitly; they are not silently substituted with another architecture, label type, or device.

## Required pair workflow

Each pair advances through these gates in order:

### 1. Authoring

- Exact dataset and pipeline selection persists.
- Project metadata identifies the pair, source inputs, provenance, and intended trainer.
- Source images/scans remain untouched.
- Physical-card identity and split rules prevent leakage.

### 2. Annotation schema

- Required labels, optional labels, geometry, class names, coordinate systems, units, and completeness rules are explicit.
- Labels are appropriate to the selected model; no boxes-as-masks or silent downgrade is allowed.
- Missing, malformed, non-finite, duplicate, or out-of-bounds labels fail with an actionable error.

### 3. Conversion

- Input and trainer schemas are explicit.
- Conversion is deterministic, provenance-preserving, and reversible enough to explain the result.
- Every mapping and rejection rule is tested.
- Unsupported conversions fail closed.

### 4. Visual verification

- The Verification tab renders the actual converted targets for the selected image, not merely label presence.
- Overlays use the pair's real geometry and class names.
- Image identity, dimensions, coordinate scaling, and label completeness are checked.
- Review/approval state persists and export is blocked until approval.

### 5. Export and publication

- Required images, labels, manifests, metadata, and configuration are present.
- Splits are deterministic and provenance-bound.
- Export validation runs before publication.
- Publication is atomic and collision-safe.
- Failed export removes only its scratch output and never edits source data.

### 6. Queue and configuration

- The queue discovers the exact handoff and preserves job identity.
- Advanced configuration is capability-specific and rejects unsupported fields.
- Save, reopen, withdrawal, restart reconciliation, and exact-settings dispatch are tested.
- Approval requires valid settings, no draft, and exact equality between approved and dispatched configuration.
- Blocked jobs remain visible and are never misreported as an empty queue.

### 7. Training execution

- The registry selects the exact trainer for the exact pair.
- Architecture, labels, device, optimizer, precision, and scheduler are not silently substituted.
- Unsupported settings fail explicitly before launch.
- Checkpoints, logs, manifests, and recovery state are real artifacts.
- Native trainer metrics are not treated as independent evaluation evidence.

### 8. Monitoring and independent evidence

- Progress, first-epoch state, metrics, checkpoints, failures, and recovery are observable.
- Evidence records evaluator identity/version, dataset and split provenance, checkpoint identity, configuration, metric, direction, timestamp, and command.
- Independent evaluation is separate from native training output.
- Accuracy claims are never fabricated or promoted from source-only evidence.

### 9. Capability publication

Only publish a pair as `verified` when all required source, automated, GUI/queue, training, and evaluation gates have evidence. Otherwise retain the most accurate lower state and expose the missing gate.

## Agent routing

The coordinator assigns one role per bounded child task:

| Role | Owns | Must not own |
|---|---|---|
| Catalog analyst | Pair enumeration and source-backed capability map | Implementation claims |
| Contract analyst | Pair contract, schemas, rejection rules | Broad refactors |
| Annotation agent | Dataset authoring and annotation UI | Trainer behavior |
| Conversion agent | Deterministic label conversion | Queue dispatch |
| Verification agent | Target overlays and approval state | Export format redesign |
| Export agent | Validation, splits, atomic publication | Source dataset mutation |
| Queue agent | Persistence, approval, reconciliation, dispatch | Trainer architecture |
| Trainer agent | Exact backend adapter and trainer tests | Alternate-model substitution |
| Evidence agent | Artifacts, metrics, evaluation, limitations | Waiving failed gates |
| Reviewer agent | Diff, test, claim, and contract review | Implementing unrelated fixes |

Shared registry, contract, publisher, queue, and trainer files are serialized. Only independent plugin work may run in parallel after shared contracts exist.

## Fresh-session and context protocol

Every child task runs in a fresh agent session. The coordinator supplies a compact packet containing only:

- objective and gate;
- exact capability pair;
- allowed files and named symbols;
- relevant contract sections;
- completed dependencies;
- acceptance criteria;
- one focused verification command;
- prohibited actions;
- required return format.

The child must not receive the entire project brain, conversation, or source tree. QMD is for targeted prose. Codebase Memory is for structure and callers. Serena is for named symbols after structural discovery. Broad onboarding dumps are prohibited.

## Autonomous coordinator loop

The coordinator may continue without operator confirmation through ordinary, non-destructive work:

1. Read the parent and choose the next unblocked child.
2. Claim it in Beads.
3. Build the compact packet and start a fresh session.
4. Review the returned diff, tests, and limitations.
5. Run the prescribed focused verification.
6. Record exact evidence and update the contract state.
7. Close only verified children; create/unblock the next dependency.
8. Continue until the pair reaches a milestone or a stop condition.

The operator receives a short milestone report after each complete gate, not a request for routine next-step instructions.

## Mandatory stop conditions

Stop and report when:

- the exact pair is unsupported or its required labels do not exist;
- the task needs files outside its packet or changes shared architecture;
- tests expose a defect outside the assigned slice;
- requirements conflict with project authority or verified behavior;
- a destructive operation, dependency installation, shared-environment change, commit/push, dataset/checkpoint mutation, GPU training, or external upload is required;
- evidence is insufficient for the requested publication state;
- an agent proposes a silent fallback, fabricated label, metric, or result.

## Required child return format

```text
Changed files:
Capability pair:
Gate:
Command(s):
Actual result:
Evidence recorded:
Limitations:
Next unblocked child:
```

## Definition of success

The mission succeeds only when the catalog is source-complete, every advertised pair has a truthful publication state, every verified pair has a complete contract and evidence chain, unsupported pairs fail clearly, and the coordinator can resume from Beads after a new session without relying on chat history.
