# ADR 0027 — Bounded Agent Coordination and Dataset-to-Training Workflow

Date: 2026-12-21  
Status: PROPOSED OPERATIONAL STANDARD  
Depends on: ADR 0010, ADR 0011, ADR 0018, ADR 0020, ADR 0026

## Context

TruScore has a substantial working application, a proven 524-card dual-contour
workflow, project-local instructions, and several context-management resources.
Loading the entire project brain for every agent wastes context and makes useful
work difficult. Giving one agent broad permission to refactor the application
also risks duplicate ownership, regressions, and loss of verified behavior.

The first product gate is not a general refactor. It is a reliable, repeatable
path from Dataset Studio to real training for every explicitly supported model:

`create dataset -> add images -> annotate -> convert labels -> verify -> export -> queue -> configure -> train -> monitor`

The 524-card dual-contour path is the reference workflow. Existing project
documentation and tools must guide agents without requiring every agent to read
all of them.

## Decision

Use one coordinator agent and short-lived specialist agents operating from
bounded task packets. The coordinator owns decomposition, dependencies, task
state, and integration order. Specialists own only the task and files named in
their packet. A reviewer/integrator checks the result before it is accepted.

No agent may declare a model or dataset supported merely because a menu option,
trainer class, or historical document exists. Support requires a verified
dataset contract, label conversion/export, queue handoff, configuration,
training run, artifacts, and monitoring behavior.

## Resource routing

| Resource | Use | Context rule |
| --- | --- | --- |
| `AGENTS.md` and project brain | Authority, safety, architecture, acceptance rules | Read the active pointers first; retrieve relevant records only |
| Beads | Durable tasks, dependencies, blockers, ownership, handoff | The coordinator is the task-state owner; do not use ad-hoc TODO lists |
| QMD | Targeted prose and decision retrieval | Return only the few relevant documents/snippets |
| Codebase Memory | Structure, symbols, callers, call chains, impact | Query the affected area; check index status |
| Serena | LSP-backed symbol navigation and focused edits | Activate the project and inspect named symbols; avoid broad onboarding dumps |
| Tests and runtime evidence | Truth about implementation and readiness | Record exact commands, results, environment, and limitations |

## Coordinator responsibilities

The coordinator must:

1. Read the compact startup manifest and verify the active worktree.
2. Inspect Beads for current work and blockers.
3. Retrieve the relevant project-brain decisions with QMD.
4. Query Codebase Memory to identify current owners, call paths, and duplicates.
5. Use Serena or direct source inspection to confirm the exact implementation.
6. Build an ordered task graph with explicit dependencies and file ownership.
7. Dispatch narrow packets to specialists and prevent overlapping edits.
8. Collect diffs and verification results; reject unsupported or fabricated claims.
9. Dispatch integration and review tasks only after specialist work is complete.
10. Present the next actionable task without requiring the operator to micromanage
    every implementation step.

## Specialist task packet

Every delegated task must contain:

- objective and reason;
- acceptance criteria;
- named files, symbols, and tests in scope;
- relevant project-brain excerpts or QMD references;
- existing implementation/example to follow;
- dependencies and assumptions;
- prohibited changes and protected data boundaries;
- exact verification commands;
- required handoff: files changed, evidence, limitations, and next blocker.

Agents must not receive a vague instruction such as “understand the project” or
“refactor the trainer.” They receive a bounded contract and return evidence.

## First delivery track: dataset-to-training reliability

The coordinator should work through these gates in order:

### Gate 1 — Inventory and baseline

Map the existing 524 workflow from Dataset Studio through Phoenix Queue and
monitoring. Identify the actual model registry, dataset contracts, exporters,
label converters, queue publisher, configuration path, worker, artifacts, and
tests. Preserve the working visual layout and behavior.

### Gate 2 — Canonical dataset contract

Define the validated dataset representation, provenance, label schema, split
rules, review state, conversion requirements, and failure behavior. Invalid or
unsupported combinations must fail before queue publication with an explanation.

### Gate 3 — Model capability adapters

For each offered model, add or verify an explicit capability record and the
adapter required for its input labels, export format, configuration, trainer,
metrics, checkpoints, and evaluation. Do not silently substitute a different
model family or label type.

### Gate 4 — End-to-end proof

For each supported pair, verify dataset creation, label conversion, visual
verification, atomic export, queue discovery, advanced settings, execution,
monitoring, checkpoint/artifact creation, and truthful failure/recovery paths.
Use disposable fixtures where possible and preserve operator datasets and runs.

### Gate 5 — Capability publication

Only combinations that pass the evidence gates may be marked available in the
UI. Unsupported combinations remain visible only when clearly labeled as
planned or unavailable with an actionable explanation.

## Later delivery tracks

After the first delivery track is reliable:

- extend Annotation Studio through independent plugins for four-corner labels,
  four-edge labels, surface damage, photometric stereo, OCR/card identity, and
  other validated annotation contracts;
- keep review, conversion, and export ownership modular so one plugin can change
  without rewriting the studio;
- extend the grading pipeline through the same contract and plugin boundaries;
- migrate PyQt to PySide incrementally, one menu/module at a time, after the
  multiple-trainable-dataset gate is passed;
- refactor duplicate code only when ownership is demonstrated and regression
  tests protect the existing workflow.

These tracks must not be bundled into a single “clean up the application” task.

## Verification standard

Every accepted task records:

- changed files and owning subsystem;
- exact test, lint, build, GUI, or native-runtime commands;
- actual results and warnings;
- dataset/model/run identifiers and artifact locations when applicable;
- what remains unverified;
- the next Beads task or explicit blocker.

CI-only, source-only, smoke, and operator-native evidence remain separate
acceptance categories. No metric, checkpoint, production claim, or supported
combination is invented or inferred from a menu entry.

## Local Qwen and GUI deployment gate

The subscription-versus-local-model choice is deferred until the first delivery
track has a stable task graph and acceptance harness. The intended division is:

- local Qwen performs bounded implementation tasks under coordinator control;
- Beads, QMD, Codebase Memory, and Serena provide durable state and targeted
  context;
- Codex performs independent review, architecture checks, and functional
  verification with the operator;
- the GUI exposes task packets, agent status, diffs, test evidence, logs,
  retries, stop/cancel controls, and human approval gates.

The GUI is not approved merely because it can chat with a model. Before adoption,
it must demonstrate isolated task execution, context limits, file/worktree
boundaries, auditable outputs, recovery after interruption, and safe integration.

## Consequences

This approach reduces repeated context loading and lets the operator delegate
implementation without surrendering architectural control. It adds coordinator
and review overhead, but that overhead is explicit, durable, and cheaper than
repeated rediscovery or broad unverified refactors. The 524 workflow remains the
golden reference while new capabilities earn support one contract at a time.
