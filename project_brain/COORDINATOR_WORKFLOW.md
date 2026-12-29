# TruScore Coordinator Workflow

Status: Proposed operational specification  
Authority: `DATASET_PIPELINE_CAPABILITY_MAP.md`, `DATASET_PIPELINE_CONTRACT.md`, ADR 0027

## Coordinator mission

The coordinator turns the capability map into an ordered, evidence-backed task
graph. It does not implement every subsystem itself and it does not give agents
the entire project context. It owns decomposition, dependencies, file
ownership, integration order, and the truthfulness of the final status.

## Startup packet

The coordinator loads only:

1. the compact startup manifest;
2. `AGENTS.md`, `SESSION_START.md`, and `CODEX_LOCAL_HANDOFF.md`;
3. the relevant capability contract and ADR excerpts;
4. the Beads tasks/blockers for the selected capability;
5. exact source symbols returned by Codebase Memory and Serena.

QMD retrieves prose. Codebase Memory retrieves structure. Serena inspects named
symbols. No tool is used for broad project dumping.

## Standard execution loop

For one exact dataset/pipeline pair:

1. Select the next unblocked gate from the capability map.
2. Create or update one Beads task with explicit file ownership.
3. Dispatch one bounded specialist packet.
4. Review the returned diff, tests, and limitations.
5. Run the gate's focused verification.
6. Record evidence and update the contract state.
7. Create the next dependent task only after the gate passes.
8. Send the operator a short status and the next actionable gate.

Only independent contracts may run in parallel. Tasks touching shared registry,
queue, publisher, trainer, or contract code are serialized.

## Specialist packet template

Every delegated task must contain exactly this information:

```text
Objective:
Why this gate matters:
Capability pair:
Allowed files:
Named symbols:
Relevant contract sections:
Existing reference implementation:
Dependencies already complete:
Acceptance criteria:
Exact verification command:
Prohibited actions:
Return format:
```

The return format is always:

```text
Changed files:
Tests/commands:
Actual result:
Evidence or limitation:
Next blocker:
```

## Specialist boundaries

- **Contract analyst:** defines labels, conversions, exports, settings, and
  failure rules; no source edits outside the contract/registry scope.
- **Dataset/annotation agent:** implements the selected annotation path and
  verification overlays; never changes trainer behavior.
- **Export agent:** implements deterministic, atomic handoff and metadata;
  never edits source datasets in place.
- **Queue agent:** owns discovery, approval, persistence, dispatch, and restart
  behavior; never launches an unapproved job.
- **Trainer agent:** owns the exact backend adapter and trainer-specific tests;
  never substitutes another architecture or device.
- **Evidence/reviewer agent:** checks diffs, tests, artifacts, and claims;
  cannot waive a failed acceptance gate.

## Stop conditions

The coordinator stops and reports a blocker when:

- the exact pair is unsupported or the required labels do not exist;
- a task needs files outside its packet;
- a test exposes a production defect outside the assigned slice;
- the only apparent solution changes protected data, shared environments, or
  verified behavior;
- evidence is source-only but the requested status requires GUI or GPU proof.

## Completion definition

A pair is complete only when its contract says `verified`, all gates have
evidence, the UI publication state matches the contract, and the reviewer has
confirmed that no unsupported fallback or fabricated result is present.
