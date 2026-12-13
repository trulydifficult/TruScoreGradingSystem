# TruScoreGradingSystem — Project Bootstrap

## Purpose

This document is the starting point for every substantial AI-assisted development session involving TruScoreGradingSystem.

Its purpose is to allow a new session to reconstruct the project correctly before modifying code.

## Repository

Authoritative GitHub repository:

`trulydifficult/TruScoreGradingSystem`

Default branch:

`main`

## Source Hierarchy

### 1. Current Working Implementation

`src/`

The `src/` directory represents the current working application as it exists today.

Current source code and verified runtime behavior take precedence over documentation claims about implementation status.

### 2. Product Mission and Acceptance Requirements

[PROJECT_MISSION.md](PROJECT_MISSION.md) preserves the operator's original
product purpose in their own words: **why** each capability exists.
[PROJECT_REQUIREMENTS.md](PROJECT_REQUIREMENTS.md) specifies traceable
outputs, consumers, verification and open performance criteria: **what**
must be achieved. Do not mistake a working training job or successful
export for satisfying its product requirement. Unset accuracy thresholds
must remain TBD. Verified source/runtime still determines what exists.

### 3. Target Enterprise Architecture

`project_brain/`

This directory defines where TruScore is intentionally going during the enterprise refactor.

It contains:

- target module boundaries
- pipeline design
- refactoring rules
- project state
- architectural decisions
- handoff information

The project brain describes the desired architecture. It does not imply that the current `src/` tree already conforms to that architecture.

### 4. Code Archaeology Sources

Potentially valuable previous implementations exist throughout the repository.

Known locations include:

- `Checkplz/`
- backup files
- older TruGrade-era scripts
- replaced root-level scripts
- experimental implementations
- oddly named historical files
- duplicate classes/functions
- Git history
- any additional archived code discovered later

`Checkplz/` is not merely an archive.

Files were placed there when newer scripts replaced older work but the older files appeared to contain functionality or ideas worth retaining.

Historical code must therefore be inspected before equivalent functionality is recreated.

Absence of functionality from the current `src/` implementation does NOT prove that the functionality was never implemented elsewhere in the repository.

### 5. Research and Future Design

`src/Docs/`

This area contains research, architecture ideas, future capabilities, experiments, and historical documentation.

Documentation is not proof of implementation.

Any claim that a documented feature currently works must be verified against current source code and/or runtime behavior.

## Canonical project-memory entrypoint

Read [PROJECT_MEMORY_INDEX.md](PROJECT_MEMORY_INDEX.md) for complete file
roles and [SESSION_START.md](SESSION_START.md) for the current live
state/next action. These are authoritative navigation and current snapshots
on the active development branch; HANDOFF.md retains dated history.
The nine uploaded ChatGPT Project baseline Markdown files are older
snapshots and never override their corresponding live GitHub versions.
Read ADR 0010 for the evidence hierarchy and the definition of VERIFIED.

A later feature acceptance can supersede an earlier historical TODO:
do not treat the October 15 Phoenix queue continuation, or the
oldest HANDOFF "NEW SESSION START HERE" marker, as the current task
when newer evidence is recorded in SESSION_START.md.

## Worktree safety gate
Verify active operator worktree path, HEAD, ancestry and tracked/untracked status separately from remote PR. Read SESSION_START.md first. Preserve generated data and checkpoints; obtain operator approval before workstation synchronization. Never use destructive cleanup or forced branch changes as session recovery.

## Required Session Startup

Before substantial development work:

1. Read this file, `PROJECT_MISSION.md`, `PROJECT_REQUIREMENTS.md`,
   `PROJECT_MEMORY_INDEX.md`, and `SESSION_START.md`.
2. Read `CURRENT_STATE.md`.
3. Read `REFACTOR_STATUS.md`.
4. Consult `HANDOFF.md` as dated history; `SESSION_START.md` owns the current active objective. The latest `NEW SESSION START HERE` marker in `HANDOFF.md` points back to that snapshot. Earlier dated instructions are historical.
5. Read the relevant existing architecture files:
   - `TruScore_Project_Brain_v1.md`
   - `TruScore_Modules_v1.md`
   - `TruScore_Pipeline_v1.md`
   - `TruScore_Refactor_Plan_v1.md`
6. Read relevant decisions under `project_brain/decisions/`.
7. Inspect the current implementation in `src/`.
8. Search the entire repository for related older or duplicate implementations before replacing or creating functionality.
9. Inspect Git history when it may explain why an implementation changed.

## Development Rules

- Trace model/feature work to PROJECT_REQUIREMENTS.md and its acceptance evidence.
- Preserve verified working functionality unless a deliberate architectural decision changes it.
- Refactor toward the architecture defined in `project_brain/`.
- Do not casually rewrite working algorithms merely because cleaner code can be written.
- Eliminate duplicate ownership.
- Do not introduce additional duplicate implementations.
- Never silently substitute an unrelated model, algorithm, or fallback.
- Never fabricate training metrics, grading results, success states, or test results.
- Missing functionality must fail explicitly.
- Verify substantial changes with tests or runtime checks.
- When one defect is found, search for similar occurrences elsewhere.
- Record important architectural decisions.
- Update project-memory documents after substantial development work.

## Core Refactoring Principle

The objective is not simply to make TruScore run.

The objective is to transform the existing working application into a coherent, testable, maintainable professional architecture without losing valuable functionality created during earlier development.


## Runtime Acceptance Protocol

User acceptance testing for TruScore is end-to-end from the real application
entrypoint.

The standard acceptance sequence is:

1. Activate the normal TruScore Python environment.
2. Launch the application through `run_truscore.py`.
3. Navigate through the real application UI to the subsystem under test.
4. Exercise the target behavior from that point.

Launching a module directly is useful for developer diagnostics and component
smoke tests, but it does NOT count as runtime acceptance unless the same behavior
has also been reached from `run_truscore.py`.

This rule exists to catch integration defects in startup, navigation, environment,
subprocess launching, and inter-module wiring that isolated tests can miss.


## Active PR branch and recovery-specific startup note

The default branch remains `main`, but feature work may be performed on an
explicit stacked pull-request branch. Before reading or changing code, fetch
the active PR head and perform all source/memory updates on that same branch;
do not assume the default branch contains the latest implementation.
For current PR #6 continuity, follow SESSION_START.md and the current
[ADR 0027](decisions/0027-phoenix-interrupted-run-recovery.md). The
checkpoint-recovery requirement is tracked as PHX-REC-01 in
PROJECT_REQUIREMENTS.md. Never treat a fresh-run clone as resume.
