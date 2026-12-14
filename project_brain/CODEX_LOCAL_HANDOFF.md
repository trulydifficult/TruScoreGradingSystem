# Codex local transition — 2026-12-13

## Mission and authority
Read AGENTS.md, PROJECT_BOOTSTRAP.md, PROJECT_MISSION.md (operator's original words), PROJECT_REQUIREMENTS.md, SESSION_START.md, PROJECT_MEMORY_INDEX.md, CURRENT_STATE.md, REFACTOR_STATUS.md, CODE_ARCHAEOLOGY.md, HANDOFF.md and applicable ADRs. Current source and verified runtime evidence govern implementation claims. The product is a precision grading/model factory, with modular specialized models, truthful measurements and eventual consumer grading advice. Accuracy and reproducibility are essential to credibility. Do not substitute boxes for contours or invent success.

## Fail-closed startup
Run read-only checks first, using Fish-compatible commands:
```fish
git -C /home/dewster/Vanguard-monitoring-test rev-parse --show-toplevel
git -C /home/dewster/Vanguard-monitoring-test status --short --branch
git -C /home/dewster/Vanguard-monitoring-test rev-parse HEAD
git -C /home/dewster/Vanguard-monitoring-test remote -v
/home/dewster/Vanguard/vanguard/bin/python --version
/home/dewster/Vanguard/vanguard/bin/python -m pip check
/home/dewster/Vanguard/vanguard/bin/python -c 'import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available())'
/home/dewster/Vanguard/vanguard/bin/python -c 'from torch.utils.tensorboard import SummaryWriter; import google.protobuf; print(google.protobuf.__version__)'
```
Stop on unexpected root, remote, HEAD, missing interpreter, failed dependency checks or unavailable ROCm. Last reported local HEAD aff4e83; verify, never assume. Vanguard-pr6 remains protected at last reported 4d227fd. Expected remote trulydifficult/TruScoreGradingSystem. Last observed PyTorch 2.13.0+rocm7.2, HIP 7.2.53211, RX 7900 XTX. Python version must be measured. Shared venv is outside active worktree; do not modify without approval. Original Vanguard is protected, read-only archaeology. Never reset, clean, stash, rename, delete or stage operator data automatically. Before switching, inspect incoming tracked paths against local modifications and untracked data, verify ancestry and backup scope; obtain operator approval. No bulk pull of PR #6.

## Immediate integration gate
Remote integration/phoenix-monitoring is based on e3e6cd1. Native five-epoch acceptance passed at 4f9c9e1; 92 tests passed at a7c9169 and queue card visibility verified at aff4e83. See SESSION_START for scope and outstanding gates. Do not repeat accepted training solely for handoff. Inspect complete diff and tests; check UI tags/theme attributes, callback lifecycle/reset, recorder ownership and telemetry failure handling. Run regression suite and record exact command, HEAD and results. Fix defects before further native training. Previous native acceptance criteria: separate small recovered dataset job, live loss during epoch one, epoch Dice/IoU, RAM vs Linux MemAvailable, swap and GPU independently, bounded history, JSONL artifact, TensorBoard event files, completed best/final/test artifacts. Preserve earlier runs. Do not adopt later recovery commits in this gate.

## After acceptance
Record exact accepted SHA, environment, evidence and unresolved issues in SESSION_START, CURRENT_STATE, REFACTOR_STATUS and HANDOFF. Review later recovery commits in logical batches; test interruption/resume on disposable schema-v2 run, preserve parent hashes and lineage. Then audit real corpus readiness, train high-resolution RGB independent two-mask model, evaluate held-out contour geometry and 24 stations separately from overlap metrics. Photometric stereo is separate modality. Do not claim production grading accuracy from smoke runs.

## Codex operating contract
Open the active worktree as project, use shared interpreter explicitly, require approval for destructive or external environment changes. Keep logs in dedicated files. Execute authorized work rather than repeatedly asking permission; report blockers precisely. Use repository archaeology before replacing functionality. Keep one active session snapshot and chronological handoff. No background execution claims. This is a proposed local startup procedure, not a tested automated startup script.


## 2026-12-14 — Full 524-card Phoenix training milestone

> **Current integration authority (2026-12-14):** Read [SESSION_START.md](SESSION_START.md), [CODEX_LOCAL_HANDOFF.md](CODEX_LOCAL_HANDOFF.md) and [PHOENIX_524_BASELINE_2026-12-14.md](PHOENIX_524_BASELINE_2026-12-14.md). Operator-reported 524-card, 50-epoch ROCm run completed; held-out 53 images mean Dice 0.9942433330615006, IoU 0.9885937936022262. Exact local training source revision and unpushed Codex changes require reconciliation. Full-image geometry and recovery remain unverified. Protect all workspaces and artifacts. Older conflicting status is historical.

Preserve reference candidate and all artifacts. Parallel development direction and outstanding verification are recorded in the baseline report. Documentation only; local source changes not synchronized.
