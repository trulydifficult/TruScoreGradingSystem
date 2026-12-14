# TruScoreGradingSystem

Before substantial work, read:

- project_brain/PROJECT_BOOTSTRAP.md
- project_brain/SESSION_START.md (current active handoff)
- project_brain/PROJECT_MEMORY_INDEX.md (authority/navigation)
- project_brain/CURRENT_STATE.md
- project_brain/REFACTOR_STATUS.md
- project_brain/CODE_ARCHAEOLOGY.md
- project_brain/HANDOFF.md
- relevant files under project_brain/decisions/

Follow the architecture and refactoring rules in project_brain/.

src/ is the current working implementation.

Before replacing or implementing substantial functionality, search the entire
repository for previous implementations, duplicates, backups, Checkplz material,
older TruGrade code, experimental code, and relevant Git history.

Do not assume missing functionality was never previously implemented.

Preserve verified working behavior unless an explicit architectural decision
changes it.

Never fabricate successful metrics, results, training behavior, or fallbacks.
Unavailable functionality must fail explicitly.

After substantial work, update the appropriate project_brain continuity files.

Treat older dated HANDOFF sections, uploaded project snapshots,
README promotional metrics, src/Docs research and generated IDE context
as historical/reference unless current source and verified behavior agree.
Distinguish headless CI, workstation GUI, actual GPU training and
independently measured model accuracy. Do not silently promote one to another.

## Local Codex startup

Read project_brain/SESSION_START.md as the sole active backlog and project_brain/CODEX_LOCAL_HANDOFF.md before any local mutation. Read PROJECT_MISSION.md and PROJECT_REQUIREMENTS.md to understand product success. Historical instructions cannot override current verified evidence or operator authorization. Verify worktree, HEAD, remote, interpreter and protected data before switching branches. Original /home/dewster/Vanguard is read-only archaeology; Vanguard-pr6 is protected; active reported worktree is /home/dewster/Vanguard-monitoring-test. Reconcile local changes before switching. Do not automatically clean, reset, stash or stage operator data. Execute authorized work, record actual test evidence, and report blockers rather than repeating plans.
