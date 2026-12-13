# NEW SESSION START HERE — TruScore active project state

Snapshot: 2026-12-13. Always fetch the latest remote HEAD and CI before work.
This is the sole current session snapshot. Historical instructions are preserved in [archive](history/SESSION_START_ARCHIVE_2026-12-13.md) and HANDOFF.md, not active backlog.

## Immediate objective
Complete Phoenix monitoring regression and native ROCm acceptance, then transition to Codex locally. Read [CODEX_LOCAL_HANDOFF.md](CODEX_LOCAL_HANDOFF.md) for startup checks and acceptance gates.
Active integration branch: integration/phoenix-monitoring, base e3e6cd1. Last reported local HEAD 4d227fd; reverify. PR #6 feature/annotation-dense-contour-canvas remains separate. Do not bulk pull or adopt later recovery changes yet.

## Product mission
Read PROJECT_MISSION.md, PROJECT_REQUIREMENTS.md and AGENTS.md. Precision sports-card grading/model factory; modular specialized models and explainable, truthful grading advice. Two independent native-resolution contours, physical outer and printed graphic. 24 centering stations: 5 top, 5 bottom, 7 left, 7 right. YOLO boxes are coarse proposals only. Current bootstrap model is RGB dual_contour_unet, independent binary masks, native 512 patches; see ADR 0028 on PR #6. Photometric stereo is separate modality. Never equate overlap with centering accuracy.

## Evidence and open gates
- Operator accepted basic quad workflow: adjust four points per border, Space saves and advances; dense editing optional. Preserve magnifier and revisit behavior.
- Annotation proposals are not reviewed ground truth. Explicit dense conversion and mask previews precede SHA-bound review and final export. Physical-card grouped splits, no automatic rename/delete.
- Recovered 50-card dataset has native training evidence. Full 524-card corpus readiness unverified.
- Native five-epoch run at ec3ce2c reported held-out mean Dice 92.96%, IoU 86.93%; not production acceptance. Native epoch graph fix at 4d227fd verified. Protobuf 6.33.6 resolved SummaryWriter import failure and pip check locally; event files unverified.
- Integration commits 05bf80e, 4b862e8, f054ff8, c62d04d implement available RAM, live loss, host memory telemetry and optional TensorBoard initialization isolation. Operator verified at 4f9c9e1 (2026-12-13): 7/7 project-memory tests and 85/85 Phoenix tests passed in isolated /home/dewster/Vanguard-monitoring-test using shared ROCm venv; one torch.jit.interface deprecation warning. Earlier 5/5 monitoring/AMD telemetry passed at ce0cdc3. GitHub push/PR CI workflows at 4f9c9e1 had no runs because branch filters require PR or designated branches. Native GUI, live telemetry, TensorBoard event generation and ROCm training remain unverified. No pull into Vanguard-pr6. Handoff 5c0c8c1 and Codex procedure 6685b09 committed.
- Later checkpoint recovery implementation on PR #6 is not adopted or native accepted here. Review separately after monitoring acceptance.
- No production model accuracy, full corpus acceptance, photometric stereo training or complete grading pipeline claimed.

## Operator-approved Phoenix interface direction (2026-12-13)
Native standalone GUI smoke at 4f9c9e1 passed: ROCm detection, RAM/swap and GPU/VRAM live histories, AMD sensor tiles and analytics plot initialization. Native five-epoch FP16 ROCm acceptance at 4f9c9e1 completed in isolated worktree, run test5_Recovered__20261213_103147_316956. Operator screenshots verify live batch/running loss, epoch loss/Dice/IoU, full-width queue-managed view, RAM/swap/GPU histories, best/final and five epoch checkpoints, nonempty TensorBoard event file and both telemetry JSONL files in artifact inventory. Held-out five images mean Dice 0.9295736081935302, mean IoU approximately 0.8693, matching prior baseline to displayed precision. Artifact contents not independently parsed; full queue scheduling and recovery not tested. UI regressions: restore copy-to-clipboard controls for Training Console, Resolved Configuration and Results & Artifacts by recovering earlier implementation; make results text area resize with available window. Epoch plots need visible single-point markers. Preserve queue design requirements. RAM bar represents used memory while overlay reports available; clarify labeling.
Preserve the existing trainer advanced configuration visual design and comprehensive controls in the Phoenix Queue. Queue owns configuration, scheduling, monitoring and results; isolated worker owns execution. Reuse existing components and one training engine, not duplicate trainers. Queue-managed settings locked during execution; standalone/manual import must not bypass dataset validation. Preserve current working queue behavior while consolidating interfaces. Operator explicitly approved finishing native training acceptance before UI relocation.

## Visual acceptance checkpoint (2026-12-13)
At eab02b9 operator reported all seven memory tests and Phoenix suite reaching 100% with no visible failures, and verified pending dataset discovery, metadata, ROCm and FP16 display. Operator explicitly prefers the trainer screenshot over the queue screenshot: navy panels, blue buttons, rounded outlined fields, cyan headings, generous spacing and coherent section hierarchy. Preserve the trainer palette and theme as the shared Phoenix standard. Configuration save, clipboard, markers and complete advanced settings remain open. Shared theme extraction is pending native verification; no unsupported settings are enabled by this change.

## UI architecture decision — native Qt migration (operator guidance 2026-12-13)
The operator prefers the trainer's deep navy/rounded blue DearPyGUI styling over the queue's previous compact controls; the shared Phoenix theme on a7c9169 passed 7 project-memory and 85 Phoenix tests and an operator GUI screenshot. The same screenshot exposed a usability regression: the 110px queue dataset-card child hid its Select button behind its own scrollbar after global spacing/padding increased. Keep Select visible without per-card scrolling. The operator wants a future incremental, menu-item-by-menu-item migration of the wider application toward PySide, preserving existing working workflows and training behavior. This is desired architecture, **not** a completed migration or permission for a wholesale rewrite. No claim that DearPyGUI itself makes PyTorch use more GPU compute; UI toolkit and model-training backend should remain decoupled. Operator clarified the migration gate: do not begin broader PySide conversion until Phoenix can accept and genuinely train multiple dataset types. Preserve usable annotation, dataset creation and training workflows throughout refactoring so the operator can develop models concurrently. Verify each supported dataset/model contract, actual training and artifacts; unsupported combinations must fail explicitly. Queue card Select visibility verified by operator screenshot at aff4e83; new regression test result not yet reported. Continue Phoenix acceptance and prepare Codex handoff.

## NEXT tasks
1. Inspect integration diff for UI and artifact lifecycle defects; run regression suite and record exact results.
2. Guarded local transition only after checking worktree, HEAD, ancestry, collisions and backups. Original /home/dewster/Vanguard protected; active /home/dewster/Vanguard-pr6; shared interpreter /home/dewster/Vanguard/vanguard/bin/python.
3. Native ROCm small-run acceptance: live loss, epoch metrics, RAM/swap/GPU, JSONL, TensorBoard event files, best/final/test artifacts.
4. Reconcile CURRENT_STATE, REFACTOR_STATUS, memory index and applicable decisions; test fail-closed Codex startup. Record accepted SHA.
5. Later recovery acceptance, full corpus readiness, RGB segmentation and independent contour/station evaluation.

## Historical evidence and navigation
- Historical foundation branch: refactor/phoenix-foundation; not the active integration target.
- Earlier archive: [history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md](history/SESSION_START_ARCHIVE_THROUGH_2026-10-19.md).
- Read [DATASET_TO_PHOENIX_HANDOFF_AUDIT.md](DATASET_TO_PHOENIX_HANDOFF_AUDIT.md) for dataset handoff context.
- Earlier data commit 20b5df6 includes card094 with two finite convex independent quads and matching YOLO enclosing boxes; numeric serialization evidence only, not pixel-level accuracy. Its proposal image hash was not independently rechecked in the four-card regression. Proposal records remain segmentation_ground_truth=false until verified conversion and review.

## Rules
Current source and verified runtime behavior govern implementation claims. Read relevant project_brain documents and inspect current and historical code before changes. Checkplz is archaeology only. Preserve user data, existing working behavior and prior runs. No destructive operations or fabricated results. Execute authorized tasks and report actual blockers. Update continuity records after substantial work.
