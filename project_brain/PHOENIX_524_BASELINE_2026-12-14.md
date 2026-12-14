# Phoenix full-corpus reference baseline — 2026-12-14

Evidence: operator supplied run.json, test_metrics.json, resolved training configuration, full 50-epoch history and GUI screenshots. Not independent execution or CI. Remote integration/phoenix-monitoring was 71bd1ed620d1bd407376a43226bfad3167ac632d when documented; exact local source revision used for training is not established. Local Codex changes are not included in this documentation commit.

## Run and results

- Run ID: First_DualContour_20261214_100816_identity_20261214_105640__20261214_111128_927676
- Run directory: /home/dewster/Vanguard-monitoring-test/models/trained/First_DualContour_20261214_100816_identity_20261214_105640__20261214_111128_927676
- Queue job suffix: 475703119662423ea3e7f095ad4639ce. Dataset path at start was under exports/training_queue/active; locate actual completed path before use.
- Dataset: 524 images reported; 53 held-out test images. Fingerprint kind structure-size-mtime-sha256, SHA256 b24cc85a6e96ab81b4bddaf97f3b878bac76b6e6a0f52df84bfa63c4ae8fe3a3, 1578 files, 652364450 bytes. This is not a cryptographic content hash of every image.
- Started 2026-12-14T17:11:28.927830+00:00; ended 2026-12-14T22:00:20.131473+00:00; duration 4h48m51s; status completed, error null.
- Best validation mean Dice 0.9945512605403035 at epoch 40; final validation mean Dice 0.9943581106501956, mean IoU 0.9888165516157715.
- Held-out checkpoint: best_model.pth.

| Held-out metric | Value |
|---|---:|
| Outer Dice | 0.9988228342074565 |
| Graphic Dice | 0.9896638319155445 |
| Mean Dice | 0.9942433330615006 |
| Outer IoU | 0.9976484365949126 |
| Graphic IoU | 0.9795391506095397 |
| Mean IoU | 0.9885937936022262 |

Train loss 0.21893789020404752 to 0.009436682402962032; validation loss 0.11885339131650444 to 0.034359316770470424; minimum validation loss 0.031616946421057106 at epoch 26. Validation overlap plateaued with modest later improvements. No production grading accuracy established. Prior 50-card run mean test Dice 0.9295736081935302, IoU 0.8693247734743295 is a different dataset/duration, not controlled comparison.

## Resolved configuration (declared, not proof every control is consumed)

Dual-Contour U-Net, dual_contour_unet, RGB 3 inputs, 2 independent binary targets, native 512px patches, 50 epochs, batch 4, FP16 mixed precision, cuda device via ROCm, AdamW LR 0.0001, weight decay 0.01, cosine annealing, deterministic seed 42, workers 2, clipping 1.0 enabled, accumulation disabled/1, early stopping disabled (patience 10, delta 0.001), checkpoint interval 1, save_best_only true, mean_dice max, advanced monitoring true. Declared dropout and label smoothing 0.10000000149011612, warmup 5, color/flip/rotation true, crop/noise false; active learning and uncertainty disabled, entropy threshold 0.2, no extra modalities, fusion null, output format empty, resume_from null.

## Artifacts and acceptance

Inventory reports best/final weights, all 50 epoch checkpoints (~19.38 GB combined), dataset_manifest.json, environment.json, model_config.json, run.json, run.log, metrics.jsonl, training_config.json, training_history.json, test_metrics.json, TensorBoard event file (26668 bytes), hardware_telemetry.jsonl (1636734 bytes), system_memory_telemetry.jsonl (837018 bytes), trainer history log. Preserve entire run and dataset/split, do not delete or overwrite. Verify hashes and backup locally; no weights or card data in Git. Candidate reference baseline, not production promotion.

Operator screenshots at epoch 26: 99% GPU utilization, 5.99/23.98 GiB VRAM, 7.62 GiB available RAM, 4.51 GiB swap, edge 68 C, junction 88 C, memory 86 C, 27.8 patches/s. Epoch times mostly 336–347s after first 493s. Sustained training acceptance achieved on operator evidence; no independent leak or thermal certification.

## Open issues

- Hardware results history shows 4599 samples / ~153 minutes vs ~289-minute run; investigate recorder lifetime, timestamp and display truncation.
- Declared warmup 5 but LR history decreases from first epoch (0.00009990133642141359) to zero; audit actual control wiring including dropout, label smoothing, augmentation.
- save_best_only true alongside all 50 checkpoints; clarify best-model selection vs recovery retention. Do not delete checkpoints. Verify final_model provenance (size alone is not proof).
- Verify exact local Git revision/diff, dataset split membership and physical identity provenance, per-image metrics and metric aggregation; no independent leakage audit yet.
- Native full-image inference, contour geometry, interrupted-run recovery, other model types remain unaccepted.
- Legacy TestNNN.jpg reviewed export initially blocked by missing six-digit physical_card_id and split_manifest. Operator subsequently trained identity-suffixed export. Local migration implementation not inspected; preserve originals and review receipts. Verification tab should support fronts, backs, paired/mixed collections, explicit mapping approval, duplicate/repeat scan grouping, specific split errors.
- Codex 0.177.4 linked-worktree hook discovery resolves primary checkout .codex; operator reported live zero hooks and standalone control success, seven hook tests passed. No primary checkout modification authorized. Local hook implementation not on verified remote; reconcile separately.

## Operator direction after baseline

Two coordinated development sessions, isolated branches/workspaces after preserving baseline and reconciling local changes. A: Phoenix, enable each offered dataset/model type with actual trainer, validation, real training and tests; complete advanced config and recovery. B: application, audit Card Manager first and then one menu/window at a time; recover existing code, separate coherent responsibilities, proper error handling and calls, preserve workflows/theme/layout/usability while improving enterprise polish. No wholesale rewrite. Shared contracts and integration review; coordinate GPU/RAM use; no concurrent heavy training by default. Earlier broad PySide migration gate remains until multi-model support; targeted Card Manager evaluation/refactoring can proceed in parallel. No branches created by this record.

Card Manager should be model-testing laboratory: checkpoint selection, native-resolution inference and overlays, ground truth comparisons, per-card boundary displacement (mean, percentile, max), 1/2/5px tolerance, corner errors, 24-point centering (5 top/bottom, 7 left/right), repeat scans, compare old annotation model. Audit all current and historical pipelines before implementing. Modular replaceable/versioned grading plugins with explicit dependencies, evidence, errors, promotion/rollback; corner and edge models, photometric stereo and surface tests, scoring separated. Market API data retained only as permitted with provenance and historical observations; Guru R-Zero-inspired agents retrieve/verify/reconcile, not fabricate knowledge. Operator reports ~500GB local archives: future read-only code inventory, no bulk upload or deletion. Commercial objective is reliable repeatable grading, not overlap claims.

## Post-run queue observations — operator reported

- After the 524-card run completed, Queue still displayed training/running. Refresh Queue discovered a pending 50-image dataset but did not reconcile the completed job. Clicking through open windows subsequently caused completion to appear. Root cause unverified; investigate event processing, worker polling and process lifecycle. Acceptance: unattended completion, persistent state reconciliation and authorized next-job dispatch without focus changes or closing results windows.
- Queue Diagnostics log scrolls vertically but clips long lines horizontally with no horizontal scrolling. Add horizontal scrolling or an equivalent complete-line viewing mechanism, preferably a horizontal scrollbar with optional wrapping. Preserve full log text and existing vertical scrolling; verify long paths and messages at different window sizes.

Backlog only; no source changes or regression tests performed for these observations.

## Next Phoenix session — advanced configuration priority

Operator requests comprehensive advanced training settings in the next session, not deferred until individually needed. Audit current queue/trainer controls, dataset/model contracts, project_brain and historical implementations before expanding. Queue owns editable configuration; trainer consumes resolved settings. Preserve existing defaults and theme, group controls by responsibility, provide descriptions and model/backend-specific applicability. Cover optimizer and scheduler parameters (including warmup), precision, batch/patch size, accumulation, clipping, regularization, loss and class weighting, augmentation, reproducibility, data loading, validation, early stopping, checkpoint retention/recovery, monitoring and supported model-specific options. Inventory additional historical controls and evaluate their applicability. Implement and test actual runtime wiring, validation, persistence, dispatch and resolved configuration; unsupported options must be explicitly unavailable with reasons, never silently ignored. Preserve baseline and coordinate GPU use. Exact supported inventory requires source audit; this is a next-session requirement, not an implementation claim.

## Additional queue lifecycle defect — removed job reappears

Operator reports repeatedly removing the pending 50-image dataset and seeing it return on Refresh Queue. Investigate persistent queue state, removal handler and filesystem discovery; root cause not verified. Acceptance: withdrawn jobs stay withdrawn across refresh and restart, underlying dataset and artifacts are preserved, explicit requeue remains possible, active jobs are protected, and regression tests cover repeated removal/refresh. Do not delete operator data to fix discovery. Address alongside delayed completion in next Phoenix session.

## Card Manager — operator walkthrough and workstation direction

Operator supplied screenshots of current Card Manager, standalone four-tab photometric results and temporary eight-tab full grading pipeline. Current layout: left selection/grading/image tools/card details, central image canvas, right market analytics and results. Operator wants smaller selection and auto-straighten controls, richer use of 2560x1440 primary display, and Card Manager as maintainer of card facts. Existing corner models are provisional, old dual-border model assisted annotation, and 24-point centering stations reportedly cluster on each side; screenshot shows many zero and implausibly large border measurements. Displayed grade/confidence/surface claims are not validated. Preserve standalone photometric and full pipeline workflows; audit source and archaeology before changes. Proposed direction: resizable panels, native image inspection and overlays, independently executable versioned analysis plugins, model comparison, 5 top/5 bottom/7 left/7 right distributed centering stations with calibrated units and explicit invalid measurements, card identity and scan history, provenance-backed market and card facts. Separate measured observations, model estimates and verified external facts. Preserve existing functionality/theme and avoid unsupported grade or confidence claims. First validate new dual-contour model on full native images and boundary precision. These are planning notes, not implemented or verified changes; detailed layout and storage contracts require operator review and source audit.

## Operator clarification — application ownership and PySide migration

This supersedes any earlier suggestion that Card Manager owns grading or market analytics. Card Manager is the card loading/display/inspection catalyst and record workspace, consuming independent grading, market analytics and photometric stereo services. Existing TruScore System menu owns the configurable modular grading pipeline, including plugin addition/removal and ordering. Desktop and Mobile API must invoke the exact same authoritative grading pipeline and versioned configuration; mobile is a consumer gateway, not a second grading implementation. Persist every scan with associated details, evidence and results; establish identity, access and provenance contracts. Operator reports previous mobile implementation duplicated pipeline; verify source and archaeology before consolidation. Proposed implementation: orchestrator dispatches ordered plugins through versioned contracts, validates dependencies, records results/errors; no direct plugin-to-plugin coupling. Equivalent inputs/configuration/model versions should yield equivalent results across clients; capture differences must not be concealed. Operator favors top-to-bottom existing menu refactor, one coherent section at a time, migrating UI to PySide while preserving behavior and independent service ownership. Coordinate with previously agreed Phoenix multi-model readiness gate and separate worktrees; exact migration timing and first slice need confirmation. Preserve standalone photometric workflow. No code changed or tests run; proposed orchestrator mechanics and storage contracts require source audit and review.

## Long-term product vision and UI evolution

Operator wants continuity beyond individual chat sessions: preserve product intent and architectural rationale in project memory. Evolve rather than replace existing visual identity; research contemporary UI patterns before committing to theme changes. Preserve collapsible icon navigation, custom fonts/backgrounds, glassmorphism, neumorphism and custom file browser. Preliminary GitHub inspection confirms src/shared/essentials contains existing theme, button styles, widgets, file browser, visual effects, assets and logging; sampled UI files use PyQt6. Browser defines duplicate theme and widgets references older src.essentials import; verify callers before consolidation. Reuse and migrate existing components rather than creating parallel libraries. Proposed research topics include dockable/detachable workspaces, multi-monitor layouts, responsive density, contrast, typography and purposeful animation. Operator sees potential commercial investment/acquisition and adaptation beyond sports cards; preserve domain-independent inspection infrastructure where practical, while prioritizing validated sports-card grading. Other domains are future possibilities requiring separate validation, models and standards, not supported features or commercial claims. No theme redesign authorized yet; research and operator review precede changes. No application code changed or runtime tests performed.
