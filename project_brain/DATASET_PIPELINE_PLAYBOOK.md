# Dataset Studio coordinator field guide

Use this with the [approved launch prompt](COORDINATOR_LAUNCH_PROMPT.md),
[master mission](MASTER_DATASET_TRAINING_MISSION.md) and
[workflow](COORDINATOR_WORKFLOW.md). The generator reads the
[existing contract](DATASET_PIPELINE_CONTRACT.md) and prints a draft. It has no
dispatch, approval, training, Beads write or project creation command.

## Quick start

Run from the worktree root. The first command lists actual selector edges.
The second prints one contract. The third prints a single specialist assignment.

```bash
~/Vanguard/vanguard/bin/python -B tools/dataset_pipeline_packet.py --list
~/Vanguard/vanguard/bin/python -B tools/dataset_pipeline_packet.py --pair border_detection_2class rgb_dual_contour
~/Vanguard/vanguard/bin/python -B tools/dataset_pipeline_packet.py --pair corner_quality_classification convnext_classification --gate annotation-schema
```

Use columns one and two from the same row. Keep the full pipeline name for
persistence. Keep the Phoenix trainer ID separate. For example,
`yolo11s_optimized` resolves to `yolo11s` for `border_detection_2class` only.
The same model under `yolo_11s_advanced` has no registered handoff.

As of 2026-12-24, the selector has 30 dataset types, 22 models and 71 pairings.
Two pairings have registered handoffs. The remaining 69 need contract review.
Recompute the inventory at startup. A registration checks routing only. Treat
catalog descriptions as intent, contract booleans as requirements, and null
values or empty lists as unresolved. Keep reviewed decisions and evidence in
the pair contract and Beads. Regenerating a draft does not restore prior work.

## Corner pair — coordinator BUILD status (2026-12-27)

Epic `9g2` (`corner_quality_classification` + `ConvNext Classification`) — the coordinator BUILD chain is complete and independently verified:

- **9g2.2 export — CLOSED.** Separate export-eligibility registry (`export_capabilities.py`) + `corner_export_adapter.py` (atomic publish, None-preserving ordinals, disjoint physical-card splits, source read-only). Corner is export-eligible but NOT handoff-registered.
- **9g2.3 queue — CLOSED.** `convnext_classification` added to the `_configuration_ready` allowlist (approval-eligibility); corner still NOT in `_CAPABILITIES` (handoff-eligibility).
- **9g2.4 trainer — CLOSED.** Genuine ConvNeXt multi-defect **ordinal** trainer (`corner_ordinal`, CORAL-style cumulative BCE; 11 defects × 0–5 + tip_loss 0–7 + wear 0–5, `None` masked). Replaces the incompatible 4-class ViT fallback. `TrainerCapability` contract registered; `convnext`/`swin` markers retained; corner NOT added to `_CAPABILITIES`.

Still open / gated:

- **9g2.1 — OPEN (operator-authorized boundary).** Real GPU training run + independent evaluation. This is the evidence that would make the corner handoff-registered and public.
- 4 coordinator red pins still red, all OUTSIDE coordinator BUILD scope: **1xc** (annotation contract) + **88c** (label conversion) = annotation/label-studio side (other agent's domain); **dle** (evidence) + **4lq** (publication) = gated on 9g2.1.

Verification (2026-12-27): training-gap 4/4, ordinal-trainer 11/11, packet 6/6, phoenix registry+config 22/22, yolo11 handoff 26/26; full coordinator 4 failed / 61 passed (only the 4 other-bead pins above). `resolve_handoff(corner)` still raises; both border pairs unchanged.

## Coordinator starter

Append this block to the approved launch prompt when starting the coordinator.

```text
Run the inventory command in DATASET_PIPELINE_PLAYBOOK.md. Reconcile each exact
pair with existing Beads parents, prior contracts and reviewed evidence before
creating issues. Preserve in-progress owners. Reuse the existing YOLO11s and
RGB pilots. Identify the first unproven gate for the selected pair.

Generate its draft and one gate packet. Resolve the input, target, model output
and independent scoring rule before coding. If there is no exact trainer or
usable label source, return a gap analysis, proposed proof and actionable blocker.
Never assign a substitute model. For implementation, supply the Beads ID, verified
dependencies, allowed files, exact symbols and one pair-specific test command.
Use a fresh specialist per gate. Serialize shared code edits. A reviewer must
rerun the test, inspect actual artifacts and record the next gate in Beads.

Carry the project identity and settings through save, reopen, conversion, export,
queue, approval, dispatch and the resolved trainer config. Explain each deliberate
wire-format change. Preserve standalone Studio. Follow the master mission's
authorization boundaries. Never treat this prompt as permission to run training.
```

### Gate handoff

Use the [capability map](DATASET_PIPELINE_CAPABILITY_MAP.md) order. The tool
prints a read-only inspection packet. It cannot infer issue ownership, prior
success, native acceptance or the correct files to change in a future plugin.

| Gate argument | Minimum evidence to return |
|---|---|
| `dataset-authoring` | Reopened project equals the original selection, file set, exclusions and settings |
| `annotation-schema` | One real target, its exact frame and units, plus examples that must be rejected |
| `label-conversion` | Known input and expected output, deterministic rerun, explicit invalid-input failures |
| `visual-verification` | Rendered target, source registration, persisted review and a stale-approval test |
| `dataset-export` | Atomic publication, source hashes, split manifest and zero group overlap |
| `queue-configuration` | Reopen, withdraw, restart, block stale drafts and compare approved settings to dispatch |
| `training-execution` | Actual adapter, effective device and settings, first epoch, checkpoints and interruption behavior |
| `monitoring-evidence` | Independent evaluator, held-out IDs, metric direction, command, failures and artifact hashes |
| `capability-publication` | Reviewer reconciles the picker, registry and source, GUI, training and evaluation evidence |

A passing generator test checks the template. A passing adapter test checks
source behavior. Neither supplies a missing native run or independent evaluation.
For a read-only gap packet, record the specific missing proof instead of closing
the gate. When an agent returns, record the following in the existing Beads child.

```yaml
pair_and_gate: <exact dataset, pipeline, trainer or unregistered, gate>
beads_parent_and_child: <IDs>
base_revision_and_local_diff: <HEAD and relevant uncommitted inputs>
changed_files: []
command_and_environment: <command, interpreter, hardware and dependencies>
actual_result: <result and counts, including skips and failures>
artifacts: <paths and digests, data split, config, model and evaluator identity>
evidence_class: <source, automated, native GUI, training or independent evaluation>
reviewer_and_decision: <name and passed, blocked or needs work>
limitations_and_next_child: <specific blocker or next verified dependency>
```

## Worked example for a new specialist

Use `corner_quality_classification convnext_classification` as the working
pilot. The picker advertises damage class probabilities. As of 2026-12-27 the
ordinal trainer is built (see the BUILD status section above), but the pair
still has **no registered handoff** — registration waits on 9g2.1 real-training
evidence. The steps below describe the original gap-analysis starting point.

1. Start with one verified front image per physical card. Keep the original
   image hash, card ID, corner position, crop rectangle and transformation.
   Store all four corners in the same split. No back image is required.
2. Ask the contract analyst to inspect the real labeling rubric. Can a corner
   have whitening and a bend at the same time? A yes requires an explicit
   multi-label target or a reviewed rule for selecting a primary class.
   Stop before training if the rubric cannot answer. Missing review cannot
   become a clean example.
3. Render the crop beside its highlighted location on the full card and the
   human decision. Reject a swapped corner, a changed image, an unknown class
   and a crop outside its image. Changing the rubric invalidates old approvals.
4. Export the class vocabulary, reviewed targets, crop transforms, source hashes
   and card-group split manifest. Require an exact ConvNeXt variant, head and
   loss that match the agreed target. Existing ViT support cannot fill that gap.
5. Set minimum per-class recall and error tolerances with the operator before
   examining the held-out set. Compare macro F1, per-class recall, class counts
   and confusion patterns to a simple baseline. Report uncertainty for rare
   defects and show false negatives. No card-grade claim follows from this test.

### Adapt the proof to the output

| Task | Target and visual check | Independent evaluation proposal |
|---|---|---|
| RGB dual contours | Exact exported JPEG, quad JSON, reviewed outer and graphic paths and two masks | Each mask's Dice and IoU, boundary error and 24 individual gap errors in pixels |
| YOLO11s detection | Two labeled boxes on the actual image, class 0 outer and 1 graphic | Per-class box AP, recall and missed borders. No segmentation score |
| 24-station geometry | Five samples each across top and bottom, seven each down left and right. Show rejected rays | Median and p95 absolute spacing error, invalid fraction, repeat-scan spread. Physical units require calibration |
| Numerical quality | Reviewed scale, rater identity and disagreements. Display individual ratings | Absolute error and inter-rater variability. Decide ordinal versus continuous before choosing loss |
| Photometric normals | Registered lighting sequence, valid-pixel mask, independent reference normals. Inspect orientation and glare | Angular error and coverage by material, separately for foil and matte |
| Multi-model fusion | Versioned predictions tied to one physical card and out-of-fold training inputs | Compare to strongest component on the same holdout. Remove one input at a time to test its contribution |

A fronts-only dataset needs no manufactured back views. For future repeated
views, group all derivatives by card. In a disposable synthetic four-image
YOLO11s test, seed 42 placed `000002_a` in validation and `000002_b` in training.
Beads `Vanguard-monitoring-test-m2u` tracks the multi-view risk. This observation
does not describe the operator's fronts-only dataset.

## Research worth testing

These are experiment proposals. No menu entries, training approvals or measured
performance follow from this shortlist. Paths below are relative to
`Checkplz/docs/`. The historical numerical claims have no weight in acceptance.

| Experiment | Local lead and primary reference | Smallest useful test and reason to stop |
|---|---|---|
| **Refine centering at the measured edge** | `Advanced_training.txt` lines 29–43 and `next_gen_architectures.txt` lines 15–21. See the [geometry audit](DUAL_BORDER_PRECISION_GEOMETRY_AUDIT.md). | Sample brightness profiles across both boundaries along each of the 24 measurement rays. Compare raw contour intersections with a local edge fit against independent markings on repeated scans. Reject ambiguous peaks on foil and patterned borders. Keep the fit only if p95 error improves without sacrificing valid coverage or repeatability. No new trainer required. |
| **Choose the next cards to review** | `state_of_the_art_tech.txt` lines 41–43 and `next_gen_architectures.txt` lines 55–61. [BADGE](https://arxiv.org/abs/1906.03671) combines diversity and uncertainty. | Begin with disagreement between repeated predictions for the same task. Compare with random selection at equal review minutes. Keep the holdout sealed. Measure confirmed corrections per hour and later held-out improvement. BADGE requires access to suitable gradient embeddings. The reviewer retains control. |
| **Separate surface relief from printed artwork** | `state_of_the_art_tech.txt` lines 47–53 and `NewTech.txt` lines 19–28. [SDM-UniPS](https://arxiv.org/abs/2303.15724) is a frame-based normal estimation candidate. [EventPS](https://openaccess.thecvf.com/content/CVPR2024/papers/Yu_EventPS_Real-Time_Photometric_Stereo_Using_an_Event_Camera_CVPR_2024_paper.pdf) needs event-camera data. | Capture fixed-pose cards under multiple lighting directions. Compare RGB alone with RGB plus normals for independently confirmed dents at equal false alarms. Include foil, printed lines and intact controls. Stop if registration, repeatability or lighting evidence fails. Normals alone supply no calibrated depth. |
| **Challenge the detector** | `next_gen_architectures.txt` line 83 and [RT-DETR](https://arxiv.org/abs/2304.08069). | Reuse the same reviewed two-box examples and split as YOLO11s. Compare per-class recall, latency and memory on the target device. Require a distinct adapter and model identity. Stop if no practical gain. |

Run the geometry comparison first. It directly tests whether better mask overlap
translates to better centering measurements. Keep research results outside the
production path until the relevant contract and evidence are reviewed.
