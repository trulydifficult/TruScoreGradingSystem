# ADR 0028 — Bootstrap RGB Dual-Contour Model and Staged Model Strategy

- **Date:** 2026-12-11
- **Status:** Accepted operator direction
- **Scope:** First full-corpus model milestone, Annotation Studio proposal
  assistance, centering measurement separation, modular grading pipeline
- **Related:** ADR 0012, 0013, 0024, 0026, 0027; BORDER-01 through BORDER-04,
  FACT-01 through FACT-04, PHX-REC-01

## Context

The operator clarified that the current high-resolution RGB dual-contour
model was intentionally selected to make practical progress rather than
jump immediately to a presumed final architecture. Older model research
and candidate comparisons must not be interpreted as a requirement to
replace or delay the current trainer.

## Decision

1. Continue with the existing dedicated high-resolution RGB
   `dual_contour_unet` as the initial model: RGB input and two independent
   outer-card / printed-graphic mask outputs.
2. The first meaningful full-corpus training target is 524 sports-card
   images, fronts only. This is the operator-confirmed target scope, not
   proof that the corpus has completed conversion, human review, export,
   split validation or Phoenix preflight.
3. The initial model is a foundation/bootstrap model. It must establish a
   real end-to-end training workflow and, after validated inference
   integration, provide useful initial border proposals to Annotation
   Studio to accelerate human annotation.
4. Do not treat U-Net as the final architecture decision. Detectron2/
   PointRend is a likely future candidate, not a predetermined winner.
   Compare candidate architectures on the same reviewed held-out data using
   boundary and geometry metrics appropriate to the task. Do not add a
   candidate trainer to the current milestone.
5. Border segmentation and 24-station centering measurement are separate
   responsibilities. The first model supplies outer and graphic contours.
   A second model/component will measure 24 full-side stations (top 5,
   bottom 5, left 7, right 7), derive centering/skew evidence and report
   measurements. The first model's mask outputs do not themselves prove
   24-station accuracy.
6. Front-only is the intentional first training scope. Back-side images,
   broader year/set coverage and their annotation effort are later corpus
   expansion, not blockers to this first milestone.
7. The grading pipeline is modular: specialized, versioned model stages
   expose explicit I/O and provenance so one stage can be replaced or
   compared without rewriting the whole pipeline. Each new model family
   still needs its own dataset contract, Annotation/Dataset Studio support,
   Phoenix trainer route and verification.
8. Guru is a multi-model orchestration/reasoning layer that synthesizes
   specialist outputs and external evidence, not a single monolithic model.
   R-Zero (operator reference:
   https://github.com/Chengsong-Huang/R-Zero) is inspiration only; it is not
   a specification or an implemented TruScore dependency.

## Immediate acceptance path

- Verify the 524 front-only target corpus by source-image identity, matching
  annotation/sidecar, both contour review states, mask/export artifacts,
  provenance and split membership. Record actual counts and exclusions.
- Complete Labels preparation, mask preview, human Verification receipts,
  reviewed export/Analysis, and training-ready Phoenix publication using
  the existing dual-contour contracts.
- Verify the exact pending job resolves to `dual_contour_unet`, RGB input,
  two independent mask targets, expected 524-card front-only scope and
  valid train/validation/test physical-card grouping.
- Run actual training on the operator's RX 7900 XTX / ROCm workstation.
  Preserve best/final checkpoints, history, held-out metrics and run
  provenance. Report measured results only; no invented acceptance
  thresholds.
- After the first model is validated, integrate it as a proposal source in
  Annotation Studio without removing human review or existing manual
  correction. Measure proposal usefulness before claiming annotation-time
  improvement.

## Explicitly out of scope for this milestone

- Selecting a final segmentation architecture or implementing
  Detectron2/PointRend/other candidate trainers.
- Building the separate 24-station measurement model/component.
- Expanding the first training run to backs or all years/sets.
- Adding photometric-stereo trainers, corner/surface specialists, Guru
  orchestration or mobile features.
- Rewriting the current working U-Net or Phoenix queue without a
  demonstrated defect and a tested need.

## Evidence boundary

The existing source/CI/native five-epoch smoke-run evidence for
`dual_contour_unet` remains valid at its recorded scope. It does not
establish that the 524-card target corpus is training-ready, that a full
corpus run has completed, that Annotation Studio proposal inference is
integrated, or that 24-station centering accuracy has been achieved.

The queue-owned interrupted-run continuation is source-implemented under
ADR 0027, but native ROCm interruption/restart/resume acceptance remains
separate and pending. Do not conflate these gates with the first full-corpus
training acceptance.
