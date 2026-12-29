# ADR 0028 — Corner and edge ownership on RGB scans

Accepted 2026-12-29 after operator use of both editors. The acceptance
covers annotation and guide placement. Model behavior needs separate tests.

## Why we made this decision

The operator reviews thousands of mostly clean cards. A corner can have a
single speck, several different defects, or no damage. Requiring an answer
for every class on every view slowed review. Separate passes for geometry,
material and structure also made it hard to see what had been saved.
The same chip near a tip could be charged to both the corner and the edge.
We wanted fast, explicit review and one reproducible boundary on the card,
even with a scanner margin or a tilted scan.

## Decision

Use upright 600 DPI scans. Measure **200 native pixels along each adjoining
side from the physical tip**. The first 200 × 200 card pixels belong to
the corner. Keep a 300 × 300 native crop for context. For each edge of
length W, score strip columns **[200, W − 200)**. For example, a 1500 px
side gives the edge columns 200 through 1299. A 2100 px side gives it
200 through 1899. This is a fixed pixel protocol. Separate other scan
scales until they have a validated conversion.

The shared implementation is `src/modules/annotation_studio/grading_zone.py`.
The two inner sides of each corner form an L. They follow the neighboring
tips when available. A lone manual tip assumes upright axes. Two crosswise
lines bound each edge. Thin dashed gold guides leave the physical cut
exposed. **G** toggles visibility. The overview keeps the full strip visible
and the zoomed inspection box stops at the limits. Neither the overlays
nor the navigator become part of the scan, magnifier pixels or label masks.

Check the physical tips before marking. Prefer saved geometry, inspect any
local dual-contour proposal and correct it manually if necessary. A scan
boundary alone cannot establish the tip. Use **Set tip** for a corner or
**Adjust four tips on scan** for an edge frame. Incorrect geometry moves
the ownership boundary. Recheck earlier labels made before the guides and
regenerate edge windows derived with the superseded 255 px margin.

## How the workflow evolved

| Date (UTC) | Work and rationale |
| --- | --- |
| 2026-12-26 | Beads 0msd, g9ks, 0tdy, cgvc, ooaw, kypa, 1gsb. Shared Studio document lifecycle, editable multi-finding corners, optional local SAM 2.1 and brush refinement, remembered card settings, resume, 300 px crops and matching normalized magnifier. One orientation lets a shared model retain four independent results. |
| 2026-12-27 | bvfy, jmbv. Replaced repeated review passes with tool → damage → severity → **Add finding**. Kept explicit pristine review and required evidence on all four positions. |
| 2026-12-27 | thrm, ib2r. Reused the finding editor for clockwise edge strips, added the shared 200 px guides, bounded navigation and partitioned edge scoring. |
| 2026-12-29 | Operator confirmed the guides distinguish corner from edge and both plugins can be used for annotation. Beads 0yqy records this decision and the repository checkpoint. |

The Studio owns file loading, navigation, magnification and save/advance
integration. `document_batch.py` and `annotation_store.py` handle batch
recovery and saved records. `plugins/finding_workspace.py` shares finding
controls. Each plugin owns its geometry, schema, validation and read-only
target conversion. Keep their export roots separate.

| | Corner Condition • RGB | Edge Condition • RGB |
| --- | --- | --- |
| Source | `images/` and `TL/TR/BL/BR` sidecar folders, `corner_rgb_v2` | `images/` and `Top/Right/Bottom/Left` sidecar folders, `edge_rgb_v1` |
| Model view | Rotate pixels and findings together to tip at TL. Preserve original position and scan transform. | Clockwise strips with 40 rows of outside context and 160 facing inward. Preserve the frame and strip coordinates. |
| Labels | 11 defect severities 0–5, tip loss 0–7 and wear 0–5 | 12 defect severities 0–5 including wear and dent |
| Reader | `corner_targets.read_corner_targets` → `corner_targets_v1` | `edge_targets.read_edge_targets` and `read_edge_windows` → `edge_targets_v1` |

**Tab** inspects positions without accepting blanks. **P** records a
pristine review and advances. **Space** saves a marked position and returns
to any skipped positions. All four need accepted findings before card
confirmation. Only a reviewed position can supply implied negatives.
Preserve explicit unknowns. Leave unreadable edges in draft. Contour follows
the actual material boundary. Rate damage separately. A point or line
localizes evidence and cannot establish a filled defect area. Keep original
scans and editable JSON when regenerating derived samples.

## What training still has to prove

The guides assist the operator. They do **not** mask model inputs. The
corner reader returns the entire 300 × 300 RGB crop. Its per-class
`dense_valid` flags describe annotation completeness. The ordinal trainer
masks unknown labels and defaults to a 224 px transform when `image_size`
is absent. Verify the effective training transform preserves fine detail
and the physical tip. A crop classifier can still learn from context.
Test matched crops with damage just inside and just outside each boundary.
If isolation is required, implement and verify the same spatial policy in
training and inference, including cases with missing tip geometry.

Edge windows are 512 × 200 with stride at most 384. Overlap supplies
context. Use each window's disjoint `score_x` in parent coordinates and
its valid-pixel mask when aggregating. One centered window may include
corner context on short spans. Keep crossing marks editable and reconcile
instances before scoring so one defect cannot incur two penalties. No
automatic cross-plugin deduplication or calibrated grade is established.

Group all views, rescans, corners, windows and augmentations by physical
card before splitting. Validate native scans, difficult clean negatives,
boundary-crossing defects and tiny positives on held-out cards. Keep RGB
capture separate from measured photometric stereo.

See the [corner operator guide](../ANNOTATION_STUDIO_CORNERS.md),
[corner conversion contract](../CORNER_RGB_PIPELINE.md) and
[edge operator and conversion guide](../EDGE_RGB_PIPELINE.md) for the
exact gestures, label semantics, examples and earlier verification.
