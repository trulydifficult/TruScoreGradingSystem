# Edge Condition • RGB

2026-12-29 · The operator confirmed both editors are usable and the guides
clarify ownership. [ADR 0028](decisions/0028-corner-edge-grading-ownership.md)
records the shared rule, why we chose it and how to test model behavior.

## Operator workflow

Choose **Edge Condition • RGB** in Modular Annotation Studio. Select a dedicated
Edges export folder separate from Corners. Use **Load Cards** with upright
600 DPI RGB scans. The operator confirmed the corner workflow and requested
the same finding controls for four full-length edges.

1. Check the Top, Right, Bottom and Left strips in clockwise order. Each
   strip shows scanner background above the card. When a matching border
   export is available, open its scan under `images/` to use the saved outer
   quadrilateral. Otherwise the local dual-contour model proposes tips.
2. Before marking, use **Adjust four tips on scan** to correct placement.
   Click TL → TR → BR → BL. Ctrl+Z undoes a tip. Manual placement is available
   during inference and when the model is missing or uncertain. Changing the
   frame is blocked once findings exist. Remove the findings first or choose
   another export folder. An incorrect outline shifts every downstream mark.
3. Click a strip at a defect to inspect at 2×. Click the small overview above
   the editor to jump elsewhere. The cyan rectangle tracks the visible span.
   Wheel zooms. Shift-drag or middle-drag pans. The magnifier follows clean
   pixels in the same orientation.
4. Select Point, Line, Polygon, Brush or SAM 2, select damage, mark it, choose
   severity and press **Add finding** or Enter. Alt+1–5 rates and adds. Wear
   also requires a location. Contour traces the visible cut using three or
   more points with no severity. Add damage separately. Right-click undoes
   a vertex, erases with Brush or prompts background in SAM. For a long mark
   use connected manual geometry or several local masks.
5. **P** records Pristine edge and advances. **Space** saves a marked edge.
   **Tab** cycles on this card without accepting blanks. **8 / 6 / 2 / 4**
   jump to Top / Right / Bottom / Left. All four need accepted findings
   before confirmation. Select a finding to edit or remove it. Remove a
   pristine review before adding damage. Esc cancels a pending mark or
   returns to all edges. Ctrl+S saves a draft. Use Resume batch or Open
   annotated for later edits. Leave unreadable evidence in draft.
6. Assign **Physical ID** before conversion if the paired filename does not
   supply it. The paired filename's ID takes precedence and keeps leading
   zeroes. Keep repeats, both faces, augmentations and all windows for one
   physical card in one split.

## Grading zones

Each corner owns the first 200 pixels along both adjacent sides. The edge
owns the span between the two gold dashed lines, measured from the
physical tips. The full strip remains visible in the grid, navigator and
Fit view. The cyan inspection box and zoomed navigation stop at the guides.
Use **G** or the grading zone button to hide or show the lines. Toggling
does not change the limits. The lines are viewport overlays and never
become training pixels. Marks that run across a guide remain editable.
For 1500 × 2100 px cards, grade 1100 px on each short edge and 1700 px
on each long edge. The [corner editor](ANNOTATION_STUDIO_CORNERS.md) uses
the same native-pixel rule.

## Coordinator handoff

The current candidate picker pair for classification is
`edge_damage_classification` + `convnext_classification` (ConvNext Classification).
It is planned. The Studio provides labels and read-only conversion. Queue
registration, trainer, calibration and publication remain separate gates.
One shared multi-label model can process all four orientations. Keep the
physical edge identity for separate evaluation and scores. RGB evidence
cannot establish multi-light or photometric stereo features.

Files consist of one byte-identical source under `images/` and four
`<stem>.json` records under `Top/`, `Right/`, `Bottom/`, `Left/`.
Source schema `edge_rgb_v1` stores scan dimensions and SHA-256, card ID,
revision, status, outline provenance, TL/TR/BR/BL tips, physical edge,
strip frame, human review state and findings. The Studio journals writes
and rejects stale edits. Recover any pending transaction in Studio.
Recompute derived data and invalidate approvals after source or label
hash changes. Split by physical ID before windowing.

Use the reference reader in `src/modules/annotation_studio/edge_targets.py`.
Both functions require a confirmed, complete set, a matching source and a
physical card ID. An example using an exported filename follows.

```python
from modules.annotation_studio.edge_targets import read_edge_targets, read_edge_windows

strips = read_edge_targets(root, image_file)
for rgb, target in read_edge_windows(root, image_file):
    assert rgb.shape == (200, 512, 3)
```

- `read_edge_targets` returns four (RGB uint8 array, `edge_targets_v1` dict)
  pairs. Rows are y and columns are x. Zero-based strip x follows TL→TR,
  TR→BR, BR→BL or BL→TL. Length includes both endpoint pixel centers.
  Row 40 is the expected outer boundary. Rows 0–39 are outside context and
  40–199 face inward. The crop assumes native 600 DPI scale. It does not
  resize or assert measured DPI. Keep other resolutions separate.
- `frame.to_scan` maps [x,y,1] to the original scan. The sampling rule is
  nearest integer via NumPy rint. Angled edges may repeat or skip individual
  scan pixels. Missing background is zero-padded. Decode `valid_pixels`
  and exclude invalid pixels from losses. Never annotate synthetic padding.
- Every mark has a stable instance ID, class, method, severity and shape.
  The twelve-class order in `defect_order` is whitening, chipping, fraying,
  peeling, discoloration, wear, fold, bend, crease, tear, dent, crushing.
  Reviewed absence is 0 and severity is the maximum per class. Local levels
  1–5 are Trace, Minor, Moderate, Significant, Severe. Wear uses Trace,
  Light, Moderate, Heavy, Extreme. `pristine` is an explicit zero review with
  no geometry. A `physical_boundary` is an open contour with null severity.
  Neither adds a damage channel.
- Point and open line are location evidence. Polygon and mask supply area
  evidence. Full mask coverage is not guaranteed. Never invent dense labels
  from sparse marks. Bitmaps are base64, row-major, most significant bit
  first. Decode with `corner_geometry.decode_mask(bits, (height, width))`.
  Saved SAM 2.1 masks include the cutoff and any accepted brush edits.
- `read_edge_windows` returns 512 × 200 windows, spaced at most 384 pixels
  apart, anchored at the grading boundaries. A 1500 × 2100 card produces
  16 windows, three on each short side and five on each long side.
  When the owned interval is shorter than 512 px, one centered window
  includes corner context. Only its owned interval contributes findings.
  `window_xywh` is the extent in strip coordinates. `valid_pixels` is local
  to that window. **Finding shapes stay in full strip coordinates**. Subtract
  the window origin and clip for display. Decode a finding mask at
  (200, strip_width) before slicing. Retain IDs across windows.
- A window with no mark of a class that is positive elsewhere receives
  null for that class. Mask those values out of loss and metrics. Reviewed
  negative classes propagate as zero. Avoid counting an overlapping mark
  twice. `score_x` is the half-open interval [200, width − 200) in strip x
  on the parent. Each window gets a disjoint part of that interval for
  aggregation. Parent findings and summaries preserve full-strip evidence.
  Corner-only marks do not supervise edge windows. Keep original geometry
  for crossing marks and deduplicate instances before grading. Regenerate
  derived windows created under the earlier 255 px rule. No grade is calculated.

## Local assistance and limitations

The locator uses the pinned local First_DualContour best checkpoint on CPU.
It fits two straight margins per tip using the first U-Net channel on four
320 px native patches. This is a proposal for upright close-cropped scans.
Large margins, skew or missing material may need manual placement. Matching
saved outer quads are checked for schema, filename, dimensions and digest.
Stale proposals fail explicitly. Existing edge records take precedence.
SAM uses a 512 px wide prompt neighborhood and reprojects logits into the
strip. This assists human marking only. No automatic damage detector runs.

## Verification • 2026-12-27

Beads ib2r supersedes the provisional 255 px band used by thrm. The
shared rule lives in `annotation_studio/grading_zone.py`. The handoff
interpreter ran 302 offscreen annotation tests with six warnings, including
local SAM, rotated guide placement, unchanged image pixels, manual correction,
navigation limits and partition coverage. The offscreen visual check used
Test100 read-only for corner proposals and a disposable scan for edge zoom.
The updated 100-card synthetic batch verified 400 centered windows on
660 × 880 px cards, 380 pristine reviews and 20 dents. Seven focused hook
tests and `git diff --check` passed. The combined source and label checksums
for both operator exports were unchanged.
This run preceded the operator's 2026-12-29 guide and annotation check.

### Earlier baseline before the 200 px rule

Beads thrm, local changes on 6b599b2, uncommitted. The editor shares finding
controls, magnifier handling, storage, batch checkpoints and Studio navigation
with corners. The three-scan read-only check opened Test100, Test041 and
Test060 through offscreen Qt and produced four U-Net strips per scan, with
short sides 1499–1507 px and long sides 2101–2104 px. No test marked these
operator scans. A full-scan CPU trial took about 26 s on Test100. The four
patch approach took 3.9 s on first load, then 1.37 and 1.35 s on the other
scans with OMP_NUM_THREADS=4. These times do not establish accuracy.

The disposable offscreen batch completed 100 smaller synthetic cards with
660 × 880 px card outlines, 380 pristine edge records, 20 localized dents
and 800 windows checked for source pixels, IDs and pristine flags. The
separate 1500 × 2100 test verifies all 20 window extents and overlap rules.
Using the handoff interpreter, 297 annotation tests passed with six warnings,
including real local SAM 2 on a synthetic strip. Seven focused hook tests
and `git diff --check` passed.

```sh
TRUSCORE_TEST_LOCAL_SAM=1 OMP_NUM_THREADS=4 QT_QPA_PLATFORM=offscreen PYTHONPATH=src "$PY" -B -m pytest -q -p no:cacheprovider --tb=short tests/annotation --disable-warnings --show-capture=no
"$PY" -B .codex/hooks/test_hooks.py
```

Next verify native interaction and tip placement across representative
stocks, edge damage and scanner margins. The defect severity rubric needs
operator review. No training, measured
grading accuracy or hosted CI is claimed.
