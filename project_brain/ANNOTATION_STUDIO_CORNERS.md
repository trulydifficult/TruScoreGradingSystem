# Annotation Studio • Corner Condition RGB

Started 2026-12-26 · Beads 0msd, g9ks, 0tdy, cgvc, ooaw, kypa, 1gsb, ppol,
bvfy, jmbv and ib2r. On 2026-12-29 the operator confirmed annotation and
guide usability. See [ADR 0028](decisions/0028-corner-edge-grading-ownership.md)
for the shared physical boundary and what remains to verify in training.

See the [RGB corner pipeline handoff](CORNER_RGB_PIPELINE.md) for the
coordinator's model proposal, reference converter and review gates.

## First batch

Choose **Corner Condition • RGB** in Modular Annotation Studio. Choose a fresh
local export folder supporting hard links. **Load Cards** accepts upright scans
with unique stems. **Card settings** records stock, finish, factory cut
and known DPI. Press OK to save immediately. **Remember for new cards in
this export** saves a local profile across restarts. Uncheck for a one-card
exception. Existing cards retain their saved values. Choose **Use remembered
settings** to apply the profile to an older card. Profiles live under the
local batch state directory, outside the five export folders.

**Studio uses a fixed 300 × 300 native pixel crop per corner.** At 600 DPI
this covers 12.7 mm across. The tighter field of view leaves more of the
interior to surface inspection. Each input dimension must be at least 600
pixels. There is no resizing. At 1200 DPI the same native crop covers 6.35 mm.
Keep capture scales separate when evaluating or training models.

For a standard 2.5 × 3.5 inch card, the display estimates 600 DPI when
the short and long edges are within 5% of 1500 and 2100 pixels, respectively.
It uses the mean length of opposite edges when four validated outer or
manually positioned tips are available, otherwise the image dimensions.
An operator-entered DPI takes priority. Estimated DPI is never written as
measured capture metadata. Older 400, 512, 640 and 800 pixel records preview
at 300 using the scan pixels around each saved tip, or the corresponding
crop corner if the tip was unknown. Opening alone leaves the files intact.
Review the four windows before editing or confirming. The first saved edit
or confirmation archives the old four JSON files (or interrupted journal)
under the local batch state directory in `history/` before publishing.
The editor rejects crops that would clip marks. Use a separate fresh export
for those cards. The raw reader retains historical sizes for recovery.

* A matching sibling `dual_contour_proposals/<stem>.json` for an exported
  `images/<stem>.jpg` supplies validated outer corners. Invalid proposals
  block loading. New crops allow up to 45 pixels outside the expected tip.
* Otherwise crops start at image bounds. The local dual-contour U-Net
  proposes missing tips in the background. An untouched new preview can
  center on those proposals (crop origin `dual_contour`). If needed, click
  a tile heading, choose **Adjust crop** and click the expected tip.
  Moving the crop asks before clearing marked work. Undo restores it.
* **Normalize tips to TL** starts enabled. The corner headings retain
  their physical positions. A cyan tick and **Tips normalized to TL**
  identify the active view. Toggling preserves pending input, undo strokes,
  zoom, mask alternatives and SAM results in flight. Switching views does
  not change source coordinates or save an annotation. A factory-rounded
  corner can be pristine.
* At 2× and 4× the magnifier follows the hovered tile or enlarged corner.
  Toggling normalization rotates the inspection window around the same scan
  pixel. Full-card positioning always uses the upright scan. Follow Cursor
  is a border handle unlock control and is hidden in Corner Condition.
* Use **Physical ID** for all scans and faces of one card. New paired names
  like `000123_a.jpg` and `000123_b.jpg` prefill `000123`. Other names require
  manual entry for conversion. Annotation drafts can still be saved without an ID.

## Grading zones

Each corner owns the first **200 × 200 native card pixels** from its
physical tip. A gold dashed L marks the two interior limits. The cut edges
remain clear. The two arms follow adjacent card sides, including their tilt.
An isolated manually placed tip uses upright axes until neighboring tips
are available. Press **G** or click the grading zone button to toggle guides.
They follow normalization, zoom and pan. They never enter the magnifier,
image, SAM input or mask. Marks may cross a boundary.

Check the proposed tip before grading. Scan bounds alone never define a
grading zone. Use **Set tip** and click the physical tip in a tile or the
enlarged crop to anchor or correct a guide. This records a manual tip
without changing the crop or moving findings. Ctrl+Z undoes the correction.
Saved manual tips and saved border geometry take priority over a proposal.
If a saved crop clips the zone, check it in the full scan before deciding
whether to adjust the crop. An existing crop is never moved by inference.

The [edge editor](EDGE_RGB_PIPELINE.md) uses the same 200 px cutoff. Existing
300 × 300 corner targets keep their original context and evidence.
See the ib2r verification entry there for the combined 302-test run.

## One-pass review

Before a card opens, the settings panel shows only a bottom-aligned success
message. Use Load Cards, Resume batch or Open annotated on the right.
Draft and confirmation buttons appear when a valid document opens.

In the grid, read progress by physical corner. A corner counts as reviewed
when it has at least one accepted finding, all observations have answers
and all proposals have been handled. Unknown observations remain excluded from training. The former
Geometry, Material, Structure and Review tabs and F1–F4 shortcuts have
been retired. Their observation fields are preserved in the same JSON.

**Tip condition** and **Wear** are damage buttons in the enlarged corner.
With Point selected, choose a severity and optionally click a location.
Without a click these two findings rate the whole corner. The grid's
**Edit ratings or mark unknowns** preserves access to older crop ratings.
Changing a grid rating alone does not add a finding. **Cannot assess the
rest** flags remaining fields as unknown.

**Space** requires an accepted finding. It saves untouched tip
condition as manufactured, wear as none and unmarked damage classes as
absent. Explicit ratings and unknowns are preserved. Use **Cannot assess**
before Space when there is insufficient evidence. Draft saves, Tab and
closing leave unreviewed fields unset. On final confirmation, the Studio
also fills omitted fields for corners with findings left via Tab.

Use **Save draft and close** or the window close button to stop mid-card.
Accepted edits save without confirmation. If a finding is unfinished,
Cancel keeps editing and Discard drops only the unfinished change. A failed
draft write keeps the window open. Use a fresh folder via **Change export
folder** to recover accepted edits if the original destination is unavailable.

## Quick annotation

For a clean corner, click **Pristine corner** or press **P**. This records
**Pristine corner — No Damage** and moves on immediately. It cannot erase
damage, unknowns or pending suggestions. To correct a clean review, select
its row in Findings and click **Remove pristine review**. The old bulk
shortcut A is retired.

For damage, enlarge the crop. Choose **Line** under **Annotation type**,
then **Crease** under **Damage type**. Click both endpoints, choose a
**Severity of damage** and click **Add finding** or press Enter. The list
updates and the editor returns to SAM 2, Whitening and no severity.
Alt+1–5 selects a severity and adds in one step. Tip condition also supports
Alt+6 and Alt+7.
Repeat for every distinct mark, including multiple marks of the same class.
Click a saved finding to edit or delete it. Use Esc to cancel a pending mark
or return to the four corners when idle. Pending marks block navigation.

| Control | Purpose |
| --- | --- |
| Wheel, Shift-drag or middle-drag, 1:1, Fit | Inspect native pixels, pan or reset the view |
| Point | One click for a speck. Location only |
| Line | Click two endpoints for a straight crease, fold or tear |
| Polygon | Click around an area. Enter closes it |
| Contour | Trace the actual outer edge through the tip with at least three vertices. Enter saves an open boundary without a damage score |
| Brush | Left-drag paints and right-drag erases at the selected diameter. Ctrl+Z undoes one stroke at a time before acceptance |
| SAM 2 | Left-click damage, right-click background. Cycle suggestions and refine with Brush. Only explicitly accepted masks are labels |
| Hide marks | Check original pixels against the overlay |
| 7 / 9 / 1 / 3 or Tab | Select TL / TR / BL / BR or cycle |
| Locate | In the four-corner grid, optional single location for a positive quick rating. Right-click the button to remove |
| P | Record a pristine finding on this corner and advance |
| Ctrl+Z / Ctrl+Y | Undo / redo a document edit. Ctrl+Z also backs out pending vertices, strokes or prompts |
| Ctrl+S / Left | Save draft / revisit the previous card |
| Space | Save a corner with findings. Confirm the card once all four have findings and suggestions have been resolved |

Tab stays on the current card and cycles TL → TR → BL → BR → TL.
**Save corner and continue**, Space and Pristine use that order, returning to skipped
corners. A fresh next card opens on TL. A draft reopens on the first
unfinished corner. Space restores TL normalization, SAM 2, cutoff 0,
5 px brush, visible marks, Whitening and no severity for the next corner.
Card settings and accepted findings remain intact.
Right-click removes the last point for Point, Line,
Polygon and Contour. Existing multi-vertex lines remain readable.

Use **Contour** for the shape of the cut. For example, on an enlarged
normalized corner, start on the straight left edge, click along the curved
or clipped tip and finish on the straight top edge. Follow the material
actually visible. Leave the path open. Avoid extending missing material to
an imaginary right angle. Enter saves the trace.
Leave Tip condition untouched for an intact factory cut, including intentionally
rounded stock. Use a positive tip loss rating for visible loss and **Cannot
assess** when uncertain. Check the tip before Space. A trace with no
explicit tip rating will receive the same intact default as other corners.

For a sharp corner with a white spot, mark the whitening and leave the tip
as manufactured. For a damaged clipped corner, trace the remaining edge,
rate tip loss and mark the clipped defect separately if visible. Include
some clean reference traces too. The trace describes the cut and has no
severity. The tip loss target describes the condition of the whole corner.

Severity anchors are preliminary. Use 1 for a trace, 2 for a minor local
mark, 3 for moderate damage, 4 for significant damage and 5 for severe
damage. Hover for guidance. Use **Cannot assess** if glare obscures evidence.
If the entire corner is unreadable, save a draft for a better scan.
Tip condition uses seven levels from trace softening through major loss.
Wear uses five from trace through extreme. A contour alone does not assign them.

Accepted edits save after 600 ms idle even while starting another mark.
Switching plugins, cards or batches and closing also save drafts.
Failed saves block departure. Change export folder can recover a draft in
a fresh destination. Reopen the same scans or exported copies with the
same export folder. Editing a confirmed card returns it to draft.

## Continuing a batch

Select the original output folder when opening the corner plugin. **Resume
batch** restores the ordered selection, checks for missing sources and
reopens the first unconfirmed card, including any accepted draft findings.
If several selections share an output folder, choose the desired one.
All-confirmed batches open on the first card for review. The bookmark covers
the batch and saved documents. Unaccepted brush strokes, the active tool,
and zoom do not persist across restarts.

**Open annotated** selects one or more exported images from a single
`images/` folder and opens their matching four records for editing in that
export. Each image is checked on open. For batches predating this feature,
use Load Cards with the original image list and matching output folder.
Studio cannot infer the original list of unselected, never-saved scans.

Studio reuses the atomic checkpoint writer and first-unfinished rule from
Border. Under the local TruScore state directory, `document_batches/` keeps
a record per plugin, export root, mode and ordered list. The Border bookmark
remains separate. Resume checks saved file metadata including change times
and pending transactions. Changed files lose their skip eligibility. Studio
verifies actual image hashes and matching label revisions on open. Bookmarks
must never be used to approve training data.

## Optional local SAM

SAM 2 starts selected. Choose another tool to keep using it for new marks.
Reopening any pixel mask selects Brush for direct edits and preserves the
saved pixels. Finishing the edit restores the drawing tool. The accepted
mask is saved without the temporary SAM prompts or alternatives.

Use **Wider** to lower the raw SAM cutoff or **Tighter** to raise it. Click
the numeric cutoff button to reset to zero. The range is −6 to +16 in 0.25
steps. The preview thresholds cached scores and checks the positive and
negative clicks. Suggestions cannot be accepted if none match. A lower
cutoff can also include background. If the selected mask no longer matches,
lower the cutoff or explicitly try another mask. New SAM findings retain
`sam_cutoff` alongside the final pixels. Inspect the mask and pixel count.
An accepted correction is a new document edit. Stroke history is limited to
the most recent 64 strokes of the active edit.

The ignored worktree cache at `.cache/truscore/sam2.1-hiera-tiny/` contains
[Meta SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5).
A different checkout needs config.json, processor_config.json,
preprocessor_config.json and model.safetensors from that revision.
The loader checks the weights SHA-256 and uses local files only via
Transformers 4.57.3. No network, training or GPU is required for inference.
The first request starts a background CPU worker. Refinements reuse the
last crop's image embedding. Esc discards a pending result. Missing or
incompatible weights produce a visible error. Manual editing is independent.

## Labels and comparisons

Store one byte-identical scan under `images/` and one JSON with the same stem
in each of `TL/`, `TR/`, `BL/`, `BR/`. Studio owns document services and the
plugin owns the observation model and editor. The active registry exposes
Border Detection and Corner Condition. Prompt Segmentation remains unverified
and is not used for SAM.

* `corner_rgb_v2` records include source SHA-256, file, dimensions,
  corner, optional physical card ID, capture metadata, UTC time, shared
  revision and draft or confirmed status. v1 opens in memory. Saving edits
  maps prior minor, moderate and severe defect ratings to 2, 3 and 5. Old
  tip locations remain unknown where the previous format lacked them.
* `label.crop_xywh` uses upright scan pixels. Right and bottom bounds
  are exclusive. `tip_xy` is an expected anchor in scan coordinates,
  potentially on the image boundary. It is not a measured tip.
* `label.findings` stores ID, class, severity, method and shape. Defects use
  1–5, tip_loss 1–7 and wear 1–5. A pristine finding has severity zero.
  The shape `{"kind":"review"}` carries no geometry and applies only to
  pristine or unlocated tip_loss and wear findings.
  Vertices are integer pixel indices in the **unrotated local crop**.
  A mask is a base64 binary bitmap, row-major with most significant bit
  first. Physical boundaries carry null severity. `label.points` stores
  quick locations in full scan pixels. Adding a finding for a located
  field preserves that quick point as a separate instance.
* `corner_geometry.normalized_sample` rotates pixels, findings and locations
  together without interpolation. Counterclockwise rotations are TL 0°,
  TR 90°, BR 180°, BL 270°. Keep the source corner as an output key for a
  single shared model. Each position can be evaluated independently.
* Null observations are unreviewed, -1 unassessable and zero visibly clear.
  Tip loss ranges from 0–7, wear 0–5. Whitening, chipping, fraying, peeling,
  discoloration, fold, bend, crease, tear, clipped and crushing are separate.
  For repeated instances the field reports maximum severity. Removing the
  last instance returns that field to unreviewed. Exclude unknowns, missing
  evidence and pending labels from supervision. A point, rating or line
  cannot establish a complete pixel mask.
* Check **All … areas fully traced** only after outlining every visible
  instance of that class on this corner. The optional check appears for
  masks and polygons. Partial marks still support crop ratings. Editing
  a finding clears the affected class from `label.complete_regions`.
  The read-only converter uses this list to set per-class pixel loss flags.
* A hidden `.<stem>.pending` journal signals an interrupted save. Reopen in
  Studio to recover. Reject missing, mixed, pending, stale or draft records
  downstream. Resolve identity and group all crops, faces, rescans and
  synthetic variants of a physical card together before splitting.
* **Compare confirmed corners** in the four-corner grid accepts one exported image for six
  within-card pairs or two matching exports for four cross-card pairs.
  Normalized, unmarked previews are randomized. Choose left, right, equal
  or skip. Choices append to optional `corner_preferences.jsonl` at the
  export root. Skips write nothing. Validate the recorded revisions before
  using preferences. These are relative judgments, not calibrated grades.

## Precomputed corner suggestions

**Load Cards** looks for `corner_proposals/<stem>.json` beside the source
`images/` directory on a fresh card, including when Space loads it.
Saved corner labels always take precedence. This input file is optional
and lives outside the five-folder export contract. There is no trained
defect detector running on Space. Both legacy corner_analysis.pt paths
were zero bytes in this checkout.

The input schema is `corner_proposals_v1`. Set `coordinate_frame` to
`tip_tl_pixels`. Include a versioned `model_id`, `image_file`, `image_sha256`,
`image_width`, `image_height` and `corners` keyed by TL, TR, BL and BR.
Each corner contains its 300 × 300 scan-frame `crop_xywh` and a `suggestions` list.
Mismatched new proposals are rejected to avoid displacing the proposed shapes.
Each entry contains a unique string `id`, a defect `class` and a `shape`
(point, line, polygon or binary mask in the normalized local frame). An empty
list never means the corner is clean.

The editor maps proposals into scan orientation and stores them separately
as unrated suggestions. Click each **Review** row, correct the class and
shape if needed, then rate and accept or reject. A pending suggestion blocks
confirmation. Accepted findings retain the model ID, suggestion ID and the
input JSON SHA-256. Saved drafts do not automatically replace edited work
with newer suggestions.

## Historical verification and limits through 2026-12-27

The operator feedback and [2026-12-29 handoff](HANDOFF.md) supersede the
earlier pending usability checks and coordinator test counts below.

Using the handoff interpreter as $PY (Python 3.11.18, PyQt6 6.10.1), all 286
annotation tests passed including opt-in local SAM inference. Six Pillow
deprecation warnings came from dual contour tests. Seven focused hook tests
and `git diff --check` passed. The annotation CI sparse checkout includes
the new modules. Hosted CI was not run.

```sh
TRUSCORE_TEST_LOCAL_SAM=1 QT_QPA_PLATFORM=offscreen PYTHONPATH=src "$PY" -B -m pytest -q -p no:cacheprovider --tb=short tests/annotation --disable-warnings
"$PY" -B .codex/hooks/test_hooks.py
git diff --check
```

On 2026-12-26, jmbv added the button workflow and required a finding on
each corner before Studio confirmation. This supersedes the earlier blank
Space and bulk-clear behavior below. The offscreen run used 100 temporary
synthetic scans, 380 explicit pristine reviews and 20 two-click creases.
All 400 normalized targets matched the expected physical IDs, pixel samples,
pristine counts and severity totals. Tests also covered Tab without changes,
reopening, removing and undoing a pristine review, rating-only Tip condition,
located Wear, pending edits and failed saves. No operator scans were used
for these tests. Native operator acceptance remains open.

The separate `tests/coordinator/test_corner*.py` run had 17 passes and two
failures. ConvNeXt still needs to declare `corner_targets_v1` and Dataset
Studio still needs to route the conversion (coordinator issue 4lq). The
reader contract is documented in [CORNER_RGB_PIPELINE.md](CORNER_RGB_PIPELINE.md).
No training was run. Changes remain uncommitted on top of 6b599b2.

For bvfy, the operator replaced mandatory per-field review with Space
accepting clear defaults on the current corner. Offscreen tests covered a
two-click crease, selection after drawing, pending input, separate tip and
wear choices, unknowns, all four positions, skipped corners, draft reopening,
write failure, the next card and batch completion. A separate offscreen run
used 100 temporary synthetic scans, 400 Space presses and 20 accepted crease
lines. All 400 normalized targets had the expected card IDs, pixels and
severity totals. Existing schema and training conversion remain unchanged.
Native operator review remains open.

Earlier, for ppol, temporary offscreen scans reproduced Wear set to Trace with
Tip condition still open. Tests verified exact field navigation after
reopening, saved draft exit, cancel and discard of an unfinished mark,
and priority of write failures over missing-rating guidance. The original
close refusal was not independently reproduced with a clean draft.

For 1gsb, the shared magnifier viewport uses the same quarter turns for
source pixels, projection and inverse projection. Tests checked all four
orientations at 2× and 4× with asymmetric pixels, edge padding, normalization
changes, corner switching and upright overview. An offscreen mouse hover on
a synthetic clipped TR showed matching views at 4×. A saved trace and a
separate tip loss rating survived reopening and conversion to corner targets.
The coordinator's target schema is unchanged. Native operator review remains
open under d52x.

For kypa, two separate offscreen Studio processes shared a temporary export
and state directory. The second process loaded the paired back scan with
the same six-digit ID, Paper, Gloss, Square and 600 DPI. The settings dialog
and full-region checkbox were visually inspected. With local SAM on the
synthetic TR spot the preview selected 108 pixels at +6, 107 at +8, 104
at +12 and 96 at +16. These counts test adjustment, not defect accuracy.
Disposable copies of Test041 and Test042 converted from 400 to 300 and
reopened with all six marks in their original scan coordinates. Original
JSON bytes were archived in temporary state. The Test043 copy retained
its 300 px crops and capture metadata. No operator export was written
during these checks. Next, validate on a native real-card pilot and use
the coordinator handoff to verify a grouped split before training.

Offscreen startup, grid and enlarged views were inspected at 1800 × 1240.
The consolidated review test saved and reopened whitening, a fold, wear,
tip loss, an unassessable corner and clear observations together in one
card. This validates the annotation workflow only. A shared model could
use separate outputs for localized damage and corner-level ratings. No
training adapter or measured performance follows from this UI change.

The 300 px pilot used the real local SAM worker on a synthetic 1500 × 2100
scan with a 108-pixel spot. Toggling orientation during inference preserved
the TR mask through editing and confirmation. Both checkbox states were
visually inspected offscreen. Automated tests reopened old masks at all four
previous sizes and compared their label bytes. Native display acceptance
and any effect on real-card accuracy still need evaluation.

The previous pilot workflow test used 550 temporary scans, 101 out-of-order
confirmations, and a partial draft at position 101. Resume restored the
draft. An external edit to label 29 moved the first review back to 29.
A real SAM offscreen check on a synthetic edge spot produced 108 selected
pixels at cutoff zero and 109 at −1. Returning to zero restored the preview.
Tests used synthetic proposal files to exercise intake and rejection.

The initial workflow also confirmed 400 records on 100 temporary synthetic
scans. Two v2 offscreen Studio runs on a synthetic card took about 6.4 and
22.4 seconds for the initial SAM request including startup. Corrections
took about 0.06–0.07 seconds on the same crop. One separate CPU probe
measured about 0.78 seconds for a new crop after warmup. These observations
do not establish real-card performance. No operator labels were migrated
on disk. The Test041 scan and all four label hashes remained unchanged.

Native acceptance and visual anchor selection remain with d52x. Inspect
a small group of consented scans with white borders, foil, factory rounding,
subtle damage and verified clean corners. Compare click time, corrections
and repeatability before scaling. Work item rtv3 follows that pilot for a
shared condition model, active review and independent calibration. No
trained corner detector, absolute grade, photometric reconstruction,
mobile/API work or Dataset Studio integration is claimed.
