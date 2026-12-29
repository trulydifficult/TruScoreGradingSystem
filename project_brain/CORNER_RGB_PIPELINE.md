# Corner RGB handoff for the dataset coordinator

Local worktree at 6b599b2, Beads kypa. Annotation Studio owns the editable
source format and the read-only normalized sample reader. Dataset Studio,
export, queue and Phoenix changes belong to the coordinator.

## Implemented scope on 2026-12-29

The coordinator's narrower `corner_quality_classification` + `ConvNext
Classification` path now has `shared/dataset_tools/corner_export_adapter.py`,
an ordinal trainer in `modules/phoenix_trainer/trainers/corner_ordinal_trainer.py`
and a trainer registry route. These components predict per-defect severity,
tip loss and wear. The Phoenix handoff registry still exposes only the two
border pairs. Independent evaluation and publication remain open.

The [200 px grading boundary](decisions/0028-corner-edge-grading-ownership.md)
is a review convention. The reader retains full 300 × 300 context and
the ordinal trainer defaults to 224 when no image size is supplied.
Check the actual transforms, outside-zone sensitivity and split integrity
before a pilot. Unknown-label masking does not enforce spatial exclusion.

## Proposed joint model and status

| Item | Decision |
| --- | --- |
| Proposed new dataset type | `corner_rgb_multitask` |
| Proposed picker key | `convnext_tiny_fpn_multitask` |
| Proposed display name | Corner RGB · ConvNeXt Tiny + FPN |
| Phoenix trainer ID | Unregistered. Proposed ID `corner_rgb_convnext_tiny_fpn_v1` |
| Training and publication | Planned. No trainer, queue registration, native run or accuracy evidence for this pair |
| Source | `corner_rgb_v2` four-JSON set and the byte-identical upright RGB scan |
| Conversion boundary | `corner_targets_v1`, one normalized 300 × 300 RGB sample per physical position |
| Reference | `src/modules/annotation_studio/corner_targets.py`, function `read_corner_targets(root, image_file)` |

Start with **one shared model** across the four positions. A single
ConvNeXt-Tiny encoder can feed an FPN pixel decoder for defect regions,
11 independent defect outputs with ordinal severity, and separate ordinal
tip loss and wear outputs. An optional edge head can use traced physical
boundaries. Keep instance IDs even if the first decoder is semantic. Pad
on the right and bottom to 320 only if the architecture needs stride 32,
mask padding out of all losses and undo padding on output. Do not shrink to
224, mirror the tips or apply untracked geometry transforms. Predict one
result per TL/TR/BL/BR. No 1–1000 grade is supervised here.

The seven picker pairs below are distinct from the proposed joint model.
The narrower ordinal milestone (Beads 9g2, 1xc and 88c) supplies no
segmentation head or independent grading evidence.

| Current dataset | Existing picker keys | Targets that can be derived safely |
| --- | --- | --- |
| corner_quality_classification | feature_pyramid_networks, swin_transformer, convnext_classification | Masked per-defect presence and severity, no single global quality class |
| corner_damage_detection | detectron2_professional, feature_pyramid_networks | Verified instance masks and polygons, derived tight boxes only for complete areas |
| corner_sharpness_rating | detectron2_subpixel, swin_transformer | Human tip loss ordinal and optional visible edge traces, no measured subpixel radius or continuous grade |

Check `tools/dataset_pipeline_packet.py --list`, the catalog, Phoenix
contract and trainer registry in the active checkout before adding a pair.
The legacy ViT path uses one integer class per image, random image splitting
and default 224 px input. Four legacy ResNet-50 configs in
`src/models/corners/{TL,TR,BL,BR}` describe damaged/sharp/soft classification.
Neither interface expresses the joint targets. Do not map to either by name.

## Exact reader and example

With `src` on PYTHONPATH, pass the export root containing `images/`, `TL/`,
`TR/`, `BL/`, `BR/` and the basename including extension.

```python
from modules.annotation_studio.corner_targets import read_corner_targets

for rgb, target in read_corner_targets(export_root, "000123_a.jpg"):
    print(target["physical_card_id"], target["corner"], target["dense_valid"])
```

The reader uses the same encoded bytes for decoding and hash validation.
It verifies four matching records before
returning any samples. Reject missing or mixed files, a pending write,
a draft, proposals, wrong identity/hash/shape, non-300 crops, invalid
ratings or instance geometry, or missing physical identity. No writes,
random augmentation or split happen in this reader. The result is a list
of four `(rgb, target)` pairs in TL, TR, BL, BR order. RGB is uint8 HWC.

For a 1200 × 1600 scan, TR crop [900,0,300,300], a marked pixel at
scan (1189,20) is (289,20) inside the original crop. After one 90°
counterclockwise turn it is **(20,10)**. Expect the source RGB triplet at
`rgb[10,20]`, the same mask bit at row 10 column 20, and a quick point at
[20,10]. Whitening severity 2 yields presence 1 and severity 2 at index 0.
An unassessable fold yields null at index 5. The same input must produce
identical pixels and target JSON on every read.

## Annotation and conversion rules

* Target metadata includes source name, source SHA-256, source dimensions,
  physical card ID, revision, input schema, capture, label hashes, position,
  original crop, origin, expected scan tip and CCW rotation. Preserve all of
  it. The expected tip may lie on a scan boundary. It is not a traced point.
  For new scans the shared parser recognizes exactly six ASCII digits
  followed by `_a` (front) or `_b` (back). Preserve the six-digit string
  including leading zeros. A conflicting saved ID blocks conversion. For
  all other names require an operator ID and leave `face` null. Do not infer
  ID or face from a partial filename match.
* Each record uses `label.observations`. Null is unfinished and blocks
  confirmation. −1 is unknown, encoded as null in target vectors. Exclude
  it from every loss and denominator. Zero means reviewed clear. Space
  accepts untouched fields on a corner with an accepted finding as zero.
  Pristine corner (P) records an explicit clean review and advances.
  The Studio requires a finding on each corner to advance the card.
  Saving a draft or moving with Tab leaves unanswered fields null.
  Final confirmation fills omitted fields on previously marked corners.
  Existing confirmed records remain readable. Positive
  defect severities 1 to 5 mean trace, minor, moderate, significant, severe.
  A crop's class severity is the maximum of its instances. Keep all instances.
* Stable zero-based vector order is whitening, chipping, fraying, peeling,
  discoloration, fold, bend, crease, tear, clipped, crushing. The reader
  supplies class names and separate presence and severity vectors. Tip loss
  0–7 and wear 0–5 use the ordinal scales in `corner_document.SCALES`.
  Use independently masked objectives. An all-unknown crop has no supervised
  classification loss. Do not infer absences from empty lists.
* Canonical position rotations in degrees CCW are TL 0, TR 90, BL 270,
  BR 180. Normalize once from the saved unrotated scan regardless of how
  the editor was displayed. Rotate pixels and marks together. To display
  predictions, invert the turns then add the crop offset. Coordinates use
  zero-based pixel indices with x right and y down.
* Raw `label.findings` can include a manual `pristine` finding with severity
  0 and shape `{"kind":"review"}`. It requires all observations to be zero.
  The reader exposes this decision as `pristine` (boolean). False means
  no explicit pristine marker, including in earlier records. Use observations
  for supervision. The reader separates `tip_loss` and `wear` instances into
  `condition_findings` and keeps their scalar scores. Their shapes may also
  be whole-corner reviews. A review supplies no pixels. Keep these records
  outside the eleven defect channels.
* Target `findings` includes defect and physical boundary instances with
  ID, class, severity, method, shape and available model
  or SAM provenance. New SAM masks include the raw `sam_cutoff` used before
  manual corrections. Always use the saved bits as ground truth, never
  re-run SAM to reconstruct an annotation. Vertices arrive in normalized crop pixels. Each
  `mask.bits` is base64 of 90,000 row-major bits packed most significant
  bit first. Decode with `corner_geometry.decode_mask(bits, 300)`.
  Encode full-resolution binary masks to lossless RLE where needed.
  For a mask, use [xmin, ymin, xmax+1, ymax+1) for exclusive box bounds.
  Validate polygon simplicity and review rasterization before exporting
  polygons as regions. Preserve overlaps and repeated instances.
* A point or `points` entry is location evidence only. A line is an open
  path. A contour is an open physical boundary with null severity. Never
  make up a radius, thickness, mask, complete outline or bounding box
  from these. A rating alone gives crop supervision only.
* The optional `label.complete_regions` lists classes the operator explicitly
  checked as fully traced on this corner. Absence of the field means no such
  approval. For a positive class, every mark must be a mask or polygon and
  the class must be in that list to set its `dense_valid` flag. Editing a
  finding invalidates coverage for affected classes. Reviewed absent classes
  have true flags for negative masks. Unknown classes have false flags.
  Exclude incomplete classes from full pixel losses and detection background
  sampling. Continue to require downstream visual verification and polygon
  quality checks. A
  comparison judgment in `corner_preferences.jsonl` is a separate signal.

## Downstream gates owned by the coordinator

1. Persist the exact pair, 300 px native frame, normalization, target version,
   class order and configuration in dataset authoring. Require real physical
   IDs. Keep all four positions, faces, rescans and variants of a card together
   in one deterministic split. Reject a scan hash linked to conflicting
   physical IDs. Do not manufacture backs or photometric inputs.
2. Verify the converted regions, paths, ordinal values and inverse-projected
   overlays against the actual scans. Bind approvals to source and all four
   label hashes, revision, split, converter version and configuration. Any
   change invalidates approval. Exclude missing or inconsistent DPI from a
   strict 600 DPI cohort. Estimated DPI is not a measured value.
3. Publish into a fresh destination atomically only after approval. Suggested
   artifacts are a versioned manifest, lossless RGB crops, target JSON,
   split membership, approval receipts, hashes and resolved settings. Keep
   the original scan and four labels immutable.
4. Add explicit Phoenix registration, backend capability checks, queue
   save/reopen and reviewed configuration identity, checkpoint/restart,
   monitoring and a real training smoke run. Block unsupported pairings.
5. Report per-class precision/recall, false positives on pristine corners,
   per-position performance, ordinal error, instance or mask overlap and
   separate boundary distance. Break out tiny damage and stock/finish groups.
   Validate on independent physical cards before grading claims.

## Local verification

The executable examples are in `tests/annotation/test_corner_condition.py`.
They exercise exact RGB and mask alignment, repeated findings, unknowns,
coverage invalidation, paired IDs, conflicting IDs, pending writes,
missing files, changed images, mixed revisions, drafts and historical crops.
The reader produces in-memory targets only. It does not publish a dataset,
approve a split or establish trainer compatibility.
