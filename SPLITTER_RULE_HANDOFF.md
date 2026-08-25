# Handoff: move flight pinning from a hand-maintained list to a computed rule

## Task

In the dataset splitter, replace the hand-maintained `force_train_groups` list
with two rules computed from images and labels. Groups matching either rule are
forced into **train** before the split runs, so they can never land in val or test.

## Why

Pinning exists because some source flights are not representative of the
deployment case (thermal drone over agricultural fields, locating one or two
fawns before mowing). The current list was built by hand and has two defects:

1. **It used total GT box count as a herd proxy.** Total count is density x group
   size, so a 50-image group with 120 boxes (2.4/frame, normal) got pinned while a
   12-image group with 96 boxes (8.0/frame, a real herd) did not.
2. **It only ever considered groups that happened to land in test**, because that
   is where the per-group evaluation output was visible. Groups sitting in train
   were never examined, and a re-split can move any of them into test.

An audit found 24 groups at >=5 boxes/frame; only 8 were pinned. Two dense groups
were sitting in test (flight229 at 12.0/frame, flight221 at 8.0/frame).

Both rules below are computable from images and labels alone, with no model and
no evaluation output involved. That is the point: the criterion must be
decidable before training, or excluding a flight is indistinguishable from
curating the test set to flatter the results.

## Rule 1 - herd density

```
density(group) = total GT boxes in group / number of images in group
pin if density >= 5.0
```

Deployment sees one or two fawns per frame. Five is already well beyond that.
Dataset median is 2.47/frame, p75 is 6.50, p90 is 8.32.

## Rule 2 - target/background thermal inversion

```
pin if contrast(group) < 0
```

Where `contrast` is the mean pixel intensity inside GT boxes minus the mean
intensity outside them, averaged over the group's images. Negative means the
labelled animals are NOT the brightest thing in frame - a sun-heated forest
canopy or field is - which inverts the "find the hot blob" prior.

Compute it exactly like this, or the threshold will not transfer:

```python
im = Image.open(path).convert("L")
im.thumbnail((512, 512))              # stats only; full res is unnecessary
a  = np.asarray(im, dtype=np.float32)
H, W = a.shape
mask = np.zeros((H, W), bool)
for cx, cy, bw, bh in yolo_boxes:     # normalised xywh
    x0, x1 = int((cx - bw/2) * W), int(np.ceil((cx + bw/2) * W))
    y0, y1 = int((cy - bh/2) * H), int(np.ceil((cy + bh/2) * H))
    mask[max(y0,0):min(y1,H), max(x0,0):min(x1,W)] = True
if mask.any() and not mask.all():
    per_image_contrast = a[mask].mean() - a[~mask].mean()
# group contrast = mean of per_image_contrast over images that have boxes
```

## Rules that were considered and REJECTED

**Do not add a minimum box-size rule.** A `median_box_px < 20` rule was tested
and dropped. It measures camera and source, not altitude: the only groups it
uniquely catches are `vlcsnap-2022-12-09`, `youtube`, `deer butting DJI_...`
and `bambi_flight22` - the non-BAMBI sources, which are the closest data to the
actual use case (farm field, one or two animals). The one flight it was meant
to catch, `bambi_flight66` (flown high over forest canopy), is already caught by
rule 2 at contrast -22.8.

## Deliberately NOT pinned

`bambi_flight225` (ground patterns that mimic targets) and `bambi_flight161`
(bright background with a clump) are known-difficult but stay in the pool. If
they land in test, the poor result is explainable from a stated property of the
footage. That is more informative than hiding them, and it keeps the exclusion
list short and rule-derived rather than hand-curated.

## Expected result - use this to verify the implementation

At threshold 5.0 on the current dataset, exactly **26 groups** should be pinned
(**377 images**), leaving 52 groups / 1220 images / 2552 boxes for the split:

```
flight6    flight13   flight15   flight56   flight57   flight66   flight84
flight129  flight130  flight132  flight143  flight156  flight158  flight162
flight163  flight177  flight178  flight221  flight222  flight223  flight229
flight247  flight248  flight249  flight251  flight252
```

All four non-BAMBI sources must remain in the pool:
`vlcsnap-2022-12-09`, `youtube`, `DJI_20241012023459_0002_T_MP4`,
`deer butting DJI_20230914180444_0001_S_MP4`.

Groups with zero boxes (the `bg_*` background-only groups) have undefined
contrast and zero density - neither rule should ever pin them.

## Also required

- **Record the rule in `split_manifest.json`**, next to the existing
  `class_policy` block, e.g.
  `"pin_policy": {"density_threshold": 5.0, "contrast_threshold": 0.0,
  "pinned_groups": [...], "manual_exempt": ["bambi_flight225","bambi_flight161"]}`.
  The manifest is the evidence that the criterion was fixed in advance.
- **Add a post-split assertion**: no group in val or test may have
  density >= 5.0 or contrast < 0. This is the check that would have caught
  flight229 the first time.

## Do NOT change

- The class policy (`deer_class_ids: [0,2]`, `ignore_class_ids: [1]`,
  `output_class: 0`) - already correct.
- The grouping key, including the fix that collapses all `vlcsnap-2022-12-09-*`
  frames into one group. They are frames from a single recording a median of
  1 second apart; splitting them per-image leaks near-duplicates across splits.
- `max_images_per_group: 50`, `val_split: 0.15`, `test_split: 0.10`.
- Background images with empty label files must be preserved, not dropped.
