# Handoff: score Ultralytics predictions with the detector's own evaluator

## Why

Ultralytics reports mAP@0.50 with COCO-style 101-point interpolation, and its IoU
vector is fixed at 0.5:0.95 - so **AP@0.25 does not exist and cannot be requested**.
The detector reports AP@0.25 and AP@0.50 from its own implementation.

Comparing those two numbers directly compares scoring code as much as models. The
fix is to push both models' raw detections through the detector's existing
evaluator, so AP@0.25 comes back and the interpolation difference disappears.

Ultralytics' `map50` stays in the results table as a secondary cross-check
column, labelled as its own metric.

## What to add

One loader that turns `predictions.json` into whatever detection structure the
evaluator already consumes for the detector's own outputs. Nothing else changes -
the matching, the IoU thresholds and the AP integration must stay byte-identical,
or the comparison is worthless.

## The file

`val(save_json=True)` writes `predictions.json` into the run directory: a flat
list of detections, in COCO format. Verified against the validator source
(`pred_to_json`, ultralytics 8.4.128):

```json
[
  {"image_id": "bambi_flight93-001234",
   "file_name": "bambi_flight93-001234.jpg",
   "category_id": 1,
   "bbox": [412.5, 233.1, 18.0, 19.5],
   "score": 0.83271}
]
```

| field | meaning |
|-------|---------|
| `image_id` | filename **stem**, as a string (cast to int only when fully numeric) |
| `file_name` | filename **with** extension - prefer this for matching |
| `category_id` | see trap 1 |
| `bbox` | `[x_topleft, y_topleft, width, height]`, **absolute pixels, original image size** |
| `score` | confidence |

## Trap 1 - category_id is 1-based

For a non-COCO dataset Ultralytics sets `class_map = list(range(1, nc + 1))`.
With one class the labels use id `0` but every prediction carries
`category_id: 1`. Convert on load:

```python
class_idx = det["category_id"] - 1
```

Getting this wrong yields AP = 0 with no error, because nothing matches.

## Trap 2 - bbox is absolute top-left xywh, labels are normalised centre xywh

The GT `.txt` files are `cls cx cy w h` normalised to [0,1]. Predictions are
top-left corner, absolute pixels, at the **original** image resolution (not
imgsz 640 - Ultralytics rescales before writing). The dataset mixes 1024x1024,
1920x1080, 416x416 and 1280x1024, so the image size must be read per image:

```python
x, y, w, h = det["bbox"]
x1, y1, x2, y2 = x, y, x + w, y + h          # -> absolute xyxy
# or, to match normalised-centre GT:
cx, cy = (x + w / 2) / W, (y + h / 2) / H
nw, nh = w / W, h / H
```

## Trap 3 - images with no detections are absent from the file

`predictions.json` contains only detections. An image where the model found
nothing contributes no entries at all. Iterate over the **test split image
list**, defaulting to an empty detection list, rather than over the keys present
in the JSON. Iterating the JSON silently drops those images and inflates recall,
because their false negatives are never counted.

This matters here: the test split deliberately contains background images with
empty label files.

## Trap 4 - use the low-confidence dump

`evaluate_ultras.py` runs two passes. Re-score the one written by **pass 1**
(`eval/<run>_ap/predictions.json`), taken at the validator default `conf=0.001`.
AP needs the full ranking including low-confidence detections; re-scoring the
operating-point dump truncates the PR curve and understates AP.

Detections are capped at `max_det=300` per image, matching the detector's own
`max_det: 300`.

## Verification

Before trusting the numbers, confirm the loader round-trips:

1. Total detections loaded == `len(json.load(...))`.
2. Number of images scored == test split image count (195 on the current split),
   **not** the number of distinct `image_id`s in the JSON.
3. Re-scored AP@0.50 should land near Ultralytics' reported `map50` - not equal,
   since the interpolation differs, but a large gap means a conversion bug
   rather than a methodology difference.
