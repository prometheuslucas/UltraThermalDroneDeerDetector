"""Dump per-image predictions in the detector evaluator's format.

The comparison is scored by ONE scorer: publishing Ultralytics' mAP50 next to
the detector's AP@0.5 would compare interpolation conventions as much as it
compares models. So this emits raw detections and lets the detector's evaluator
do the scoring for both.

    {"model": ..., "split": "test", "conf_floor": 0.05,
     "box_format": "xyxy normalised [0,1]",
     "images": [{"name": ..., "group": ..., "gt": [[x1,y1,x2,y2], ...],
                 "pred": [[x1,y1,x2,y2,score], ...]}]}

Predictions come from results.boxes.xyxyn, which is already normalised, so no
pixel conversion is involved. GT is read from the label files as shipped.

Usage:
    python export_predictions.py A_seed7 yolo26n-pretrained
    -> predictions/preds_yolo26n-pretrained_seed7.json
"""
import json
import re
import sys
from pathlib import Path

from ultralytics import YOLO

from data_path import check_data_yaml
from evaluate import extract_group_key, find_best   # one definition, not a copy

ROOT = Path(__file__).resolve().parent
IMGSZ = 640
# Low floor on purpose: the scorer sweeps thresholds itself, so anything cut
# here is a point it can never recover. Not the 0.25 predict default.
CONF_FLOOR = 0.05
# Images per predict() call - see the comment in main().
CHUNK = 32


def load_gt(lab_dir, stem):
    """Normalised xyxy from a label file's normalised centre-xywh.

    Corners are clamped to [0, 1]. Boxes sitting exactly on the frame edge come
    out ~1e-6 outside after the cx +/- w/2 arithmetic (44 of 5417 here, i.e.
    0.001 px at 1024) - float noise, not annotation. Ultralytics clips its own
    predictions to the image bounds, so clamping keeps both sides consistent.
    """
    lab = lab_dir / f"{stem}.txt"
    if not lab.exists():
        return []
    clamp = lambda v: round(min(1.0, max(0.0, v)), 6)
    boxes = []
    for line in lab.read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            cx, cy, w, h = (float(v) for v in p[1:5])
            boxes.append([clamp(cx - w / 2), clamp(cy - h / 2),
                          clamp(cx + w / 2), clamp(cy + h / 2)])
    return boxes


def main():
    """Write one run's test predictions as a JSON dump for the shared scorer."""
    if len(sys.argv) != 3:
        sys.exit("usage: python export_predictions.py <run-name> <variant-label>")
    run, variant = sys.argv[1], sys.argv[2]
    seed_match = re.search(r"seed(\d+)", run)
    seed = seed_match.group(1) if seed_match else "unknown"

    cfg = check_data_yaml()
    img_dir = Path(cfg["path"]) / cfg["test"]
    lab_dir = Path(str(img_dir).replace("images", "labels"))

    # Every image in the split, including backgrounds with an empty label file.
    # Skipping those would hide their false positives.
    paths = sorted(p for p in img_dir.iterdir()
                   if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    model = YOLO(find_best(run))

    images = []
    # Predict in chunks: given a LIST source, Ultralytics sizes its warmup batch
    # to the whole list, so passing all 2,095 BAMBI Frames test images at once
    # asks for ~12.8 GiB and OOMs a 16 GB P100. The 196-image audited split fit
    # under 1 GiB, which is why this only appeared on the larger dataset.
    for i in range(0, len(paths), CHUNK):
        chunk = paths[i:i + CHUNK]
        results = model.predict(chunk, conf=CONF_FLOOR, imgsz=IMGSZ,
                                stream=True, verbose=False)
        for path, r in zip(chunk, results):
            pred = [[round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6), round(c, 6)]
                    for (x1, y1, x2, y2), c in zip(r.boxes.xyxyn.tolist(),
                                                   r.boxes.conf.tolist())]
            pred.sort(key=lambda b: -b[4])
            images.append({
                "name": path.name,
                "group": extract_group_key(path.name),
                "gt": load_gt(lab_dir, path.stem),
                "pred": pred,
            })

    out_dir = ROOT / "predictions" 
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"preds_{variant}_seed{seed}.json"
    out.write_text(json.dumps({
        "model": f"{variant}-seed{seed}",
        "split": "test",
        "conf_floor": CONF_FLOOR,
        "box_format": "xyxy normalised [0,1]",
        "images": images,
    }))

    n_gt = sum(len(i["gt"]) for i in images)
    n_pred = sum(len(i["pred"]) for i in images)
    n_bg = sum(1 for i in images if not i["gt"])
    print(f"{len(images)} images ({n_bg} background)   {n_gt} gt   {n_pred} pred")
    n_groups = len({i["group"] for i in images})
    print(f"{n_groups} groups -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
