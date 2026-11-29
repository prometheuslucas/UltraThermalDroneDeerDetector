"""Evaluate a finished run on the TEST split, with a per-source-group breakdown.

Counting follows the detector's convention, not Ultralytics', so the two tables
line up:

  * operating threshold = max-F1 from a confidence sweep (not a fixed value,
    and not Ultralytics' 0.001 default)
  * greedy matching at IoU >= 0.5: predictions in descending confidence order
    each claim the unclaimed GT box they overlap most; a claim clearing 0.5 is
    a TP, otherwise a FP. Unclaimed GT boxes are FN. One GT claimed once.
  * an image with an empty label file is background - any detection is a FP

Because the matching differs from Ultralytics' internal one, all TP/FP/FN come
from predictions.json rather than from metrics.box.image_metrics. val() is
therefore only run once: at the default conf=0.001, which keeps the full
low-confidence ranking that both the sweep and the AP need.

Usage:  python evaluate.py A_seed7
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from data_path import check_data_yaml

ROOT = Path(__file__).resolve().parent
IMGSZ = 640
IOU_THR = 0.5

_ROBOFLOW_SUFFIX_RE = re.compile(r"_jpg\.rf\.[A-Za-z0-9]+$", re.IGNORECASE)
_FRAME_INDEX_RE = re.compile(r"-\d+$")
_VLCSNAP_RE = re.compile(r"^(vlcsnap-\d{4}-\d{2}-\d{2})-", re.IGNORECASE)
# BAMBI detection exports are named "<flight>_<frame>", e.g.
# "152_14393_jpg.rf.HASH.jpg" -> "bambi_flight152". Copied from the detector's
# data/splitter.py; without it every BAMBI Frames image is its own group.
_BAMBI_EXPORT_RE = re.compile(
    r"^(\d+)_\d+(?:_(?:jpe?g|png))?(?:\.rf(?:\.[A-Za-z0-9]+)?)?$",
    re.IGNORECASE)


def extract_group_key(filename: str) -> str:
    """Map a frame filename to the source video/flight it came from."""
    stem = Path(filename).stem
    # VLC snapshots are named for the wall-clock moment the screenshot was
    # taken, not video id + frame index, so every frame would otherwise be
    # its own group. All 158 of these are ONE continuous 4.5-minute
    # recording (median 1s apart, 62% of consecutive pairs near-identical).
    vlc = _VLCSNAP_RE.match(stem)
    if vlc:
        return vlc.group(1).lower()
    bambi = _BAMBI_EXPORT_RE.match(stem)
    if bambi:
        return f"bambi_flight{int(bambi.group(1))}"
    stem = _ROBOFLOW_SUFFIX_RE.sub("", stem)   # drop "_jpg.rf.<hash>"
    stem = _FRAME_INDEX_RE.sub("", stem)       # drop the trailing "-113"
    return stem if stem else Path(filename).stem


def find_best(run):
    """Locate <run>/weights/best.pt without assuming where Ultralytics put it."""
    hits = sorted(ROOT.glob(f"**/{run}/weights/best.pt"))
    if not hits:
        sys.exit(f"no weights/best.pt found for run '{run}' under {ROOT}")
    return hits[0]


def load_ground_truth():
    """{filename: [(x1, y1, x2, y2), ...]} in absolute pixels, for every test image.

    Keyed on every image in the split, so images the model found nothing in
    still contribute their false negatives.

    Deliberately does NOT clamp corners, unlike load_gt in export_predictions.py.
    That one clamps because its output is a dump declaring a [0,1] contract;
    this one feeds the metric path, and every number reported from it was
    computed unclamped. A 1e-6 corner shift cannot move an IoU across 0.5, so
    clamping here would buy nothing and cost exact reproducibility of past
    results. The detector project makes the same split for the same reason -
    do not "unify" these two loaders.
    """
    cfg = check_data_yaml()
    img_dir = Path(cfg["path"]) / cfg["test"]
    lab_dir = Path(str(img_dir).replace("images", "labels"))

    gt = {}
    for img in sorted(img_dir.iterdir()):
        if img.suffix.lower() not in (".jpg", ".jpeg", ".png"):
            continue
        with Image.open(img) as im:
            W, H = im.size
        boxes = []
        lab = lab_dir / (img.stem + ".txt")
        if lab.exists():
            for line in lab.read_text().splitlines():
                p = line.split()
                if len(p) >= 5:
                    cx, cy, w, h = (float(v) for v in p[1:5])
                    boxes.append(((cx - w / 2) * W, (cy - h / 2) * H,
                                  (cx + w / 2) * W, (cy + h / 2) * H))
        gt[img.name] = boxes
    return gt


def load_predictions(path):
    """{filename: [(score, x1, y1, x2, y2), ...]}, confidence-sorted.

    predictions.json stores bbox as absolute top-left xywh at the ORIGINAL
    image resolution, so it needs no rescaling - only corner conversion.
    Single-class dataset, so category_id (which is 1-based, not 0) is ignored.
    """
    preds = defaultdict(list)
    for d in json.loads(Path(path).read_text()):
        x, y, w, h = d["bbox"]
        preds[d["file_name"]].append((d["score"], x, y, x + w, y + h))
    for v in preds.values():
        v.sort(key=lambda p: -p[0])
    return preds


def iou(a, b):
    """Intersection over union of two boxes.

    Args:
        a (Sequence[float]): Box as (x1, y1, x2, y2).
        b (Sequence[float]): Box as (x1, y1, x2, y2), same units as `a`.

    Returns:
        float: IoU in [0, 1]; 0 when the boxes do not overlap.
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def match(gt_boxes, preds, conf):
    """Greedy TP/FP/FN for one image at a confidence threshold."""
    claimed = [False] * len(gt_boxes)
    tp = fp = 0
    for score, *box in preds:
        if score < conf:
            break                                    # preds are sorted desc
        best_i, best_iou = -1, 0.0
        for i, g in enumerate(gt_boxes):
            if claimed[i]:
                continue
            v = iou(box, g)
            if v > best_iou:
                best_i, best_iou = i, v
        if best_i >= 0 and best_iou >= IOU_THR:
            claimed[best_i] = True
            tp += 1
        else:
            fp += 1
    return tp, fp, len(gt_boxes) - tp


def totals(gt, preds, conf):
    """Sum TP, FP and FN over all test images at one confidence threshold.

    Args:
        gt (dict): Image name -> list of ground-truth boxes.
        preds (dict): Image name -> predictions (score, x1, y1, x2, y2),
            sorted by descending score.
        conf (float): Confidence threshold.

    Returns:
        tuple: (TP, FP, FN) over the whole split.
    """
    tp = fp = fn = 0
    for name, boxes in gt.items():
        a, b, c = match(boxes, preds.get(name, []), conf)
        tp, fp, fn = tp + a, fp + b, fn + c
    return tp, fp, fn


def prf(tp, fp, fn):
    """Precision, recall and F1 from counts (0 where undefined).

    Args:
        tp (int): True positives.
        fp (int): False positives.
        fn (int): False negatives.

    Returns:
        tuple: (precision, recall, F1).
    """
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def main():
    """Evaluate one run on the test split: max-F1 operating point and per-group table."""
    if len(sys.argv) != 2:
        sys.exit("usage: python evaluate.py <run-name>")
    run = sys.argv[1]
    check_data_yaml()
    best = find_best(run)

    # Single pass at the default conf=0.001: the sweep and the AP both need
    # the full low-confidence ranking.
    m = YOLO(best).val(data=ROOT / "data.yaml", split="test", imgsz=IMGSZ,
                       save_json=True, project="eval", name=run, exist_ok=True,
                       verbose=False)

    gt = load_ground_truth()
    preds = load_predictions(Path(m.save_dir) / "predictions.json")

    # confidence sweep under OUR matching, so the operating point is consistent
    # with the per-group table below
    best_conf, best_f1 = 0.0, -1.0
    for i in range(1, 100):
        c = i / 100
        f1 = prf(*totals(gt, preds, c))[2]
        if f1 > best_f1:
            best_conf, best_f1 = c, f1

    tp, fp, fn = totals(gt, preds, best_conf)
    p, r, f1 = prf(tp, fp, fn)

    print(f"\nrun            {run}")
    print(f"checkpoint     {best}")
    print(f"split          test        {len(gt)} images")
    print(f"\noperating point   conf = {best_conf:.2f}")
    print(f"  TP {tp:6d}   FP {fp:6d}   FN {fn:6d}")
    print(f"  precision {p:.4f}   recall {r:.4f}   F1 {f1:.4f}")
    print("\nultralytics metric (own interpolation, cross-check only)")
    print(f"  mAP@0.50        {m.box.map50:.4f}")
    print(f"  mAP@0.50:0.95   {m.box.map:.4f}")

    groups = defaultdict(lambda: [0, 0, 0, 0, 0])   # imgs, GT, TP, FN, FP
    for name, boxes in gt.items():
        g = groups[extract_group_key(name)]
        a, b, c = match(boxes, preds.get(name, []), best_conf)
        g[0] += 1
        g[1] += len(boxes)
        g[2] += a
        g[3] += c
        g[4] += b

    print(f"\n{'group':<40}{'imgs':>6}{'GT':>5}{'TP':>5}{'FN':>5}{'FP':>5}")
    for key, (imgs, n_gt, n_tp, n_fn, n_fp) in sorted(groups.items(), key=lambda kv: -kv[1][3]):
        print(f"{key[:40]:<40}{imgs:>6}{n_gt:>5}{n_tp:>5}{n_fn:>5}{n_fp:>5}")

    print(f"\npredictions    {Path(m.save_dir) / 'predictions.json'}\n")


if __name__ == "__main__":
    main()
