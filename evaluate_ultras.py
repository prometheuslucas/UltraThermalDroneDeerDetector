"""Evaluate a finished Ultralytics run on the TEST split.

Two passes are required, and the reason matters:

  pass 1  conf=0.001 (validator default). Keeps every low-confidence detection,
          which is what the PR curve needs, so mAP and the F1-Confidence curve
          are correct. Its predictions.json is the file to re-score with the
          detector's own evaluator - the full ranking has to be present or AP
          is silently truncated.
  pass 2  conf=<best-F1 confidence from pass 1>. image_metrics is computed at
          the validator's confidence, so at 0.001 the TP/FP/FN counts are
          swamped by noise detections. This pass gives the operating point.

Usage:  python evaluate_ultras.py A_seed7
"""
import csv
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
IMGSZ = 640


def find_best(run):
    """Locate <run>/weights/best.pt without assuming where Ultralytics put it.

    The save directory depends on `project` and on the runs_dir setting, so it
    is searched for rather than hardcoded.
    """
    hits = sorted(ROOT.glob(f"**/{run}/weights/best.pt"))
    if not hits:
        sys.exit(f"no weights/best.pt found for run '{run}' under {ROOT}")
    if len(hits) > 1:
        print(f"warning: {len(hits)} matches for '{run}', using {hits[0]}")
    return hits[0]


def read_history(run_dir):
    """Best epoch and its val losses, from the run's results.csv.

    best.pt is the best-FITNESS epoch, not the last one, so the last row of
    results.csv is the wrong thing to report. Fitness is recomputed here with
    Ultralytics' own weighting: 0.1*mAP50 + 0.9*mAP50-95.
    """
    csv_path = run_dir / "results.csv"
    if not csv_path.exists():
        return None
    with open(csv_path) as f:
        rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
    if not rows:
        return None

    def col(row, *names, default=0.0):
        for n in names:
            if n in row and row[n] not in ("", None):
                return float(row[n])
        return default

    best = max(rows, key=lambda r: 0.1 * col(r, "metrics/mAP50(B)") + 0.9 * col(r, "metrics/mAP50-95(B)"))
    return {
        "epoch": int(col(best, "epoch")),
        "total": int(col(rows[-1], "epoch")),
        "box": col(best, "val/box_loss"),
        "cls": col(best, "val/cls_loss"),
        "dfl": col(best, "val/dfl_loss"),
    }


def best_f1_conf(metrics):
    """Confidence maximising F1, from the F1-Confidence curve.

    curves_results[1] is [x=confidence, y=f1 per class, "Confidence", "F1"].
    """
    x, f1 = metrics.box.curves_results[1][0], metrics.box.curves_results[1][1]
    f1 = f1.mean(0) if getattr(f1, "ndim", 1) > 1 else f1  # average over classes
    return float(x[f1.argmax()]), float(f1.max())


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: python evaluate_ultras.py <run-name>")
    run = sys.argv[1]
    best = find_best(run)
    data = ROOT / "data.yaml"

    # pass 1 - AP and the F1 curve, with the full low-confidence ranking dumped
    m1 = YOLO(best).val(data=data, split="test", imgsz=IMGSZ, save_json=True,
                        project="eval", name=f"{run}_ap", exist_ok=True, verbose=False)
    conf, _ = best_f1_conf(m1)

    # pass 2 - operating point. No save_json: pass 1's dump is the one to keep.
    m2 = YOLO(best).val(data=data, split="test", imgsz=IMGSZ, conf=conf,
                        project="eval", name=f"{run}_op", exist_ok=True, verbose=False)

    im = m2.box.image_metrics
    tp = sum(v["tp"] for v in im.values())
    fp = sum(v["fp"] for v in im.values())
    fn = sum(v["fn"] for v in im.values())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0

    h = read_history(best.parent.parent)
    print(f"\nrun            {run}")
    print(f"checkpoint     {best}")
    print(f"split          test        {len(im)} images")
    if h:
        print(f"best epoch     {h['epoch']} / {h['total']}"
              f"   (val box/cls/dfl = {h['box']:.4f} / {h['cls']:.4f} / {h['dfl']:.4f})")

    print(f"\noperating point   conf = {conf:.4f}")
    print(f"  TP {tp:6d}   FP {fp:6d}   FN {fn:6d}")
    print(f"  precision {prec:.4f}   recall {rec:.4f}   F1 {f1:.4f}")

    print("\nthreshold-independent")
    print(f"  mAP@0.50        {m1.box.map50:.4f}")
    print(f"  mAP@0.50:0.95   {m1.box.map:.4f}")

    print(f"\npredictions    {Path(m1.save_dir) / 'predictions.json'}\n")


if __name__ == "__main__":
    main()
