"""Ultralytics YOLO26 baselines for the from-scratch thermal deer detector comparison.

Trains three variants x N seeds and reports each on the held-out TEST split.
The val split picks best.pt; test is touched only for the final number, so it is
never involved in model selection.

  A_n_pretrained  yolo26n.pt    COCO-pretrained - what a practitioner would ship
  B_n_scratch     yolo26n.yaml  random init     - same "no pretrained weights"
                                                  constraint as the hand-written
                                                  detector; the apples-to-apples run
  C_s_pretrained  yolo26s.pt    COCO-pretrained - what extra capacity buys

Run detached on a shared box:
    CUDA_VISIBLE_DEVICES=3 nohup python -u train_yolo.py > yolo.log 2>&1 &
"""
import argparse, csv, statistics, time
from pathlib import Path
from ultralytics import YOLO

from data_path import check_data_yaml

ROOT = Path(__file__).parent
DATA = ROOT / "data.yaml"

# variant -> (weights spec, epochs).  ".pt" loads COCO weights, ".yaml" builds random-init.
VARIANTS = {
    "A_n_pretrained": ("yolo26n.pt", 200),
    "B_n_scratch": ("yolo26n.yaml", 600),   # longer: it has no features to start from
    "C_s_pretrained": ("yolo26s.pt", 200),
}


def run_one(variant, seed, args):
    """Train one variant with one seed and validate best.pt on the test split.

    Args:
        variant (str): Key of VARIANTS.
        seed (int): Training seed.
        args (argparse.Namespace): Image size, batch size, device and output folder.

    Returns:
        dict: Variant, seed, parameter count, Ultralytics test metrics,
        training minutes and the path of best.pt.
    """
    spec, epochs = VARIANTS[variant]
    tag = f"{variant}_seed{seed}"
    model = YOLO(spec)
    params = sum(p.numel() for p in model.model.parameters())

    t0 = time.time()
    model.train(data=DATA, epochs=epochs, imgsz=args.imgsz, batch=args.batch,
                seed=seed, pretrained=spec.endswith(".pt"), device=args.device,
                project=args.out, name=tag, exist_ok=True, plots=False)
    train_min = (time.time() - t0) / 60

    # Reload best.pt explicitly, so the reported number is unambiguously the
    # val-selected checkpoint rather than whatever is left in memory.
    best = Path(model.trainer.save_dir) / "weights" / "best.pt"
    # save_json writes per-image predictions (COCO format) into the run dir,
    # so these detections can be re-scored with the project's own AP evaluator.
    m = YOLO(best).val(data=DATA, split="test", imgsz=args.imgsz, device=args.device,
                       save_json=True, project=args.out, name=f"{tag}_test", exist_ok=True)

    return {"variant": variant, "seed": seed, "params": params,
            "mAP50": round(m.box.map50, 4), "mAP50_95": round(m.box.map, 4),
            "precision": round(m.box.mp, 4), "recall": round(m.box.mr, 4),
            "train_min": round(train_min, 1), "weights": str(best)}


def main():
    """Train all chosen variants and seeds, write results.csv and print mean ± std."""
    p = argparse.ArgumentParser()
    p.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default=str(ROOT / "runs"))
    args = p.parse_args()
    check_data_yaml()

    rows = []
    for variant in args.variants:
        for seed in args.seeds:
            rows.append(run_one(variant, seed, args))
            print("  ->", rows[-1], flush=True)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # mean +- sample stdev across seeds; a single seed is labelled n=1, not given a spread
    def agg(rs, k):
        """Format metric `k` over the runs `rs` as mean ± sample std (or n=1)."""
        xs = [r[k] for r in rs]
        return f"{statistics.mean(xs):.3f} ± {statistics.stdev(xs):.3f}" if len(xs) > 1 \
            else f"{xs[0]:.3f} (n=1)"

    print(f"\n{'variant':<16}{'params':>11}{'mAP50':>17}{'mAP50-95':>17}{'P':>8}{'R':>8}{'min':>7}")
    for v in args.variants:
        rs = [r for r in rows if r["variant"] == v]
        print(f"{v:<16}{rs[0]['params']:>11,}{agg(rs, 'mAP50'):>17}{agg(rs, 'mAP50_95'):>17}"
              f"{statistics.mean(r['precision'] for r in rs):>8.3f}"
              f"{statistics.mean(r['recall'] for r in rs):>8.3f}"
              f"{sum(r['train_min'] for r in rs):>7.0f}")
    print(f"\nresults -> {out / 'results.csv'}")


if __name__ == "__main__":
    main()
