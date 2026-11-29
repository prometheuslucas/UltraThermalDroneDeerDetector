from pathlib import Path
from ultralytics import YOLO
import sys

from data_path import check_data_yaml

ROOT = Path(__file__).resolve().parent
run = sys.argv[1]
check_data_yaml()
best = ROOT / "runs" / "detect" / "runs" / run / "weights" / "best.pt"
if best.exists():
    metrics = YOLO(best).val(
        data = ROOT / "data.yaml",
        split = "test",
        imgsz = 640,
        save_json = True,
    )

    print(f"mAP50: {metrics.box.map50:.4f} \n"
          f"mAP50_95: {metrics.box.map:.4f} \n"
          f"precision: {metrics.box.mp:.4f} \n"
          f"recall: {metrics.box.mr:.4f} \n"
          # f"per image metrics: {metrics.box.image_metrics} \n"
          f"predictions saved to: {metrics.save_dir} \n")
else:
    print(f"best.pt not found for run {run}")




