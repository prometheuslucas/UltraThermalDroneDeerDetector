import sys
from pathlib import Path
from ultralytics import YOLO

from data_path import check_data_yaml

check_data_yaml()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
model = YOLO("yolo26n.pt")
ROOT = Path(__file__).resolve().parent

model.info()

results = model.train(
    data= ROOT / "data.yaml",
    exist_ok = False,
    workers = 2,
    epochs = 100,
    imgsz = 640,
    batch = 12,
    seed = seed,
    patience = 12,
    project = "runs", name = f"A_seed{seed}",
    pretrained = True
)


