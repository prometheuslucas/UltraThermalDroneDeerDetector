from ultralytics import YOLO

model = YOLO("yolo26n.pt")

model.info()

results = model.train(
    data= "data.yaml",
    epochs = 100,
    imgsz = 640,
    batch = 12,
    seed = 7,
    device = 0,
    patience = 12,
    project = "runs", name = "A_seed7", exist_ok = True,
    pretrained = True
)


