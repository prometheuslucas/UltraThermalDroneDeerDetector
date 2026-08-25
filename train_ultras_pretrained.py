from ultralytics import YOLO

model = YOLO("yolo26n.pt")

n_parameters  = sum(p.numel() for p in model.model.parameters())
model.info()

results = model.train(
    data= "data.yaml",
    epochs = 100,
    imgsz = 640,
    batch = 64,
    seed = 7,
    device = 0,


