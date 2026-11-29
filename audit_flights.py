"""Per-group environment audit - evidence for pin/keep decisions that does NOT
look at model scores. Everything measured here could have been measured before
training a single epoch, which is exactly what makes it a defensible criterion.

  boxes/img   herd density        - rescue ops see 1-2 deer, not a herd
  box_px      apparent deer size  - altitude proxy: smaller = flown higher
  img_mean    scene brightness    - hot field / hot canopy
  contrast    mean(inside GT boxes) - mean(outside), in 0-255 units
              = thermal separability. Near zero means the deer do not stand
              out from the background at all, whatever the model does.
"""
import json, collections, re
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).parent / "dataset"
PINNED = set(json.load(open(ROOT / "split_manifest.json"))["force_train_groups"])

def group(name):
    """Map an image file name to its source recording (video or flight).

    Args:
        name (str): Image file name.

    Returns:
        str: The group key: the name without extension, Roboflow suffix and
        frame number; all vlcsnap images form one group.
    """
    s = re.sub(r'\.(jpg|png)$', '', name, flags=re.I)
    s = re.sub(r'_(jpg|png)\.rf\.[A-Za-z0-9]+$', '', s)
    if s.startswith('vlcsnap'):
        return 'vlcsnap-2022-12-09'
    return re.sub(r'-\d+$', '', s)

stats = collections.defaultdict(lambda: dict(split=set(), imgs=0, boxes=0,
                                             px=[], mean=[], contrast=[]))
for split in ("train", "val", "test"):
    for img_path in sorted((ROOT / split / "images").iterdir()):
        g = group(img_path.name)
        st = stats[g]; st["split"].add(split); st["imgs"] += 1

        lab = ROOT / split / "labels" / (img_path.stem + ".txt")
        boxes = [list(map(float, l.split()[1:5]))
                 for l in lab.read_text().splitlines() if l.split()] if lab.exists() else []
        st["boxes"] += len(boxes)

        im = Image.open(img_path).convert("L")
        im.thumbnail((512, 512))                 # stats only - full res is unnecessary
        a = np.asarray(im, dtype=np.float32)
        H, W = a.shape
        st["mean"].append(a.mean())
        if not boxes:
            continue

        mask = np.zeros((H, W), bool)
        for cx, cy, bw, bh in boxes:
            x0, x1 = int((cx - bw / 2) * W), int(np.ceil((cx + bw / 2) * W))
            y0, y1 = int((cy - bh / 2) * H), int(np.ceil((cy + bh / 2) * H))
            mask[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)] = True
            st["px"].append(np.sqrt(bw * bh) * 640)     # size normalised to imgsz 640
        if mask.any() and not mask.all():
            st["contrast"].append(a[mask].mean() - a[~mask].mean())

rows = []
for g, st in stats.items():
    rows.append((g, "+".join(sorted(st["split"])), "PIN" if g in PINNED else "",
                 st["imgs"], st["boxes"] / max(st["imgs"], 1),
                 float(np.median(st["px"])) if st["px"] else 0.0,
                 float(np.mean(st["mean"])),
                 float(np.mean(st["contrast"])) if st["contrast"] else 0.0))

print(f"{'group':<24}{'split':<12}{'pin':<5}{'imgs':>5}{'box/img':>9}{'box_px':>8}{'img_mean':>10}{'contrast':>10}")
for r in sorted(rows, key=lambda r: r[7]):        # sorted by thermal contrast
    print(f"{r[0][:24]:<24}{r[1]:<12}{r[2]:<5}{r[3]:>5}{r[4]:>9.2f}{r[5]:>8.1f}{r[6]:>10.1f}{r[7]:>10.1f}")

with open(Path(__file__).parent / "flight_audit.csv", "w", newline="") as f:
    import csv
    w = csv.writer(f)
    w.writerow(["group", "split", "pinned", "imgs", "boxes_per_img", "box_px", "img_mean", "contrast"])
    w.writerows(sorted(rows, key=lambda r: r[7]))
