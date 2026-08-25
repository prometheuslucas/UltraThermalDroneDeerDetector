"""Apply the single-class policy to a copy of the dataset. Never edits the source.

The labels in dataset/ still carry the original 3 classes:
    0 = deer      (4319 boxes)  -> keep as 0
    1 = Person    (  19 boxes)  -> drop
    2 = roe-deer  ( 244 boxes)  -> merge into 0
Ultralytics hard-errors on a class id >= nc, so this must run before training.

Split membership is copied verbatim - nothing is re-split, re-shuffled or moved.
Images are symlinked (one link per split) so no pixels are duplicated on disk.
"""
import os, shutil
from pathlib import Path

REMAP = {0: 0, 2: 0}          # 1 (Person) is absent -> dropped
ROOT = Path(__file__).parent
SRC, DST = ROOT / "dataset", ROOT / "dataset_1class"

for split in ("train", "val", "test"):
    (DST / split / "labels").mkdir(parents=True, exist_ok=True)
    kept = dropped = 0

    for txt in sorted((SRC / split / "labels").glob("*.txt")):
        lines = []
        for line in txt.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            cls = int(parts[0])
            if cls in REMAP:
                lines.append(" ".join([str(REMAP[cls])] + parts[1:]))
                kept += 1
            else:
                dropped += 1
        # an empty file is a background image - Ultralytics wants it kept, not deleted
        (DST / split / "labels" / txt.name).write_text("\n".join(lines) + ("\n" if lines else ""))

    # one symlink per split rather than 1500 file copies; fall back to a copy
    # on filesystems that refuse links (e.g. Windows without developer mode)
    link, target = DST / split / "images", (SRC / split / "images").resolve()
    if not link.exists():
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError:
            shutil.copytree(target, link)

    print(f"{split:5}: {kept:5} boxes kept, {dropped:3} Person boxes dropped, "
          f"{len(list((DST / split / 'labels').glob('*.txt')))} label files")
