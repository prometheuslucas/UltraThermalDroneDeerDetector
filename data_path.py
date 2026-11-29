"""Check that data.yaml points at the dataset before any script uses it.

data.yaml ships with a placeholder instead of a machine-specific path. Every
script calls check_data_yaml() first, so a missing or wrong path stops with
one clear message instead of an Ultralytics error deep inside training (a
relative or wrong path can also make Ultralytics look in its own datasets
folder and find nothing).
"""
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"
PLACEHOLDER = "REPLACE_WITH_DATASET_PATH"


def check_data_yaml(data_yaml=DATA_YAML):
    """Load data.yaml and check that its dataset folders exist.

    Args:
        data_yaml (Path): The dataset config to check.

    Returns:
        dict: The parsed config.

    Raises:
        SystemExit: If `path:` is still the placeholder, is not absolute, or a
            split's image folder does not exist.
    """
    cfg = yaml.safe_load(Path(data_yaml).read_text(encoding="utf-8"))
    root = str(cfg.get("path") or "")
    hint = f"Set 'path:' in {Path(data_yaml).name} to the dataset folder (see README, 'Paths to set')."
    if not root or PLACEHOLDER in root:
        sys.exit(f"{hint}\n  It is still the placeholder.")
    if not Path(root).is_absolute():
        sys.exit(f"{hint}\n  Use an absolute path; Ultralytics resolves a relative one "
                 f"against its own datasets folder. Now: {root}")
    missing = [f"{split}: {Path(root) / cfg[split]}" for split in ("train", "val", "test")
               if not (Path(root) / cfg[split]).is_dir()]
    if missing:
        sys.exit(f"{hint}\n  Missing image folders:\n    " + "\n    ".join(missing))
    return cfg
