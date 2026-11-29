# UltraThermalDroneDeerDetector — YOLO26 comparison models

Comparison side of the project *KI-gestützte Erkennung von Wildtieren in
Wärmebildern von Drohnen* (MLDL, TH Köln): what does a deer detector built from
scratch by a student achieve compared with company-built Ultralytics models?
The from-scratch detector lives in the companion repository
[**ThermalDroneDeerDetector**](https://github.com/prometheuslucas/ThermalDroneDeerDetector); this repository trains Ultralytics YOLO26
(Jocher et al., 2026) on exactly the same split and dumps its predictions, so
that both are scored by one shared scorer (`compare_predictions.py` there).
Same data, same split, 7 seeds each, every model at its own best threshold. Method, data and results are described in
the project documentation, which is submitted separately.

## Models

| Run name | Weights | Start |
|---|---|---|
| `A_seed<s>` | `yolo26n.pt` | pretrained on COCO (Lin et al., 2014) |
| `B_seed<s>` | `yolo26n.yaml` | random initialisation, same no-pretraining constraint as the detector |
| `C_seed<s>` | `yolo26s.pt` | pretrained on COCO, larger model |

Seven seeds per model (7, 13, 42, 64, 67, 83, 101). Image size 640, batch 12,
patience 12, at most 100 epochs (300 for B); Ultralytics defaults otherwise.

## Setup

```bash
pip install -r requirements-server.txt   # GPU server (CUDA 12.6 build of torch)
pip install -r requirements-local.txt    # laptop, CPU only
```

`ultralytics` is pinned to 8.4.128 in both files.

## Data

The dataset is not included. The hand-audited dataset is published separately
on Hugging Face as [**Thermal Drone Deer (hand-audited)**](https://huggingface.co/datasets/prometheuslucas/ThermalDroneDeer), already split and
with single-class labels; it is the split exported by the companion repository
(`scripts/export_for_ultralytics.py`).
`prepare_labels.py` applies the single-class policy (deer and roe deer become
class 0, persons are dropped) if the labels still carry the original classes.
The data sources are listed in the companion repository.

## Paths to set

The repository contains no machine-specific paths. Before the first run, fill in:

| File | Setting | Value |
|---|---|---|
| `data.yaml` | `path:` (now `REPLACE_WITH_DATASET_PATH`) | Absolute path to the exported dataset, the folder that holds `train/`, `val/` and `test/` |

Every script checks this first (`data_path.py`) and stops with a message if
the placeholder is still there, the path is relative (Ultralytics would look
in its own datasets folder instead) or a split's `images/` folder is missing.
`prepare_labels.py` and `audit_flights.py` expect the dataset in `dataset/`
inside this repository.

## Workflow

1. **Train** one seed per call:
   ```bash
   python train_ultras_pretrained.py <seed>            # A
   python train_ultras_random_initialisation.py <seed> # B
   python train_ultras_pretrained_small.py <seed>      # C
   ```
2. **Evaluate** a run on the test split with the detector's matching
   (max-F1 operating point, greedy matching at IoU 0.5, per-group table):
   `python evaluate.py A_seed7`
3. **Export predictions** for the shared scorer (0.05 confidence floor):
   `python export_predictions.py A_seed7 yolo26n-pretrained`
   → `predictions/preds_yolo26n-pretrained_seed7.json`

Other files:

| File | Purpose |
|---|---|
| `train_yolo.py` | First version: all variants and seeds in one loop (not used for the reported runs) |
| `evaluate_ultras.py` | Ultralytics' own test-split validation, as a cross-check |
| `data_path.py` | Checks the dataset path in `data.yaml` before any script uses it |
| `audit_flights.py` | Per-flight statistics (deer per image, deer size, brightness, thermal contrast) measured before training; writes `flight_audit.csv` |

## Sources

- Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). *Ultralytics YOLO26: Unified real-time end-to-end vision models* (arXiv:2606.03748). arXiv. https://doi.org/10.48550/arXiv.2606.03748
- Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. In *Computer Vision – ECCV 2014* (pp. 740–755). Springer. https://doi.org/10.1007/978-3-319-10602-1_48
