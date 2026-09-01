# Ultralytics API notes — enough to write the baseline yourself

Everything you need is three calls: `YOLO(...)`, `.train(...)`, `.val(...)`.
Defaults below are verified against the current docs.

## 1. Loading a model — this one line is variant A vs variant B

```python
from ultralytics import YOLO

model = YOLO("yolo26n.pt")     # A: COCO-pretrained. Downloads the weights on first use.
model = YOLO("yolo26n.yaml")   # B: builds the same architecture, RANDOM INIT. No download.
```

`.pt` = weights. `.yaml` = architecture only. That is the whole apples-to-apples
distinction — same graph, same recipe, different starting point.

Belt-and-braces for B: also pass `pretrained=False` to `.train()`. Loading from
`.yaml` is already random-init, but the explicit flag makes the intent
unarguable when your professor reads the code.

**Parameter count** (you need this for the results table):

```python
n_params = sum(p.numel() for p in model.model.parameters())
model.info()   # also prints layers / params / GFLOPs
```

Read it *before* `.train()` — afterwards the model has been moved and wrapped.

## 2. Training

```python
results = model.train(
    data="data.yaml",     # your dataset config
    epochs=50,
    imgsz=640,
    batch=16,
    seed=s,               # the only thing that changes between your 7 runs
    device=0,             # index WITHIN CUDA_VISIBLE_DEVICES, so 0 is normal
    project="runs", name=f"B_seed{s}", exist_ok=True,
    pretrained=False,     # A: True   B: False
)
```

Arguments worth knowing about, with their defaults:

| arg | default | why you care |
|-----|---------|--------------|
| `seed` | `0` | your 7-seed spread |
| `deterministic` | `True` | already on — good, leave it |
| `patience` | `100` | early stop after N epochs with no val improvement |
| `close_mosaic` | `10` | disables mosaic for the last N epochs |
| `amp` | `True` | mixed precision; fine on P100 (full-rate FP16) |
| `val` | `True` | validates each epoch, drives `best.pt` |
| `plots` | `True` | set `False` for speed on 14 runs |
| `optimizer` | `'auto'` | picks optimiser + LR for you |
| `lr0` | `0.01` | left alone — "out of the box" is the point |
| `workers` | `8` | lower it if the shared box is busy |
| `cache` | `False` | `'disk'` speeds up epochs; costs disk |

Leave the augmentation and LR defaults alone. Your report's claim is
"what Ultralytics gives you out of the box", and tuning would weaken it.

## 3. Evaluating on TEST

Training ends by validating on the `val:` split. That is *not* your headline
number — you need `test`, explicitly:

```python
from pathlib import Path
best = Path(model.trainer.save_dir) / "weights" / "best.pt"

m = YOLO(best).val(
    data="data.yaml",
    split="test",         # DEFAULT IS "val" — forgetting this silently reports the wrong split
    imgsz=640,
    save_json=True,       # per-image predictions -> predictions.json, for your own evaluator
)
```

Reloading `best.pt` by hand is optional (training leaves the best weights in the
model) but makes it explicit that you are reporting the val-selected checkpoint.

### Getting the numbers out

```python
m.box.map50    # mAP@0.5      <- compare with your AP@0.50
m.box.map      # mAP@0.5:0.95
m.box.mp       # mean precision at best-F1 confidence
m.box.mr       # mean recall at best-F1 confidence
m.box.map75    # mAP@0.75
m.box.maps     # per-class mAP50-95 (length 1 here)
m.box.image_metrics  # per-image P / R / F1 / TP / FP / FN
```

Two caveats for the methodology section of your report:

- `mp` / `mr` are taken at the **best-F1 confidence**, not a fixed operating
  point. They are not comparable to your P=0.61 / R=0.46 at conf 0.77.
- `map50` is COCO-style 101-point interpolated. Report it as Ultralytics' own
  metric, and don't call a sub-0.02 difference decisive.

`predictions.json` is the bridge: re-score it with your own evaluator and you
get a genuinely like-for-like AP@0.5.

## 4. Gotchas that would silently ruin the comparison

1. **`split="test"` in `.val()`.** Default is `val`. Easiest mistake to make.
2. **Use an absolute `path:` in data.yaml.** A relative one is resolved against
   Ultralytics' `datasets_dir` setting (default `~/datasets`), not against the
   yaml file. Check with `yolo settings`. This is the most common way to
   silently train on the wrong data, or on nothing at all.
3. **Never hand Ultralytics a bare directory** — it can auto-split. A `data.yaml`
   with explicit `train:` / `val:` / `test:` entries always wins.
4. **Labels are found by swapping the last `/images/` for `/labels/`.** So
   `<split>/images/` + `<split>/labels/` works; anything else silently finds
   zero labels and trains on an empty target set.
5. **Empty `.txt` files are background images and must be kept**, not deleted.
   A missing `.txt` is also treated as background.
6. **Read params before `.train()`.**
7. **`device=0` means the first *visible* GPU**, so it stays 0 no matter which
   physical card `CUDA_VISIBLE_DEVICES` selected.
8. **Variant A downloads `yolo26n.pt` on first use.** If the server blocks
   outbound traffic, fetch it on the laptop and `scp` it across. Variant B needs
   no download — `.yaml` is shipped inside the package.

## 5. Shape of the loop

Two nested loops over variants and seeds, one row appended per run, then mean
and stdev per variant at the end. `statistics.mean` / `statistics.stdev` from
the standard library are enough — `stdev` needs n>=2, so guard for n=1.

Collect per run: variant, seed, params, mAP50, mAP50-95, precision, recall,
wall-clock minutes (`time.time()` around `.train()`).

## 6. Recipe alignment with the hand-written detector

The detector's `config_server.yaml` and the Ultralytics defaults line up more
closely than expected. Worth stating in the report, since it narrows what the
A/B difference can be attributed to.

| detector setting | Ultralytics | verdict |
|---|---|---|
| `epochs: 100` | `epochs=100` | match |
| `patience: 12` | `patience=12` | match |
| `early_stop_metric: ap` | fitness = `0.1*mAP50 + 0.9*mAP50-95` | close, see below |
| `use_ema: true`, decay 0.999 | EMA on by default | match |
| `val_max_detections: 300` | `max_det=300` | match |
| `batch_size: 12` | default 16 | pick one, use it for BOTH variants |
| `deterministic: false` | `deterministic=True` | Ultralytics is stricter |
| `seed: 42` | `seed=` per run | arbitrary; only the count matters |

**The early-stopping caveat.** Ultralytics does stop on an AP-based quantity, not
on loss - but its fitness is weighted 0.9 toward mAP50-95, whereas the detector
stops on AP@0.5. So the two are stopping on related but not identical signals.
One sentence in the methodology section covers it.

**Batch size.** The detector uses 12 because larger batches hit OOM on these
P100s. Ultralytics' default is 16. Either is defensible; 64 is not - it risks
OOM on the same hardware and is a deliberate departure from the out-of-the-box
defaults the comparison is supposed to measure. Whatever is chosen must be
identical across variants A and B, since it also changes the auto-scaled LR.
