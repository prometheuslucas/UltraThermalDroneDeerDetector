# YOLO26 baseline — server setup (8× Tesla P100, sm_60)

## 1. The rule: the CUDA line matters, not the torch version

Pascal was never dropped by torch *version*. It was dropped from the **CUDA 13.x
build line**. From PyTorch's own build config (`.ci/manywheel/build_env_setup.py`,
`TORCH_CUDA_ARCH_LIST_TABLE`):

| CUDA line | x86_64 arch list | sm_60? |
|-----------|------------------|--------|
| **12.6**  | 50, 60, 70, 75, 80, 86, 90 | **yes** |
| 13.0 / 13.2 / 13.4 | 75, 80, 86, 90, 100, 120 | no |

So you do **not** need an old torch. `cu126` wheels are still built for the
current release, and they still carry `sm_60`. Verified available for cp310:

- `torch` on cu126: 2.6.0 … 2.9.1, 2.10.0, 2.11.0, 2.12.x, **2.13.0**
- `torchvision` on cu126: 0.21.0 … 0.27.x, **0.28.0**

**torch 2.13.0 + cu126 was the right call.** Keep it.

The trap is that a bare `pip install torch` resolves to the newest CUDA line
(13.x), which has no `sm_60` — `cuda.is_available()` still returns `True` and
every kernel then dies with *no kernel image is available for execution on the
device*. Always pass the cu126 index URL explicitly.

## 2. Route A: fresh separate venv (clean-room; NOT what this server uses — see 2b)

The pins live in `requirements-server.txt` — that file is the single source of
truth, and it carries the reasoning as comments so nobody relaxes `+cu126` later.

```bash
python3.10 -m venv ~/venvs/yolo26 && source ~/venvs/yolo26/bin/activate
pip install -U pip

# Uninstall first: pip treats a wrong-but-present build as "already satisfied"
# and will silently keep it.
pip uninstall -y torch torchvision
pip install -r requirements-server.txt
```

Installing torch and ultralytics in one resolve means ultralytics cannot drag
torch onto another CUDA line afterwards. Verify anyway:

```bash
python -c "import torch, ultralytics; print(torch.__version__, ultralytics.__version__); print(torch.cuda.get_arch_list())"
```

Expect `2.13.0+cu126`, `8.4.128`, and `sm_60` in the arch list. If
`torch.__version__` does not end in `+cu126`, something overrode the pin —
re-run the install before going any further.

Finally, a real kernel launch — `is_available()` lies, so actually compute something:

```bash
CUDA_VISIBLE_DEVICES=1 python -c "import torch; x=torch.randn(64,64,device='cuda'); print((x@x).sum().item())"
```

## 2b. Which install route was actually used

Two routes exist. **The one taken was B.**

**A - clean separate venv** (`requirements-server.txt`). The right answer for
anyone starting fresh with disk to spare. Not used here: the home quota could not
hold a second ~6 GB copy of torch and the CUDA libraries, and the 843 MB torch
wheel kept failing mid-download.

**B - share the detector's venv** (`deer_env`), which already had the correct
`torch 2.13.0+cu126`. Ultralytics only needs `torch>=1.8.0`, so nothing had to
move. A constraints file keeps pip from touching what matters:

```bash
printf 'torch==2.13.0+cu126
torchvision==0.28.0+cu126
numpy==1.26.4
' > ~/torch-pins.txt
pip install --dry-run -c ~/torch-pins.txt ultralytics==8.4.128   # inspect first
pip freeze > ~/detector-venv-backup.txt
pip install --no-cache-dir -c ~/torch-pins.txt ultralytics==8.4.128
pip check
```

The **numpy pin is the important one**: pip wanted 1.26.4 -> 2.2.6, a major
release with a changed C ABI, inside the venv the hand-written detector runs in.
`-c` is a *constraints* file - it caps versions without installing anything.

`requirements-server.txt` is kept as the clean-room recipe, but is NOT what this
server runs. Route B is specific to a shared, quota-limited account.

## 3. Pick a free GPU

All eight are P100-PCIE-16GB (sm_60). As of your last check GPU 0 was busy
(13 GB, 99%) and 1-7 were idle. Re-check before launching — it is a shared box:

```bash
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv
```

`CUDA_VISIBLE_DEVICES=1` makes GPU 1 the only visible card, so inside Python it
is `device=0`. That indirection is deliberate: your script never hardcodes a
physical card.

## 4. Smoke test BEFORE the real runs

One epoch, ~1 minute. Proves four things at once: sm_60 kernels actually fire,
`data.yaml` resolves, labels are found, and YOLO26 runs on this torch. Do not
skip it and then lose 12 hours to a typo.

```bash
CUDA_VISIBLE_DEVICES=3 python -c "
from ultralytics import YOLO
YOLO('yolo26n.yaml').train(data='data.yaml', epochs=1, imgsz=640, batch=8,
                           device=0, project='smoke', name='t', exist_ok=True)
"
```

Uses `.yaml`, so it needs no weight download. Check the log shows
**train=1435, val=318** images found — if it says 0, your `path:` is wrong
(see gotcha 2 in ULTRALYTICS_NOTES.md).

## 5. Run detached

```bash
CUDA_VISIBLE_DEVICES=3 nohup python -u train_yolo.py > yolo.log 2>&1 &
disown
tail -f yolo.log
```

## 6. If things go wrong

- **`no kernel image is available`** — you are on a CUDA 13.x build. Reinstall
  from the cu126 index (step 2) and confirm `+cu126` in `torch.__version__`.
- **YOLO26 errors on cu126** — unlikely, since 2.13.0 is current, but if some op
  is missing: fall back to `yolo11n`/`yolo11s` and say so in the report. The
  A-vs-B comparison stays valid either way. Colab's T4 is the other option.
- **AMP check fails or hangs** — P100 has full-rate FP16 so AMP normally works;
  if not, pass `amp=False` to `.train()`.
- **`yolo26n.pt` download blocked** — fetch it on the laptop, `scp` it over.
  Variant B needs no download.
- **OOM** — drop batch 16 to 8. Keep it identical across variants.
