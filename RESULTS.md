# Results — Ultralytics baseline and the BAMBI Frames data-scale experiment

Everything measured on this side of the project, with the caveats needed to read each
number. Written 2026-10-19.

Related files in this repo: `SETUP.md` (server/environment), `ULTRALYTICS_NOTES.md`
(Ultralytics API and gotchas), `SPLITTER_RULE_HANDOFF.md` and
`EVALUATOR_INGEST_HANDOFF.md` (specs handed to the detector project).
The detector project's own `REPORT.md` §4 holds the audited-split comparison;
its `HANDOFF.md` holds the task definition. Both live in the other repo.

---

## 1. The two datasets

**Audited split** (hand-curated, the project's own): train 1,434 / val 318 / test 196,
225 GT boxes in test, ~19% background in train. All 225 test positives come from 7 BAMBI
flights; the non-BAMBI sources (vlcsnap, YouTube, DJI) contribute background frames only.

**BAMBI Frames** (Roboflow fork of `bambi-wrezq/bambi_detect`, 19,252 frames, 223 flights):
train 14,162 / val 2,995 / test 2,095, 2,105 GT boxes in test. Background share
50% / 61% / 51%. Split built on the laptop, shipped by `tar | ssh`. No flight spans two
splits. The pin rule ran: 30 flights forced to train (25 for density >=5 boxes/frame,
5 for negative target-background contrast; flight229 for both), with flight161 and
flight225 manually exempt, `max_images_per_group: 0`.

Class policy on both: deer = {0, 2}, boar (1) dropped, so boar-only frames become background.

---

## 2. Models and training cost

| model | params | epochs run | best epoch | min/run | total |
|---|---|---|---|---|---|
| A yolo26n.pt (COCO-pretrained) | 2,504,190 | 20-60 | 8-48 (med 29) | 186 | 21.6 GPU-h |
| B yolo26n.yaml (random init) | 2,504,190 | 42-97 | 30-85 (med 57) | 307 | 35.8 GPU-h |
| C yolo26s.pt (COCO-pretrained) | 9,948,638 | 36-61 | 24-49 (med 32) | 313 | 36.5 GPU-h |
| the detector (for reference) | 1,868,039 | 32-83 | 20-71 | — | — |

7 seeds each (7 13 42 64 67 83 101), batch 12, workers 2, imgsz 640, patience 12,
epochs 100 (B: 300). No run reached its epoch cap, so every model converged under its own
early-stopping rule. Val mAP50 at the best epoch: A 0.8667 ± 0.0242, B 0.8517 ± 0.0113,
C 0.8591 ± 0.0104.

Patience 12 was chosen after replaying the audited runs: it would have changed the selected
checkpoint in only 2 of 7 B runs, at a cost of 0.007 val mAP50.

---

## 3. The complete comparison

AP@0.50, BAMBI test set, one scorer throughout. *Italic* = leak-inflated: includes the
7 flights the audited models trained on, which carry 1,713 of the 2,105 test boxes.

| model | trained on | n | AP50 full | AP50 clean-22 | AP25 clean-22 | F1 | prec | rec | conf | ceiling | det/img |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A nano pre | BAMBI | 7 | 0.772 ± .029 | 0.571 ± .130 | 0.571 ± .130 | 0.579 | 0.568 | 0.597 | 0.61 | 0.863 | 1.1 |
| B nano scratch | BAMBI | 7 | 0.788 ± .021 | 0.597 ± .082 | 0.597 ± .082 | 0.617 | 0.567 | 0.685 | 0.67 | 0.922 | 1.2 |
| C small pre | BAMBI | 7 | 0.807 ± .010 | 0.741 ± .034 | 0.741 ± .034 | 0.707 | 0.767 | 0.660 | 0.62 | 0.879 | 0.7 |
| detector | BAMBI | 7 | 0.361 ± .018 | 0.055 ± .007 | 0.060 ± .006 | 0.148 | 0.100 | 0.295 | 0.83 | 0.880 | 293.8 |
| A nano pre | audited | 6 | *0.129 ± .043* | 0.017 ± .012 | 0.036 ± .007 | 0.065 | 0.037 | 0.291 | 0.26 | 0.438 | 5.5 |
| B nano scratch | audited | 7 | *0.179 ± .048* | 0.032 ± .010 | 0.047 ± .012 | 0.090 | 0.052 | 0.341 | 0.29 | 0.671 | 9.1 |
| C small pre | audited | 7 | *0.175 ± .063* | 0.029 ± .011 | 0.043 ± .007 | 0.084 | 0.047 | 0.424 | 0.28 | 0.616 | 6.0 |
| detector | audited | 7 | *0.066 ± .010* | 0.000 | 0.007 ± .001 | 0.003 | 0.003 | 0.020 | 0.68 | 0.168 | 305.3 |

A has 6 seeds: the audited-trained `A_seed7` was excluded by decision after an anomalous
result; it was not retrained to confirm.

For contrast, the audited-split comparison (detector project, REPORT.md §4):
C 0.835 ± 0.036, A 0.834 ± 0.051, B 0.743 ± 0.028, detector 0.581 ± 0.029.

### What the table supports

- **Training data outweighs architecture in effect size.** The detector gains +0.295 AP on
  the full test from changing training set alone (0.066 -> 0.361). No architectural change
  in the project moved anything comparable.
- **With 10x data, pretraining stops mattering.** On the audited split A beat B by +0.090.
  On BAMBI, B ties or beats A. Capacity adds +0.019 (C over B).
- **Within the same training data the architecture ranking holds**: BAMBI-trained YOLO
  0.571-0.741 vs detector 0.055 on clean-22 — same images, same training set, no leak.
- **Recall ceiling is the cleanest discriminator.** BAMBI-trained models reach 0.86-0.92;
  audited-trained YOLOs cap at 0.44-0.67; the audited detector at 0.168 — it never emits a
  box on 83% of these deer at any confidence.
- **AP@0.25 ~= AP@0.50** everywhere, so errors are missed animals, not mislocated boxes.
- Seed spread shrinks with more data (C: ±0.037 audited -> ±0.010 BAMBI full).

When writing the 0.000 cell, always pair it with recall 0.020 and ceiling 0.168, or it reads
as a missing value rather than a measured collapse.

---

## 4. clean-22, and why the leak forces it

7 BAMBI test flights (85, 104, 129, 177, 206, 224, 230) are in the audited train/val and
carry 1,713 of 2,105 test boxes. Excluding them leaves **1,257 images / 392 GT / 22 flights**
that neither family trained on. Exact-duplicate accounting:

- **145 frames are identical** (same flight *and* frame number) between audited train+val
  and the BAMBI test split.
- **125 of the 131** BAMBI-sourced frames in the audited *test* set sit in BAMBI's train/val.
  Only flight120 is clean — 2 images, 2 boxes.

So BAMBI-trained models can never be scored on the audited test set. A number directly
comparable with the detector's 0.581 would require retraining on BAMBI with the audited test
flights excluded.

---

## 5. Diagnostics — what the collapse is not

Run because an 0.02-vs-0.57 gap looked implausible.

- **Not rendering.** On the 145 identical frames the two extractions are effectively the same
  file: 1024x1024, mean intensity 72.2 vs 73.8, mean |pixel difference| 3.2/255.
- **Not annotation style.** Those frames carry 305 boxes (ours) vs 297 (BAMBI), counts agree
  on 92%, and neither side labels an animal the other missed.
- **Not overfitting to the audited set.** The detector *trained on BAMBI* still scores 0.055
  on clean-22, and it never saw audited data.
- **Target size, like for like** (sqrt(w*h) px @640, p10/median/p90):

| set | p10 | median | p90 |
|---|---|---|---|
| audited test, BAMBI flights | 24.7 | 29.4 | 33.0 |
| audited train, BAMBI flights | 20.4 | 27.1 | 34.6 |
| BAMBI train (all) | 14.7 | 21.5 | 28.8 |
| clean-22 | 10.6 | 18.1 | 34.7 |

  The audited **test** set is the outlier — a narrow, large-deer band — not BAMBI.
- **Box inflation.** `evaluate.py`'s own diagnostic: the audited-trained detector draws boxes
  1.43x wide / 1.35x tall versus GT on BAMBI data; the BAMBI-trained one 1.16x / 1.10x. It
  learned on ~27 px deer and is seeing ~18 px ones.

---

## 6. Methodological notes

**Empty frames reveal, they do not bias.** clean-22 is 80% empty, the audited test 33%. A
higher empty share does not handicap a model — it exposes its false-positive rate, and
deployment (a drone over a field before mowing) is mostly empty frames. clean-22 is therefore
the *more* realistic exam and the audited test the optimistic one. It remains a confound only
for the narrow question "does more data help", since the two families met different
background diets (audited ~19%, BAMBI 50%).

**AP across architectures partly measures candidate volume.** At the 0.05 recording floor the
detector emits ~294 detections per image against YOLO's ~1. Global-ranking AP is dominated by
that difference on a sparse test set. Report the best-F1 operating point alongside AP for any
cross-architecture claim.

**Scorer offset.** The standalone scorer used here reads about +0.010 high against the
detector project's evaluator (0.5907 vs 0.581 on the same dumps; recall ceilings matched
exactly). Treat these numbers as provisional until re-scored by `compare_predictions.py`.

---

## 7. Generalisation probe

21 BAMBI-trained models over 642 audited images whose flight/source never appears in BAMBI
Frames (689 GT, 56% empty).

| variant | AP@0.50 | F1 | prec | rec | ceiling | det/img |
|---|---|---|---|---|---|---|
| A | 0.302 ± 0.048 | 0.471 | 0.575 | 0.401 | 0.449 | 1.1 |
| B | 0.282 ± 0.033 | 0.455 | 0.551 | 0.389 | 0.431 | 1.0 |
| C | 0.294 ± 0.017 | 0.476 | 0.581 | 0.406 | 0.436 | 1.0 |

Not memorisation: precision and detection discipline hold on unseen sources. But the recall
ceiling of 0.43-0.45 means they cannot see these targets — median GT 15.9 px, p10 6.2 px,
far below BAMBI's 21.5 median. Pretraining and capacity are irrelevant again, now across
three different test populations.

**One-sided only.** These images are training data for the audited models, so no cross-family
comparison is possible from this probe.

---

## 8. Two extension experiments

**Temporal aggregation** (REPORT.md §8 item 3). Keep a detection only if another lies within
0.05 normalised distance in a frame of the same flight within 30 frame indices. BAMBI-trained
YOLO, full test, F1/precision/recall:

| variant | plain | temporal |
|---|---|---|
| A | 0.755 / 0.774 / 0.739 | 0.724 / 0.774 / 0.681 |
| B | 0.758 / 0.765 / 0.752 | 0.726 / 0.760 / 0.695 |
| C | 0.795 / 0.835 / 0.760 | 0.760 / 0.827 / 0.706 |

Precision unchanged, recall down ~5 points. YOLO's false positives are **spatially persistent
across frames**, not single-frame flicker, so temporal confirmation keeps them and discards
genuine one-off detections. Untested on the detector, whose false positives come from bright
patterned terrain and may behave the same way. BAMBI's frame sampling is irregular (gaps
1-30), so "consecutive" is approximate.

**Hotspot pre-filter.** Per frame, the strongest deer-sized bright spot: 28 px inner window
against an 84 px surround at 1024 px, stride 14, max over the frame, all 2,095 test frames.
Scores in `hotspot_scores.json`.

Pooled it fails — frames with deer median 77.6, empty frames 74.9; keeping 95% of deer frames
also keeps 93% of empty ones. **Per flight it often works**: 7 of 13 flights reach AUC >= 0.80
(flight177 1.00, flight237 0.98, flight129 0.98, flight104 0.94), median AUC 0.80. But 3
flights are at or below chance and flight349 is **inverted** (0.29 — background hotter than
the deer).

So a fixed global threshold cannot work, because scene temperature ranges differ; per-flight
or adaptive calibration could, which is realistic in deployment (one field, one flight). It
would be a **compute-saving** filter (skip inference on empty frames, relevant on Jetson),
not an accuracy filter, and it must detect the inverted-contrast regime and disable itself.
Most flights contribute only ~10 empty frames, so single-flight AUCs are noisy.

---

## 9. evaluate.py performance (detector project)

Seven seeds in parallel with default threading ran **>3 hours with zero output**. The same
script run sequentially on 1 October took **~25 minutes per seed** (directory birth 14:47:05
to `preds.json` creation 15:11:11).

Cause: torch defaults to one thread per core (44 here). Seven processes x 44 threads burned
**129 core-hours in 2.94 h wall**, mostly OpenMP barrier spinning on tiny tensors. `py-spy
dump` showed every process inside `non_maximum_suppression` (`training/metrics.py:89-90`)
called from `evaluate.py:198`, advancing but slowly, RSS flat.

**Fix that worked, no code change:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OPENBLAS_NUM_THREADS=1`. CPU time then tracks wall-clock ~1:1 and all 7 seeds completed.

**Speed-up plan (proposed, not implemented, all result-identical):**

1. Pin threads to 1 (above).
2. **Spatial bucketing in NMS** — the main fix. The centre-distance rule is local (0.05
   normalised, ~51 px at 1024). Bucket candidates into cells that size and compare a kept box
   only against its own bucket plus the 8 neighbours; anything further fails both criteria by
   construction. With ~18,000 candidates per image that is ~400 comparisons instead of 18,000
   per iteration, bit-identical output.
3. Single-pass threshold sweep, if the max-F1 sweep re-matches per threshold.
4. Batch the forward pass (minor — the GPU sat at 0% throughout; never the bottleneck).

**Rejected deliberately:** capping candidates with top-k before NMS. It would break
comparability with every dump recorded at the 0.05 floor and discard the tail that gives the
0.83 recall ceiling. Ultralytics is fast partly because `max_det=300` makes exactly that trade.

**Acceptance test** for any change: re-run the old 196-image test set with a known checkpoint
and confirm the dump is byte-identical.

---

## 10. Artefacts (laptop, none in git)

| what | where |
|---|---|
| 21 YOLO BAMBI runs + dumps + logs | `PycharmProjects/Bambi big dataset/server_runs_ultras_bambi/` |
| detector BAMBI runs, results, logs | `PycharmProjects/Bambi big dataset/server_runs_deers_bambi/` |
| audited detector on BAMBI (7 dumps) | `PycharmProjects/Bambi big dataset/detector_audtrained_on_bambi/` |
| audited YOLO on BAMBI (20 dumps) | `PycharmProjects/predictions_audtrained_on_bambi/` |
| generalisation probe (21 dumps + script) | `PycharmProjects/Bambi big dataset/probe_bambi_models_on_audited_sources/` |
| audited-split runs and dumps | `server_runs_ultras/`, `predictions/` (this repo, gitignored) |

Server: `~/ultras` (YOLO side), `~/deers` (detector). The audited YOLO weights were deleted
from the server and re-uploaded as `old_runs/<run>_aud/` for the cross-evaluation.

---

## 11. Open

- These numbers come from the standalone scorer. Re-score every dump with the detector
  project's `compare_predictions.py` for the report.
- Nothing here is in the detector project's `REPORT.md`. Its §9 talking points still state
  the audited-only headline (pretraining +0.09, capacity nothing), which BAMBI contradicts —
  one reconciling sentence is needed if BAMBI is presented.
- The `PAPERS` cell in `notebooks/05_model_comparison.ipynb` is still scaffolding.
- Temporal aggregation untested on the detector.
- NMS bucketing not implemented.
