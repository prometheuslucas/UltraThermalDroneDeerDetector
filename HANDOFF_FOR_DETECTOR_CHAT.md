# Master handoff — Ultralytics side → detector project

For the assistant finishing this project in the detector repo. Self-contained on
**results and decisions**; everything else is referenced, not repeated.

## Do not repeat — read these instead

In the **detector repo** (you have them):

| file | what it already covers |
|---|---|
| `HANDOFF.md` | task definition, BAMBI Frames provenance and class ids, `config_bambi_frames.yaml` rules, the `--skip-split` trap, course constraints, user preferences, "Things that WILL bite you", standard workflows, TODO |
| `HANDOFF.md` addendum 2026-10-17 | training launched, GPU 0 ECC fault, `~/deer_env/bin/python` requirement, `evaluate.py` GPU + `--no-annotated`, the evaluation command, disk cleanup, planned config cleanup |
| `REPORT.md` §4 | the audited-split comparison (detector 0.581 ± 0.029, YOLO B 0.743, A 0.834, C 0.835) |
| `REPORT.md` §5, §7, §8, §9 | negative results, caveats, extension list, talking points |
| `ULTRALYTICS_HANDOFF.md` | the original brief, `extract_group_key`, per-group table spec, dump format addendum |

In the **Ultralytics repo** (`Code/Ultralytics Projects/Ultra Thermal Drone Deer Detector/`):

| file | what it covers |
|---|---|
| `RESULTS.md` | the long form of sections 2–6 below, with full tables |
| `SETUP.md` | server environment, cu126/sm_60 pinning, GPU selection |
| `ULTRALYTICS_NOTES.md` | Ultralytics API, arguments, the six gotchas |
| `SPLITTER_RULE_HANDOFF.md` | the density/contrast pin rule spec (implemented) |
| `EVALUATOR_INGEST_HANDOFF.md` | COCO `predictions.json` ingestion spec |

---

## 1. Status in one paragraph

The teacher's data-scale experiment is **done and scored**: three Ultralytics variants and
the detector, each 7 seeds, trained on BAMBI Frames and on the audited split, all evaluated
on the BAMBI test set by one scorer. The 2×2 is complete. **None of it is in `REPORT.md`**,
the `PAPERS` cell is still scaffolding, and no slides exist. Presentation is Thursday.

## 2. The headline numbers

AP@0.50, BAMBI test. *Italic* = leak-inflated (contains the 7 flights the audited models
trained on — 1,713 of 2,105 boxes).

| model | trained on | n | AP50 full | AP50 clean-22 | F1 | prec | rec | ceiling | det/img |
|---|---|---|---|---|---|---|---|---|---|
| A nano pre | BAMBI | 7 | 0.772 ± .029 | 0.571 ± .130 | 0.579 | 0.568 | 0.597 | 0.863 | 1.1 |
| B nano scratch | BAMBI | 7 | 0.788 ± .021 | 0.597 ± .082 | 0.617 | 0.567 | 0.685 | 0.922 | 1.2 |
| C small pre | BAMBI | 7 | 0.807 ± .010 | 0.741 ± .034 | 0.707 | 0.767 | 0.660 | 0.879 | 0.7 |
| detector | BAMBI | 7 | 0.361 ± .018 | 0.055 ± .007 | 0.148 | 0.100 | 0.295 | 0.880 | 293.8 |
| A nano pre | audited | 6 | *0.129 ± .043* | 0.017 ± .012 | 0.065 | 0.037 | 0.291 | 0.438 | 5.5 |
| B nano scratch | audited | 7 | *0.179 ± .048* | 0.032 ± .010 | 0.090 | 0.052 | 0.341 | 0.671 | 9.1 |
| C small pre | audited | 7 | *0.175 ± .063* | 0.029 ± .011 | 0.084 | 0.047 | 0.424 | 0.616 | 6.0 |
| detector | audited | 7 | *0.066 ± .010* | 0.000 | 0.003 | 0.003 | 0.020 | 0.168 | 305.3 |

AP@0.25 on clean-22 ≈ AP@0.50 for every row (e.g. A 0.571 vs 0.571), so the errors are
missed animals, not mislocated boxes. Audited-trained A is 6 seeds: `A_seed7` was excluded
by decision after an anomalous result and not retrained.

Training cost: A 21.6, B 35.8, C 36.5 GPU-h; params A/B 2,504,190, C 9,948,638, detector
1,868,039. No run hit its epoch cap.

### Four claims this supports

1. **Training data outweighs architecture in effect size** — the detector gains +0.295 AP
   on the full test from changing training set alone (0.066 → 0.361).
2. **With 10× data, pretraining stops mattering** — A beat B by +0.090 on the audited split;
   on BAMBI, B ties or beats A. Capacity adds +0.019.
3. **Within the same training data the §4 ranking holds** — BAMBI-trained YOLO 0.571–0.741
   vs detector 0.055 on clean-22, same images, no leak.
4. **Recall ceiling is the real discriminator** — 0.86–0.92 for BAMBI-trained models,
   0.44–0.67 for audited-trained YOLO, 0.168 for the audited detector.

## 3. clean-22 and the leak

7 BAMBI test flights (85, 104, 129, 177, 206, 224, 230) are in the audited train/val and
carry 81% of the test boxes. Excluding them leaves **1,257 images / 392 GT / 22 flights**
unseen by both families. **145 frames are byte-level identical** (same flight *and* frame)
between audited train+val and BAMBI test; **125 of the 131** BAMBI-sourced frames in the
audited *test* set are in BAMBI's train/val. The reverse direction is therefore impossible —
confirming the warning already in `HANDOFF.md`. A number comparable to 0.581 needs retraining
on BAMBI without the audited test flights.

## 4. Diagnostics — what the collapse is *not*

Rendering (identical images: mean |pixel diff| 3.2/255), annotation style (305 vs 297 boxes,
92% count agreement), and overfitting (the BAMBI-*trained* detector also scores 0.055 on
clean-22) are all ruled out. What remains: false-positive volume on a sparse population, and
target size — the audited **test** set is a narrow large-deer band (p10 24.7 / median 29.4)
while clean-22 reaches down to 10.6 px. `evaluate.py`'s own diagnostic shows the audited
detector drawing boxes 1.43× wide on BAMBI data vs 1.16× for the BAMBI-trained one. Full
tables in `RESULTS.md` §5.

## 5. Two methodological points to carry into the report

**Empty frames reveal rather than bias.** clean-22 is 80% empty, the audited test 33%. A
higher empty share exposes a model's false-positive rate; it does not handicap it. Deployment
is mostly empty frames, so clean-22 is the *realistic* exam and the audited test the
optimistic one. (It stays a confound only for "does more data help", since the two families
trained on different background diets — audited ~19%, BAMBI 50%.)

**AP across architectures partly measures candidate volume.** At the 0.05 floor the detector
emits ~294 detections per image against YOLO's ~1. Pair every cross-architecture AP claim
with the operating-point columns.

## 6. Experiments beyond the main comparison

- **Generalisation probe** — 21 BAMBI-trained models on 642 audited images from sources BAMBI
  never contained (689 GT): AP 0.282–0.302, precision 0.55–0.58, **recall ceiling 0.43–0.45**.
  Not memorisation; they simply cannot see targets this small (median GT 15.9 px, p10 6.2).
  One-sided — those images are training data for the audited models.
- **Temporal aggregation** (`REPORT.md` §8 item 3) — tested, **does not work**: precision
  unchanged, recall −5 points. YOLO's false positives are spatially persistent across frames,
  not single-frame flicker. Untested on the detector.
- **Hotspot pre-filter** (user's idea) — fails pooled (deer-frame median 77.6 vs empty 74.9)
  but works per flight: 7 of 13 flights at AUC ≥ 0.80, median 0.80, one **inverted** at 0.29.
  Needs per-flight calibration; it is a compute-saving filter, not an accuracy one.
  Per-frame scores in `hotspot_scores.json`.

## 7. `evaluate.py` is 7× slower than it needs to be

Seven seeds in parallel with default threading: **>3 h, zero output**. Sequentially on
1 Oct: **~25 min per seed**. Cause: torch takes one thread per core (44), so 7 × 44 threads
burned 129 core-hours in 2.94 h wall, mostly OpenMP barrier spinning on tiny tensors.
`py-spy dump` located it in `non_maximum_suppression` (`training/metrics.py:89-90`).

**Working fix, no code change:** `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

**Not implemented:** spatial bucketing in NMS — the centre-distance rule is local (~51 px at
1024), so comparing a kept box only against its own bucket plus 8 neighbours is
bit-identical and cuts ~18,000 comparisons per iteration to ~400. Plus a single-pass
threshold sweep if the sweep re-matches per threshold. **Deliberately rejected:** top-k
capping before NMS — it would break comparability with every dump recorded at the 0.05 floor.
Acceptance test for any change: byte-identical dump on the 196-image test set.

## 8. Artefacts (laptop, none in git)

| what | where |
|---|---|
| 21 YOLO BAMBI runs + dumps + logs | `PycharmProjects/Bambi big dataset/server_runs_ultras_bambi/` |
| detector BAMBI runs, results, logs | `PycharmProjects/Bambi big dataset/server_runs_deers_bambi/` |
| audited detector on BAMBI (7 dumps) | `PycharmProjects/Bambi big dataset/detector_audtrained_on_bambi/` |
| audited YOLO on BAMBI (20 dumps) | `PycharmProjects/predictions_audtrained_on_bambi/` |
| probe (21 dumps + script) | `PycharmProjects/Bambi big dataset/probe_bambi_models_on_audited_sources/` |
| audited-split runs and dumps | Ultralytics repo: `server_runs_ultras/`, `predictions/` |

Server: `~/ultras` (YOLO), `~/deers` (detector). Audited YOLO weights were deleted from the
server and re-uploaded as `old_runs/<run>_aud/`.

## 9. Open, in priority order

1. **Re-score every dump with `compare_predictions.py`.** All numbers above come from a
   standalone scorer that reads **+0.010 high** against the project evaluator (0.5907 vs
   0.581 on the same dumps; recall ceilings matched exactly). They are provisional.
2. **`PAPERS` cell** in `notebooks/05_model_comparison.ipynb` — still all `None`.
   `REPORT.md` §6 marks it pending. Weakest graded criterion; the user has read 3 papers.
3. **Write the BAMBI results into `REPORT.md`.** Nothing above is in it.
4. **Reconcile `REPORT.md` §9.** It still says pretraining adds +0.09 and capacity nothing.
   On BAMBI both change. One sentence is enough, but it is needed if BAMBI is presented.
5. **Slides.** None exist. Suggested scope: one slide for the BAMBI headline; keep the
   clean-22 transfer analysis for questions — it needs three caveats to state honestly.
6. Temporal aggregation untested on the detector; NMS bucketing not implemented.

## 10. Writing cautions

- The `0.000` cell is a real measurement. Always pair it with recall 0.020 and ceiling 0.168,
  or it reads as a missing value.
- Never present the italic column as a result — it is an upper bound containing the leak.
- Absolute numbers from the audited split and from BAMBI are **different exams**; only
  within-dataset comparisons are valid. Report them side by side, never merged.
