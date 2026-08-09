# TMU cTM class-sum NILM controlled reproduction

## Outcome

**Research classification: B — only part of the devices/routes retain a compositional response.**

All five models finish at train accuracy 1.000; validation/test isolated raw-argmax accuracy is 0.947 ± 0.032 / 0.983 ± 0.015. The mechanism result is not A: fridge evidence reverses under overlap, microwave is weak/unstable, and no seed has all three triple devices strictly positive relative to the same-group background. It is not C because dishwasher retains strong pair/triple evidence in nearly every group, and not D because isolated learning succeeds.

The standard TMU result qualitatively reproduces the provisional Han pattern (dishwasher stable, fridge collapse, microwave unstable). This makes a Han-only implementation bug an insufficient explanation; the standard multiclass TM/ordinary 4-bit representation is implicated, though this run cannot separate those two factors.

## Shared data and parity gate

- Counts: train 150, validation 240, test 240; continuous/Boolean shapes are `(N,60)` / `(N,240)`. 
- Class mapping: `0 fridge, 1 microwave, 2 dishwasher`; train contains isolated k=1 only.
- Features read `aggregate_power_w` only; labels use `electrical_active_mask[anchor_index]`.
- Source Python/NumPy: 3.12.13 / 2.4.2; target Python/NumPy: 3.11.15 / 1.26.4.
- Parity: **PASS** — all 12 saved arrays match in dtype, shape, SHA-256, and every element; neutral config, mapping, and every counterfactual metadata row also match.
- Source dependency hashes were stable during export: `True`; Git status stable: `True`; post-run relevant drift: `{}`.
- Exact typed hashes are in `data_hashes.json`; arrays are in `shared_phase2_dataset.npz`.

## TMU 0.8.3 score semantics

- Entrypoint: `tmu.models.classification.vanilla_classifier.TMClassifier`.
- `number_of_clauses=100` is per class: 300 total; each class has 50 +1 and 50 −1 clauses.
- `weighted_clauses=False` keeps those weights fixed; one `fit(..., shuffle=True)` call is one epoch.
- Inference uses `clip_class_sum=False, return_class_sums=True`; raw signed int32 scores are clause-output dot weights.
- Theoretical raw range is `[-50,+50]`; `raw/100` is saved only as an auxiliary normalized CSV column.
- Five models run sequentially to completion because TMU's CPU C RNG is library-global.

## Train accuracy history

| epoch | mean ± std | min–max |
|---:|---:|---:|
| 1 | 0.749 ± 0.095 | 0.633–0.900 |
| 2 | 0.997 ± 0.003 | 0.993–1.000 |
| 3 | 1.000 ± 0.000 | 1.000–1.000 |
| 4 | 1.000 ± 0.000 | 1.000–1.000 |
| 5 | 1.000 ± 0.000 | 1.000–1.000 |
| 6 | 1.000 ± 0.000 | 1.000–1.000 |
| 7 | 1.000 ± 0.000 | 1.000–1.000 |
| 8 | 0.999 ± 0.003 | 0.993–1.000 |
| 9 | 1.000 ± 0.000 | 1.000–1.000 |
| 10 | 1.000 ± 0.000 | 1.000–1.000 |

## Raw class-sum separation on test

Values are mean ± population std across the five seed-level distributions. Ranges pool the seed extrema.

| device | present mean / median / range | absent mean / median / range | AUROC overall | AUROC k=1 | AUROC k=2 |
|---|---:|---:|---:|---:|---:|
| fridge | -2.115 ± 1.306 / -2.400 ± 1.356 / -21..14 | -2.453 ± 0.996 / -0.800 ± 0.748 / -19..3 | 0.458 ± 0.036 | 0.991 ± 0.010 | 0.532 ± 0.051 |
| microwave | -0.202 ± 0.601 / -0.600 ± 0.490 / -5..15 | -3.342 ± 0.814 / -1.600 ± 0.970 / -16..3 | 0.697 ± 0.026 | 0.997 ± 0.004 | 0.949 ± 0.049 |
| dishwasher | 2.157 ± 0.619 / 0.800 ± 0.400 / -1..16 | -4.308 ± 1.153 / -3.900 ± 1.356 / -15..0 | 0.987 ± 0.009 | 1.000 ± 0.000 | 0.959 ± 0.024 |

## Counterfactual mechanism evidence on test

Each cell is the mean ± population std across the five seed-level group means. Retention is interpreted only together with E_iso and the positive rate.

| focus | E_iso | E_pair | E_triple | pair retention | triple retention | pair positive | triple positive |
|---|---:|---:|---:|---:|---:|---:|---:|
| fridge | 4.110 ± 0.793 | -3.770 ± 0.698 | -3.040 ± 1.061 | -1.311 ± 0.670 | -1.172 ± 0.584 | 0.040 ± 0.037 | 0.000 ± 0.000 |
| microwave | 4.710 ± 0.673 | 0.260 ± 0.348 | -0.730 ± 0.240 | 0.077 ± 0.077 | -0.209 ± 0.111 | 0.390 ± 0.107 | 0.070 ± 0.098 |
| dishwasher | 10.040 ± 2.022 | 7.400 ± 1.646 | 5.010 ± 1.746 | 0.793 ± 0.078 | 0.547 ± 0.126 | 0.990 ± 0.020 | 0.990 ± 0.020 |

- partner score change when added: 5.093 ± 0.720; seeds `[5.166666666666667, 5.416666666666667, 4.516666666666667, 6.216666666666667, 4.15]`.
- third score change when added: 2.433 ± 0.568; seeds `[1.7833333333333334, 3.4833333333333334, 2.4166666666666665, 2.3333333333333335, 2.15]`.
- partner score-change positive rate: 0.823 ± 0.023; seeds `[0.7833333333333333, 0.8166666666666667, 0.85, 0.8333333333333334, 0.8333333333333334]`.
- third score-change positive rate: 0.633 ± 0.052; seeds `[0.6166666666666667, 0.6166666666666667, 0.5833333333333334, 0.7333333333333333, 0.6166666666666667]`.
- pair: both true devices strictly positive vs background: 0.053 ± 0.016; seeds `[0.03333333333333333, 0.06666666666666667, 0.03333333333333333, 0.06666666666666667, 0.06666666666666667]`.
- triple: all true devices strictly positive vs background: 0.000 ± 0.000; seeds `[0.0, 0.0, 0.0, 0.0, 0.0]`.

## Five-method test comparison

| method | macro F1 | micro F1 | exact | concurrency | predicted-k MAE | k0 FPR |
|---|---:|---:|---:|---:|---:|---:|
| argmax_one_hot | 0.569 ± 0.009 | 0.595 ± 0.005 | 0.246 ± 0.004 | 0.250 ± 0.000 | 1.000 ± 0.000 | 1.000 ± 0.000 |
| fixed_per_class | 0.780 ± 0.013 | 0.764 ± 0.013 | 0.427 ± 0.037 | 0.445 ± 0.030 | 0.819 ± 0.034 | 1.000 ± 0.000 |
| dynamic_mvp | 0.696 ± 0.025 | 0.701 ± 0.022 | 0.347 ± 0.051 | 0.358 ± 0.045 | 1.114 ± 0.071 | 1.000 ± 0.000 |
| always_off | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 1.500 ± 0.000 | 0.000 ± 0.000 |
| always_on | 0.667 ± 0.000 | 0.667 ± 0.000 | 0.250 ± 0.000 | 0.250 ± 0.000 | 1.500 ± 0.000 | 1.000 ± 0.000 |

Both calibrated rules have k0 FPR=1.000 for every seed. Fixed-threshold macro F1 therefore cannot be read as successful NILM rejection; always-on already reaches macro F1=0.667 with the same k0 failure. Dynamic MVP failure rejects only this frozen candidate formula.

### Per-device precision / recall / F1

| method | fridge | microwave | dishwasher |
|---|---:|---:|---:|
| argmax_one_hot | 0.392 ± 0.069/0.250 ± 0.063/0.300 ± 0.052 | 0.849 ± 0.142/0.378 ± 0.155/0.489 ± 0.114 | 0.998 ± 0.004/0.858 ± 0.126/0.918 ± 0.077 |
| fixed_per_class | 0.518 ± 0.017/0.895 ± 0.017/0.656 ± 0.012 | 0.610 ± 0.023/0.973 ± 0.038/0.749 ± 0.024 | 0.973 ± 0.031/0.907 ± 0.100/0.934 ± 0.049 |
| dynamic_mvp | 0.487 ± 0.045/0.683 ± 0.159/0.565 ± 0.085 | 0.616 ± 0.023/0.988 ± 0.015/0.759 ± 0.020 | 0.621 ± 0.053/1.000 ± 0.000/0.765 ± 0.039 |
| always_off | 0.000 ± 0.000/0.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.000 ± 0.000/0.000 ± 0.000 |
| always_on | 0.500 ± 0.000/1.000 ± 0.000/0.667 ± 0.000 | 0.500 ± 0.000/1.000 ± 0.000/0.667 ± 0.000 | 0.500 ± 0.000/1.000 ± 0.000/0.667 ± 0.000 |

### Per-k exact / F1

| method | k=0 | k=1 | k=2 | k=3 |
|---|---:|---:|---:|---:|
| argmax_one_hot | 0.000 ± 0.000/0.000 ± 0.000 | 0.983 ± 0.015/0.983 ± 0.015 | 0.000 ± 0.000/0.660 ± 0.009 | 0.000 ± 0.000/0.500 ± 0.000 |
| fixed_per_class | 0.000 ± 0.000/0.000 ± 0.000 | 0.533 ± 0.151/0.798 ± 0.051 | 0.353 ± 0.080/0.828 ± 0.013 | 0.820 ± 0.134/0.969 ± 0.024 |
| dynamic_mvp | 0.000 ± 0.000/0.000 ± 0.000 | 0.573 ± 0.116/0.769 ± 0.050 | 0.177 ± 0.104/0.799 ± 0.026 | 0.640 ± 0.277/0.932 ± 0.053 |
| always_off | 1.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.000 ± 0.000 |
| always_on | 0.000 ± 0.000/0.000 ± 0.000 | 0.000 ± 0.000/0.500 ± 0.000 | 0.000 ± 0.000/0.800 ± 0.000 | 1.000 ± 0.000/1.000 ± 0.000 |

### Per-active-set exact match

| active set | argmax | fixed | dynamic | off | on |
|---|---:|---:|---:|---:|---:|
| none | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 1.000 ± 0.000 | 0.000 ± 0.000 |
| fridge | 1.000 ± 0.000 | 0.620 ± 0.181 | 0.550 ± 0.152 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| microwave | 0.960 ± 0.037 | 0.310 ± 0.369 | 0.410 ± 0.171 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| dishwasher | 0.990 ± 0.020 | 0.670 ± 0.150 | 0.760 ± 0.111 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| fridge+microwave | 0.000 ± 0.000 | 0.850 ± 0.138 | 0.080 ± 0.136 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| fridge+dishwasher | 0.000 ± 0.000 | 0.210 ± 0.166 | 0.110 ± 0.196 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| microwave+dishwasher | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.340 ± 0.263 | 0.000 ± 0.000 | 0.000 ± 0.000 |
| fridge+microwave+dishwasher | 0.000 ± 0.000 | 0.820 ± 0.134 | 0.640 ± 0.277 | 0.000 ± 0.000 | 1.000 ± 0.000 |

## Calibration and runtime

Thresholds use overlap validation labels (k=0/1/2/3); clauses still see isolated train only. Test inference occurs only after thresholds.json is written.

| seed | fixed thresholds [fridge,microwave,dishwasher] | dynamic tau / delta | runtime s |
|---:|---|---:|---:|
| 4001 | `[-5, -1, 0]` | -1.0 / 2.0 | 1.317 |
| 4002 | `[-3, -3, 1]` | -1.0 / 4.0 | 1.294 |
| 4003 | `[-8, -1, 0]` | -1.0 / 1.5 | 1.259 |
| 4004 | `[-4, -3, 1]` | -1.0 / 4.0 | 1.373 |
| 4005 | `[-6, -4, 0]` | -1.0 / 4.0 | 1.231 |

Per-seed runtime: 1.295 ± 0.049 s, min–max 1.231–1.373; values `[1.3166264000028605, 1.2940845000048284, 1.2587095999988378, 1.372870500003046, 1.2309243999989121]`. End-to-end runner runtime: 11.729 s.

## Cautious Han comparison

The Han values below are context from a dirty repair snapshot, not a final benchmark:

| device | TMU AUROC | provisional Han AUROC | TMU pair/triple retention | provisional Han pair/triple retention |
|---|---:|---:|---:|---:|
| fridge | 0.458 ± 0.036 | 0.451 ± 0.044 | -1.311 ± 0.670 / -1.172 ± 0.584 | -1.763 ± 0.753 / -1.435 ± 0.789 |
| microwave | 0.697 ± 0.026 | 0.618 ± 0.069 | 0.077 ± 0.077 / -0.209 ± 0.111 | -0.357 ± 0.435 / -0.740 ± 0.659 |
| dishwasher | 0.987 ± 0.009 | 0.992 ± 0.011 | 0.793 ± 0.078 / 0.547 ± 0.126 | 0.817 ± 0.035 / 0.609 ± 0.047 |

Both snapshots learn isolated examples, keep dishwasher, lose fridge under overlap, and fail triple strict-positive evidence. TMU microwave pair evidence is somewhat less collapsed than Han, but its triple evidence remains negative and seed/route dependent. Raw score magnitudes are deliberately not compared across implementations.

## Thermometer encoding decision

**Worth one future, encoding-only controlled ablation: yes.** The pattern surviving a move from Han to standard TMU makes a Han-specific implementation explanation unlikely to be sufficient, while ordinary 4-bit binary encoding remains shared. Thermometer encoding would directly test the representation hypothesis. It was not run here, and no tuning/REDD/rTM/deployment work was started.

## Limitations

- Synthetic three-device Simulator with one fixed data seed per split; five model seeds do not measure dataset variability.
- Validation contains overlap examples and calibrates thresholds; only clause learning is isolated-only.
- TMU standard defaults include 8 TA state bits, unlike Han N_state=50; learning/update internals also differ. This is required by the standard-TMU question but prevents attributing differences to a single line of code.
- Han repair artifacts are dirty/provisional and predate later source edits; the comparison is qualitative context.
- Fixed/dynamic high recall coexists with 100% k0 false-positive rate; it is not mechanism success.
- No null/background class, hyperparameter search, thermometer encoding, rTM, REDD, or deployment was included.

## Provenance, tests, and files

Copied byte-for-byte from the source: `simulator.py`, `tests/test_simulator.py`. Neutral logic was referenced from `class_sum_pipeline.py`, `run_class_sum_mvp.py`, `tests/test_class_sum_pipeline.py`, and `tsetlin/utils/booleanize.py`; no Han Tsetlin/bitarray/protobuf implementation was copied.

Target changes:

- Added `simulator.py`, `run_tmu_class_sum_multiseed.py`, `scripts/export_source_reference.py`.
- Added `src/class_sum_rtm_nilm/{config,data,metrics,tmu_adapter,experiment,reporting}.py` and updated package `__init__.py`.
- Copied `tests/test_simulator.py`; added `tests/test_data_pipeline.py`, `tests/test_tmu_adapter.py`, `tests/test_experiment.py`.
- Updated `.gitignore`, `README.md`, `pyproject.toml`, and `uv.lock`; pre-existing `.python-version` and all `REDD/` content were preserved.
- Generated the ignored `temp/class_sum_tmu/` snapshot, five seed directories, summaries, JSON/CSV/NPZ, and plots.

The source project was not modified by this task. The source tree did change externally during the initial audit, so this report does not claim the whole source directory stayed constant; the accepted reference export is pinned by before/after hashes and had no relevant post-run drift.

Test result: 23 tests in 2.057 s — OK; pycuda warning accepted and CPU fallback used.

Reproduce:

```powershell
uv sync
uv run python -B -m unittest discover -s tests -p "test_*.py" -v
uv run python -B run_tmu_class_sum_multiseed.py
```

`git diff --stat` (empty because this repository has no commit and all project files are untracked):

```text
<empty>
```

`git status --short`:

```text
?? .gitignore
?? .python-version
?? README.md
?? REDD/
?? pyproject.toml
?? run_tmu_class_sum_multiseed.py
?? scripts/
?? simulator.py
?? src/
?? tests/
?? uv.lock
```

Complete numeric originals and mean/std/min/max are in `multiseed_summary.json` and `multiseed_summary.csv`; seed-level raw scores, thresholds, metrics, deltas, and plots are in each `seed_*/` directory.
