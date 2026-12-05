# von Frey force and unit-type classification (120 trials)

Final code and results for the von Frey analysis of one recorded unit (Chan 5):
which afferent type the unit resembles (SA1 / SA2 / DA / AT), and whether its firing separates the three
von Frey forces (25 / 65 / 100 g).

## Data
- Spike times: Spike2-sorted spikes from `정리중(1)_reference.xlsx` (sheets 25g / 65g / 100g + single spikes in "burst 요약").
  They match the unit extracted from the ns5 recordings at 99-100 %.
- Trials: the Excel blue trials only (red trials and 65 g trial 36 excluded) = 40 / 40 / 40 = 120 trials.
  Trial boundaries: spikes split at gaps >= 0.35 s, >= 8 spikes, first to last spike; each block matches one blue trial.
- Unit-type reference: 9 reference axons (SA1 x2, SA2 x2, DA x2, AT x3; 84 trials) from the uploaded `.mat` files.
- All inputs are in `matlab/classification_data.xlsx`.

## Methods
**Force (3-class linear SVM, one-vs-one)**

| model | inputs |
|---|---|
| Method 1 | log peak IFR (IFR smoothed with sigma 25 ms) |
| Method 2 | log mean IFR, duration, log peak IFR, peak time |
| Method 3 | 20-point IFR curve (window block +-0.2 s, sigma 5 % of window, raw Hz), log mean IFR, duration |

Features are z-scored on the training trials only (the curve as one block; scalars weighted sqrt(20) in Method 3).
LOO: train on 119 trials, test the held-out one, C = 1. Nested LOO: C (Methods 1-2) or one of the 20 searched
configurations (Method 3) is chosen by 5-fold CV inside the 119 training trials.
Decision margin = smaller of the two pairwise SVM scores toward the true force.

**Unit type**: Method 3 of `SA2_blue_test_SVM_9axons_120.m` (peak time, LV, mean FR, last-5 FR + adaptive 1/6
time-bin FR; test trial time = (spike - first spike) / 4 s, FR = (1/ISI) / max), z-scored, linear SVM one-vs-one, C = 1.

## Results
| model | LOO (/120) | nested (/120) | 25 g | 65 g | 100 g |
|---|---|---|---|---|---|
| Method 1: peak | 104 (86.7 %) | 103 | 35 | 32 | 37 |
| Method 2: mean + duration + peak + peak time | 108 (90.0 %) | 108 | 37 | 35 | 36 |
| Method 3: curve + mean + duration | 115 (95.8 %) | 114 | 39 | 38 | 38 |

Unit type: SA2 108 / 120 (90 %), SA1 6, AT 5, DA 1. SA2 by force: 33 / 36 / 39.

Notes: Method 3 was selected by a search, so the nested 114 is the safer estimate. Each force was recorded in a
separate file, so force and session are confounded.

## Files
| path | content |
|---|---|
| `matlab/` | `run_all.m` reproduces every result and figure panel (no toolbox needed); see `matlab/README.md` |
| `results/figures/fig1_unit_type.png`, `fig2_force_separation.png` | assembled Figures 1 and 2 |
| `results/figures/panels/` | single panels without titles or axis labels (fig1a-e, fig1a_half, fig2a-h) |
| `results/tables/trials_120.csv` | per trial: features, unit type, SA2 margin, force predictions (LOO / nested) and margins |
| `results/tables/force_summary.csv` | correct counts per model |
