# von Frey 120-trial classification: data and MATLAB code

## Files
| file | content |
|---|---|
| `run_all.m` | Runs everything: analysis, check against Python, results workbook, figure panels |
| `vf_analysis.m` | Analysis steps 1-3 (trials and features, unit type, force classification) |
| `vf_figures.m` | Figure 1 b-e and Figure 2 a, c-e panels |
| `vf_lib.m` | Shared utilities: sheet reader, smoothing, IFR, curves, linear SVM (one-vs-one) |
| `classification_data.xlsx` | All input data (see below) |

## Run
Open this folder in MATLAB and run `run_all`. No toolbox is needed (the linear SVM uses the libsvm algorithm, written in `vf_lib.m`).
Outputs go to `output/`: `matlab_results.xlsx`, `fig1_b..e.png`, `fig2_a.png`, `fig2_c..e.png`.
The nested validation trains about 36,000 small SVMs and takes a few minutes (about 25 min in Octave).
Set `RUN_NESTED = false` in `run_all.m` for a quick run.

## Workbook `classification_data.xlsx`
| sheet | content |
|---|---|
| README | sheet descriptions |
| spikes | Spike2-sorted spike times (condition, excel_trial, kind, t_s) |
| blue_trials | the 120 Excel blue trials used |
| unit_reference | 9 reference axons for the unit-type classifier (SA1 x2, SA2 x2, DA x2, AT x3), normalised trials [t_norm, fr_norm] |
| nested_folds | inner 5-fold assignment for nested LOO (same folds as the Python run) |
| search_top20 | the 20 searched configurations chosen from in the Method 3 nested LOO |
| python_reference | Python results per trial (features, curve, predictions, margins) for checking |
| results | summary per model |

## Processing
1. `step1_trials`: spikes -> blocks (gap >= 0.35 s, >= 8 spikes) -> 120 blue trials -> features
   - mean IFR = mean(1/ISI); duration = last - first spike
   - peak IFR = max of 1/ISI smoothed with sigma 25 ms (block +-0.2 s); peak time = time of that max from block start
   - 20-point IFR curve: window = block +-0.2 s (capped at half the gap to the neighbouring block), sigma = 5 % of the window, raw Hz
2. `step2_unit_type`: unit type, Method 3 of the uploaded SA2_blue_test_SVM_9axons_120.m
   - test trial: t = (spike - first spike) / 4 s, FR = (1/ISI) / max
   - features: peak time, LV, mean FR, last-5 FR + observed 1/6 time-bin FR; z-scored; linear SVM (one-vs-one, C = 1)
   - SA2 decision margin = minimum of the SA2-vs-SA1/DA/AT scores
3. `step3_force`: force classification (3-class linear SVM, one-vs-one)
   - Method 1: log peak IFR. Method 2: log mean + duration + log peak + peak time. Method 3: 20-point curve + log mean + duration (curve z-scored as one block, scalar weight sqrt(20))
   - LOO: train on 119 trials, test the held-out one, C = 1 fixed
   - nested: in each split, C (Methods 1-2) or one of the 20 configurations (Method 3) is chosen by 5-fold CV inside the 119 training trials
   - margin: smaller of the two pairwise scores toward the true force (LOO model)
4. Figures: `fig1_panels` (1b-e), `fig2_panels` (2a, 2c-e), one PNG per panel without titles or axis labels.
   Colours are fixed values and figure/axes/text colours are set explicitly, so the PNGs are the same under the light or dark MATLAB theme.

## Verification (same code run in Octave 8.4)
- 120 trials and features (mean, peak, peak time, duration): difference from Python < 1e-12
- unit type: 120/120 identical (SA2 108, SA1 6, AT 5, DA 1)
- force: LOO 104 / 108 / 115 and nested 103 / 108 / 114; per-trial predictions identical to Python (120/120) for all methods, LOO and nested
- margins: max difference 0.03 (SVM convergence tolerance 1e-3)
- IFR curve: up to 0.15 Hz (0.25 %) difference at the few 1 ms grid points that coincide exactly with a spike time (floating point); no effect on any prediction
- `readtable` / `writetable` (Excel I/O) are not in Octave, so that part was tested with CSV copies of the same sheets
