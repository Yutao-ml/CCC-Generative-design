# Cohort S and the electrothermal response model

## What the comparison measures

The intelligent agent uses an estimate of current concentration and thermal nonuniformity to adjust the influence of response guidance. Cohort S tests the accuracy of this estimate for individual generated structures. The [feedback comparison](matched.md) separately evaluates changes in generated populations under different control policies.

All five fits forecast the same two finite-element (FE) responses for the same 2,048 stacks. Each uses 12 bootstrap ridge regressors with 96 random Fourier features per member. The original controller uses 21 morphological inputs. The extended fits retain information about the order of the sections and the local distribution of carbon near structural boundaries. The 71-input results describe subsequent experiments with the response model. They do not measure the performance of the original controller.

## Results

| Fit | Role on S | Fitting stacks | Current R² | Thermal R² | Current MAE (A/cm²) | Thermal MAE (K·s) |
|---|---|---:|---:|---:|---:|---:|
| `adjacent71` | Prespecified candidate | 5,060 | 0.5940 | 0.7343 | 35.26 | 0.2216 |
| `matched_revised71` | Matched control | 5,060 | 0.6473 | 0.7337 | 35.47 | 0.2220 |
| `revised71` | Earlier fit | 4,036 | 0.5974 | 0.7323 | 35.93 | 0.2222 |
| `directional72` | Directional control | 625 | 0.2125 | 0.7352 | 41.85 | 0.2192 |
| `original21` | 21-input DEV refit (`matched300`) | 300 | 0.0758 | 0.1364 | 49.66 | 0.4098 |

The archived label `original21` identifies the original input representation with coefficients fitted on 300 epoch-270 DEV cases. In the [cross-cohort analysis](decisions.md) this fit is named `matched300`. The [historical fit and its two-parameter refit](../CORRECTIONS.md#peak-current-density-at-20-ms) use a different set of 300 cases.

The matched comparison holds the fitting records, random features, regularization settings and 67 descriptors constant. Four columns differ in how they quantify carbon around neighboring windows. The adjacent-window variant had slightly lower mean absolute error (MAE) for current, while the matched control had lower root mean squared error (69.01 versus 74.04 A/cm²). At S0312, the FE current was 3,302.33 A/cm². The two forecasts were 4,716.41 and 3,562.01 A/cm², respectively. This stack alone contributed 35.3% of the total observed current sum of squares about the mean. Comparisons with earlier controls also reflect different fitting sets.

The prespecified decision required positive predictions and R² of at least 0.60 for each response. The S candidate fell below the current threshold. Its 95% case-bootstrap interval for current R² was 0.4175–0.6967. For the matched control it was 0.3870–0.8141. Selection of that control for follow-up occurred after evaluation on S.

### Subsequent tests

The [peak-current comparison](peak_current.md) retains four of the five S fits and adds a 21-input fit trained on the same 5,060 pairs as the matched control. The earlier 4,036-case fit remains in the S table above.

The selected control was evaluated without refitting on 2,048 new stacks in T. Its R² values were 0.3156 for current and 0.7273 for the thermal integral. A later boundary-feature model fitted to 41,412 records gave 0.4198 and 0.7422 on 8,192 new Z stacks. The [transfer check](decisions.md) distinguishes fixed-fit retesting from an updated model. The [T and Z records](../data/transfer/) contain the response series, archived predictions and inputs for the 21-variable replay.

## Data and units

- [Draws](../data/cohort_s/) consist of 32 consecutive archives, `draw_01.npz` through `draw_32.npz`. Each contains `fields`, an unsigned 8-bit array of shape (64, 4, 100, 100). A stack contains four ordered generated carbon sections. The two random streams for latent vectors and generator noise use consecutive seed pairs from (49701, 49702) through (49763, 49764) at epoch 270. Pixel-area averaging transfers each 512 × 512 section to the 100 × 100 grid before rounding to 8 bits. These separate draws have no row correspondence to the 500 PNG exports.
- [Predictions](../data/cohort_s/predictions.csv) list S0001 through S2048 in archive and row order. The digest covers all four sections in C order. Each fit supplies one pair of response estimates. All rows enter the analysis.
- [FE histories](../data/cohort_s/S_history.csv) contain six readings per stack. The current endpoint J is the spatial maximum at 20 ms in A/cm². The thermal endpoint I is the trapezoidal integral of the spatial temperature range from 0 to 50 ms, with 0.010 s steps. A temperature difference in °C has the same numerical value in K. The integral is in K·s.
- [Fitting inputs](../data/cohort_s/fit_inputs.npz) contain the archived descriptor matrices and fitting responses. The [matrix guide](cohort_s_matrices.md) specifies how to reconstruct the five designs. The replay starts from stored descriptors. Extraction of all experimental descriptors from fields and rerunning FE simulations are outside this release.
- [Scores](../data/cohort_s/scores.csv) include R², MAE, root mean squared error, nonpositive prediction counts and the forecast at the largest observed current. R² uses one minus the residual sum of squares divided by the observed sum of squares about the S mean. Columns ending in `p025` and `p975` are percentile limits from 10,000 resamples of 2,048 complete stacks with replacement, using the same draws for each fit. They describe sampling variation conditional on the fitted models and numerical setup.

## Verification

Run the following commands at the repository root with the documented dependencies installed.

```sh
python scripts/verify_manifest.py .
python scripts/verify_cohort_s.py --bootstrap
python scripts/replay_s.py
```

The first command checks file integrity. The second matches stacks to predictions by SHA-256, verifies 8,192 distinct sections, derives both endpoints from the time series and compares the scores with the archived values. Omit `--bootstrap` for a faster check of point estimates. A successful verification means the calculations agree with the archived records. The candidate's threshold decision is printed separately. The last command refits all five ensembles from the stored matrices on the CPU.
