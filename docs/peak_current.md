# Predicting and ranking peak current density

The 71-input extension recovered about half of the 21 highest finite-element (FE) peaks in each of two cohorts of 2,048 assemblies. The model also ranked more of the highest-current assemblies near the front of a 205-case review queue than either 21-input comparator. Estimates of the peak magnitude varied more between cohorts.

![Predicted versus FE peak current density at 20 ms for the same fitted 71-input ensemble on cohorts S and T. Eleven and ten assemblies, respectively, fall in the top 21 of both rankings.](peak_current.svg)

Each point represents one four-section assembly. The dashed line marks equal values. Points below it indicate underprediction. The FE target is the maximum current density in the volume at 20 ms. Here the upper 1% is defined **across assemblies**, distinct from the upper 1% of sampled nodes within one assembly.

## Model lineage

All fits use 12 bootstrap ridge regressors with 96 random Fourier features per member. The original representation aggregates seven section descriptors into means, standard deviations and ranges. The 71-input extension retains section order and local information about carbon near boundaries. Its two variants share the 5,060 fitting pairs and 67 columns. Four columns differ in the treatment of neighboring regions.

The prespecified S candidate, `adjacent71`, reached current R² = 0.5940. The comparison model, `matched_revised71`, reached 0.6473 and was selected after examining S. The same fitted comparison model was then applied to T without updating its parameters. Its current R² fell to 0.3156. The original joint requirement of R² ≥ 0.60 for both responses was missed by the S candidate and by the selected model on T. The 71-input model was developed after the original feedback runs.

## Equal evaluation cohorts

| Fit | Fitting cases | S current R² | T current R² | S top 21 hits | T top 21 hits | S top 205 hits | T top 205 hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| 21-input DEV refit | 300 | 0.0758 | 0.1029 | 0 | 1 | 52 | 42 |
| 21-input recalibration | 5,060 | 0.0891 | 0.1158 | 1 | 0 | 43 | 44 |
| 72-input directional control | 625 | 0.2125 | 0.2647 | 7 | 2 | 91 | 86 |
| 71-input adjacent windows | 5,060 | 0.5940 | 0.4295 | 11 | 9 | 118 | 118 |
| 71-input matched control | 5,060 | **0.6473** | **0.3156** | **11** | **10** | **118** | **120** |

Hits count the intersection of the highest k FE peaks and highest k predicted means in each cohort. We round 1% and 10% up to 21 and 205 respectively. Equal predictions retain source order. The larger 21-input comparison uses the same fitting cases as the two 71-input variants. Its regularization settings also differ, which limits attribution to the input representation alone. The 300-case DEV refit is named `original21` in the archived forecasts and `matched300` in the [transfer analysis](decisions.md). The [historical fit](../CORRECTIONS.md#peak-current-density-at-20-ms) used a different development population.

Compared with the 21-input recalibration, the matched 71-input control reduced absolute current error for 1,398 of 2,048 cases on S and 1,386 of 2,048 on T. The mean reductions were 15.52 A/cm² (95% interval 12.64–19.31) and 13.38 A/cm² (11.36–15.33), respectively. The [paired analysis](../data/peak_current/paired_errors.csv) resamples the case-wise differences in absolute error, retaining the two forecasts for each FE value together. Positive differences favor the matched control.

## Interpreting the extremes

| Matched 71-input control | S | T |
|---|---:|---:|
| Current R², 95% case-bootstrap interval | 0.3870–0.8141 | 0.0427–0.5258 |
| Temperature-range integral R² | 0.7337 | 0.7273 |
| Current MAE across all assemblies (A/cm²) | 35.47 | 33.52 |
| Current MAE within the 21 highest FE peaks (A/cm²) | 371.47 | 414.07 |
| Underpredicted peaks among the highest 21 | 19/21 | 15/21 |
| Highest 21 FE peaks found among the first 205 predictions | 17/21 | 14/21 |

The last row simulates prioritizing 10% of assemblies for FE review. On T, this ordering recovered 14 of the 21 highest peaks. The equal-size 21-input fit recovered four. Seven of the T extremes fell outside the 205-case queue even with 71 inputs. This retrospective comparison supports prioritization. The [verified workflow](decisions.md#verification-of-extreme-responses) evaluates every assembly before assigning final ranks. It retains its documented 21-input queue.

The largest S peak accounts for 35.3% of the observed sum of squares around the mean. As a sensitivity check, omitting this single case lowers the matched control's R² to 0.4583. On T, the adjacent-window model has the higher R², while the matched control recovers one more of the highest 21 cases. The full results include all cases. These comparisons show why ranking success and error in physical units are reported together.

All 95% intervals are percentile intervals from 10,000 resamples of whole assemblies, conditional on the fitted model and simulation settings. They do not account for selecting the control on S or for uncertainty from retraining. The two cohorts contain generated structures evaluated under the same numerical protocol. Transfer to measured peak currents remains untested.

## Reproduction

Run these commands from the repository root with the documented dependencies installed.

```sh
python scripts/peak_current.py
python scripts/peak_plot.py
```

The two-cohort comparison adds the 5,060-case 21-input control in place of the earlier 4,036-case fit from the [S-only evaluation](cohort_s.md). The first command fits each ensemble once using the [development matrices](cohort_s_matrices.md), predicts both cohorts before reading evaluation responses and checks the predictions against the archived outputs. It recomputes the FE endpoints from six observation times, checks row order and regenerates the rank statistics. The second command checks the figure against the full table. Use `--out results/current` on the first command to write new copies of the tables and `--out results/current/scatter.svg` on the second to export a copy of the archived plot.

- [Scores](../data/peak_current/scores.csv) include all five fits on both cohorts. Median relative error is the median of (prediction − FE) / FE within the 21 highest FE peaks.
- [Case ranks](../data/peak_current/case_ranks.csv) list all 4,096 IDs, FE peaks and predictions with descending ranks. A rank of one denotes the largest current.
- [T input matrices](../data/peak_current/T_inputs.npz) hold ordered arrays x, a and b for the matched 71-input, adjacent 71-input and directional 72-input fits. Their first 21 shared columns supply the 21-input controls. The row order matches [T histories and forecasts](../data/transfer/T.npz). The archived input digest is checked before use.
- [Sensitivity results](../data/transfer/influence.csv) cover every single-case deletion. The [later Z evaluation](decisions.md#follow-up-evidence-and-sensitivity) concerns a different fit.

The replay starts at the saved descriptor matrices. It covers fitting, inference and scoring. Extraction of all extended descriptors from new raw fields and new FE solves remain outside this release.
