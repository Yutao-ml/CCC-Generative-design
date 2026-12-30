# Validation and figure correspondence

The historical-library checks below remain separate from the [epoch-270 experiments](matched.md). All paths below are relative to the repository root. The [run commands](../README.md#run-the-checks) use the archived numerical exports. [Solver settings](../configs/response_parameters.json) and [material inputs](../data/model_settings/material_parameters.csv) identify the physical model. The original finite-element project files are outside this archive.

## Agent prediction and feedback

[Errors by response](prediction_validation.txt) cover the original configuration and a refit of its 21-input random Fourier feature ensemble. Both use the [same encoding, outputs and feedback rule](agent_methods.md). The refit changes two scalar parameters. All 300 development assemblies remain in the analysis.

1. For each seed from 0 to 4, permute the 300 indices and assign successive indices cyclically to five folds. Predict each held-out set of 60 from the other 240. Report metrics on the pooled predictions for each repetition, then average. A second protocol withholds each of the three sampling cohorts in turn.
2. For the refit, partition each outer training set into four inner folds. Each fit uses its own training medians and interquartile ranges. Minimize the average absolute error after dividing channel errors by 135 A/cm² and 0.85 K·s. The grid combines gamma in {0.001, 0.003, 0.01, 0.03, 0.1, 0.35} with ridge in {0.01, 0.1, 0.5, 2}. One pair serves both channels. Repeating this selection over the full development set gives the [refit configuration](../configs/agent_refit.json).
3. The [validation program](../scripts/validate_surrogate.py) writes row-level predictions, all inner losses, fold scores, rank diagnostics and the selected configuration. R² uses the sum of squared deviations from the evaluation-set mean as denominator. The training-mean skill score and median absolute-error baseline are separate diagnostics.
4. The next check uses 60 additional assemblies. The refit was selected on the 300 development records before solving these cases. The [holdout script](../scripts/validate_holdout.py) fits and predicts before loading the new response histories. Its bootstrap resamples 60 paired errors with replacement 5,000 times using seed 1729. The reported intervals condition on the fitted models and this simulation population.

### New simulations

From library identifiers 1–10,000, exclude the original section identifiers and those used by the two benchmarks. Draw 240 identifiers without replacement from the sorted remainder with NumPy `default_rng(1729)`. Assign consecutive groups of four to NEW_001 through NEW_060. The simulation library contains generated fields. Its size does not count completed simulations. The evaluation checks distinct section content across the development and test sets.

| File under [data/validation](../data/validation) | Content |
|---|---|
| `holdout_sources.csv` | Assembly, section order, library identifier and source digest |
| `holdout_inputs.npz` | Exact interpolation values reconstructed as `intensity_millionths[level_index] / 1e6` in assembly, section, y, x order (60 × 4 × 100 × 100) |
| `holdout_history.csv` | Six outputs at 10 ms intervals from 0 through 50 ms for each new assembly and three repeat controls |
| `holdout_predictions.csv` | All 60 simulated endpoints and both sets of predicted means, ensemble spreads, penalties and selection indicators |

The screening domain measures 60 × 60 × 20 µm. The screening discretization uses 12 × 12 × 3 elements and adaptive backward differentiation with relative tolerance 0.01. Times in the pulse expression are in seconds. Maximum current density is evaluated at 20 ms. Trapezoidal integration of the spatial temperature range uses time in seconds. Repeat solves for SRS_001, SYS_094 and ET_selected agree with the archived outputs at the tested resolution. These controls are excluded from the 60-case scores. All cases share the same library and physical assumptions, so transfer to measured electrical responses remains untested.

### Decision quality and batch size

The two-channel score averages softplus penalties computed from the normalized ensemble mean plus 0.75 times its spread. The comparison score uses the finite-element responses with zero spread. Within each held-out fold, compare the highest-scoring tenth under the two scores. Mean overlap rises from 38% to 54% across repeated folds. On the 60 new assemblies it rises from 2/6 to 3/6. These ranking measures complement the individual response errors.

For the six new cases with lowest predicted penalty, the ratio of mean realized penalty to the full-group mean is 0.763 under the original fit and 0.691 after refitting. Using the thermal channel alone for selection gives 0.682 after refitting. This comparison provides no evidence of a consistent two-channel advantage. The small selected groups limit precision.

At the study batch size, 12 sections yield three assemblies. The upper tenth rounded up selects one assembly. In shuffled triples within held-out folds, the highest predicted and simulated penalties identify the same assembly in 58.8% of cases using the original fit and 61.8% after refitting. Random selection would give one third. This diagnostic concerns a minibatch maximum. Estimating a population tail requires more observations.

## Fig. 5c and the feedback loop

The [recorded series](../data/validation/replay_budgets.csv) tracks the best rank after 20 to 100 queries in increments of five. The fixed policy leads at 25 and 30. The adaptive policy first reaches 0.0324415 at the recorded budget of 45 and the fixed policy at 60. They finish at the same value. This is a comparison of search progress on archived responses. The [paired continuation experiment](matched.md) evaluates new draws with equal output counts and matched update budgets separately.

The [archived event table](../data/validation/replay_events.csv) uses evaluation count as its unique key. The final two budgets share the display epoch 300. These entries describe the historical replay. For example, the event at 30 evaluations records a boost at mean query disagreement 0.356. The released training controller uses a 0.30 cutoff on its own epoch statistic. The event table lacks the full training states and candidate-level query order required to reproduce the original decisions. The 10,000 structural fields and the 300 released response pairs have different roles.

The [controller commands](agent_methods.md#controller-initialization-for-a-new-run) check gradient propagation and replay on a reduced run. The optional initialization change applies only to new runs. The archived trajectory and inference checkpoint predate it.

## Fig. 5d–f and the energy balance

The archived fine discretization uses 40 × 40 × 8 elements. The file `fine_sections_20ms.npz` contains fields for REF and ET at 20 ms. Keys use the case prefix followed by `_J_A_cm2` or `_T_C`. Each array contains four 41 × 41 planes in z, y, x order, at z = 0, 20/3, 40/3 and 20 µm. The x and y spacing is 1.5 µm. Pool 6,724 observations per case. Volume extrema in `fine_power.csv` have a different spatial support.

| Quantity | REF | ET | Relative decrease |
|---|---:|---:|---:|
| Mean of 68 highest section currents (A/cm²) | 97.528 | 41.358 | 57.6% |
| Nodes above 50 A/cm² | 137 | 9 | 93.4% |
| Pooled temperature standard deviation (K) | 13.093 | 2.633 | 79.9% |
| Electrical input over 50 ms (µJ) | 115.321 | 83.105 | 27.9% |

The arrays in `surface_temperatures.npz` use the keys `REF_surface_T_C` and `ET_surface_T_C`. The four frames at z = 0 follow 5, 20, 35 and 50 ms in time, y, x order. The 20 ms frame matches the first registered plane in each case. At 35 ms the surface maxima are 303.79 and 203.09 °C, respectively.

The final row of the table is a retrospective calculation from the archived solutions. Integrate the loaded-face mean voltage relative to ground times imposed current at 0.5 ms output intervals. The electrode area is 1.2 × 10⁻⁹ m². Independently integrate the volume-average Joule source times 7.2 × 10⁻¹⁴ m³. The two energy estimates agree within 9 × 10⁻⁶ in relative terms. The same current pulse delivers less energy to ET. Differences in heating reflect electrical input as well as spatial redistribution.

## Compression

Use [the current compression analysis](balance.md) for force, moment, work and paired decisions. The [two-face diagnostic](relative.md) also gives the fixed-support load scaling. The 63-count result below uses historical arithmetic.

The [original signed face means](../data/validation/original_support_faces.csv) and the [fixed-support sensitivity calculation](../data/validation/fixed_faces.csv) each contain 300 candidates and the two benchmarks. Both stationary calculations use a pressure of 1 MPa at x = 60 µm, the screening discretization and the same material assignments. The mechanical calculation excludes electrical and thermal loading.

The original rigid-motion constraint allows both faces to move. The magnitude of the mean loaded-face displacement reproduces the stored displacement within 1.1 × 10⁻⁸ µm. Relative shortening uses the mean axial displacement at x = 0 minus that at x = 60 µm. For SYS_100 these means are −84.2978 and −84.8719 µm. Their difference is 0.5741 µm, or about 0.96% of the gauge length. Dividing the loaded-face magnitude alone by the length gives 141.45%.

Across the original cases, 35 signed differences are nonpositive. The [audit](../scripts/audit_evidence.py) lists all of them. A separate 10% displacement flag in the [screening check](../scripts/audit_screening.py) identifies 37 large absolute displacements. The criteria overlap in 21 cases. A sign reversal cannot be resolved by taking an absolute value. The historical count of 63 modulus passes reproduces the archived calculation, but its interpretation as relative stiffness requires reassessment.

Section 5.7 defines relative displacement. For CM, the archived magnitude of 0.028660 µm gives 2.094 GPa. The two-face difference in the repeat solve is 0.001889 µm, giving 31.769 GPa under that definition. Of the 265 candidates with positive relative shortening, 149 reach this latter value. The other 35 extend in that calculation. They are retained for direct comparison under both revised loading conditions. This calculation identifies a discrepancy between the displacement definition and the historical modulus export. Neither the signed subset nor the fixed-support run establishes a corrected count for the original boundary condition.

Fixing the face at x = 0 produces positive shortening in all 302 cases. The largest nominal strain is 0.451%. The apparent moduli are 16.220 GPa for CM and 17.651 GPa for ET. Using CM as the benchmark gives 206 modulus passes among 300 candidates, with zero joint passes. CM denotes a selected benchmark. The changed constraint affects the comparison and these results are reported separately. Global nominal strain cannot establish local linearity or calibrate the low-signal material law.

## Fig. 5g–i and individual thresholds

The [full-range plot](full_range.svg) includes SYS_094 at 3,497.18 A/cm², above the 800 A/cm² display limit. Its same-resolution repeat confirms numerical reproducibility at that setting. Mesh convergence has not been tested.

Individual pass counts are 39 for mean current, 73 for maximum current, zero for the temperature-range integral and 96 for the maximum-temperature-rise integral. The ET temperature-range threshold is 0.455012 K·s against a candidate minimum of 0.542781 K·s. This ratio is largest in 290 of 300 cases. Omitting that condition as a sensitivity check gives 18 electrothermal passes and five joint passes using the original modulus convention. With all four conditions, the temperature-range criterion alone excludes every candidate. The zero joint count applies to these sampled candidates and benchmarks.
