# Carbon-ceramic microstructure design

[Version 1.15.0](RELEASE_NOTES.md) revises the mechanical screen using signed face motion, support reactions and two loading conditions. All 300 candidates and both reference assemblies are retained. The generator, the 500 maps, the electrothermal finite-element (FE) histories and the agent models are unchanged.

## Compression screening

The former 2.094 GPa value used the motion of one face. Both faces could move, and the rigid-motion constraints carried the applied load. The relative-motion result of 31.769 GPa under that condition also depends on those restraints. We retired both values as compression benchmarks.

| Loading condition | CM threshold | Reaching CM | Meeting all five criteria |
|---|---:|---:|---:|
| One fixed face | 16.220 GPa | 206/300 | 0/300 |
| Equal opposed pressures | 15.904 GPa | 177/300 | 0/300 |

All 35 previously extending cases shorten in both comparisons. The decisions agree for 269 candidates, including 176 reaching both mechanical thresholds. Fixed-end apparent moduli are at least twice the opposed-load values in 20 cases. The temperature-range integral alone excludes all 300 at the specified electrothermal limits. The counts describe a linear numerical screen with boundary-dependent stiffness. Global balance checks do not establish material behavior at large local strains.

[Analysis and figures](docs/balance.md) · [Paired decisions](data/balance/supported_screen.csv) · [382 solver records](data/balance/solver_rows.csv) · [Recompute](scripts/check_balance.py)

## Peak current prediction

The 71-input extension retains section order and local carbon distributions in the same 12-member random Fourier feature ensemble. At 20 ms, it placed about half of the 21 highest FE peaks in the top 21 predictions in each cohort. Both fits below used the same 5,060 training cases. Each cohort contains 2,048 separate evaluation cases.

| Cohort | Inputs | Current R² | Highest 21 FE peaks in first 21 ranks | Highest 21 FE peaks in first 205 ranks |
|---|---:|---:|---:|---:|
| S · selection | 21 | 0.0891 | 1 | 9 |
| S · selection | 71 | **0.6473** | 11 | 17 |
| T · retest | 21 | 0.1158 | 0 | 4 |
| T · retest | 71 | **0.3156** | 10 | 14 |

The prespecified 71-input candidate reached R² = 0.5940 on S. The table shows the matched variant selected after examining S and then tested unchanged on T. On T, its mean absolute error fell by 13.38 A/cm² relative to the 21-input fit. It underestimated 15 of the 21 highest FE peaks. These results support prioritizing high-current cases for FE evaluation. Final rankings still use complete FE histories. The original feedback controller retains its 21 inputs.

[Analysis and scatter plot](docs/peak_current.md) · [Five fits on both cohorts](data/peak_current/scores.csv) · [Individual predictions](data/peak_current/case_ranks.csv) · [Paired errors](data/peak_current/paired_errors.csv)

## Numerical update

**Historical 21-input fit.** On the same 60 held-out assemblies, recalibrating two coefficients of the 21-input model increased R² from **0.039 to 0.130**. The number of correctly identified cases among the six highest currents rose from **one to two**. Extreme currents remain difficult to predict. In the updated screening workflow, predictions set the evaluation order and complete FE results determine the final ranking.

[Correction record and planned revisions](CORRECTIONS.md) · [Recomputed values](data/update_metrics.json) · [Verification script](scripts/verify_update.py)

## Repository guide

| Task | Data and results |
|---|---|
| Compare supported compression | [Loading protocol](docs/balance.md), [agreement plot](docs/support_agreement.svg) and [residuals](data/balance/residuals.csv) |
| Audit the original boundaries | [Two-face results and load check](docs/relative.md), [all 302 records](data/relative/face_screen.csv) and [threshold sensitivity](data/relative/summary.json) |
| Test the original gradient | [Protocol and results](docs/directions.md), [historical fit](data/directions/paired.csv) and [two-parameter refit](data/directions/refit_paired.csv) |
| Test ranking and transfer | [Methods](docs/decisions.md), [all 21-input tests](data/transfer/decisions.csv), [individual predictions](data/transfer/case_scores.csv) and [verified order](data/transfer/verified_order.csv) |
| Isolate an observed feedback increase | [Matched final-window comparison](docs/decay.md) and [16 paired outcomes](data/decay/branch_pairs.csv) |
| Examine heating and sampling | [Time-matched input, temperature and current distributions](docs/response_context.md) |
| Verify the final export | [Image index](data/image_index.csv), [descriptor means](data/epoch270/descriptor_means.csv) and [spatial curves](data/epoch270/spatial_curves.csv) |
| Check the response model | [Fitting and validation](docs/matched.md), [held-out scores](data/paired/holdout_scores.json) and [independent test](data/paired/prospective_scores.json) |
| Compare structural inputs on cohort S | [Test design](docs/cohort_s.md), [2,048 FE histories](data/cohort_s/S_history.csv), [five sets of forecasts](data/cohort_s/predictions.csv) and [scores](data/cohort_s/scores.csv) |
| Examine the screening order | [125 assemblies](data/paired/verified_screen.csv) ranked by finite-element (FE) results. Predicted current is used for prioritization only. |
| Compare feedback policies | [192 paired outcomes](data/paired/paired_endpoints.csv), [window log](data/paired/controller_windows.csv) and [results by training seed](data/paired/policy_scores.json) |
| Recheck the historical library | [Definitions](docs/data_dictionary.md), [historical tests](docs/validation.md), [compression](docs/validation.md#compression) and [full-range plot](docs/full_range.svg) |

The [subsequent tests](docs/cohort_s.md#subsequent-tests) distinguish the fixed-model retest on T from a later fit evaluated on Z.

## Run the checks

Use Python 3.12 in a fresh environment from the repository root. No FE solver or critic weights are needed to check the stored results.

```sh
python scripts/verify_manifest.py .
python scripts/verify_update.py
python -m pip install -r requirements.txt
python scripts/verify_cohort_s.py --bootstrap
python scripts/replay_s.py
python scripts/peak_current.py
python scripts/peak_plot.py
python scripts/relative_screen.py
python scripts/load_scaling.py
python scripts/check_balance.py
python scripts/compression_plot.py
python scripts/support_agreement.py
python scripts/gradient_probe.py
python scripts/gradient_probe.py --refit
python scripts/direction_summary.py
python scripts/decision_check.py
python scripts/verified_decisions.py
python scripts/decay_audit.py
python scripts/paired_predictions.py
python scripts/response_context.py
python scripts/verify_epoch.py
python scripts/verify_matched.py
python scripts/screen_matched.py
python scripts/populations.py
```

The 500 PNGs are stored in 20 ZIP files. The scripts read each member directly. To extract them or generate new fields, use new output directories.

```sh
python scripts/image_store.py --out results/epoch270
python scripts/run_examples.py --out results/examples --device cpu --count 2
```

## Historical checks

The default example writes `supported_screen.csv` for current decisions and `face_screen.csv` for the earlier displacement audit. Append `--legacy-screen` to the example command to generate the former single-face sensitivity tables as well. Historical counts use that older convention.

```sh
python scripts/audit_screening.py --out results/screening
python scripts/audit_evidence.py --out results/evidence
python scripts/validate_surrogate.py --nested --nested-repeats --out results/cv
python scripts/validate_holdout.py --out results/holdout
```

For the test suite, install `requirements-dev.txt` and run `python -m pytest -q`. See [training](docs/agent_methods.md) and [matched experiments](docs/matched.md) for the scope of the numerical exports and the continuation requirements.

[Availability](AVAILABILITY.md) · [Citation](CITATION.cff) · [MIT code license](LICENSE) · [CC BY 4.0 data and weights](data/LICENSE.md)
