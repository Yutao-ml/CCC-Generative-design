# Numerical corrections and scope of the results

Version 1.15.0 separates an error in displacement measurement from the boundary conditions of the compression test. [Current tables and plots](docs/balance.md) replace the earlier mechanical screening results. The [fixed-model transfer check](docs/peak_current.md) and the FE-based final electrothermal rankings remain unchanged.

**Revision status.** Numerical displays using 2.094 GPa, 63 passes and 237 failures need revision. For the revised screen, plot all 300 mechanical ratios against the four-condition electrothermal ratio, with a separate threshold for each loading condition. Distinguish the 21-input feedback model from the later 71-input comparison in any updated descriptions.

Run `python scripts/check_balance.py` for the current compression results. Run `python scripts/verify_update.py` to check the [prior arithmetic and holdout results](data/update_metrics.json).

## Compression and screening

| Quantity | Original loaded face | Original relative magnitude | Fixed end | Opposed pressures |
|---|---:|---:|---:|---:|
| CM benchmark or diagnostic (GPa) | 2.094 | 31.769 | 16.220 | 15.904 |
| At or above CM among 300 | 63 | 151 | 206 | 177 |
| All four electrothermal limits and CM | 0 | 0 | 0 | 0 |

The first two columns are historical diagnostics. Applying a sign check to the second column leaves 149 passes, 116 failures and 35 extensions. All 35 shorten with a fixed end and with opposed pressures. The previous sign exclusions are unnecessary in these two screens. The [full comparison](data/balance/supported_screen.csv) identifies the 31 cases whose classification depends on the revised loading condition.

The original condition satisfies global equilibrium in the 40 checked cases through reactions at rigid-motion constraints. These constraints provide no prescribed support plane. The two revised loading conditions give distinct apparent stiffnesses. Their agreement on 176 passing candidates is a paired sensitivity result. Experimental validation and a calibrated nonlinear description of highly loaded local regions remain open.

The temperature-range integral alone excludes all 300 candidates. ET reaches CM under both revised conditions and is a separate reference. No inference of a universal trade-off follows from zero joint passes in this cohort.

## Peak current density at 20 ms

The historical 21-input model was refitted on the same 300 training cases. The bandwidth parameter changed from 0.35 to 0.01 and the ridge coefficient from 2.0 to 0.5. The 12-member ensemble, 96 random Fourier features per member, target definition and [60 held-out cases](data/validation/holdout_predictions.csv) were unchanged. The comparison uses the spatial maximum of current density at 20 ms in each assembly.

| Same-library holdout | Original fit | Recalibrated fit |
|---|---:|---:|
| R² for peak current density | 0.0393 | 0.1303 |
| Mean absolute error (A/cm²) | 54.88 | 50.74 |
| Overlap of the six highest predicted and six highest FE currents | 1/6 | 2/6 |
| Prediction for the largest FE peak of 729.53 A/cm² | 221.05 | 266.20 |

The mean absolute error decreased by 4.14 A/cm². The [paired 95% bootstrap interval](docs/prediction_validation.txt) for this decrease spans zero (−4.69 to 13.29 A/cm²). A constant prediction at the training median achieved 47.21 A/cm². The refit still underestimated the highest current by a wide margin. These results support a numerical improvement on this holdout, with substantial uncertainty about transfer to other cases.

**How the updated workflow uses predictions.** In the [transfer checks](docs/decisions.md), the predictions establish a queue for FE evaluation. The [final ranking](data/transfer/verified_order.csv) uses FE endpoints for every case. Missing or inconsistent histories stop the ranking procedure. This verification step prevents a low prediction alone from clearing a candidate. It has no effect on the accuracy of earlier predictions or on completed training runs.

The transfer checks use a separate epoch-270 fitting population. Its 300-case model recovered 0/21, 1/21 and 2/82 of the top 1% of FE peaks on S, T and Z. The 5,060-case recalibration recovered 1/21, 0/21 and 2/82, respectively. [All comparisons](data/transfer/decisions.csv) retain the original cohorts. Local feedback results and the later 71-input experiments answer different questions from peak-current prediction by the historical fit.

### Structural inputs and retesting

The later analysis compares current estimates from 21 and 71 inputs with the same 5,060 training pairs. The prespecified 71-input fit achieved R² = 0.5940 on S. After evaluating S, the matched 71-input fit (R² = 0.6473) was selected for retesting. On T its R² was 0.3156, compared with 0.1158 for the 21-input recalibration on these training pairs.

When 205 of 2,048 cases were ranked first for review, the matched fit captured 17 of the 21 highest peaks on S and 14 on T, compared with nine and four for the 21-input fit. Magnitudes of the highest peaks were frequently underestimated. These [retrospective rankings](docs/peak_current.md#interpreting-the-extremes) quantify the potential of the extended representation for triage. The historical controller and the 60-case estimates above are unchanged.

## Different questions about feedback

| Evidence | Supported interpretation | Remaining uncertainty |
|---|---|---|
| [Historical query record](data/validation/replay_budgets.csv) | Adaptive and fixed policies first reached the same best recorded rank at 45 and 60 queries. | Their final recorded ranks are equal. There are 10,000 library fields and 300 historical response pairs. The complete query sequence is unavailable. |
| [Original configuration and refit](docs/directions.md) | 11/20 and 17/20 local descent steps gave lower FE penalties than the corresponding opposite steps. | The refit used the same selected structures and was assessed after the original test. A local field perturbation cannot reproduce a complete generator update. |
| [Paired generator continuations](docs/decay.md) | One isolated feedback increase reduced mean FE loss by 17.57% over decay at the same state. | Of three seeds only one showed this increase. The 16 evaluation pairs share that state. Across all seeds, the mean current and upper loss quantile remain higher than the starting generator's. |
| [Prediction and ranking](docs/decisions.md) | The matched 21-input ensemble provides some joint ranking information. | The highest currents are poorly resolved. All final ranks in the transfer check require full FE histories. The 71-input comparisons are later experiments. |

The released controller uses three complete assemblies per 12-section update. Taking the top tenth rounded up selects the batch maximum. Its guard monitors training-curve health and critic separation. Morphology enters through the generator losses. The [historical trajectory and the continuation](docs/decay.md) use different control settings.

## Electrothermal comparison

The same applied current delivers less energy to ET than to REF. [Time-aligned diagnostics](docs/response_context.md) retain the unadjusted observations and compare temperature dispersion per unit input and relative to mean heating. The two ET exports differ in numerical settings and lack a shared field digest, which prevents a mesh-only attribution. The [full-range distribution](docs/full_range.svg) includes SYS_094 at 3,497.18 A/cm².
