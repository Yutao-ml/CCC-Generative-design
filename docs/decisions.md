# What the 21-input agent can rank

The [historical holdout comparison](../CORRECTIONS.md#peak-current-density-at-20-ms) gives paired peak-current results before and after the two-parameter refit. The matched 300-case model below uses different training records.

The two response channels estimate peak current density at 20 ms (J in A/cm²) and the temperature-range integral from 0 to 50 ms (I in K·s). For a batch of 12 sections the controller groups four sections per assembly and targets the highest predicted penalty among three assemblies. We measured both individual prediction accuracy and agreement on that decision. [Local perturbations](directions.md) separately test the direction of the feedback gradient. The [paired continuation](decay.md) tests a change in the weight assigned to that gradient.

## Fits and comparisons

Each fit uses the same seven section descriptors, three summaries across sections, 12 bootstrap members, 96 random Fourier features per member, and seed 2646. The section summaries discard the order of the four sections. Two fits with the same input dimension can have different training populations and regularization.

| Fit | Development sample | Gamma | Ridge | Interpretation |
|---|---|---:|---:|---|
| historical300 | 300 historical response pairs | 0.35 | 2 | Reconstruction with the original settings |
| matched300 | 300 epoch-270 DEV cases | 0.001 | 0.1 | Used in the paired continuations and called original21 in the archived comparisons |
| larger5060 | 5,060 development pairs | 0.001 | 0.1 | Larger fitting set with unchanged matched settings |
| tuned5060 | Same 5,060 pairs | 0.003 | 0.5 | Retrospective recalibration of two coefficients |

The 5,060 pairs come from the first 21 columns of the [S development matrix](cohort_s_matrices.md) and its response vector. The first 300 match DEV. Larger fits use all development cases, including earlier evaluations, so no scores from those earlier evaluation sets are attributed to these fits. For the recalibration, the existing five-fold search (seed 27020) minimizes mean squared error divided by the corresponding training-fold variance over both channels. The [24 search results](../data/transfer/fit_grid.csv) use only development records. The choice to perform these additional comparisons followed inspection of the archived results. S, T and Z are retrospective checks of these refits.

## Decisions and individual predictions

| Cohort | Fit | R² J | R² I | Top 1% J recovered | Joint agreement | Thermal-only agreement |
|---|---|---:|---:|---:|---:|---:|
| NEW, 60 | historical300 | 0.039 | 0.146 | 0/1 | 48.82% | 49.70% |
| S, 2,048 | historical300 | −0.156 | −0.143 | 0/21 | 32.28% | 32.45% |
| S | matched300 | 0.076 | 0.136 | 0/21 | 51.68% | 51.53% |
| S | larger5060 | 0.090 | 0.164 | 1/21 | 52.85% | 51.79% |
| S | tuned5060 | 0.089 | 0.165 | 1/21 | 52.88% | 51.85% |
| T, 2,048 | matched300 | 0.103 | 0.164 | 1/21 | 52.62% | 52.62% |
| T | tuned5060 | 0.116 | 0.195 | 0/21 | 54.33% | 53.48% |
| Z, 8,192 | matched300 | 0.040 | 0.144 | 2/82 | 51.64% | 51.55% |
| Z | tuned5060 | 0.046 | 0.175 | 2/82 | 53.16% | 52.42% |

[All 13 comparisons](../data/transfer/decisions.csv) · [Case-level values and spreads](../data/transfer/case_scores.csv)

NEW tests the historical fit on separate sections from its own library. Applying this fit to S, T or Z tests transfer to a different input population. The matched fit ranks joint penalties better than random selection (one third) within these cohorts. Its gain over ranking by the thermal channel alone is small. Enlarging the fitting set improves joint agreement by about one to two percentage points. The highest currents remain difficult to identify.

For each channel we add 0.75 times the ensemble standard deviation to the mean, divide by 135 or 0.85, subtract one and apply softplus. The joint score averages the two terms. The finite-element (FE) reference uses the same function of the observed endpoints with zero spread. Both ablations rank by one predicted channel and keep the same joint reference. The current_triples column instead tests the upper current score against J alone.

The agreement statistic includes every unordered triple in the evaluation cohort. If one assembly exceeds c others under both rankings, it is the common winner of c(c−1)/2 triples. Summing over assemblies and dividing by the total number of triples gives the exact fraction. The later row wins a tie. Overlapping triples share observations and cannot be counted as independent experiments. Top 1% recovery uses the largest ceiling(n/100) ensemble means and the corresponding set of FE peaks over assemblies. The nodal upper tail within one assembly is a separate statistic.

## Verification of extreme responses

[Complete FE order](../data/transfer/verified_order.csv) uses the matched300 upper penalty to order review, highest first. Final ranks use the observed joint penalty, lowest first. All 12,288 records receive a decision based on their six time points. No predicted value can clear a candidate or eliminate it. The check stops on missing cases, mismatched order, invalid extrema or inconsistent endpoints. This retrospective procedure requires complete FE coverage and makes no claim of saved solves. It does not improve the accuracy of J or certify guidance during training.

## Follow-up evidence and sensitivity

| Evaluation | Structural inputs | R² J | R² I | Range of J R² across single-case deletions |
|---|---|---:|---:|---:|
| S candidate | adjacent71 | 0.594 | 0.734 | 0.484–0.612 |
| S matched control | matched_revised71 | 0.647 | 0.734 | 0.458–0.662 |
| T retest, unchanged fit | matched_revised71 | 0.316 | 0.727 | 0.262–0.405 |
| Z later model, 41,412 fitting cases | outer71 | 0.420 | 0.742 | 0.301–0.512 |

S0312 accounts for 35.3% of the current sum of squares about the S mean. Removing that single observation as a diagnostic reverses the order of the first two fits. The [influence table](../data/transfer/influence.csv) computes these ranges over all possible single deletions without refitting. Reported primary values include every case. The control was chosen for T after examining S. The Z model changed its features and fitting set. These extended fits provide context on generalization and cannot quantify the accuracy of the original 21-input controller.

## Files and checks

Run `python scripts/decision_check.py` and `python scripts/verified_decisions.py`. The first rebuilds the 21 inputs for NEW and S, checks identifiers, refits models and evaluates the joint decision. It verifies that the archived forecast labelled original21 is reproduced by matched300. It checks exact descriptor-row uniqueness across the 5,060 fitting cases and S/T/Z. Section-level hashes are available for DEV, VAL, CAL, TST, S, T and Z. Coverage of the remaining development pairs is limited to the descriptor table.

The [T](../data/transfer/T.npz) and [Z](../data/transfer/Z.npz) archives store ordered case identifiers (ids), 21 descriptors (x21), recorded endpoints (observed), forecast arrays indexed by case, method and channel (forecast, methods), and six rows per case (history). Columns are time in ms, maximum and minimum temperature in °C, their range in K, and mean and maximum current density in A/cm². The history comes from numerical exports. Descriptors were recomputed from the packed, ordered four-section fields using the common encoder. stack_sha256 contains hexadecimal digests of the row-major uint8 grids and section_sha256 holds the corresponding 32-byte digests per section. T and Z permit 21-input refitting and rescoring all stored forecasts. The [extended T matrices](../data/peak_current/T_inputs.npz) also support [fixed-model replay on S and T](peak_current.md). S includes the ordered evaluation fields. Re-extracting extended descriptors from raw T or Z fields requires additional inputs.
