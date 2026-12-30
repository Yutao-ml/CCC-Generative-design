# Epoch-270 fields and paired feedback

## Identifying the evaluation population

The final generation log selects epoch 270. The run log records the 14 descriptor means on the floating-point fields underlying the first 500 final exports. The export and the intermediate candidate previews are separate draws. The generator tensor set is unchanged. The [checkpoint record](../data/metadata.json) includes the source and inference digests. The [image index](../data/image_index.csv) links original filenames, ZIP archives and PNG digests. These are archived outputs. Individual sampling states for this export are unavailable.

[Population means](../data/epoch270/descriptor_means.csv) distinguish the logged floating-point means from those recomputed on PNGs. For each descriptor, take the absolute difference between the generated and measured means, divide by the measured mean plus 10⁻⁶, cap at 2 and average over 14 descriptors. The archived baseline aggregate is 0.08050144. The baseline column contains rounded means. The logged generated aggregate is 0.04294079 (46.66% reduction). Reading the PNGs gives 0.04251686 (47.18%). [Individual PNG descriptors](../data/epoch270/png_descriptors.csv) permit a direct check.

The spatial check averages curves over images, then evaluates chord distributions, lineal paths and local area fractions. The measured and generated averages agree with the archived curves to numerical precision. Errors are smaller than those of the archived baseline in 26 of 28 comparisons. Both exceptions concern carbon lineal paths. The [curves file](../data/epoch270/spatial_curves.csv) supplies the full baseline averages. The 20 illustrative GAN images are a separate sample.

## Cohorts and field transfer

The [previous collection](https://github.com/Yutao-ml/CCC-Generative-design/tree/00095a3c1fb16ac59ccf1a1519aaaa48674647bf/data/generated_examples/dmegan) and the historical response tables describe a different population. Historical arrays remain linked to their own responses. All new response labels come from new solves. Never join cohorts by row number.

| Group | Assemblies | Purpose | Section IDs |
|---|---:|---|---|
| DEV | 300 | Fit and five-fold tuning | 1,200 drawn without replacement from 501–10,000 with NumPy default_rng(27019) |
| VAL | 125 | First independent evaluation | Final exports 1–500, in order |
| CAL | 100 | Set the high-current review rule | First 400 of 800 remaining IDs drawn with default_rng(27021) |
| TST | 100 | New evaluation after defining the rule | Last 400 of that draw |

The sampling frame for each random draw is the sorted list of eligible IDs. Each consecutive group of four sections forms one assembly. The [first map](../data/paired/section_map.csv) and [second map](../data/paired/recheck_map.csv) contain original PNG hashes and the corresponding hashes on the solver grid. The 2,500 section IDs and grid hashes are unique. Only VAL includes the source PNGs in this release. Other groups supply the actual 100 × 100 inputs as unsigned 8-bit arrays in row-major section order. DEV has three sequential shards of 100 assemblies each.

A separable pixel-overlap integral transfers the 512 × 512 fields onto a 100 × 100 grid. Round to the nearest 8-bit level, divide by 255 and retain six decimals. During gradient updates the same area integral operates on continuous intensities. Use [populations.py](../scripts/populations.py) to compare distributions on this grid. The Wasserstein distance between distributions of section-mean intensity and VAL is 0.04449 for the historical screening inputs and 0.00353 for DEV. This diagnostic addresses one marginal distribution. It does not establish identical joint statistics.

## Electrothermal targets and model selection

The new solves use the [screening configuration](../configs/response_parameters.json) and [material parameters](../data/model_settings/material_parameters.csv). The domain is 60 × 60 × 20 µm with four section positions. The electrical pulse has amplitude factor 10 A/cm², with decay rates 20 and 100 s⁻¹. The mapped grid has 12 × 12 × 3 elements. Output times are 0, 10, 20, 30, 40 and 50 ms. Relative solver tolerance is 0.01. Histories store temperature extrema, their difference and the mean and maximum current density. The response pair is the spatial maximum at 20 ms in A/cm² and the trapezoidal time integral of the temperature range in K·s. The time index refers to the sampled output. The calculations use COMSOL Multiphysics 6.3.0.290. Reanalysis starts from numerical exports. The full solver project is external.

The same 21 smooth inputs, 12 bootstrap members and 96 random Fourier features serve both channels. Each fold derives medians, interquartile ranges and response scales from its training subset. One shared pair of coefficients minimizes mean squared error normalized by training-fold variance over the two channels. [Grid losses](../data/paired/parameters.json) cover 24 choices. The selected bandwidth parameter is 0.001 and the ridge coefficient is 0.1. All 300 DEV assemblies enter the final frozen fit. No auxiliary predictor or field-based correction is used.

[VAL results](../data/paired/holdout_scores.json) compare the historical fit transferred to VAL, a DEV fit with the original coefficients and the DEV fit with the selected coefficients. The corresponding current R² values are −0.677, −0.007 and 0.071. The tuned fit ranks none of the 13 largest observed currents in its highest 13. VAL111 reaches 539.14 A/cm² at 20 ms against a prediction of 157.81 A/cm². This discrepancy motivates direct verification.

## Review of high current

The queue score is predicted current plus 0.75 times the bootstrap spread. For each reference level, sort scores among CAL cases whose computed current reaches that level. Use the k-th smallest score with k = floor(0.10 × (positive count + 1)). If k is zero, request review of all cases. This empirical priority rule was introduced after inspecting VAL. TST is the separate test. The 135 A/cm² channel scale and DEV 90th percentile are diagnostic levels. Neither is a material safety limit.

[Policy](../data/paired/queue_policy.json) · [Test records](../data/paired/review_outcomes.csv) · [Performance](../data/paired/prospective_scores.json)

On TST the peak-current and temperature-integral R² values are 0.099 and 0.119. The 10 highest current predictions recover 2 of the 10 highest computed values. At the 135 A/cm² reference level, the calibrated cut prioritizes 88 of 100 records and captures 61 of 63 positives. The unadjusted upper score prioritizes 91 and captures 62. At the DEV upper-decile level of 250.21 A/cm², the unadjusted score misses all 12 positives.

Every case has an FE result, including cases below the queue cut. The priority flag controls review order only. Final scoring requires both finite, positive FE endpoints. The highest-current rule has seven calibration positives, so it defers the entire set. This fallback has no computational saving.

The [verified order](../data/paired/verified_screen.csv) is a reanalysis of VAL, separate from TST. Higher upper scores determine earlier review. Lower penalties on complete FE pairs determine the final order. VAL111 moves from position 82 in the review queue to position 124 of 125 in the FE ranking. Identifiers, units and roles of predicted and solved values remain distinct. No compression output is assigned to these new assemblies.

## Paired continuation experiment

The historical [budget replay](validation.md) describes progress through a fixed candidate pool. Here the response distribution is measured on newly generated assemblies. The three initial continuation arms start from the same generator and critic with fresh AdamW states. The comparison keeps the original dimensions, morphology objectives, group size of four and frozen response model. The first window has zero guidance in all three arms. The next gain is logged at the end of each window. Sixteen windows of four generator updates with 12 images per update give 64 updates per continuation. At three assemblies per batch the 10% upper tail consists of one assembly. Window labels 271–286 identify shortened controller windows, not full epochs. No endpoint selection uses the evaluation draws.

| Arm | Procedure | Mean current (A/cm²) | Mean integral (K·s) | Mean loss | Median | 90th percentile |
|---|---|---:|---:|---:|---:|---:|
| B | Original generator | 167.59 | 1.989 | 1.222 | 1.119 | 1.673 |
| Z | Continued with zero gain | 199.31 | 2.007 | 1.311 | 1.213 | 1.815 |
| F | Continued with gain 0.08 | 187.29 | 2.018 | 1.284 | 1.182 | 1.748 |
| A | Continued with event-dependent gain | 178.44 | 1.771 | 1.154 | 1.042 | 1.709 |

Training seeds 6101–6103 each contribute 16 evaluation assemblies per arm. Every pair shares the latent seed (training seed + 2000), injected-noise seed (+ 3000) and draw index. All 192 assemblies were solved. Array files draws_B, draws_Z, draws_F and draws_A follow seed order, then draw order. The three training seeds are the replication units. Cases within a seed share the same generator. The log shows a feedback boost in one of the three adaptive runs. Most differences in applied weight reflect decay. The experiment tests the combined controller at this horizon. A [paired final-window intervention](decay.md) directly evaluates the one boost against geometric decay from the same state.

For each assembly, evaluate the mean of softplus(J/135 − 1) and softplus(I/0.85 − 1), where J and I are the two FE endpoints. This quantity measures realized response penalties. Ensemble spread enters the training objective only. Relative to F and Z, A gives lower mean penalties in all three seed groups and in 41/48 and 44/48 pairs, respectively. Compared with B, A lowers the pooled mean by 5.61% but increases mean current and the 90th percentile of the penalty. One seed shows a higher mean penalty than B. The evidence supports a comparison with equal-budget continuations under these conditions. It does not establish universal improvement over the initial distribution.

[Controller windows](../data/paired/controller_windows.csv) · [All paired endpoints](../data/paired/paired_endpoints.csv) · [Per-seed results](../data/paired/policy_scores.json)

The continuation run used PyTorch 2.9.1 with CUDA 13.0. Adaptive pooling backward can be nondeterministic on CUDA. The released inputs, controller trajectories and time histories support numerical reanalysis on CPU. Regeneration of the three training branches requires a separately held local critic with the checked digest. The generator-only arm can be run with python scripts/paired_training.py --arms B --out results/start. GPU and CPU RNG implementations may differ.
