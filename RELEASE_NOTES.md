# Version 1.15.0

The [compression reanalysis](docs/balance.md) adds 302 stationary solves under opposed pressures and 40 targeted checks for each one-sided loading condition. The 40 include all 35 historical extensions. Each solve records the two face means, areas, centroids, volume, total force and moment reactions, strain energy and a local stress diagnostic.

- **Correction.** The former one-sided load with rigid-motion suppression is retained for diagnosis only. Both revised comparisons use positive relative shortening and their own CM references. Earlier source tables are preserved.
- **Screen.** The bonded-end model gives 206 passes. Opposed uniform pressures give 177. The [paired results](data/balance/supported_screen.csv) agree on 176 passes and 93 failures. No candidate satisfies all four electrothermal limits.
- **Checks.** Run `python scripts/check_balance.py` for the [numerical residuals](data/balance/residuals.csv), cross-work and thresholds. The default example adds `supported_screen.csv` and `support_summary.json`. The [comparison](docs/compression_comparison.svg) and [agreement](docs/support_agreement.svg) plots retain the complete candidate range.
- **Scope.** The fixed-end displacements are reused for the full population, with 40 direct repeats. All new calculations are linear stationary mechanical solves on the existing screening mesh. There are no new electrothermal solves, generator updates or changes to the response forecasts.

# Version 1.14.2

[Peak current prediction](docs/peak_current.md) now includes the T descriptor matrices, paired errors, descending ranks and a plot of all 4,096 cases. The new [replay](scripts/peak_current.py) fits each ensemble once and applies it to S and T. All targets come from the retained FE histories.

- **Model selection.** The 71-input comparison fit reached current R² of 0.6473 on S and 0.3156 on T after selection on S. The prespecified candidate reached 0.5940 and 0.4295, respectively.
- **Extreme cases.** On T, the selected fit identified 10 of the 21 highest FE peaks within its first 21 ranks and 14 within its first 205. Seven fell outside that larger set. The original controller, FE-based final ranks and compression calculations are unchanged.
- **Verification.** Run `python scripts/peak_current.py` followed by `python scripts/peak_plot.py`. The [paired analysis](data/peak_current/paired_errors.csv) compares 21 and 71 inputs using the same fitting cases.

# Version 1.14.1

This patch consolidates the [numerical corrections and planned revisions](CORRECTIONS.md). The numerical evidence comes from existing records. Model weights, simulation results and earlier prediction tables are unchanged.

- **Compression calculation.** Relative face motion supersedes the earlier single-face interpretation. The signed decision distinguishes 149 passes, 116 failures and 35 unresolved cases. Mechanical verification of the original support remains open.
- **Peak-current evaluation.** The comparison now reports both fitted settings on the same 60 cases, including prediction error at the highest observed peak. Full FE histories are required to finalize the transfer rankings.
- **Verification.** Run `python scripts/verify_update.py` to recompute both comparisons and check [the stored values](data/update_metrics.json).

# Version 1.14.0

See [numerical corrections](CORRECTIONS.md) for the change in interpretation and the status of the original counts.

- Switched the default mechanical screen to signed face pairs. The old one-face calculation remains available for comparison. The [compression analysis](docs/relative.md) gives the magnitude calculation, pending cases, alternative fixed support, two load levels and one-at-a-time threshold omissions.
- Added [20 paired direction checks](docs/directions.md) for each of two frozen settings of the 21-input model. These include 80 perturbed field solves and two repeats of unchanged fields.
- Branched from a common training state at the only observed gain increase and added [16 FE solves for decay alone](docs/decay.md). The adaptive branch regenerated the archived input stacks byte for byte. No critic weights are distributed.
- Added [T and Z histories, influence statistics and model comparisons](docs/decisions.md). The expanded 21-input fits use no auxiliary model. The 71- and 72-input experiments remain separate. Recomputed final ranks require complete FE histories.
- Added [input-energy normalization and a two-setting comparison](docs/response_context.md). Analysis of the two available settings leaves discretization error unresolved.
- The original generator, archived FE values and historical simulation records are unchanged. All new perturbations and the decay branch have separate identifiers. New comparisons are retrospective and have no effect on the earlier runs.

# Version 1.13.0

This update adds [cohort S](docs/cohort_s.md) to the public 1.9.0 baseline. The new data cover all 2,048 test structures and all five fitted configurations. The generator checkpoint, its 500 image exports, historical screening data, controller and feedback experiments are unchanged.

The prespecified candidate met the thermal target and fell below the peak-current target. The matched control was selected for further testing after the S comparison. The [follow-up summary](docs/cohort_s.md#subsequent-tests) distinguishes that fixed-fit test from the later feature revision. All reported point estimates use full cohorts.

Run `python scripts/verify_cohort_s.py --bootstrap` to check the stored data and intervals. Run `python scripts/replay_s.py` to reproduce the five prediction sets from archived matrices.

# Version 1.9.0

## Epoch-270 data

The 500 illustrative DME-GAN images from [version 1.8.0](https://github.com/Yutao-ml/CCC-Generative-design/tree/00095a3c1fb16ac59ccf1a1519aaaa48674647bf) are replaced by the 500 final exports identified in the generation log. Each PNG is stored unchanged inside a ZIP archive. The selected generator, the 32 characterization images, the 80 comparison examples and the historical response records are unchanged. The historical library cannot be relabeled as output of this checkpoint.

## New numerical checks

- 300 matched training assemblies, 125 validation assemblies, 100 calibration assemblies and 100 additional test assemblies have disjoint section IDs. The [matched analysis](docs/matched.md) records the training-only selection procedure and the two held-out evaluations.
- The original 21-input architecture is retained. Updated inputs improve population alignment. Peak-current prediction remains insufficient for exclusion decisions. The [new electrothermal ranking](data/paired/verified_screen.csv) uses all 125 FE pairs, including extreme responses. It is independent of historical combined mechanical and electrothermal counts.
- Three training seeds compare the original generator, unguided continuation, fixed guidance and adaptive guidance. Each arm supplies 48 new assemblies without filtering. The adaptive arm reduces mean FE penalty by 10.16% relative to fixed guidance and 12.02% relative to unguided continuation. Its upper decile boundary exceeds the original generator's. See [per-seed differences](data/paired/policy_scores.json).
- The [fixed-pool replay](docs/validation.md) is preserved. It measures query efficiency. The independent continuation experiment measures new generator draws.
- The original compression convention and [two-face displacement checks](docs/validation.md#compression) remain separate. This update makes no change to mechanical results.

## Reuse

The image reader, index and tests now support checked archive members. Code using the old standalone paths can extract the collection with `python scripts/image_store.py --out results/epoch270`. Historical results remain accessible through the [previous release notes](https://github.com/Yutao-ml/CCC-Generative-design/blob/00095a3c1fb16ac59ccf1a1519aaaa48674647bf/RELEASE_NOTES.md).
