# Data and code availability

The [versioned correction record](CORRECTIONS.md) documents the change to relative displacement, the limits of peak-current estimates and the planned updates to associated figures and tables.

## Data

The [project repository](https://github.com/Yutao-ml/CCC-Generative-design) contains measured carbon maps, generated examples, the selected inference checkpoint and the retained response records. [Data definitions](docs/data_dictionary.md) describe the populations and units. [Supplementary validation](docs/validation.md) includes 60 additional assemblies from the same structural library, three repeat electrothermal solves, signed face means, recorded replay budgets, and the registered section and power data for REF and ET.

[Cohort S](docs/cohort_s.md) adds 2,048 four-section stacks, the corresponding six-point response histories, five sets of predictions and the descriptor matrices and training responses for refitting. The [transfer records](docs/decisions.md) add case-level forecasts, screening histories and 21-variable descriptors for the T and Z evaluations. The [relative compression analysis](docs/relative.md) preserves both boundary conditions. [Feedback tests](docs/directions.md) include 80 perturbed inputs and two repeat solves. The [decay comparison](docs/decay.md) adds 16 finite-element evaluations.

The [current prediction archive](data/peak_current/) adds the extended input matrices for T, rank tables for all 4,096 S and T cases, paired errors and summary statistics. The [protocol](docs/peak_current.md) specifies how the comparison fit was chosen and how the highest peaks were counted.

The [mechanical archive](data/balance/) includes the ordered solver outputs, computed balance residuals, candidate decisions and [loading definitions](docs/balance.md). The [Python check](scripts/check_balance.py) reproduces the analysis using these tables. The [Java driver](scripts/FaceBalance.java) documents the settings used for the additional solves. Independent new solves require a compatible licensed installation, the external native model template and its ordered interpolation inputs.

## Code

The repository contains DME-GAN inference, descriptor analysis, response screening, a differentiable random-Fourier-feature ensemble, controller training and replay, and scripts for testing the original and refitted ensemble. [Release notes](RELEASE_NOTES.md) identify the changes from the study configuration. The [reproduction commands](README.md#run-the-checks) use stored FE outputs. [Matched records](docs/matched.md) add new FE evaluations, all paired outcomes and a review-queue analysis. The continuation script requires a separate local critic. The complete structure library, the original solver projects and all historical generator training runs are outside this example archive.

The [S audit](scripts/verify_cohort_s.py) verifies inputs and recomputes performance statistics. The [regression replay](scripts/replay_s.py) refits the five ensembles on the CPU using saved descriptors. The [two-cohort replay](scripts/peak_current.py) reproduces the matched comparisons, and the [plot script](scripts/peak_plot.py) rebuilds the two-panel figure from the case ranks.
