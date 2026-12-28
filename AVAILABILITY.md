# Data and code availability

## Data

The [project repository](https://github.com/Yutao-ml/CCC-Generative-design) contains measured carbon maps, generated examples, the selected inference checkpoint and the retained response records. [Data definitions](docs/data_dictionary.md) describe the populations and units. [Supplementary validation](docs/validation.md) includes 60 additional assemblies from the same structural library, three repeat electrothermal solves, signed face means, recorded replay budgets, and the registered section and power data for REF and ET.

## Code

The repository contains DME-GAN inference, descriptor analysis, response screening, a differentiable random-Fourier-feature ensemble, controller training and replay, and scripts for testing the original and refitted ensemble. [Release notes](RELEASE_NOTES.md) identify the changes from the study configuration. The [reproduction commands](README.md#run-the-checks) use stored FE outputs. [Matched records](docs/matched.md) add new FE evaluations, all paired outcomes and a review-queue analysis. The continuation script requires a separate local critic. The complete structure library, the original solver projects and all historical generator training runs are outside this example archive.
