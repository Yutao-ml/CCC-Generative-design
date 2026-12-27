# Release 1.8.0

This post-submission update separates the study calculations from additional validation. It retains the archived response tables, image collection and inference parameters. No historical labels, candidate counts or field values were adjusted to improve a score.

## Restoration and verification

The previous main branch contained incomplete agent definitions and a missing feature table. This release restores the paired smooth inputs, controller and validation entry points from the [complete 1.6.3 revision](https://github.com/Yutao-ml/CCC-Generative-design/tree/f81929074a4a2e811273ff610e5fe224aaf7a1fb) and rebuilds the manifest. The validation record reports both study endpoints. Earlier scores from a field-assisted estimator do not describe the manuscript surrogate and are outside the comparisons in this release.

## Additional calculations

- Both settings use the same 21 inputs, 12 bootstrap ridge models and 96 random Fourier features per model. The original parameters remain the default. The optional refit changes only the shared kernel and ridge coefficients. The inner-fold criterion uses both physical response channels on their original scales.
- Sixty new assemblies from the same library were evaluated after parameter selection. Their 240 sections are disjoint from the development sections. Three repeat solves check numerical agreement with archived records. [Scores and protocol](docs/prediction_validation.txt) include the weaker peak-current results.
- The optional `--initialize-feedback-gain` switch addresses zero gain persisting through multiplicative attenuation. Use the same switch for a new training run and its replay. It has no role in scoring the frozen ensemble. A reduced test now retains all ensemble members and features.
- The archived Fig. 5c budget series, section-level observations and terminal power data support the [response audit](docs/validation.md). The representative cases received the same pulse with different terminal voltages.
- All 302 compression cases were solved again at 1 MPa under the original rigid-motion suppression and separately with a fixed support. The stored CM value of 2.094 GPa reproduces the loaded-face magnitude convention. The original-support repeat gives 31.769 GPa from the two face means under the relative displacement definition in Section 5.7. Thirty-five candidates have nonpositive relative shortening. This discrepancy requires review. The second condition changes the boundary constraint. Its counts must remain separate from the historical Fig. 5h–i counts.
- The full-range plot includes SYS_094. A repeat solve confirmed the archived value at the screening resolution. The extreme peak remains in every development-set analysis.

The new validation measures prediction on simulated assemblies and supports a numerical audit of the reported comparisons. A prospective comparison of freshly generated populations under matched simulation budgets remains open.
