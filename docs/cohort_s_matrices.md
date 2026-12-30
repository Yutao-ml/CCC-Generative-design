# Refit from stored morphology descriptors

Run `python scripts/replay_s.py` from the repository root after installing the project dependencies. This CPU check refits each ensemble using the saved design matrices and training responses. It verifies both predictions for every S stack against `predictions.csv`. The S response histories do not enter the regressions. The replay starts at the descriptor stage and covers the regression step only.

| Fit | Training rows | Inputs | Gamma | Ridge coefficient |
|---|---:|---:|---:|---:|
| adjacent71 | 5,060 | 71 | 0.0000001 | 0.00005 |
| matched_revised71 | 5,060 | 71 | 0.0000001 | 0.00005 |
| revised71 | 4,036 | 71 | 0.0000001 | 0.00005 |
| directional72 | 625 | 72 | 0.001 | 0.1 |
| original21 | 300 | 21 | 0.001 | 0.1 |

All fits use the existing bootstrap ridge ensemble with 12 members, 96 random Fourier features per member and pseudorandom seed 2646. The input and response medians and interquartile ranges are computed from each training subset. The primary fit and matched control share the same rows and all but four morphology columns. Comparisons with the other controls also reflect differences in training size or settings.

The NumPy archive `data/cohort_s/fit_inputs.npz` uses the following keys. Column numbers below start at one. All numeric matrices are stored in double precision. The regression module converts fitted coefficients and inference inputs to single precision.

- `ids` and `fields_sha256` align each test row with the corresponding input stack. The test rows follow the prediction table from S0001 to S2048.
- `train_y` contains 5,060 response pairs in the original training order. The first column is peak current density at 20 ms in A/cm². The second column is the temperature-range integral in K·s. Each fit uses the first rows up to its training size.
- `train_x` and `test_x` hold the 71 morphology columns for adjacent71.
- `train_matched` and `test_matched` replace columns 57–60 with the matched control's four support descriptors.
- `train_previous` and `test_previous` replace columns 66–71 of the matched control to reconstruct revised71 after selecting the appropriate training rows.
- `train_directional` and `test_directional` append 16 columns to the shared first 56 columns to reconstruct directional72. The first 21 shared columns give original21, labelled matched300 in the [transfer checks](decisions.md).

Only identical numeric blocks were deduplicated. The prediction check uses the source comparison tolerances (absolute 0.012 and relative 0.0002) to accommodate numerical variation across linear algebra libraries. The archived predictions determine the reported metrics.

## Fixed-model comparison on S and T

The [two-cohort replay](../scripts/peak_current.py) uses the first 21 shared columns of all 5,060 development rows for `tuned5060` (gamma 0.003, ridge coefficient 0.5). This comparator replaces the earlier `revised71` fit in the two-cohort table. The other four fits are common to both analyses. The [T matrices](../data/peak_current/T_inputs.npz) supply `x` (matched 71), `a` (adjacent 71) and `b` (directional 72). Their rows follow T0001 through T2048. The replay verifies the shared 21 columns against the ordered T response archive and checks both predicted channels against the retained forecasts.
