# Local feedback directions on 20 assemblies

A regression score measures the level of the response. A feedback update also depends on how the predicted loss changes with a small change in its inputs. We evaluated the sign of this change in a paired finite-element (FE) experiment. The comparison uses a fixed set of 20 assemblies selected by the original controller. A separate [generator intervention](decay.md) addresses parameter updates.

## Design

1. Take the [60 held-out assemblies](../data/validation/holdout_sources.csv) from the historical library in their recorded order. Form 20 consecutive groups of three. For each group select the assembly with the highest predicted two-channel upper penalty using the historical fit. Each group uses twelve sections. No FE outcome enters the selection.
2. Freeze the selected inputs and compare two versions of the same ensemble on the same 300 historical training pairs. Both have 21 inputs and 12 members with 96 random Fourier features. The original uses gamma 0.35 and ridge 2. The prior [refit](../configs/agent_refit.json) uses 0.01 and 0.5, respectively. Both historical fits use a different training population and settings from the DEV fit used for paired generator continuation.
3. Differentiate the unit-gain loss with respect to four normalized 100 × 100 input fields. For the refit use the same active structure even if the refit would choose a different member of the triple. Divide the gradient by its root mean square and multiply by 0.005. Cap each component of this perturbation at ±0.02. Add and subtract it, clip intensities to [0, 1] and round to six decimals. Clipping affects the realized perturbation. The intended contrast is a finite local step.
4. Solve both directions for each configuration using the same [screening settings](../configs/response_parameters.json) and [material constants](../data/model_settings/material_parameters.csv). The 80 new evaluations use the 12 × 12 × 3 discretization, a 10 ms output interval and the common current pulse. Two additional solves of unchanged inputs from groups 1 and 20 check agreement with the historical endpoints. They do not enter the 20 pairs. The refit comparison was conducted after viewing the original direction check.

The combined FE loss is the mean of softplus(J/135 − 1) and softplus(I/0.85 − 1). J is the maximum current density in A/cm² at 20 ms. I integrates the spatial temperature range over 50 ms in K·s. This evaluation uses the physical responses without ensemble uncertainty.

## Results

Each count gives the number of cases in which the descent step lowered the measured quantity. Columns comparing with the opposite step hold the gradient source fixed. The last two columns use the unmodified field as the reference.

| FE outcome | Original vs opposite | Refit vs opposite | Original vs unmodified | Refit vs unmodified |
|---|---:|---:|---:|---:|
| Joint loss | 11/20 | 17/20 | 11/20 | 18/20 |
| Peak current density | 9/20 | 14/20 | 8/20 | 14/20 |
| Temperature-range integral | 12/20 | 18/20 | 13/20 | 18/20 |

The mean joint loss difference (descent minus opposite) changed from +0.00082 to −0.07916. For the refit, J changed by −4.26 A/cm² and I by −0.132 K·s on average. The original surrogate predicted a lower joint penalty in 19 of the 20 contrasts. Its physical results were much less consistent.

In the direct comparison of the two descent fields, the refit produced a lower FE loss for 14 of 20 cases and a lower current for 11 of 20. These are distinct comparisons from the 17/20 and 14/20 opposite-step counts above. The two-sided exploratory sign test for 14/20 gives p = 0.115. The contrast table reports unadjusted sign tests and the range of means across all single-case omissions. The unit is an active structure within one historical library, conditional on fitted models and fixed directions. The tests are descriptive and share cases across endpoints.

These local steps probe a derivative in field space. Generator updates must additionally propagate through the generator parameters, morphology loss and optimizer. The local response does not establish improved accuracy for extreme currents, process feasibility of field edits or transfer to another generator. See [between-structure performance](decisions.md).

## Reproduction

- [Historical directions](../data/directions/paired.csv) and [time series](../data/directions/history.csv)
- [Refit directions](../data/directions/refit_paired.csv) and [time series](../data/directions/refit_history.csv)
- [Paired contrasts](../data/directions/contrast.json)

M and P denote subtraction and addition. R marks the refit and C an unchanged repeat. Each row records the source ID, group, realized root mean square change, model outputs and FE endpoints. The input digest covers four arrays of rounded intensity millionths as little-endian signed 32-bit integers in section, y, x order. The solver files contain coordinates in µm and decimal intensities. The history schema matches the S time series.

```sh
python scripts/gradient_probe.py
python scripts/gradient_probe.py --refit
python scripts/direction_summary.py
```

Add `--fields results/original` or `--refit --fields results/refit` to the gradient command to regenerate the grids in a new directory. Numerical library differences can affect the last decimal and hence a digest. The verification commands use the stored time series. The original external FE model and solver are needed for new solves.


The perturbation and decay solves used the same template (SHA-256 `a55364afc3e433b35406ca8cc7ee1314b2213e5638bf88bbe47c77b50bba5bda`) and local batch class (SHA-256 `cc4a754b8428f3c7a9e283d31954e9bad73754ba22b318999545591daa78fc3e`). These identifiers distinguish the numerical setup from the distributed scripts. The external template and compiled class are outside this release.
