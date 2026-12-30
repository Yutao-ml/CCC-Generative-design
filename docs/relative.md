# Compression from the relative motion of the two faces

This page documents the earlier displacement audit. For the current two loading conditions see [axial load balance](balance.md) and the [correction record](../CORRECTIONS.md#compression-and-screening).

**The displacement convention changes the modulus threshold and candidate classifications.** With the original constraints, the relative displacement gives 31.769 GPa for CM. The earlier 2.094 GPa used motion of the loaded face alone. The four electrothermal conditions already exclude all 300 candidates, so this change leaves the joint count at zero.

[All 302 records](../data/relative/face_screen.csv) · [Counts and sensitivity](../data/relative/summary.json) · [Calculation](../scripts/relative_screen.py)

## Displacement and sign

For each assembly, let $u_0$ and $u_L$ be mean axial displacements on the opposite and loaded faces, in the same global coordinates. The load points towards decreasing $x$. With $L=60$ µm and applied pressure $P=0.001$ GPa, compute

$$
d = u_0-u_L, \qquad \epsilon_c = d/L, \qquad E_{c,\mathrm{eff}}=P/|\epsilon_c|.
$$

Equation (19) uses a magnitude. The order of operations matters. Subtract the faces first, then take the absolute value. Adding a common translation to both faces leaves the result unchanged. For CM the original signed means are −0.026771005 and −0.028659610 µm. Their difference is 0.001888605 µm. In SYS_100 the loaded face moves by −84.872 µm, while the two faces approach by 0.5741 µm, giving a nominal compressive strain of 0.957%.

The magnitude alone cannot distinguish compression from extension. The table preserves both the arithmetic result and the sign. Positive $d$ indicates shortening. A zero difference has no finite modulus. For $d \leq 0$ the compression decision remains open. All rows stay in the table.

## Historical and fixed-support thresholds

| Calculation | CM (GPa) | ET (GPa) | Modulus at least CM | Joint passes |
|---|---:|---:|---:|---:|
| Historical loaded-face magnitude | 2.094 | 2.110 | 63/300 | 0/300 |
| Original constraints, Eq. (19) magnitude | 31.769 | 33.295 | 151/300 | 0/300 |
| Original constraints, positive shortening required | 31.769 | 33.295 | 149 pass, 116 fail, 35 pending | 0/300 |
| Fixed opposite face, separate boundary condition | 16.220 | 17.651 | 206/300 | 0/300 |

The historical row reproduces the [single-face export](../data/responses/mechanical_response.csv). For the [original constraints](../data/validation/original_support_faces.csv), rigid-motion suppression permits both faces to move. Among 265 shortening cases, 108 classifications change relative to the historical calculation. The two additional magnitude passes, SRS_086 and SYS_074, exhibit extension. Under the [fixed boundary](../data/validation/fixed_faces.csv), the opposite face has zero displacement in every case. All 302 assemblies shorten. This boundary change affects both CM and the population. Each row uses its own CM, with no transfer of values between supports.

Holding the positive-shortening results and CM fixed, classifying the 35 pending candidates in all possible ways gives **149–184** modulus passes. One additional sensitivity check flags SRS_015. Its shortening of 0.00016314 µm gives 367.78 GPa, above the largest constituent Young's modulus of 150 GPa. A constrained apparent stiffness can differ from a constituent Young's modulus. Treating this case as pending widens the range to **148–184**. These are conditional counting bounds. Their coverage does not extend to systematic errors in the loads, supports or reference.

The [reaction and work checks](balance.md) now cover all 35 cases with extension, both benchmarks and three additional controls for each one-sided condition. All 302 assemblies were also evaluated with opposed pressures. Reaction totals do not identify individual constraint locations or certify a physical support. The original results remain available for sensitivity analysis only.

## Contribution of each screening condition

The [histories](../data/responses/thermal_history.csv) give the mean and peak current density at 20 ms, the integral of the temperature range, and the integral of peak temperature rise above 20 °C. Trapezoidal integration spans 0–50 ms in seconds. Each endpoint is divided by the corresponding ET value. The largest ratio $R_{ET}$ must be at most 1. The mechanical ratio $R_E=E/E_{CM}$ must be at least 1. ET and CM serve as benchmarks and remain outside the cohort counts.

| ET condition applied alone | Passing candidates |
|---|---:|
| Mean current density | 39 |
| Peak current density | 73 |
| Temperature-range integral | 0 |
| Peak temperature-rise integral | 96 |

ET has a temperature-range integral of 0.455012 K·s. The lowest candidate value is 0.542781 K·s. Even if every mechanical decision changed, no candidate could meet all four ET criteria. ET itself exceeds the CM threshold under both constraints. The absence of a joint pass among the 300 entries cannot establish a general trade-off between electrical and mechanical behavior.

Omitting only the temperature-range condition leaves 18 electrothermal passes. The joint counts then become 5 under the historical convention, 9 under the original two-face magnitude calculation, 9–11 when sign decisions remain open and 16 with the fixed support. Omitting any other single condition leaves zero. These omissions measure sensitivity. All four criteria remain in the primary screen.

## Reproduction and fields

From the repository root, run

```sh
python scripts/relative_screen.py
python tests/test_relative.py
```

Use `python scripts/relative_screen.py --out results/relative_check` to write a fresh copy in a new directory. The checks start from archived solver exports. The script checks identifiers, pressure, length, support labels, loaded-face agreement, response history and benchmark roles.

- `historical_*` retains the old single-face result for comparison.
- `original_*` and `fixed_*` use the two signed means at each support. `eq19_pass` records the magnitude comparison. `sign_screen` holds nonshortening cases for review. `extended_screen` also holds values above the largest phase Young's modulus.
- `joint_sign_screen` requires both an ET pass and a sign-qualified modulus pass. A failed ET condition settles the joint decision even when the mechanical status is open.
- `rank_*` orders the 300 candidates by increasing $R_{ET}$ or decreasing apparent modulus. The ranks include all finite magnitude values, even when the sign is under review. Ties share the first occupied rank. Reference ranks are blank.
- `summary.json` records counts, review IDs and the single-condition sensitivity checks. A pair of bounds gives the minimum and maximum number of passes as pending decisions vary.

## Two pressures at the fixed support

A second stationary calculation at 100 Pa checks the pressure dependence of the apparent stiffness. Both calculations fix face 1 at $x=0$ and apply pressure on face 6 at $x=60$ µm. The original rigid-motion constraint is a different case. It disables the fixed face and roller, leaving rigid-motion suppression active. The source excerpts show the final activation states immediately before each solve.

| Fixed support | 100 Pa | 1 MPa |
|---|---:|---:|
| CM apparent modulus (GPa) | 16.219763646 | 16.219763641 |
| ET apparent modulus (GPa) | 17.651251359 | 17.651251352 |
| Candidate passes | 206/300 | 206/300 |
| Peak local stress-to-modulus ratio, minimum to maximum over 302 records | 0.000324–0.01855 | 3.243–185.515 |

The largest relative difference in apparent modulus is below $4\times10^{-10}$ across 302 paired assemblies. No candidate changes classification. The peak diagnostic is the maximum of the local von Mises stress divided by the assigned modulus, evaluated as `maxop1(solid.misesGp/E_eff)`. This dimensionless ratio is distinct from a measured strain or a nominal face shortening. At 1 MPa the peak exceeds one in every assembly. Large local ratios warrant checking the low-modulus regions and the constitutive assumptions. Proportional scaling is expected in a linear calculation and cannot verify local elastic behavior. This comparison tests only the fixed-support model.

[Solver table extracts](../data/relative/fixed_loads.csv) · [Boundary settings and source identifiers](../data/relative/boundary_extracts.json)

- Each row retains signed face means, the exported modulus and the peak ratio from one solver output. The source table digest identifies its archived file. The two runs used the same template and Java source by SHA-256. Digests identify external files for traceability. The numerical extracts and boundary settings are included here.
- Each input key is SHA-256 over the ASCII concatenation of four lowercase section digests in section order, without separators. The 1,208 section digests were checked against the source inputs at assembly. The [section index](../data/agent/section_sources.csv) covers the 300 candidates. The boundary extract records the two reference sets. Reusing an assembly at two loads gives paired observations.
- Run `python scripts/load_scaling.py` to check the ID pairs, input keys, high-pressure face table, modulus calculations and decisions. Run `python tests/test_load_scaling.py` for regression tests. The relative modulus difference uses the low-pressure result as denominator. The shortening and peak-ratio comparisons also divide the high-to-low response ratio by the pressure ratio of 10,000.
