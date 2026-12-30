# Axial compression under two loading conditions

Under the earlier single-sided pressure, constraints preventing rigid motion carried the net external load. The loaded-face displacement gave a CM value of 2.094 GPa. The relative travel gave 31.769 GPa for that same condition. Neither quantity characterizes an axially supported specimen. Version 1.15.0 reports two fully specified loading conditions and retains the original results for diagnosis.

| Condition | CM (GPa) | ET (GPa) | Candidates reaching CM | Joint passes |
|---|---:|---:|---:|---:|
| Fixed end, pressure at the other end | 16.220 | 17.651 | 206/300 | 0/300 |
| Equal inward pressure on both ends | 15.904 | 17.375 | 177/300 | 0/300 |

CM denotes the reference used for the mechanical threshold. ET supplies the four electrical and thermal thresholds. These two references are excluded from the 300 candidates. Each condition uses its own CM. Both screens require positive shortening. The classifications agree for 269 of 300 candidates (89.7%). The two CM values differ by about 1.95% relative to the fixed-end value, yet individual candidates can be much more sensitive.

![Comparison of all 300 candidates with their respective CM thresholds](support_agreement.svg)

All 35 candidates with a historical sign reversal shorten under both revised conditions. One reaches both thresholds, two reach the fixed-end threshold only, and 32 reach neither. For example, SRS_086 changes from a shortening of −0.0006714 µm in the original case to +0.0035433 µm with one fixed face and +0.0035893 µm under opposed loading. For SRS_015, a small historical displacement difference had led to an apparent 367.78 GPa. The two revised values are 16.371 and 15.995 GPa. The complete [paired table](../data/balance/supported_screen.csv) includes all such records.

### Sensitivity of individual moduli

The fixed-to-opposed modulus ratio has a median of 1.024. Of the 300 candidates, 20 have a ratio of at least two and nine have a ratio of at least ten. SYS_009 has the largest ratio, 33.63 (11.383 versus 0.338 GPa). Both values fall below their respective CM thresholds. SRS_026 changes classification, from 16.597 GPa under fixed support to 1.346 GPa under opposed pressure. A count of matching classifications can conceal substantial changes in stiffness.

The fixed end suppresses all motion on one face, while opposed pressure permits nonuniform deformation there. Across these cases the fixed-end value is always higher. The two screens represent different idealized end conditions. Selecting a value for an experimental specimen requires information about the actual support and load transfer.

### What the combined screen measures

All 300 candidates exceed the temperature-range integral for ET. The minimum, 0.542781 K·s for STR_004, is 19.29% above the ET value of 0.455012 K·s. That candidate meets the other three electrothermal criteria and both condition-specific mechanical thresholds. ET itself also exceeds both CM values. Zero joint passes therefore describe this sample at the four specified limits. The count alone cannot establish an inherent mechanical–electrothermal trade-off.

Removing just the temperature-range criterion as a sensitivity check leaves 18 electrothermal passes, of which 16 and 14 respectively reach the fixed and opposed mechanical thresholds. The full screen retains all four criteria. Moving only the mechanical cutoff from 99% to 101% of the respective CM changes the fixed count from 216 to 192 and the opposed count from 189 to 170. These cutoff perturbations illustrate sensitivity, without assigning statistical confidence to a threshold.

![Fixed-end modulus ranks, four-criterion screen and historical arithmetic](compression_comparison.svg)

### Numerical closure

| Load case | Newly checked assemblies | Largest force residual | Largest moment residual | Largest work residual |
|---|---:|---:|---:|---:|
| Single-sided pressure, rigid modes suppressed | 40 | 5.11 × 10⁻¹⁰ | 1.85 × 10⁻¹⁰ | 5.62 × 10⁻¹⁰ |
| Fixed end | 40 | 1.75 × 10⁻¹³ | 5.21 × 10⁻¹⁴ | 3.23 × 10⁻¹² |
| Opposed pressures | 302 | 1.17 × 10⁻¹¹ | 8.35 × 10⁻¹² | 2.19 × 10⁻¹⁰ |

The maximum normalized cross-work residual over all 302 matched structures was 5.52 × 10⁻⁹ or less. These tests distinguish equilibrium from suitability of a boundary condition. The old condition can satisfy global equilibrium through its artificial restraints even when the mean separation of the two faces increases.

## Geometry, materials and loads

Every stationary calculation uses the same four ordered section inputs, material mapping and 12 × 12 × 3 swept mesh. The cell spans 60 × 60 × 20 µm. Face 1 lies at x = 0 and face 6 at x = 60 µm. Their centroids are at y = 30 µm and z = 10 µm. Each face has area 1,200 µm². A 1 MPa pressure on one face gives an inward force of 1.2 mN. The electrical and thermal physics are inactive.

| Solver label | Load on face 1 | Load on face 6 | Kinematic condition | Use |
|---|---:|---:|---|---|
| legacy | None | −1.2 mN | Rigid motion suppressed | Diagnose the former single-sided load |
| fixed | None | −1.2 mN | Face 1 fixed in all directions | Compression with a restrained end |
| balanced | +1.2 mN | −1.2 mN | Rigid motion suppressed | Compression under opposed uniform tractions |

The fixed condition represents a bonded, immobile end. The opposed condition permits lateral motion and warping of both faces. It prescribes a uniform normal traction on each face, without a rigid platen. Both use the pressure on **one** face in the modulus calculation. The equal opposing loads sum to zero and carry the same axial force through the cell.

The opposed calculation covers two references and all 300 candidates. For the two one-sided conditions, we reused the full [original](../data/validation/original_support_faces.csv) and [fixed](../data/validation/fixed_faces.csv) displacement exports. New reaction and work checks cover 40 targeted assemblies under each condition. This set contains all 35 historical extensions, the two references, SRS_015 (high apparent stiffness), SYS_100 (large face motion) and STR_004 (smallest normalized electrothermal penalty). Those targeted cases cannot estimate a population frequency. The 382 solver rows include the pilot cases once.

## Why the old value changes

Write the mean axial displacements at faces 1 and 6 as $u_0$ and $u_L$, positive toward increasing x. The reported displacement convention matters twice. The loaded face alone includes translation. Subtracting the two face means removes translation, yet the displacement difference also depends on how the applied resultant is transmitted into the model.

For the one-sided load with rigid motion suppressed, the constraints must carry the missing 1.2 mN reaction. They do not prescribe an opposing traction or a supported plane. The loaded face is the only face where the pressure does work. A positive strain energy therefore constrains the sign of $-u_L$ but leaves the sign of $u_0-u_L$ undetermined. The 35 historical extensions remain in the record. Taking their absolute values would convert a change of sign into an apparent compressive response.

Under opposed loading the work is proportional to $u_0-u_L$. At the fixed end $u_0=0$, so the same difference also measures the loaded-face travel. For both loading conditions the script requires positive shortening before computing a modulus.

$$
d=u_0-u_L,\qquad E_{\mathrm{app}}=P L/d,\qquad d>0.
$$

With $P$ in Pa and both lengths in µm, multiply the result by $10^{-9}$ to obtain GPa. Each screen compares the candidate with CM under its own loading condition. The [historical calculations](relative.md) retain the two earlier definitions for traceability.

## Independent checks on the stationary solution

For signed axial loads $F_i$ on face centroids at position $\mathbf r_i$, the expected reaction force and moment about the origin are the negatives of the applied resultants. The [driver](../scripts/FaceBalance.java) evaluates the three total reaction components, the three total reaction moments and the volume integral of the strain energy density. The [verification script](../scripts/check_balance.py) uses these measurements to test

$$
e_F=\frac{\|\mathbf R+\sum_i F_i\mathbf e_x\|}{PA},\qquad
e_M=\frac{\|\mathbf M+\sum_i\mathbf r_i\times (F_i\mathbf e_x)\|}{PAL}.
$$

For linear elastic loading from zero, the external work is $W=\tfrac12\sum_i F_i u_i$. The script checks $|U-W|/W$ using the integrated strain energy $U$. The reference force $PA$ and moment $PAL$ remain nonzero even under opposed pressures. The force and moment tests use total reactions. They cannot locate individual constraint reactions or establish the physical adequacy of an assumed support.

A further check pairs each opposed solve B with the previous one-sided calculation A on the same structure. They share the same linear stiffness and rigid-motion constraints. Equality of the two cross-work terms gives

$$
-Fu_L^{B}=F(u_0^{A}-u_L^{A}).
$$

The script divides the absolute mismatch in this displacement identity by the positive shortening in B. The check tests the consistency of both solves, input pairing and sign convention. It also explains how a reversed relative motion in A can coexist with a positive shortening in B. For all residual checks a dimensionless tolerance of $10^{-6}$ flags numerical inconsistencies. This tolerance concerns numerical balance alone.

## Physical scope

The calculated values characterize the discretized linear model under the specified end conditions. The local maximum of von Mises stress divided by the assigned modulus is a diagnostic of high local loading. It is distinct from nominal shortening divided by gauge length. The [two-load check](relative.md#two-pressures-at-the-fixed-support) found proportional scaling from 100 Pa to 1 MPa at the fixed support. Under opposed pressure at 1 MPa the peak local ratio ranges from 3.22 to 185.52 across 302 assemblies, while the largest nominal shortening strain is 0.6182%. These scales limit direct interpretation as a realizable elastic deformation. The new results describe the linear stiffness response. No mesh convergence, nonlinear material calibration or experimental validation follows from a small equilibrium residual.

## Reproduction

Run from the repository root with the dependencies in requirements.txt.

```sh
python scripts/load_scaling.py
python scripts/relative_screen.py
python scripts/check_balance.py
python scripts/compression_plot.py
python scripts/support_agreement.py
```

The default checks do not write files. Use the option `--out results/balance` on check_balance.py to export derived tables to a new directory. Each plotting script accepts `--out` followed by a new SVG filename. All arithmetic and figures use the included tables. Running new finite-element solves additionally requires COMSOL Multiphysics 6.3 with Solid Mechanics, the identified model template and the ordered source interpolation files. These native inputs are external to the archive.

- [Settings](../data/balance/run.json) record template and driver digests. The Java driver takes the template path, a reserved output-directory argument, a condition label, pressure in Pa, and one or more groups of an identifier and four input paths. It prints a RESULT header, a ROW record and a completion marker per assembly. Batch ingestion should verify every expected identifier.
- [Solver rows](../data/balance/solver_rows.csv) store the two centroids, areas, signed face means, reaction vectors about zero, integrated energy, maximum local ratio and volume. The section key hashes the concatenation of the four ordered source digests. The [source index](../data/agent/section_sources.csv) identifies candidate sections. [Reference keys](../data/relative/boundary_extracts.json) identify ET and CM.
- [Residuals](../data/balance/residuals.csv) preserve all three equilibrium/work tests. The apparent modulus field is empty for the legacy diagnostic. [Paired screening](../data/balance/supported_screen.csv) includes both references, all candidates, the historical sign and the cross-work residual. Only rows with role candidate contribute to population counts.
- [Summary](../data/balance/summary.json) includes all criteria and the leave-one-criterion-out calculations. The fixed and opposed load cases are paired observations on the same candidates.
