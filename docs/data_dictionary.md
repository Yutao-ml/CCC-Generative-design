# Example data and computation definitions

The current mechanical output is the [paired screen](../data/balance/supported_screen.csv). The [balance checks](balance.md) explain both loading conditions and all units. The [earlier two-face table](../data/relative/face_screen.csv) preserves the original constraints as a diagnostic. Use the legacy option only to reconstruct the old loaded-face exports described below.

## Images and checkpoint

Characterization PNG files are RGB carbon-element maps. The reference loader extracts the red channel, resizes it bilinearly to 512x512 pixels and divides intensities by 255. The resulting normalized two-dimensional fields are used for morphology analysis. Their numeric filename order is preserved.

The 580 retained generated PNG files are grayscale fields with intensities in [0,255]. New samples are saved both as normalized float32 arrays and as 8-bit PNGs. Descriptor values computed after 8-bit saving can differ from values computed on floating-point fields.

The checkpoint contains the generator state only. `configs/inference.json` specifies the matching inference architecture and latent scale. The released inference checkpoint is selected at epoch 270 and requires no reference-image bank. The archived PNGs retain their original identifiers and checksums. The included inference implementation does not perform training or select checkpoints.

## Replaying a new field

New runs write `sample_index.json`, `latent_vectors.npy` and `noise_rng_states.npy` next to the existing array and PNG outputs. The index links each zero-based row to the checkpoint digest and hashes of the latent, pre-forward noise state, float32 field and PNG. The noise-injection layers consume random draws during inference. To replay one row from a CPU example, use the same software environment and run this Python snippet in the repository root.

```python
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "src")
from dmegan_examples.inference import replay_sample
folder = Path("results/examples/new_fields")
field = replay_sample(Path("."), folder, row=0, device="cpu")
with np.load(folder / "fields_float32.npz", allow_pickle=False) as saved:
    np.testing.assert_allclose(field, saved["fields"][:1], rtol=1e-6, atol=1e-6)
```

Use the original device type. Floating-point results can vary across hardware or software versions. The additional records apply to newly generated samples only.

## Image descriptors

Descriptors are computed on each normalized field. The binary mask uses the retained 256-bin Otsu calculation and `intensity > max(threshold,0.03)`. Connected components use four-neighbour connectivity. Distances and areas refer to the image grid.

| Descriptor | Definition | Unit |
|---|---|---|
| `mean_intensity` | Pixel mean | 1 |
| `std_intensity` | Population standard deviation | 1 |
| `p95_intensity` | 95th intensity percentile | 1 |
| `area_fraction` | Binary-mask occupancy | 1 |
| `interface_density` | Half the sum of horizontal and vertical neighbour-change fractions | 1 |
| `component_count` | Number of carbon-mask connected components | count |
| `mean_component_area` | Mean component area | pixel^2 |
| `correlation_length` | First horizontal binary-mask lag below exp(-1), capped at 128 pixels | pixel |
| `hist_entropy` | Entropy of the 64-bin intensity histogram using natural logarithms | nat |
| `gradient_mean` | Mean magnitude of the discrete intensity gradient | pixel^-1 |
| `edge_density` | Fraction with discrete gradient magnitude greater than 0.05 | 1 |
| `autocorr_x` | Normalized one-pixel horizontal intensity autocorrelation | 1 |
| `autocorr_y` | Normalized one-pixel vertical intensity autocorrelation | 1 |
| `component_area_max` | Largest component area | pixel^2 |

The example script reports per-image descriptors and arithmetic group means for six groups: characterization, AR, VAE, diffusion, GAN and DME-GAN. Their saved-set sizes and source populations differ. These descriptive summaries do not re-estimate the full model-comparison statistics.

## Response data

`thermal_history.csv` contains 0-50 ms records at 10 ms intervals. `Tmax_C` and `Tmin_C` are extrema in degrees Celsius; `DeltaT_K` is their difference in kelvin. `Jmean_A_cm2` and `Jmax_A_cm2` are current-density responses in A/cm^2. `mechanical_response.csv` contains the compression displacement in micrometres and the historical single-face modulus in GPa.

The response data contain all 300 candidate records and two benchmark records. The candidates comprise three retained sampling cohorts of 100 entries each. Cohort labels identify selection methods, not independent physical experiments. Only the response columns consumed by these examples are included. The included tables are retained numerical results; running the examples does not solve a finite-element model.

The response quantities used for screening are the mean and maximum current density at 20 ms, the time integral of `DeltaT_K`, and the time integral of `Tmax_C - 20`. Time is converted from milliseconds to seconds before trapezoidal integration, giving K*s for both integrals. The arithmetic of the stored effective modulus can be reproduced using the nominal 1 MPa pressure and 60 micrometre loading length via `E_GPa = 0.001*60/abs(displacement_um)`.

For each record, the electrothermal ratio is the maximum of the four response ratios relative to the electrothermal reference. The modulus ratio is the modulus divided by that of the modulus reference. Electrothermal and modulus conditions are evaluated as ratios <= 1 and >= 1, respectively. Reference records are reported separately from candidates. These classifications describe this fixed example subset and its stated benchmarks.


## Screening checks

The study export stores the absolute mean axial displacement at the loaded face. Its derived modulus depends on the displacement reference. Under rigid-motion suppression both faces can move. New signed exports at 1 MPa and an explicit fixed-support sensitivity run are provided under [validation](validation.md). The original and fixed-support files describe distinct boundary conditions.

The historical arithmetic gives 63 modulus-only passes and 237 entries meeting neither class. The optional displacement flag above 0.1 of the gauge length holds 37 decisions. This leaves 263 records and preferentially excludes low apparent moduli. That flag and the sign of the two-face difference test different properties. Use the [paired results](../data/validation/original_support_faces.csv) to inspect the signed displacements.

The [full-range screening plot](full_range.svg) shows every candidate. SYS_094 has a peak of 3497.18 A/cm², above the 800 A/cm² display limit of Fig. 5g. A repeat at the same discretization reproduces this peak. Mesh convergence remains untested. The temperature-range limit alone excludes all 300 assemblies.

### Signed displacement check

`python scripts/check_face_displacements.py --input faces.csv --out results/faces` accepts a separate export with this header.

```text
record_id,pressure_Pa,length_um,support_id,loaded_ux_um,opposite_ux_um
```

Supply all 302 IDs for one pressure, gauge length and support condition. Both face means must use the same global axis directed toward the loaded end. Shortening equals opposite-face minus loaded-face displacement. The modulus in GPa is pressure in Pa times 1e-9 divided by the shortening-to-length ratio. The tool rejects mixed cases and nonpositive shortening. Supply a distinct support label for each boundary condition. It writes a separate assessment and requires signed source data for the specified condition.

## Saved image subsets and source index

The AR, VAE, diffusion and GAN folders each contain the first 20 saved evaluation images in numeric order. The DME-GAN collection contains the first 500 final exports at epoch 270. For these rows the archive column gives the ZIP path and the basename of file gives the member name. The SHA-256 column covers the uncompressed PNG. The 500 fields map to 125 new four-section assemblies only. The historical agent arrays retain their original response IDs. See the [cohort definitions](matched.md).

## Structure-response table

`structure_response.csv` contains 300 retained records. Seven section-level quantities are summarized by the across-section mean, population standard deviation and range, forming 21 features. The quantities are normalized intensity mean and standard deviation, binary carbon-mask occupancy, uniformity, aggregation, interface density and normalized radial correlation length. The suffix `section_sd` means population standard deviation across representative sections.

For this retained table, uniformity is 1/(1+CV) on a 10x10 partition; aggregation is the largest eight-connected carbon component divided by carbon area; interface density uses a 3x3 morphological gradient; radial correlation length is normalized by half the image width. These seven screening descriptors are separate from the 14 per-image evaluation descriptors described above. The response model uses the separate smooth encoding in `feedback_soft21.csv`.

The response columns give average and maximum current density at 20 ms (A/cm^2), integrated temperature range and maximum temperature rise (K*s), and effective compressive modulus (GPa). `Keff_GPa` records the historical single-face calculation. For current compression comparisons join `run_id` to `record_id` in [the supported screen](../data/balance/supported_screen.csv). Use `fixed_GPa` and `fixed_pass` for the bonded end, or `opposed_GPa` and `opposed_pass` for opposed pressures. The [original two-face table](../data/relative/face_screen.csv) is retained to diagnose the historical sign reversals. `run_id` links each row to the transient and mechanical response tables. The three cohorts draw from one library. The 1,200 paired section fields have distinct numerical content.

## Physical and training settings

`data/model_settings/four_model_settings.csv` and `material_parameters.csv` reproduce the corresponding settings and material-input tables in the reference configuration. `configs/response_parameters.json` records the retained domain, excitation, heat-transfer, output-interval and compression settings. The constitutive inputs are prescribed equivalent-property values. The example script reads retained outputs and does not rerun these finite-element models.


## Generated tables

The example command writes per-image descriptors, group means, `face_screen.csv` and `relative_summary.json` under the requested output directory. Add `--legacy-screen` to export `response_screening.csv` and `mechanical_subset.csv` for historical comparisons. See [evaluation details](agent_methods.md#prediction-check) for the held-out prediction check on the same retained 300 assemblies.

## Checkpoint storage

The generator-state export is stored as three ordered binary parts of 20,000,000, 20,000,000 and 8,204,771 bytes. `selected_generator.pt.parts.json` records each part's size and SHA-256 and the combined size and SHA-256. The loader checks and reassembles the parts in memory. All 64 state entries match the source epoch-270 generator. The inference export omits discriminator and optimizer states. An optional `python scripts/restore_checkpoint.py --out results/selected_generator.pt` command restores the export to a standalone file.


## Agent feedback inputs

`data/agent/` supplies 300 paired sets of four retained interpolation sections. Six NPZ files store normalized float64 intensities at 100x100 points per section and the corresponding run identifiers. Arrays use `record, section, y, x` order. Numeric values are parsed from the retained solver-input text fields without spatial filtering. Source text-file SHA-256 hashes, section order and NPZ positions are listed in `section_sources.csv`.

`feedback_soft21.csv` contains smooth descriptor inputs calculated by the released feedback encoder, with unchanged maximum-current-density and thermal-integral targets linked by `run_id`. The `feature_schema` field identifies this encoding. The existing 21-column screening table retains its original descriptor definitions. The validation script checks section uniqueness across the retained records.

The response scales 135 A/cm^2 and 0.85 K*s normalize the two channels before the ensemble-dispersion contribution and softplus penalty are calculated. Further algorithm definitions and run instructions are in `agent_methods.md`.

## Additional checks

See [validation.md](validation.md) for the additional data, units, sample definitions and reproduction commands.
