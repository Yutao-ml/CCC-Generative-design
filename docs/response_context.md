# Electrical work and spatial response at 20 ms

At 20 ms, ET received 27.94% less electrical energy than REF under the same imposed current pulse. Its temperature rise was also more uniform relative to its own mean. The coefficient of variation fell by 70.29%, with a lower value in each of the four sampled planes. A uniform rescaling of every temperature rise would preserve this coefficient.

| Fine-discretization quantity | REF | ET |
|---|---:|---:|
| Electrical work through 20 ms (µJ) | 40.635 | 29.283 |
| Electrical work through 50 ms (µJ) | 115.321 | 83.105 |
| Mean temperature rise at 20 ms (K) | 181.917 | 123.125 |
| Temperature standard deviation at 20 ms (K) | 13.093 | 2.633 |
| Standard deviation per µJ delivered through 20 ms (K/µJ) | 0.3222 | 0.0899 |
| Coefficient of variation of temperature rise at 20 ms | 0.07197 | 0.02138 |
| Coefficient of variation of current density magnitude at 20 ms | 1.873 | 1.143 |

## Separating the effects of scale and dispersion

The [terminal histories](../data/validation/fine_power.csv) give voltage relative to ground and imposed current. Integrating their product by the trapezoidal rule with times in seconds gives electrical work in joules. The output interval is 0.5 ms. An independent integration of mean Joule heating over the 7.2 × 10⁻¹⁴ m³ volume and the same times agrees to within 0.002% for each case at both endpoints. Electrical work includes energy subsequently lost to the surroundings.

For the [20 ms fields](../data/validation/fine_sections_20ms.npz), subtract the 20 °C initial temperature from every observation before computing the mean rise. The coefficient of variation equals the population standard deviation divided by the mean. All 6,724 observations carry equal weight across four 41 × 41 planes at z = 0, 20/3, 40/3 and 20 µm. These summaries describe the sampled planes. The four values for each channel in the [numerical summary](../data/response_context/field_summary.json) follow the same plane order.

The ET-to-REF ratio of temperature standard deviations factors into three measured ratios at 20 ms.

| Electrical work | Mean rise per unit work | Coefficient of variation of rise | Product |
|---:|---:|---:|---:|
| 0.72064 | 0.93919 | 0.29712 | 0.20110 |

This identity separates overall heating from spatial dispersion. Normalizing the standard deviation by energy delivered through **20 ms** gives a 72.09% decrease. The calculation uses each case's own input history. Estimating the effect of geometry alone under equal delivered energy would require a controlled comparison accounting for heat capacity, heat loss and the pulse history.

## Peak current and spatial support

| Peak at 20 ms (A/cm²) | REF | ET |
|---|---:|---:|
| Four sampled planes, 40 × 40 × 8 elements | 191.99 | 117.48 |
| Whole domain, 40 × 40 × 8 elements | 209.01 | 159.03 |
| Whole domain, 12 × 12 × 3 elements | Unavailable | 113.81 |

The [two exported histories](../data/response_context/et_settings.csv) pair the electrothermal reference labels `ET_selected` and `ET` at each common positive time. At 20 ms the whole-domain maximum is 39.73% higher under the finer setting. Across 10–50 ms the differences range from 39.73% to 39.88% relative to screening. The [settings](../configs/response_parameters.json) also specify different output intervals. The archive lacks a shared input-field digest for these two reference records and a screening counterpart for REF. This comparison therefore flags sensitivity between exports. It cannot isolate the effect of mesh spacing, establish convergence or validate a correction factor for other structures.

## Full screening distribution

The [complete ranked list](../data/response_context/candidate_currents.csv) retains all 300 historical candidates, excluding the two benchmarks. It gives each 20 ms whole-domain peak, sampling method, ascending rank, empirical cumulative fraction and an indicator for the 800 A/cm² display limit. The median is 144.38 A/cm². SYS_094 reaches 3,497.18 A/cm², followed by SYS_008 at 708.37 A/cm². Only SYS_094 exceeds the display limit. See the [full-range plot](full_range.svg).

At the screening setting, the repeated histories of SYS_094 and ET_selected agree with the archived current and temperature maxima at all six output times to numerical precision. This checks repeatability at one setting. The candidate ordering applies to that setting alone.

## Reproduction

Run `python scripts/response_context.py` from the repository root to verify the three stored outputs. Add `--out results/response_context` to generate a fresh copy in a new directory. The calculation uses existing exports and requires only NumPy.
