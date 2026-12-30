# What the feedback trajectories establish

The paired experiment measures the complete adaptive policy against fixed and zero guidance. A retrospective check identifies the windows in which its applied gain differed from geometric decay. In the sole run where the two schedules diverged, a new continuation branches from a shared state, followed by finite-element (FE) evaluation of all 16 decay-only draws. The [four archived arms](matched.md#paired-continuation-experiment) retain their original scores.

## Decisions and applied gains

Run `python scripts/decay_audit.py` to replay the controller on the [recorded window means](../data/paired/controller_windows.csv), check the [gain sequences](../data/decay/applied_gains.csv) and recompute all paired outcomes from the [FE histories](../data/paired/policies_time.csv). An optional `--out results/decay` writes copies in a new directory.

Window 271 starts with zero feedback. Each decision takes effect one window later. Arm D uses the original initial gain and decay coefficient. At window 271 + k, for k from 1 to 15, its applied weight is 0.08 × 0.985ᵏ. This retrospective comparator has no state-triggered gain changes or rollback. Both A and D still use the same response loss.

| Training seed | Windows with equal applied weights | First difference | Applied A | Scheduled D |
|---|---:|---|---:|---:|
| 6101 | 16/16 | None | — | — |
| 6102 | 16/16 | None | — | — |
| 6103 | 15/16 | 286 | 0.318475 | 0.063773 |

The sole boost was recorded at the end of window 285 in seed 6103. Only the final four generator updates in that run used a different weight. Decisions at the end of window 286 had no subsequent effect. There were no rollbacks. For seeds 6101 and 6102 the comparison covers the gain schedule only.

## Physical outcomes by training seed

Each cell gives mean dimensionless FE loss over 16 matched draws. The three training seeds are the replication units. B uses the initial generator, Z zero gain, F fixed gain and A adaptive gain.

| Seed | B | Z | F | A |
|---|---:|---:|---:|---:|
| 6101 | 1.1641 | 1.1897 | 1.2019 | 1.1410 |
| 6102 | 1.2595 | 1.4900 | 1.3829 | 1.3293 |
| 6103 | 1.2429 | 1.2539 | 1.2674 | 0.9906 |

In the two runs whose schedules matched geometric decay throughout, A averaged 4.43% lower loss than F, 7.81% lower than Z and 1.93% higher than B. This grouping follows the observed events. Seed 6103 contributed the largest A–F difference, motivating a separate comparison at the point where the gain changed.

The [outcome table](../data/decay/paired_outcomes.csv) includes the loss distribution and separate contributions of current and temperature. Each term is half the softplus of the normalized FE response minus one, with subtraction inside the softplus. Current is scaled by 135 A/cm² and the thermal integral by 0.85 K·s. The two terms sum to the realized loss for every assembly. Negative differences favor A.

| Contrast | Current term | Thermal term | Total mean difference | Pairs with lower loss for A |
|---|---:|---:|---:|---:|
| A − F | −0.0185 | −0.1119 | −0.1304 | 41/48 |
| A − Z | −0.0513 | −0.1063 | −0.1576 | 44/48 |
| A − B | +0.0248 | −0.0933 | −0.0685 | 26/48 |

Relative to the starting generator, the mean thermal contribution fell while the mean current contribution rose. The empirical 90th percentile of loss was 1.709 for A, 1.748 for F, 1.815 for Z and 1.673 for B. The mean loss advantage over equal-budget continuations therefore has different implications for the two channels and for the upper tail. This decomposition describes realized outcomes. A channel-by-channel intervention during training would be needed to estimate each channel's causal effect.

## Paired intervention at the final window

The run for seed 6103 shares the first 60 generator steps. Immediately before window 286 the program copies the generator, critic, both AdamW states, previous training statistics, controller, step index and random number states in memory. It runs four updates with the triggered weight, restores the saved state and runs the same four updates with decay only. The loader uses a single process. The two arms use the same latent and injected-noise seeds for evaluation. The [run metadata](../data/decay/paired.json) give the window schedule and SHA-256 digests of the 16 ordered stacks per arm as contiguous unsigned bytes.

The [new adaptive log](../data/decay/branch_log.csv) matches every recorded window of A3. The new adaptive fields on the solver grid match the last 16 entries of [the archived adaptive draws](../data/paired/draws_A.npz) byte for byte. Accordingly the same FE responses are used once. The final log entry for D3 records its next, unused gain. The [new decay draws](../data/decay/draws_D3.npz) have shape 16 × 4 × 100 × 100. Their [six observations per draw](../data/decay/branch_time.csv) yield [paired endpoints and losses](../data/decay/branch_pairs.csv). J denotes peak current at 20 ms in A/cm² and I the time integral of the temperature range in K·s.

| Outcome for seed 6103 | Triggered gain A3 | Decay only D3 | Pairs lower under A3 |
|---|---:|---:|---:|
| Mean peak current density (A/cm²) | 143.41 | 175.23 | 13/16 |
| Mean temperature-range integral (K·s) | 1.5825 | 1.8916 | 15/16 |
| Mean FE loss | 0.9906 | 1.2016 | 16/16 |

For this intervention, the mean loss fell by 17.57% relative to decay alone. The current and thermal terms contributed −0.0780 and −0.1331 to the absolute mean difference of −0.2111. The empirical 90th percentile of the loss fell from 1.7989 to 1.1664. This paired comparison estimates the effect of the final gain change conditional on one training state. The seed was selected retrospectively because it contained the only boost. All 16 pairs share that training state, so the result leaves variability across independent training runs unresolved.

To regenerate both sets of fields with a locally held critic, use a new output path.

```sh
python scripts/paired_last_window.py --critic PATH_TO_LOCAL_CRITIC --out results/fork
```

The command requires CUDA. It checks for identical gain schedules up to the intervention and retains the floating-point behavior of the archived run. Adaptive pooling backward can introduce numerical variation across GPU runs. Verify field digests before reusing any response records.

## Did the applied 21-input model anticipate the direction of change?

The [paired forecast audit](../data/decay/paired_predictions.csv) refits the actual DEV ensemble (300 cases, gamma 0.001 and ridge 0.1). The final evaluation fields in each arm are encoded on their screening grid. For J and I the table compares the signs of the changes in the predicted means and the corresponding FE observations. For the joint criterion it compares the difference in predicted upper penalties to the difference in realized FE penalties. Each difference is adaptive minus comparator. The stored results concern generated fields after training. They provide a check of directional consistency, separate from the quality of the gradients at intermediate updates.

| Comparator | Pairs | J direction agrees | I direction agrees | Joint direction agrees | FE loss lower under A |
|---|---:|---:|---:|---:|---:|
| Initial generator B | 48 | 37 | 33 | 34 | 26 |
| Zero gain Z | 48 | 37 | 37 | 37 | 44 |
| Fixed gain F | 48 | 33 | 40 | 39 | 41 |
| Final-window decay D, seed 6103 | 16 | 13 | 15 | 16 | 16 |

Run `python scripts/paired_predictions.py` to check the stack identities and reproduce all 160 contrasts. The comparisons reuse adaptive fields and share training states. Strong agreement can arise when almost every pair changes in the same direction. For example, always anticipating a decrease would agree on 41/48 comparisons with F versus 39/48 for the fitted upper penalty. This distinction limits interpretation as discrimination of individual successes and failures.

## Running the comparator across seeds

For a future paired run, provide the local indexed critic and a fresh output directory.

```sh
python scripts/paired_training.py --arms AD --critic PATH_TO_LOCAL_CRITIC --out results/paired_ad
```

The command generates matched A and D fields for all three seeds. Keep the same solver settings and evaluate all 16 draws per seed and arm before comparing paired seed means. The field generator does not run the external solver. Numerical variation between GPU runs can affect trajectories. The default BZFA command retains the archived design.

## Historical search record

The [joined budget and event table](../data/decay/historical_queries.csv) uses evaluation count as the unique key. The initial 20-evaluation row has no recorded event. The last two budgets share display coordinate 300. Fixed guidance leads at 25 and 30 evaluations, adaptive guidance at 45, 50 and 55. Both first show the common final best rank of 0.03244147 at different recorded budgets, 45 for adaptive and 60 for fixed. The series agree from 60 through 100.

These budget records describe historical search in a fixed pool. The 16 adaptive events include ten boost gains below 0.08 and six query attenuations by a factor of 0.55. The paired training controller uses a minimum boost base of 0.08 and an uncertainty attenuation of 0.50. The event labels alone cannot reproduce the historical policy from the current controller. The archive lacks the per-candidate query order and full decision states needed to reconstruct that search or attribute a change in generator sampling to its event sequence.
