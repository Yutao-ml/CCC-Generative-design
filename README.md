# Carbon-ceramic microstructure design

Data and code for *Morphology-constrained generative design of heterogeneous microstructures with adaptive tail-risk electrothermal guidance*.

[Release 1.8.0](RELEASE_NOTES.md) preserves the epoch-270 DME-GAN checkpoint, 32 measured maps, 580 generated examples, 300 screening assemblies and two benchmark records. The [validation guide](docs/validation.md) distinguishes submitted results from additional simulations and a refit of the same surrogate.

## Run the checks

Use Python 3.12 in a fresh environment. Run these commands from the repository root with new output directories.

```sh
python scripts/verify_manifest.py .
python -m pip install -r requirements.txt
python scripts/run_examples.py --out results/examples --device cpu --count 2
python scripts/audit_screening.py --out results/screening
python scripts/audit_evidence.py --out results/evidence
python scripts/validate_surrogate.py --nested --nested-repeats --out results/cv
python scripts/validate_holdout.py --out results/holdout
```

| Study question | Source and output |
|---|---|
| Which fields and weights are supplied? | [Image provenance and units](docs/data_dictionary.md). The example writes generated fields, replay states and descriptor means. |
| How well does the surrogate predict both responses? | [Original and refitted scores](docs/prediction_validation.txt), [60 new predictions](data/validation/holdout_predictions.csv) and [training and replay](docs/agent_methods.md). |
| What supports Fig. 5c–f? | [Evaluation budgets](data/validation/replay_budgets.csv), 13,448 registered nodal observations, eight surface frames and two power histories. |
| How sensitive are the screening results? | [All 300 candidates](docs/full_range.svg), single-criterion checks and [paired displacement exports](docs/validation.md#compression). |

The FE tables and arrays allow numerical reanalysis without a solver. The released Python programs do not launch FE jobs. Peak-current prediction remains limited, and the original displacement convention affects the interpretation of the mechanical counts.

Run the tests with `python -m pip install -r requirements-dev.txt` and `python -m pytest -q`.

[Availability](AVAILABILITY.md) · [Software citation](CITATION.cff) · [MIT code license](LICENSE) · [CC BY 4.0 data and weights](data/LICENSE.md)
