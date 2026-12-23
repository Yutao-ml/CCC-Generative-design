# Carbon-ceramic microstructure design

DME-GAN inference, image analysis and electrothermal screening for *Morphology-constrained generative design of heterogeneous microstructures with adaptive tail-risk electrothermal guidance*.

The repository includes the epoch-270 generator, 32 experimental maps, 580 generated examples, 300 candidate assemblies and two reference records.

## Run the examples

Use Python 3.12 in the repository root. Choose a new output directory for each run.

```sh
python scripts/verify_manifest.py .
python -m pip install -r requirements.txt
python scripts/run_examples.py --out results/examples --device cpu
python scripts/audit_screening.py --out results/screening
```

The screening audit generates a full-range plot and separate counts for the historical sample and the post-hoc mechanical subset.

## Evaluate predictions

```sh
python scripts/validate_surrogate.py --out results/surrogate
```

[Prediction validation results](docs/prediction_validation.txt) · [Prediction check](docs/agent_methods.md#prediction-check) · [Screening checks](docs/data_dictionary.md#screening-checks) · [Release scope and data status](RELEASE_NOTES.md)

Run the tests with `python -m pip install -r requirements-dev.txt` and `python -m pytest -q`.

[Agent and training](docs/agent_methods.md) · [Data and screening definitions](docs/data_dictionary.md) · [Availability](AVAILABILITY.md) · [Citation](CITATION.cff)

Code under [MIT](LICENSE). Data and weights under [CC BY 4.0](data/LICENSE.md).
