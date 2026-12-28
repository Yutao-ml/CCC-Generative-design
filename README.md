# Carbon-ceramic microstructure design

[Version 1.9.0](RELEASE_NOTES.md) provides the epoch-270 DME-GAN generator, its 500 final image exports, and electrothermal data for evaluating a 21-input feedback agent.

| Task | Data and results |
|---|---|
| Verify the final export | [Image index](data/image_index.csv), [descriptor means](data/epoch270/descriptor_means.csv) and [spatial curves](data/epoch270/spatial_curves.csv) |
| Check the response model | [Fitting and validation](docs/matched.md), [held-out scores](data/paired/holdout_scores.json) and [independent test](data/paired/prospective_scores.json) |
| Examine the screening order | [125 assemblies](data/paired/verified_screen.csv) ranked by finite-element (FE) results. Predicted current is used for prioritization only. |
| Compare feedback policies | [192 paired outcomes](data/paired/paired_endpoints.csv), [window log](data/paired/controller_windows.csv) and [results by training seed](data/paired/policy_scores.json) |
| Recheck the historical library | [Definitions](docs/data_dictionary.md), [historical tests](docs/validation.md), [compression](docs/validation.md#compression) and [full-range plot](docs/full_range.svg) |

The new comparisons use the same response-model family. Peak-current ranking remains weak. Final ranking uses complete FE records. The historical library and the new groups have separate identifiers and simulation results.

## Run the checks

Use Python 3.12 in a fresh environment from the repository root. No FE solver or critic weights are needed to check the stored results.

```sh
python scripts/verify_manifest.py .
python -m pip install -r requirements.txt
python scripts/verify_epoch.py
python scripts/verify_matched.py
python scripts/screen_matched.py
python scripts/populations.py
```

The 500 PNGs are stored in 20 ZIP files. The scripts read each member directly. To extract them or generate new fields, use new output directories.

```sh
python scripts/image_store.py --out results/epoch270
python scripts/run_examples.py --out results/examples --device cpu --count 2
```

## Historical checks

```sh
python scripts/audit_screening.py --out results/screening
python scripts/audit_evidence.py --out results/evidence
python scripts/validate_surrogate.py --nested --nested-repeats --out results/cv
python scripts/validate_holdout.py --out results/holdout
```

For the test suite, install `requirements-dev.txt` and run `python -m pytest -q`. See [training](docs/agent_methods.md) and [matched experiments](docs/matched.md) for the scope of the numerical exports and the continuation requirements.

[Availability](AVAILABILITY.md) · [Citation](CITATION.cff) · [MIT code license](LICENSE) · [CC BY 4.0 data and weights](data/LICENSE.md)
