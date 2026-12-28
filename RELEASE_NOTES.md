# Version 1.9.0

## Epoch-270 data

The 500 illustrative DME-GAN images from [version 1.8.0](https://github.com/Yutao-ml/CCC-Generative-design/tree/00095a3c1fb16ac59ccf1a1519aaaa48674647bf) are replaced by the 500 final exports identified in the generation log. Each PNG is stored unchanged inside a ZIP archive. The selected generator, the 32 characterization images, the 80 comparison examples and the historical response records are unchanged. The historical library cannot be relabeled as output of this checkpoint.

## New numerical checks

- 300 matched training assemblies, 125 validation assemblies, 100 calibration assemblies and 100 additional test assemblies have disjoint section IDs. The [matched analysis](docs/matched.md) records the training-only selection procedure and the two held-out evaluations.
- The original 21-input architecture is retained. Updated inputs improve population alignment. Peak-current prediction remains insufficient for exclusion decisions. The [new electrothermal ranking](data/paired/verified_screen.csv) uses all 125 FE pairs, including extreme responses. It is independent of historical combined mechanical and electrothermal counts.
- Three training seeds compare the original generator, unguided continuation, fixed guidance and adaptive guidance. Each arm supplies 48 new assemblies without filtering. The adaptive arm reduces mean FE penalty by 10.16% relative to fixed guidance and 12.02% relative to unguided continuation. Its upper decile boundary exceeds the original generator's. See [per-seed differences](data/paired/policy_scores.json).
- The [fixed-pool replay](docs/validation.md) is preserved. It measures query efficiency. The independent continuation experiment measures new generator draws.
- The original compression convention and [two-face displacement checks](docs/validation.md#compression) remain separate. This update makes no change to mechanical results.

## Reuse

The image reader, index and tests now support checked archive members. Code using the old standalone paths can extract the collection with `python scripts/image_store.py --out results/epoch270`. Historical results remain accessible through the [previous release notes](https://github.com/Yutao-ml/CCC-Generative-design/blob/00095a3c1fb16ac59ccf1a1519aaaa48674647bf/RELEASE_NOTES.md).
