# Release 1.6.3

This release consolidates prediction scores and their evaluation protocol into the open text validation record. The 1.6.2 documentation cleanup is retained. All archived scientific data and the original analysis and evaluation implementations are retained. Scientific data other than the release metadata are byte-identical to the checksum-verified 1.6.1 archive.

- [Prediction check](docs/agent_methods.md#prediction-check) documents the original study surrogate and links the [numerical validation results](docs/prediction_validation.txt) and scope of the earlier exploratory estimator.
- [Screening checks](docs/data_dictionary.md#screening-checks) document the retained displacement convention, archive discrepancy, 37 pending mechanical records, 263-entry diagnostic subset and extreme electrothermal value.
- [Controller records](docs/agent_methods.md#controller-records) document the retrospective comparison.

The 500 retained DME-GAN PNGs have separate provenance from the epoch-270 inference checkpoint. See [image-set provenance](docs/data_dictionary.md#saved-image-subsets-and-source-index). This release contains a complete historical cohort and a separately generated mechanical diagnostic subset.
