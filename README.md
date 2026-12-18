# eHealth · FHIR R4 and hospital readmission

This local snapshot contains the corrected Odoo 19 Community addon, FastAPI service, UCI pipelines, Synthea tooling, validation code, tests and aggregate evidence through Phase 5. Start with the [final scientific report](docs/thesis_phase5_final_validation.md) and [reproduction guide](docs/thesis_reproducibility_guide.md). The [Albanian tables](ml/results/thesis_phase5/tables_sq.md) and [vector figure](ml/results/thesis_phase5/auc_sq.pdf) summarize the internal UCI comparison.

Run `py -3.12 -B scripts/verify_release.py` from a fresh extraction before installing dependencies. Check the package origin separately before loading Python model binaries. SHA256SUMS detects changed contents and provides no signature.

- The service consumes the frozen 26-input artifact. The 30-input pipeline is a research comparator. The 27-input experiment lives separately under `ml/experiments/phase5`.
- Evaluation used the historical internal UCI test partition. FHIR measurements describe synthetic data availability. No clinical deployment or external performance claim is supported.
- Patient files, local settings, credentials, databases and environments are excluded. Use the guide to obtain public data and regenerate synthetic fixtures privately.
- Prior documents retain their historical scope. Phase 5 supersedes earlier availability estimates and adds hold-out results for the experimental model. Follow the guide for portable paths and commands.

## Reproduction routes

Use the [table and figure index](docs/thesis_reproducibility_guide.md#thesis-index) to locate the supporting files. For a first check, run the integrity verifier above. To repeat the UCI evaluation, follow steps 1 and 2 of the guide. The Synthea fixture and Odoo checks require separate local environments.

This distribution contains the selected technical records. The Phase 4 mapping reader references the technical source table in docs/feature_mapping_source.md. Original fitted pipelines, test files, metrics and diagrams are preserved. Check SHA256SUMS on a fresh copy before rerunning scripts that regenerate outputs.
