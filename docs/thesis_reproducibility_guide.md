# Reproducing the eHealth thesis through Phase 5

Use a fresh local extraction of `eHealth_Kodi.zip`. Commands below assume Windows PowerShell at the extracted root, a short local path and separate disposable resources. Keep an untouched copy for comparison. Historical scripts can replace their outputs. Do not run them in the original development workspace. The archive contains technical reports, aggregate tables, figures and a checksum verifier.

## 1. Verify the release and prepare Python

Use 64-bit Python 3.12.2. Compare the archive digest with a trusted copy and run the verifier before loading joblib artifacts. The ML-only steps require neither PostgreSQL nor Java. The second environment supports Odoo and the Synthea batch wrapper.

```powershell
py -3.12 -B scripts/verify_release.py
py -3.12 -m venv .venv-ml
$ml = '.\.venv-ml\Scripts\python.exe'
& $ml -m pip install -r requirements-ml.lock.txt
& $ml -m pip check
& $ml -B -m unittest ml.tests.test_thesis_phase5 ml.tests.test_ml_service
py -3.12 -m venv .venv
$od = '.\.venv\Scripts\python.exe'
& $od -m pip install -r requirements.lock.txt
& $od -m pip check
```

The reference ML environment has XGBoost 3.4.1, scikit-learn 1.9.1, pandas 3.1.1, NumPy 2.5.5 and joblib 1.6.0. Locks pin package versions. They do not bundle platform wheels, Python, PostgreSQL, Odoo or Java. Preserve the local environment details when reporting deviations. A service test using the processed cohort may skip before step 2.

## 2. Reproduce the UCI results

Download the public [UCI dataset 296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) with the supplied downloader. Credit Clore, Cios, DeShazo and Strack, *Diabetes 130-US Hospitals for Years 1999–2008*, [DOI 10.24432/C5230J](https://doi.org/10.24432/C5230J), CC BY 4.0. The script preserves the source, writes a private manifest under `data/uci_diabetes/raw` and verifies existing files. Keep raw, processed and predicted rows local.

```powershell
& $ml -B scripts/download_uci_diabetes.py
& $ml -B ml/src/uci_preprocessing.py build
& $ml -B ml/src/thesis_phase5.py --verify
& $ml -B -m unittest ml.tests.test_thesis_phase5 ml.tests.test_ml_service ml.tests.test_uci_readmission
```

Expected primary CSV SHA-256 is `391c9425c9028b94e1342ea47a4033e7566af9ebe099c0df39dff2b6effd447a`. A mismatch should be investigated before analysis. The verification command checks the source, cohort, frozen artifacts, metadata, historical summaries and Odoo contract, reloads the separate experiment and repeats the bootstrap without fitting. It compares all 35 estimates and intervals, confusion counts, predictor order, cohort sizes and dictionary counts. For an aggregate-only refresh use the last analysis command without `--verify` in a working copy.

**Optional independent 27-input fit.** In a second fresh working copy, retain the JSON reference and put the supplied experimental binary aside. Rebuild the UCI cohort there as above. Run these commands once. This tests the fit against the reference without updating the reference. The original pipelines remain frozen.

```powershell
Rename-Item -LiteralPath ml/experiments/phase5/disposition27.joblib -NewName disposition27.reference.joblib
& $ml -B ml/src/thesis_phase5.py --fit27 --verify
```

The script refuses to overwrite an experimental binary. Serialization differences can change file digests. The reference replay requires the original distributed binary. Use the untouched extraction for subsequent verification. The historical training entry points `uci_models.py run` and `uci_validation.py model` fit many pipelines. They are supplied for audit and are outside the Phase 5 procedure.

## 3. Recreate synthetic inputs privately

Use the project layout with sibling folders `../synthea`, `../data` and, for integration only, `../odoo19ce`. Use an isolated parent with no pre-existing runs. Synthea raw data alone require about 30 GB for the main five batches. Allow additional space for the pilot, extracted data and logs.

The historical folder/release label was **4.0.0**. The [Synthea project](https://github.com/synthetichealth/synthea) JAR available for inspection reports **v3.4.0-18-ga07a65555** internally. Obtain a matching binary and check its digest. The historical manifests did not bind the binary by hash. Place the JAR at `../synthea/synthea-4.0.0/synthea-with-dependencies.jar` and Java 21.0.13.1 under `../synthea/jre/<runtime>/bin/java.exe`. The reference JAR digest is `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1`. A matching label alone cannot establish equivalence.

```powershell
Get-FileHash ../synthea/synthea-4.0.0/synthea-with-dependencies.jar -Algorithm SHA256
$raw = Join-Path (Resolve-Path ..).Path 'data\synthea_raw'
$logs = Join-Path (Resolve-Path ..).Path 'data\synthea_logs'
New-Item -ItemType Directory -Path $raw,$logs -Force
.\scripts\generate_synthea.ps1 -Population 100 -Seed 42 -YearsOfHistory 10 -OutputRoot (Join-Path $PWD 'data\synthea\raw')
& $od -B scripts/restore_test_fixtures.py
.\scripts\run_synthea_batches.ps1 -Seeds 42 -Threads 4 -JavaMaxHeap 3g -JavaToolOptions '-XX:+UseG1GC' -RawRoot $raw -LogRoot $logs
.\scripts\run_synthea_batches.ps1 -Seeds 43,44,45,46 -RawRoot $raw -LogRoot $logs
$run = 'synthea-4.0.0_p1000_seed42_ref20261122_hist0_excl-Claim-ExplanationOfBenefit'
& $od -B scripts/make_fhir_sample.py --fhir-dir (Join-Path $raw "$run\fhir") --size 15 --seed 42
```

The pilot fixture recipe uses zero-based file and entry positions in the original 113 sorted patient files. Different builds, time zones, ordering or generated resources can break these fixtures. The original time offsets follow Central European time. The five principal batches target 1,000 living patients each in Massachusetts, all modules, matched patient and clinician seeds 42–46, reference and end 20261122, lifetime export, US Core 6.1.0 R4 transactions, no Claim or ExplanationOfBenefit. The scripts set the remaining exporter flags. G1 for 42 follows the historical narrative only. Extension runs used one thread, 1200m and SerialGC. See [generation settings](../ml/results/thesis_phase4/synthea_batches.csv) and [all scanned sources](../ml/results/thesis_phase5/fhir_inputs.csv). Seeds cannot guarantee bitwise identity.

The auxiliary runs are optional and never enter main totals. The scanner also discovers `../data/synthea_checks/*/fhir` and `../data/synthea_superseded/*/fhir` with sibling metadata. The three 20-living checks A/B/C used seed 42, reference 20261122, lifetime history and a wall-clock end recorded as 20261123. A used the default thread count and heap, B and C two threads and 2g. Only B excluded Claim and ExplanationOfBenefit. D was a five-living fixed-end check with limited manifest evidence. The superseded 1,000-living seed-42 run used four threads, 3g, full history, excluded Claim/EOB and the earlier wall-clock end. Exact historical wall-clock runs cannot be recreated from day-level metadata. Keep their published rows separate.

## 4. Rebuild or inspect tables and figures

Run the following in a disposable working copy. The first command needs only the packaged aggregates and the ML environment. It rebuilds the Albanian Markdown/CSV tables and the two-panel figure as PDF, SVG and 350 dpi PNG. The next commands require generated data. Use `--workers 1` on memory-constrained machines. Compare main totals independently of optional datasets.

```powershell
& $ml -B scripts/phase5_tables.py
& $ml -B ml/src/thesis_phase3.py
& $ml -B ml/src/synthea_extended.py describe --stage stage1_5000 --raw-dir $raw
& $ml -B ml/src/synthea_extended.py trace --stage stage1_5000 --raw-dir $raw
& $ml -B ml/src/thesis_phase4.py
& $ml -B scripts/phase5_disposition.py --workers 3
& $ml -B scripts/phase5_provenance.py
& $ml -B scripts/phase5_tables.py
& $ml -B -m unittest ml.tests.test_thesis_phase5 ml.tests.test_readmission_features
```

Keep the trace and its console output private. The Phase 4 verifier expects original cohort counts, logs, build, protocol and event classifications. If it rejects regenerated data, report the mismatch. Never substitute new results for historical measurements. The Phase 5 scanner likewise checks the original 9,710-episode total. Use a fresh extraction for every comparison with the published evidence. No Synthea classifier is required or supported by the Phase 4 decision.

<a id="thesis-index"></a>
### Thesis index

| Item | Evidence and calculation |
|---|---|
| Tables 1–2 | Study questions, Odoo models and FHIR importer in `odoo/custom_addons/ehealth_core`. |
| Table 3 | [Import, update and reference checks](thesis_phase2_odoo_validation.md), sections R05–R06. Historical timings depend on the local machine. |
| Table 4 | [UCI population and split](thesis_phase3_ml_validation.md), section R03. Rebuild with step 2. |
| Tables 5–6 | `ml/results/uci_model_comparison/results.json` and [fold-level ROC-AUC](../ml/results/thesis_phase3/cross_validation_metrics.csv). |
| Table 7 | [Thresholds](../ml/results/thesis_phase3/threshold_metrics.csv) and [27-input comparison](../ml/results/thesis_phase5/metrics_sq.csv). |
| Table 8 | Development-only ablations in [model_validation.json](../ml/results/final_validation/model_validation.json). |
| Table 9 | [Internal UCI comparison](../ml/results/thesis_phase5/tables_sq.md) and [paired intervals](../ml/results/thesis_phase5/intervals.csv). |
| Table 10 | Age groups in the historical model_validation.json file. |
| Tables 11–12 | [Synthea cohorts](../ml/results/thesis_phase4/synthea_batches.csv) and [protocol](../ml/results/thesis_phase4/synthea_protocol_criteria.csv). |
| Table 13 | [30-input mapping](../ml/results/thesis_phase4/final_feature_mapping.csv), source table in [R04](feature_mapping_source.md). |
| Figures 1–2 | Architecture and split diagrams based on the addon, FastAPI service and UCI split. |
| Figures 3–4 | [ROC curves](../ml/results/uci_model_comparison/roc_curves.pdf) and [confusion matrices](../ml/results/final_validation/confusion_matrix.pdf). |
| Figures 5–7 | [PR](../ml/results/thesis_phase3/precision_recall_curve.pdf), [calibration](../ml/results/final_validation/calibration_curves.pdf) and [paired intervals](../ml/results/thesis_phase5/auc_sq.pdf). Historical calibration maps and original out-of-fold vectors are unavailable. |
| Figures 8–15 | Odoo screenshots. Recreate with synthetic fixtures in a disposable database. |
| Figure 16 | [Synthea events by batch](../ml/results/synthea_extended/stage1_5000/events_by_batch_and_mechanism.pdf). |

For the five-batch discharge analysis use [coverage](../ml/results/thesis_phase5/fhir_coverage.csv), [coding](../ml/results/thesis_phase5/mapping_sq.csv) and [provenance](../ml/results/thesis_phase5/provenance.csv). These data do not establish field availability at discharge.

## 5. Optional isolated Odoo and FastAPI checks

Use PostgreSQL 17.2 and [Odoo Community 19.0](https://github.com/odoo/odoo) in the sibling checkout. The inspected checkout HEAD was `d36b9405fe5d2ede753c6d7eceb778ecef20f67b`. This identifies the checkout at review time. Configure a local role, external credential storage and fresh UTF-8 databases created from template0. Copy `config/odoo.conf.example` to `config/odoo.conf`, fill in the two absolute addon roots and use the exact test database name and anchored filter. Never point this copy at development. Use locally generated test fixtures from step 3. Example for two new empty databases provisioned by the reviewer follows.

```powershell
$unit = 'eh_phase2_unit_0000000000'
$sample = 'eh_phase2_sample_0000000001'
.\scripts\run_odoo.ps1 -d $unit "--db-filter=^$unit$" --data-dir="$env:TEMP\$unit" --max-cron-threads=0 -i ehealth_core --test-tags=/ehealth_core --stop-after-init
.\scripts\run_odoo.ps1 -d $sample "--db-filter=^$sample$" --data-dir="$env:TEMP\$sample" --max-cron-threads=0 -i ehealth_core --no-http --stop-after-init
.\scripts\run_ml_service.ps1 -Port 18091
```

The final command runs in the foreground. In another shell at the same root set `$od`, `$unit`, `$sample` as above. Use the sample database and its anchored filter in the disposable configuration for the two dry-run reports. Keep loopback outside proxies.

```powershell
Invoke-RestMethod http://127.0.0.1:18091/health
& $od -B scripts/validate_phase2.py --database $unit --mode fixtures --port 18091
foreach ($i in 1,2) {
    & $od -B scripts/import_fhir_bundles.py -d $sample data/synthea/fhir/p1000_seed42_n15 --dry-run --report "data/processed/fhir_import/p1000_seed42_n15_run$i.json"
}
& $od -B scripts/validate_phase2.py --database $sample --mode sample
```

The two reports provide regenerated file hashes for the runner. They are independent of the historical reports and cannot authenticate those runs. The validation modes commit to the disposable databases for fresh reads. Stop the service and retire those isolated resources after testing. Original replay requires the unavailable pre-correction builder plus private row-level evidence. An exact historical replay and exact latency replication remain outside this portable package.

## 6. Package boundaries

The repository includes the frozen pipelines and the separately stored research artifact, source, tests, dependency locks, selected historical aggregates and Phase 5 results. No raw bundles, extracted rows, original test patient files, event traces, patient-level integration logs, credentials, database files, virtual environments or caches are shipped. The portable copy removes author and machine details, replaces synthetic fixture identifiers with local lookups and uses test names in two restored fixtures. Runtime addon logic and model binaries are unchanged. Two historical JSON files use relative paths with corresponding checksum references updated only in the repository copy. The evidence archive preserves original numerical provenance. Run `scripts/verify_release.py` before regeneration, since changed outputs will no longer match the distribution manifest.
