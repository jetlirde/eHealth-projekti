# Phase 2 — Odoo temporal correctness and integration validation

## Scope and final decisions

Validation date 17 December 2026. This report supersedes the Phase 1 conclusions only for the corrected implementation and the tests below. Historical files are unchanged. Paths beginning with **addon/** mean `odoo/custom_addons/ehealth_core/`. Lines refer to the Phase 2 files unless explicitly labelled original.

| Review | Final status | Conclusion |
|---|---|---|
| R05 | **VERIFIED** for stated policy and tested snapshots | Known late issues, ends and fractional timestamps no longer cross the tested cutoff. Missing timestamps, mutable versions and proxy definitions limit inference about actual clinical availability. |
| R06 | **VERIFIED** for scoped import and updates, **MISSING EVIDENCE** for historical 50.9 s | All 16,485 supported records retained identity on unchanged reimport. All 31,215 scoped links or resolved medication projections agreed with source data. No general FHIR conformance or global reference claim. |
| R09 | **VERIFIED** for synthetic technical validation | 55 independent expected vectors matched 1,430 values, 55 live API scores agreed with direct prediction and stored rounding, and 4 blocked cases produced no prediction call or score change. |

The clinical data used here were synthetic. Only disposable local PostgreSQL databases were used for Odoo. Explicit database selection and exact database filters overrode project defaults, with separate temporary data directories, HTTP disabled for the import runner, no scheduled workers and a loopback-only prediction service. Database creation and disposal used the local maintenance connection. No access to the development database, no model fitting, data regeneration, clinical data evaluation, changes to UCI pipelines, publication or thesis edits.

## Prediction policy fixed before implementation

Scope is R05, R06 and R09. A0 is the individual index admission, D0 its discharge. This is a retrospective snapshot reconstruction. Use UTC plus original fractional seconds, closed [A0,D0] for stay events and inclusive availability by D0. Calendar length and age retain the UTC date convention. Preserve fractions up to nine digits alongside second-resolution ORM timestamps. Never round a later instant into the window.

- Only finished acute IMP encounters are scorable. Retain demographic, death and population gates. If a supplied Patient or index version timestamp exceeds D0, block because its earlier contents are unknown. For other resources ignore versions marked updated after D0. Treat absent meta.lastUpdated as unknown, using specific event evidence below. Actual ingestion time, late entry without source timestamps and erased prior versions cannot be reconstructed.
- Stay observations require an in-window effective time, final status and an explicit issue time by D0. Unknown issue time, preliminary, amended, corrected and cancelled snapshots cannot stand in for an original result. Apply the same filter to laboratory eligibility, counts, glucose and HbA1c. Exclude post-cutoff edits when detectable.
- Stay medication requests require an in-window authored time and an order intent. Exclude cancelled, draft, entered-in-error and unknown requests. Count authored orders, including subsequently completed or stopped ones, without inferring administration. Check version time on referenced Medication as well. Status without a change time cannot establish the original order state.
- For both stay-specific sources, a contradictory encounter link overrides temporal coincidence. A missing link is accepted only if no other same-patient visit covers the fact time. Never limit chronic diagnosis history to the index link. Require both onset and recorded date by D0, retain prior active diagnoses, and exclude abatement before A0. Retain the original ranking and proxies.
- Prior utilization uses completed finished encounters starting in [A0−365 days,A0) and ending by A0. Exclude open and overlapping visits. Treat touching or overlapping inpatient segments connected to the index as continuous care, including chains. Without evidence of transfer, a positive gap, including 24 h, stays separate. The Synthea label merger is not evidence for imposing a 24-hour inpatient washout on UCI visit counts. Exclude SNF. A completed ED ending at admission may count as a visit. For the admission proxy alone require EMER start before A0 and a known finished end in [A0−24 h,D0]. This allows documented ED overlap through admission.
- Keep the frozen 26-input schema and unchanged missing levels. Do not score old imports as validated snapshots until the addon schema is upgraded and source bundles reimported in an authorized environment. Never substitute effective time or database write time for a missing release timestamp. Older rows cannot recover discarded information by schema upgrade alone.

**Operational limits.** A missing end and an end later than D0 both imply an encounter may still be open at D0. Neither supplies a completed prior visit or qualifies for the ED proxy. Planned, cancelled and entered-in-error encounters cannot establish overlap. A known ED end exactly at D0 can support the proxy, without being counted as a completed pre-admission ED visit. The 24 h proxy is inclusive. The prior-year interval uses 365 elapsed days. For inpatient continuity the extractor walks prior IMP segments backwards, extending the start of the index chain across overlaps and touching endpoints. It does not merge unrelated historical visits into synthetic episodes. A positive gap can still be a transfer in reality. No transfer-intent adjudication is available.

**Upgrade precaution.** This is a schema change. First upgrade and reimport the original authoritative bundles on a disposable copy, validate identity and issue/precision fields, then assess any separately authorized rollout. An authorized later migration would need to reimport all relevant linked resources, including historical visits, and explicitly recalculate or retire stale scores. No automatic score refresh or timestamp backfill occurs. An old record with no stored fraction cannot be distinguished from one recorded at an exact second without source comparison. Odoo form timestamps remain second-resolution. Manual edits are outside the source-precision guarantee. Do not infer that a missing result was never ordered.

## R05 — Original defects and regression evidence

The original evidence is `docs/feature_mapping_source.md` L166–185. Original `addon/services/readmission_risk.py` SHA-256 was `169f1d5e9cfed3f7fe13b8ea508f53a96f67403d9e78edbd35b32e30ca7e8303`. The policy above and hand-specified cases were written before the first production correction. The first run used `/ehealth_core:TestPhase2` against the original implementation. Of 53 tests, 24 passed and **29 failed**, with zero errors. Those failures include deliberately stricter policy checks in addition to the original code defects.

| Original exposure and source lines | Failing case suffixes in `addon/tests/test_phase2.py` (generated from `phase2_cases.py`) | Failures |
|---|---|---:|
| Effective-only labs and missing availability checks. Original `services/fhir_mapping.py` L294–340 and `services/readmission_risk.py` L124–126, 176–178, 194–195, 210–220, 233–236 | lab_late, lab_half, lab_unknown, lab_amended, lab_edit, lab_effective_half, nano_later | 7 |
| Unbounded ED end and prior visits counted by start alone. Original builder L128–147, 222–224, 230–231 | ed_exact, ed_future, ed_half, ed_open, ed_overlap | 5 |
| Open, overlapping or contiguous admissions counted independently. Original builder L128–132, 224 | imp_open, imp_overlap, imp_future, imp_touch, transfer_chain | 5 |
| Patient/time query mixed linked stays. Original builder L124–126 | ambiguous, conflict | 2 |
| Onset substituted for missing recording, future onset or amended diagnosis allowed. Original builder L134–141 | dx_unknown, dx_onset, dx_recorded, dx_edit | 4 |
| Order cutoff precision, cancellation and version. Original builder L179–180, 195–202, 221–229, 237 | rx_cancelled, rx_drug_edit, rx_edit, rx_half | 4 |
| Patient and index snapshot versions unchecked. Original builder L151–169 | late_patient, late_index | 2 |

Original `services/fhir_mapping.py` L651–665 discarded subsecond precision across resources. The corrected importer stores validated UTC whole seconds plus a sparse nanosecond map. Event comparison uses ordered pairs, including age-independent death checks, relative boundaries, diagnosis ordering and latest HbA1c. The exact feature cutoff records the discharge fraction independently of the live source record. A source version after discharge suppresses the affected snapshot or blocks the index context. A late replacement can erase an earlier valid value. The policy cannot reproduce an overwritten version from one mutable row. A trustworthy version history or discharge snapshot is required for that stronger claim.

### Attribution review

Rechecked `data/synthea/fhir/p1000_seed42_n15/` using the manifest and original window definition in the audit L181. All **39** cross-linked Observation/window pairs occurred exactly at admission. **38** were linked to an EMER visit (36 laboratory, two vital signs), and **one** laboratory observation was linked to AMB. Two EMER observations used one of the glucose/HbA1c feature codes. A shared timestamp alone cannot determine whether ED work belongs to the inpatient stay. Explicitly linked non-index results and requests are excluded even at A0. A missing link is allowed only for unambiguous time attribution. A chronic condition can remain relevant despite a different original encounter. This policy trades some potential ED clinical context for reproducible encounter ownership. It is an integration convention.

### R04 mapping changes

The following rules supersede the historical mapping. All 26 inputs retain their names, order, types and allowed categories. The four excluded features remain unavailable.

| R04 rows | Updated mapping or gate |
|---|---|
| 1, 9, 10 | Same UTC date difference, discharge age band and gender encoding. Check patient and index version, death instant and exact discharge cutoff. |
| 2, 17, 18 | Add `Observation.issued → ehealth.observation.issued_datetime` alongside effective time. Final available results only, apply stay ownership. Lab count uses laboratory category. Existing glucose and HbA1c code, unit and band rules still apply. No qualifying value gives zero count or `not_measured`. |
| 3, 8, 11, 19–26 | Use attributed in-window authored orders with valid intent and status. Honor later version evidence for both request and referenced Medication. Existing distinct-code counting and display matching remain proxies. Missing matches give zero or `no`. |
| 4–6 | Prior finished AMB, EMER and non-SNF IMP by start within 365 days, completed by admission, with current inpatient segments excluded. |
| 7, 14–16 | Require both Condition onset and recording by discharge, version and abatement checks. Historical diagnoses remain eligible. Same reason fallback, deduplication and heuristic groups. No qualifying reason or diagnosis gives 0 and `missing` as applicable. |
| 12–13 | EMER start before admission, finished end between A0−24 h and D0 inclusive. Otherwise both levels are `missing`. |

Across resource types `meta.lastUpdated` maps to `source_updated` when present. For the request it takes the later supplied version of request and referenced Medication. `time_fractions` carries subsecond remainders. Zero and missing categories may represent excluded or uncertain evidence. The input distributions may change even with a byte-identical model. These policies do not establish equivalence to UCI coding.

## R06 — Import integrity and timing

**Sample provenance.** `data/synthea/fhir/p1000_seed42_n15.manifest.json` L1–88, SHA-256 `243ede64b7b3822bb76986b1732880744e62c526305f16f93c578641d3e9d6e0`, defines the 15 files from the original seed-42 pilot. All 15 filenames and SHA-256 values matched the manifest and both `data/processed/fhir_import/p1000_seed42_n15_run1.json` and `data/processed/fhir_import/p1000_seed42_n15_run2.json`. The manifest is the per-file checksum list. Patient-bearing filenames are intentionally omitted. The input contained 61,245,648 bytes and 28,911 entries.

**Database conditions and method.** Fresh addon installation, admin acting as eHealth Manager, zero rows in all five supported models at entry. `scripts/validate_phase2.py` L38–153 checks inputs and persisted relationships. `addon/services/fhir_batch_import.py` L184–229 uses perf_counter over the file loop including reads, hashes, JSON decoding, per-bundle savepoints and ORM work. Commit after each successful batch, then open a fresh cursor. Database creation, registry loading, outer commits and independent graph checks are outside the batch timer. The wizard on the populated copy uses `addon/wizard/fhir_import_wizard.py` L50–89. Its separate timer spans action_import including folder handling and report-line writes, excluding initial wizard creation and subsequent verification. The wizard transaction is rolled back and counts checked again from a fresh cursor.

| Resource | Initial created | Repeat unchanged | Wizard unchanged |
|---|---:|---:|---:|
| Patient | 15 | 15 | 15 |
| Encounter | 2,291 | 2,291 | 2,291 |
| Condition | 1,156 | 1,156 | 1,156 |
| Observation | 12,262 | 12,262 | 12,262 |
| MedicationRequest | 761 | 761 | 761 |
| **Supported total** | **16,485** | **16,485** | **16,485** |

All three operations imported 15/15 files with zero failures, zero unexpected updates and zero duplicate supported (type, FHIR ID) keys. The internal record IDs were stable across reads and 6,968 Observation component rows remained separate. Each run resolved 81 Medication entries into requests and skipped 12,345 unsupported entries, including 4,971 Procedure, 3,589 DiagnosticReport and 81 MedicationAdministration. Totals reconcile to 28,911. All 12,262 Observation release times were present in the sample. Whole seconds and source fractions were checked against the persisted fields.

**Scoped relationships.** Independently index each raw Bundle by fullUrl and relative Type/id, then compare the expected target type and logical ID with freshly read records. For cross-links, check ownership. Referenced Medication is copied into a request, so its verification covers logical ID, code and system rather than a foreign key.

| Consumed source path | Locally resolved | Matched in Odoo |
|---|---:|---:|
| Encounter.subject | 2,291 | 2,291 |
| Condition.subject and encounter | 1,156 + 1,156 | 2,312 |
| Observation.subject and encounter | 12,262 + 12,262 | 24,524 |
| MedicationRequest.subject and encounter | 761 + 761 | 1,522 |
| MedicationRequest.reasonReference | 485 | 485 |
| MedicationRequest.medicationReference | 81 | 81 |
| **Total** | **31,215** | **31,215** |

There were **31,134 relational links plus 81 copied medication references**, zero unresolved in the consumed scope and zero cross-patient mismatches. This says nothing about unconsumed references, external resources or formal profile validity.

**Controlled changes.** `addon/tests/test_phase2.py` L43–81 changes one field at a time on the same synthetic graph with preserved FHIR IDs. Patient gender, Encounter status, Observation quantity, Condition display and MedicationRequest status each produced exactly one update. All five subcases passed stable identity/count, mapped-value, link and subsequent unchanged assertions. L10–31 separately checks a changed release, cleared fraction and removed issue time. These are transactional test changes, separate from the unchanged 15-file reimports.

| Measurement series | Initial creation | Unchanged repeat | Wizard method |
|---|---:|---:|---:|
| Historical reports, totals L736–790 | 104.519 s | 70.459 s | No primary record for 50.9 s |
| Phase 2 initial rehearsal during development | 49.762 s | 45.612 s | 46.491 s |
| **Phase 2 final isolated run** | **39.754 s** | **43.529 s** | **43.061 s** |

Final batch throughput was 414.7 and 378.7 supported resources/s. An additional unchanged verification before historical reconstruction took 32.987 s on the rehearsal database and was rolled back. Each timing is a single observation of its specified path. The wizard is a server method measurement, excluding browser latency. Differences cannot establish a speedup or a causal explanation. The historical 50.9 s claim remains unverified as recorded in the Phase 1 audit L221. No new timing is a replacement for its missing primary evidence.

## R09 — Independent end-to-end validation

**Design.** `addon/tests/phase2_cases.py` L4–28 defines an ordered literal vector and missing levels without importing the model, mapper or extractor. L30–78 builds synthetic transaction bundles. L79–220 specifies expected deltas and blocking outcomes by hand. The first controls predate production fixes. Seven supplemental cases test concurrent valid results, outpatient completion and a fractional admission. The cases define executable test expectations for the stated policy. They do not supply clinical ground truth or independent human adjudication.

For the normal fixture the expected numeric sequence is [2, 2, 1, 1, 1, 0, 1, 0, 60, 1, 1]. The ED levels are emergency and emergency_room. Diagnosis groups are diabetes, missing, missing. Glucose is >200, HbA1c >7, metformin steady and the remaining seven medication levels no. Two orders share one code. Diabetes is linked to a previous ambulatory encounter. The missing-information fixture retains demographics and stay duration but expects zero utilization and clinical counts, missing categorical fields, not_measured laboratory bands, and no for every drug status. The scored out-of-population cases carry a demonstration-only basis.

**Execution.** `scripts/validate_phase2.py` L159–175, 231–350 namespaces synthetic resources, serializes JSON, imports through the real batch service, commits and checks relationships in a new cursor. It compares all values, key order and types before invoking `action_calculate_readmission_risk`. A forwarding observer records the actual Requests exchange in memory. Local Uvicorn serves the production FastAPI application on loopback. A separate ML interpreter loads the frozen artifact and scores the **expected** vectors directly in artifact order. No mocked responses enter these results. Acceptance is absolute API–direct difference ≤10⁻⁶, Odoo score equal to direct rounded to four decimals, exact identity and metadata agreement. After commit the harness rereads all score fields from another cursor.

| Final test endpoint | Verified result |
|---|---:|
| Synthetic FHIR bundles / supported records / scoped references or projections | 59 / 536 / 984 |
| Scorable / locally eligible / demonstration only | 55 / 32 / 23 |
| Exact vector matches / exact feature-value comparisons | 55 of 55 / 1,430 of 1,430 |
| Real prediction POSTs / matched request payloads | 55 / 55 |
| Maximum absolute API–direct score difference | 0.0 |
| Stored score matches at four decimals | 55 of 55 |
| Expected model version, artifact hash, canonical feature hash, cutoff including fraction, basis, note presence and calculation timestamp present | 55 of 55 |
| Blocked for missing birth, open index, late Patient or late index version | 4 of 4, zero calls and zero score-state changes |
| Fresh committed-state reads matching all score fields | 59 of 59 |

The blocking cases began without scores. Existing mocked failure tests cover other service/client paths separately. These measurements do not test browser display, concurrent writes or preservation of multiple prediction versions.

### Paired controls

Baseline and unavailable variants have identical API scores within each row. Values below are rounded to six decimals from raw ranking scores. Positive controls change the expected feature values and demonstrate sensitivity. Exact cutoff and offset-equivalent timestamps were tested, including a discharge at .500000000 and an issue time one nanosecond later.

| Baseline and excluded variant | Timely control | Baseline = variant | Control |
|---|---|---:|---:|
| No labs vs late release or D0+0.5 s | Both final labs issued during stay | 0.311195 | 0.275399 |
| No ED vs open ED or end after D0 | ED completed exactly 24 h before A0 | 0.232086 | 0.275399 |
| No requests vs requests after D0 | Two timely orders of one drug | 0.236699 | 0.275399 |
| No diagnosis vs future onset or future recording | Recorded in time with prior onset | 0.261192 | 0.275399 |
| No earlier IMP vs open or future-ended IMP | Completed prior IMP separated by 24 h | 0.275399 | 0.369724 |
| Existing normal-fixture labs vs two higher late releases | Higher results released by D0 | 0.275399 | 0.283094 |
| No additional AMB vs overlapping or future-ended AMB | Additional completed outpatient visit | 0.275399 | 0.270173 |

Other cases cover the 365-day lower bound and one nanosecond outside, midnight with equivalent UTC offsets, fractional A0, missing and conflicting links, open and overlapping ED, D0 equality, ED just outside 24 h, contiguous IMP chains, gaps of zero, exactly 24 h and just over, amended and missing issue times, medication cancellation and late metadata. In addition to the end-to-end fixtures, ORM tests exercise death at and just after D0, precision clearing and loss of an issue time on reimport.

### Impact on the historical sample

`docs/feature_mapping_source.md` L282–291, `scripts/check_ml_integration.py` L21–74 and `ml/results/final_validation/e2e_odoo.json` L2–1065 describe the earlier integration exercise. The isolated reconstruction used the 15-file sample plus `addon/tests/data/synthea_bundle_patient_{a,b,c}.json`. The three additions and replay were rolled back. `scripts/validate_phase2.py` L176–229 loaded the exact original builder from a temporary pre-change copy with a checked digest and contract. It evaluated the same persisted records with both builders. The legacy builder ignores newly stored temporal fields. The replay verified **multisets** of input SHA-256 values and corresponding rounded predictions, avoiding any assumption about database IDs.

| Check | Result |
|---|---:|
| Ended IMP examined / scorable / rejected | 29 / 24 / 5 |
| Old vectors and four-decimal scores matched to archive | 24 / 24 |
| Changed vectors / unchanged vectors | 5 / 19 |
| Changed inpatient counts / aggregate change | 3 / −3 |
| Changed lab counts / aggregate change | 2 / −37 |
| Changed direct raw scores / changed four-decimal scores | 3 / 3 |
| Maximum absolute score difference before vs after | 0.10886732 |
| Meeting every local population check after correction | 0 of 24 |

The two count changes account for all changed inputs. The 37 removed laboratory rows align with the 37 cross-linked laboratory pairs. The earlier 24/24 result remains evidence of same-input score consistency for the earlier vectors. **Do not reuse its predictions as corrected outputs.** The replay evaluated direct frozen predictions for both versions. Live HTTP and committed storage were independently tested in the 59-fixture series. The matching reconstruction does not establish identity of the original database snapshot or all historical resource versions.

## Regression, code and reproducibility

| Execution | Total executed | Passed | Failed | Errors | Skipped |
|---|---:|---:|---:|---:|---:|
| Original implementation, first targeted regression run | 53 | 24 | 29 | 0 | 0 |
| First corrected full addon run | 174 | 174 | 0 | 0 | 0 |
| Final full addon after seven extra fixtures and two additional tests | 183 | 183 | 0 | 0 | 0 |
| Selected existing synthetic ML service tests | 9 | 9 | 0 | 0 | 0 |

The final addon run includes 121 existing tests and 62 new tests (59 generated cases, one changed-resource test with five subcases, two additional checks). Counts include the existing access, import, eligibility, valid vector, mocked failure and portal/internal/manager checks. The final log reported 183 tests with no failures or errors and no skip entries. Runs overlap and should not be summed. The first end-to-end rehearsal used 52 cases (48 scored, 4 blocked) before expanding to 59. `ml/tests/test_ml_service.py` L65–141 was run selectively using unittest. One test at L88–95 was deliberately **excluded from selection** because it reads real UCI rows. The nine selected tests use an in-process TestClient. A Starlette TestClient deprecation warning did not affect the live loopback validation. No clinical or UCI training tests ran.

### Changed files and rationale

| Path relative to addon unless stated | Change |
|---|---|
| `__manifest__.py` L3 | Version 19.0.1.5.0 for the new stored fields. |
| `models/fhir_resource_mixin.py` L16–19, `models/ehealth_observation.py` L43–70 | Version bound, subsecond precision and separate issue time. |
| `services/fhir_mapping.py` L231–237, 267–275, 294–340, 651–702, `services/fhir_importer.py` L50–112, 171–187 | Parse issue time, reject subsecond reversed intervals and carry precision/version data through identity-preserving upserts, clearing obsolete fields on reimport. |
| `services/readmission_risk.py` L24–28, 116–243, 251–325 | Shared eligibility/feature filters, history, ED, attribution, precise time ordering and availability. |
| `models/ehealth_encounter_readmission.py` L36–43, 60–80, `views/ehealth_encounter_readmission_views.xml` L32, `views/ehealth_observation_views.xml` L10, 40 | Persist cutoff remainder, expose it in developer mode and show the separate release time. |
| `tests/phase2_cases.py` L1–220, `tests/test_phase2.py` L1–101, `tests/__init__.py` L10 | Synthetic cases, expected values, changed resources, version/precision regression and discovery. |
| `tests/test_fhir_mapping.py` L109–134, `tests/test_fhir_mapping_clinical.py` L74–89, 154–159, `tests/test_readmission_risk.py` L149–154 | Preserve whole-second assertions, add reversal and issue checks, supply explicit issue times for historically valid ORM labs without changing expected vectors. |
| Project `scripts/validate_phase2.py` L1–397 | Guarded aggregate runner for sample, replay and real local API validation. |
| Project `docs/thesis_phase2_odoo_validation.md` | This policy, evidence and scientific scope. |

### Repetition and safeguards

Use fresh disposable databases only. The report records a local Windows 10 build 19045 environment, Python 3.12.2, Odoo 19.0 Community Edition, PostgreSQL 17.2, FastAPI 0.165.0, Uvicorn 0.54.0, XGBoost 3.4.1, sklearn 1.9.1, pandas 3.1.1 and joblib 1.6.0. Odoo and ML used the existing separate virtual environments.

1. For a future comparison, preserve a private copy of the pre-change builder and its adjacent contract before upgrading. Exact historical replay requires that source, the archived JSON, original sample and three synthetic bundles. The historical script alone cannot infer the old extractor from a score. The temporary source copy used in this audit is not an added repository artifact.
2. Create disposable empty PostgreSQL databases from template0 with UTF-8 and unique names matching `eh_phase2_(unit|sample)_[0-9a-f]{10}`. Always specify both the exact database and an anchored matching database filter, private data directory and disabled cron. Install `ehealth_core` without demo data. Run tests with `--test-tags=/ehealth_core` and local-only interface. For existing isolated copies use an explicit addon upgrade after schema changes. Never rely on default database settings.
3. Use `.venv/Scripts/python.exe -B scripts/validate_phase2.py --database <sample-db> --mode sample` on a fresh installation. Optional `--mode replay --baseline-builder <original-file>` requires this populated test database, the exact historical source checksum and the unchanged contract.
4. Use the production `ml/service/readmission_service.py` application on 127.0.0.1 port 18091 with the local artifact. Run the validation script with `--database <unit-db> --mode fixtures --port 18091` on a separate empty addon installation. Keep loopback traffic outside proxies. Tests use commits for independent cursor verification. Stop the temporary service and dispose of the test databases after verification.

**Integrity.** The following SHA-256 digests matched before and after. The 26-input contract was also compared byte for byte with the pre-change copy.

| Artifact | SHA-256 |
|---|---|
| `ml/models/uci_readmission_v1/platform.joblib` | `936d5992cd97bfe9cd811ff82622eef6a6348d47adf6f6acd3a1030df9bd9419` |
| `ml/models/uci_readmission_v1/full.joblib` | `48ec49d4d34f5717ff4d8528e25f49054caef036169b2db04c44b71493f7797e` |
| `ml/models/uci_readmission_v1/metadata.json` | `608d5bb5375c91b463413245d866d068763018fb9abfc70702e2d3e8ab394c5f` |
| `addon/services/readmission_model_contract.json` | `8e4b9f72e40eca2522af09a2ef24b86c535a1286cfd2ab1411e594cd380edf72` |

## Scientific interpretation

The results establish technical integration on the tested software path and correct extraction against the independently specified synthetic cases. They do not establish correctness for every FHIR producer, clinical attribution of overlapping visits or real-time availability under late documentation. UCI performance belongs to the existing UCI experiments. No predictive accuracy was estimated on these fixtures. Raw class-weighted scores are for technical comparison, not calibrated patient probabilities. No clinical utility, safety, transportability or external validity has been demonstrated.
