# eHealth – Parashikimi i ripranimit në spital brenda 30 ditëve

Platforma importon të dhëna klinike në formatin HL7 FHIR R4. Moduli `ehealth_core` në Odoo 19 përgatit 26 karakteristika për secilin hospitalizim të përshtatshëm. Shërbimi FastAPI ia përcjell ato modelit XGBoost dhe kthen rezultatin në formularin e hospitalizimit.

Projekti është zhvilluar për hulumtim. Rezultati i modelit nuk është probabilitet i kalibruar për përdorim klinik. Për demonstrim përdorni vetëm të dhëna sintetike.

| Çfarë dëshironi të provoni? | Hapat |
|---|---|
| Të shihni rezultatet pa instaluar programe | [Tabelat në shqip](ml/results/thesis_phase5/tables_sq.md) dhe [grafiku i krahasimit](ml/results/thesis_phase5/auc_sq.png) |
| Të merrni një parashikim për një rast sintetik | 1–3 |
| Të riprodhoni krahasimin e tri varianteve të XGBoost | 1, 2 dhe 4 |
| Të provoni importimin FHIR dhe parashikimin në Odoo | 1–3 dhe 5 |

## 1. Shkarkimi dhe kontrolli i projektit

Komandat janë për **Windows PowerShell** me Git dhe Python 3.12 (64 bit). Versioni i përdorur në eksperiment ishte 3.12.2. Hapni PowerShell në një dosje të re. Nëse e keni projektin lokalisht, hapni dosjen ku ndodhet ky README dhe ekzekutoni vetëm komandën e verifikimit.

```powershell
git -c core.autocrlf=false clone https://github.com/jetlirde/eHealth-projekti.git
Set-Location eHealth-projekti
git config --local core.autocrlf false
py -3.12 -B scripts/verify_release.py
```

Mesazhi i pritur është `Verified 132 SHA-256 entries and parsed Python, XML and JSON.` Ky kontroll krahason skedarët me listën `SHA256SUMS`. Nëse del `Changed file`, kontrolloni kopjen dhe formatin e fundrreshtave para se të vazhdoni. Ngarkoni modelet `.joblib` vetëm nga një burim i besuar.

## 2. Instalimi dhe testimi i modelit

Për këtë pjesë mjafton mjedisi Python i modelit. Odoo, PostgreSQL dhe Java nuk kërkohen. Ekzekutoni komandat nga dosja kryesore e projektit.

```powershell
py -3.12 -m venv .venv-ml
$ml = '.\.venv-ml\Scripts\python.exe'
& $ml -m pip install -r requirements-ml.lock.txt
& $ml -m pip check
& $ml -B -m unittest -v ml.tests.test_thesis_phase5 ml.tests.test_ml_service
```

Vazhdoni kur instalimi të ketë përfunduar pa gabime. Para përgatitjes së të dhënave të UCI-së, testi që varet nga ato të dhëna mund të shfaqet si `skipped`. Nëse anashkalohen të gjitha testet e shërbimit, kontrolloni instalimin e bibliotekave dhe praninë e skedarit `ml/models/uci_readmission_v1/platform.joblib`.

## 3. Parashikimi për një rast sintetik

**Terminali 1.** Nisni FastAPI dhe lëreni terminalin hapur.

```powershell
.\.venv-ml\Scripts\python.exe -B ml/service/readmission_service.py --port 8091
```

**Terminali 2.** Hapni një dritare tjetër PowerShell në dosjen kryesore të projektit.

```powershell
$api = 'http://127.0.0.1:8091'
Invoke-RestMethod "$api/health"
Invoke-RestMethod "$api/schema"
```

Te `/health` priten `status = ok`, `model_loaded = True` dhe `n_features = 26`. Adresa `/schema` tregon fushat që pranon modeli.

Komandat në vijim marrin rastin sintetik `normal` nga [testet e integrimit](odoo/custom_addons/ehealth_core/tests/phase2_cases.py). Ato ruajnë një skedar FHIR për Odoo në dosjen e përkohshme dhe dërgojnë në FastAPI 26 vlerat e pritshme për të njëjtin rast.

```powershell
$ml = '.\.venv-ml\Scripts\python.exe'
$demo = Join-Path $env:TEMP 'ehealth_demo_fhir.json'
$body = & $ml -B -c "import json,runpy,sys,pathlib; m=runpy.run_path('odoo/custom_addons/ehealth_core/tests/phase2_cases.py'); name,b,f,ok=next(m['cases']()); assert name=='normal' and ok and len(f)==26; pathlib.Path(sys.argv[1]).write_text(json.dumps(b),encoding='utf-8'); print(json.dumps({'features':f}))" $demo
if ($LASTEXITCODE -ne 0) { throw 'Rasti sintetik nuk u krijua.' }
Invoke-RestMethod -Method Post -Uri "$api/predict" -ContentType 'application/json' -Body $body
Write-Output $demo
```

Shënoni vlerën `risk_score` dhe versionin `model_version`. Te hapi 5 mund t’i krahasoni me rezultatin që llogarit Odoo pas importimit. Në këtë provë FastAPI merr direkt vlerat e testit. Në Odoo ato nxirren nga burimet FHIR. Për ta ndalur shërbimin pas provës, shtypni **Ctrl+C** në terminalin 1.

## 4. Riprodhimi i rezultateve të Machine Learning

Ky eksperiment përdor [Diabetes 130-US Hospitals for Years 1999–2008](https://doi.org/10.24432/C5230J) nga UCI, publikuar nga Clore, Cios, DeShazo dhe Strack me licencën CC BY 4.0. Të dhënat shkarkohen lokalisht. Për këtë analizë nuk nevojitet një server FastAPI aktiv.

```powershell
$ml = '.\.venv-ml\Scripts\python.exe'
& $ml -B scripts/download_uci_diabetes.py
& $ml -B ml/src/uci_preprocessing.py build
& $ml -B ml/src/thesis_phase5.py --verify
& $ml -B -m unittest -v ml.tests.test_thesis_phase5 ml.tests.test_ml_service ml.tests.test_uci_readmission
```

Skripti i parë shkarkon të dhënat. I dyti përgatit grupet e zhvillimit dhe testimit duke mbajtur hospitalizimet e të njëjtit pacient në të njëjtin grup. Komanda me `--verify` përdor modelet e ruajtura, rillogarit treguesit dhe i krahason me rezultatet e referencës pa i ritrajnuar modelet. Procesi përfshin 5 000 përsëritje bootstrap sipas pacientit dhe mund të zgjasë.

Grupi i testimit përmban 19 845 hospitalizime të 13 996 pacientëve, me 2 298 raste pozitive sipas kategorisë `<30` të UCI-së.

| Varianti i XGBoost | Karakteristika | ROC-AUC | Precizioni mesatar (AP) |
|---|---:|---:|---:|
| Modeli i integruar në Odoo | 26 | 0.647376 | 0.208737 |
| Modeli eksperimental me statusin e daljes | 27 | 0.675416 | 0.231257 |
| Modeli i plotë | 30 | 0.679424 | 0.234006 |

Këto rezultate vijnë nga një grup i brendshëm testimi i përdorur edhe më parë. Për variantin me 27 karakteristika nuk u vërtetua nëse statusi i daljes ishte i disponueshëm në çastin e parashikimit. Për këtë arsye ai u vlerësua veçmas.

## 5. Nisja e aplikacionit në Odoo

Përdorni një bazë të re lokale për demonstrim. Mbajeni FastAPI aktiv në portën 8091. Projekti përmban modulin eHealth. Odoo 19 Community dhe PostgreSQL instalohen veçmas.

### 5.1. Mjedisi për Odoo

Në terminalin 2, nga dosja e projektit, shkarkoni Odoo në dosjen fqinje `odoo19ce`. Nëse kjo dosje përmban tashmë versionin e duhur, kapërceni komandën e klonimit. Për të ripërdorur një konfigurim ekzistues, kapërceni edhe kopjimin e skedarit shembull.

```powershell
git clone --branch 19.0 --single-branch https://github.com/odoo/odoo.git ../odoo19ce
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
if (!(Test-Path config/odoo.conf)) { Copy-Item config/odoo.conf.example config/odoo.conf }
(Resolve-Path ../odoo19ce).Path
(Resolve-Path .).Path
```

Dy komandat e fundit shfaqin rrugët që duhen vendosur te `addons_path`. Dega 19.0 mund të ndryshojë. Gjatë kontrollit të projektit, versioni i Odoo-s kishte identifikuesin `d36b9405fe5d2ede753c6d7eceb778ecef20f67b`.

### 5.2. PostgreSQL dhe konfigurimi

Në eksperiment u përdor PostgreSQL 17.2. Me mjetet e PostgreSQL në PATH dhe një llogari administrimi lokale, krijoni përdoruesin dhe bazën vetëm një herë. Nëse përdoruesi `ehealth` ekziston për këtë provë, kapërceni komandën e parë. Zgjidhni një emër tjetër nëse baza ekziston dhe përdoret për punë të tjera.

```powershell
createuser -h 127.0.0.1 -U postgres --pwprompt ehealth
createdb -h 127.0.0.1 -U postgres -O ehealth -T template0 -E UTF8 ehealth_demo
```

Hapni `config/odoo.conf`. Zëvendësoni `<ODOO_ROOT>` dhe `<EHEALTH_ROOT>` me dy rrugët e shfaqura më sipër, në të njëjtën radhë. Ruani të tri dosjet e moduleve te `addons_path`. Përditësoni fushat ekzistuese sipas shembullit.

```ini
db_host = 127.0.0.1
db_port = 5432
db_user = ehealth
db_name = ehealth_demo
dbfilter = ^ehealth_demo$
http_interface = 127.0.0.1
http_port = 8069
```

Për autentikimin përdorni skedarin lokal `%APPDATA%\postgresql\pgpass.conf` me një rresht të formatit `127.0.0.1:5432:*:ehealth:FJALEKALIMI_LOKAL`. Zëvendësoni pjesën e fundit me fjalëkalimin e përdoruesit të provës. Lëreni bosh `db_password` në konfigurimin shembull. Mbani jashtë Git-it konfigurimin lokal, fjalëkalimet, kopjet e bazës dhe të dhënat individuale.

### 5.3. Instalimi i modulit dhe prova në shfletues

Ekzekutoni komandën e parë vetëm për instalimin fillestar në bazën bosh. Pasi instalimi të përfundojë pa gabime, përdorni komandën e dytë për nisjen e zakonshme.

```powershell
.\scripts\run_odoo.ps1 -d ehealth_demo -i ehealth_core --without-demo=all --stop-after-init
.\scripts\run_odoo.ps1 -d ehealth_demo
```

1. Hapni [Odoo lokal](http://127.0.0.1:8069/web?db=ehealth_demo) dhe hyni me administratorin e bazës së provës ose një përdorues me rolin **eHealth / Manager**.
2. Te **eHealth → Import FHIR** zgjidhni **One bundle file**. Hapni skedarin `%TEMP%\ehealth_demo_fhir.json` të krijuar në hapin 3 dhe kryeni importimin.
3. Te **eHealth → Encounters** hapni hospitalizimin e klasës `IMP` të datave 3–5 janar 2025. Rasti përmban edhe dy vizita të tjera.
4. Shtypni **Calculate Readmission Risk**. Te **30-Day Readmission Risk** krahasoni rezultatin dhe versionin e modelit me përgjigjen e FastAPI nga hapi 3, duke marrë parasysh rrumbullakimin në ekran.

Nëse butoni mungon, kontrolloni rolin, klasën `IMP` dhe datën e daljes. Nëse shërbimi nuk përgjigjet, provoni [kontrollin e gjendjes](http://127.0.0.1:8091/health) dhe kontrolloni që parametri `ehealth_core.ml_service_url` në Odoo të përputhet me adresën lokale të shërbimit.

## 6. Provat e zgjeruara

Hapat 6–8 shërbejnë për analizat shtesë. Për një parashikim të vetëm mjaftojnë hapat 1–3. Përdorni një kopje të veçantë të projektit. Disa skripta zëvendësojnë rezultatet ekzistuese.

### 6.1. Kontrolli i të dhënave dhe i modelit eksperimental

Pas hapit 4, vlera SHA-256 e skedarit `data/processed/ml/uci_diabetes/primary_all_encounters/uci_readmission.csv` duhet të jetë `391c9425c9028b94e1342ea47a4033e7566af9ebe099c0df39dff2b6effd447a`. Komanda me `--verify` kontrollon 35 vlerësime dhe intervalet e tyre, matricat e konfuzionit dhe renditjen e hyrjeve.

Për të provuar ritrajnimin e variantit me 27 karakteristika, përsëritni hapat 1, 2 dhe 4 në një kopje tjetër. Ruani skedarin JSON të referencës dhe ekzekutoni vetëm një herë komandat e mëposhtme. Skedari i ritrajnuar mund të ketë një vlerë tjetër SHA-256. Për verifikimin e zakonshëm përdorni kopjen me modelin origjinal.

```powershell
Rename-Item -LiteralPath ml/experiments/phase5/disposition27.joblib -NewName disposition27.reference.joblib
& $ml -B ml/src/thesis_phase5.py --fit27 --verify
```

### 6.2. Gjenerimi i të dhënave sintetike

Krijoni mjedisin `.venv` sipas pikës 5.1. Pranë dosjes së projektit nevojiten dosjet `synthea` dhe `data`. Llogaritni rreth 30 GB vetëm për pesë grupet kryesore dhe hapësirë shtesë për pilotin dhe skedarët e përpunuar.

Vendosni Java 21.0.13.1 te `../synthea/jre/<runtime>/bin/java.exe` dhe skedarin e [Synthea-s](https://github.com/synthetichealth/synthea) te `../synthea/synthea-4.0.0/synthea-with-dependencies.jar`. Dosja historike quhej 4.0.0, ndërsa versioni i brendshëm i skedarit të kontrolluar ishte `v3.4.0-18-ga07a65555`. SHA-256 i tij ishte `ed43c20ad40ba5c3bc724503a5af032715fe3c491620b766148e7c2361e6ecc1`. Regjistrat fillestarë nuk ruajtën hash-in e programit, ndaj identiteti i versionit historik nuk mund të garantohet.

```powershell
$od = '.\.venv\Scripts\python.exe'
$ml = '.\.venv-ml\Scripts\python.exe'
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

Tri mostrat e testimit varen nga renditja e 113 skedarëve të pacientëve të pilotit. Ndryshimet në version, zonë kohore ose renditje mund të ndryshojnë rezultatet. Në pesë grupet kryesore u synuan nga 1 000 pacientë të gjallë në Massachusetts, me vlera fillestare 42–46 dhe datën 22 nëntor 2026. U përfshi historiku i plotë, pa Claim dhe ExplanationOfBenefit. Provat ndihmëse dhe ekzekutimet e zëvendësuara mbahen veçmas. Shihni [parametrat e gjenerimit](ml/results/thesis_phase4/synthea_batches.csv) dhe [burimet e kontrolluara](ml/results/thesis_phase5/fhir_inputs.csv).

### 6.3. Tabelat dhe grafikët

Për të rindërtuar tabelat në shqip dhe grafikun me intervalet nga rezultatet e ruajtura, mjafton mjedisi i hapit 2.

```powershell
& $ml -B scripts/phase5_tables.py
```

Për analizën e plotë përfundoni hapat 4 dhe 6.2. Ekzekutoni komandat në të njëjtin terminal ku janë përcaktuar `$ml` dhe `$raw`. Nëse memoria është e kufizuar, përdorni `--workers 1`.

```powershell
& $ml -B ml/src/thesis_phase3.py
& $ml -B ml/src/synthea_extended.py describe --stage stage1_5000 --raw-dir $raw
& $ml -B ml/src/synthea_extended.py trace --stage stage1_5000 --raw-dir $raw
& $ml -B ml/src/thesis_phase4.py
& $ml -B scripts/phase5_disposition.py --workers 3
& $ml -B scripts/phase5_provenance.py
& $ml -B scripts/phase5_tables.py
& $ml -B -m unittest ml.tests.test_thesis_phase5 ml.tests.test_readmission_features
```

Mbajini lokalisht gjurmët e episodeve dhe daljen e komandës `trace`. Skriptat kontrollojnë numrin e episodeve, regjistrat e gjenerimit dhe klasifikimin e ngjarjeve. Nëse të dhënat e rigjeneruara ndryshojnë nga 9 710 episodet e analizës fillestare, dokumentoni dallimet veçmas. Në Synthea nuk u trajnua klasifikues.

<a id="burimet"></a>
## 7. Burimet e tabelave dhe figurave

| Pjesa e punimit | Burimi |
|---|---|
| Tabelat 1–2 | Pyetjet hulumtuese, [modelet dhe importuesi FHIR](odoo/custom_addons/ehealth_core) |
| Tabela 3 | [Importimi, riimportimi dhe kontrolli i lidhjeve](docs/thesis_phase2_odoo_validation.md) |
| Tabela 4 | [Ndarja e pacientëve të UCI-së](docs/thesis_phase3_ml_validation.md), hapi 4 |
| Tabelat 5–6 | [Rezultatet e algoritmeve](ml/results/uci_model_comparison/results.json) dhe [pesë ndarjet](ml/results/thesis_phase3/cross_validation_metrics.csv) |
| Tabela 7 | [Pragjet](ml/results/thesis_phase3/threshold_metrics.csv) dhe [treguesit e modeleve](ml/results/thesis_phase5/metrics_sq.csv) |
| Tabelat 8 dhe 10 | [Ndikimi i karakteristikave gjatë zhvillimit dhe rezultatet sipas moshës](ml/results/final_validation/model_validation.json) |
| Tabela 9 | [Krahasimi në UCI](ml/results/thesis_phase5/tables_sq.md) dhe [intervalet e besimit](ml/results/thesis_phase5/intervals.csv) |
| Tabelat 11–12 | [Grupet Synthea](ml/results/thesis_phase4/synthea_batches.csv) dhe [kriteret](ml/results/thesis_phase4/synthea_protocol_criteria.csv) |
| Tabela 13 | [30 karakteristikat](ml/results/thesis_phase4/final_feature_mapping.csv) dhe [fushat FHIR](docs/feature_mapping_source.md) |
| Figurat 1–2 | Arkitektura e Odoo dhe FastAPI, ndarja e pacientëve në UCI |
| Figurat 3–4 | [Lakoret ROC](ml/results/uci_model_comparison/roc_curves.pdf) dhe [matricat e konfuzionit](ml/results/final_validation/confusion_matrix.pdf) |
| Figurat 5–7 | [Precision–Recall](ml/results/thesis_phase3/precision_recall_curve.pdf), [kalibrimi](ml/results/final_validation/calibration_curves.pdf) dhe [intervalet](ml/results/thesis_phase5/auc_sq.pdf) |
| Figurat 8–15 | Pamje të ndërfaqes së Odoo-s me raste sintetike. Për demonstrim ndiqni hapin 5. |
| Figura 16 | [Episodet sipas grupit të gjenerimit](ml/results/synthea_extended/stage1_5000/events_by_batch_and_mechanism.pdf) |

Për statusin e daljes shihni [praninë e fushës](ml/results/thesis_phase5/fhir_coverage.csv), [përputhjen e kodeve](ml/results/thesis_phase5/mapping_sq.csv) dhe [kohën e regjistrimit](ml/results/thesis_phase5/provenance.csv). Koha e regjistrimit nuk vërteton kur u bë i disponueshëm kodi. Për kalibrimin ruhen rezultatet e përmbledhura. Mungojnë kalibratorët origjinalë dhe parashikimet individuale të validimit.

## 8. Testet e integrimit në Odoo dhe FastAPI

Këto teste bëhen vetëm në baza të reja. Pas hapave 5.1, 5.2 dhe 6.2, ndalni instancën demonstruese të Odoo-s në portën 8069. Krijoni dy baza bosh sipas shembullit të hapit 5.2 me emrat e mëposhtëm. Mos përdorni baza ekzistuese. Skriptat e validimit ruajnë ndryshime në bazat e provës.

```powershell
$unit = 'eh_phase2_unit_0000000000'
$sample = 'eh_phase2_sample_0000000001'
.\scripts\run_odoo.ps1 -d $unit "--db-filter=^$unit$" --data-dir="$env:TEMP\$unit" --max-cron-threads=0 -i ehealth_core --test-tags=/ehealth_core --stop-after-init
.\scripts\run_odoo.ps1 -d $sample "--db-filter=^$sample$" --data-dir="$env:TEMP\$sample" --max-cron-threads=0 -i ehealth_core --no-http --stop-after-init
.\scripts\run_ml_service.ps1 -Port 18091
```

Lëreni shërbimin në portën 18091 hapur. Në një terminal tjetër në dosjen kryesore, përdorni konfigurimin lokal të provës dhe vendosni `db_name = eh_phase2_sample_0000000001` dhe `dbfilter = ^eh_phase2_sample_0000000001$` për importimet provuese. Sigurohuni që kërkesat lokale të mos kalojnë përmes një proxy.

```powershell
$od = '.\.venv\Scripts\python.exe'
$unit = 'eh_phase2_unit_0000000000'
$sample = 'eh_phase2_sample_0000000001'
Invoke-RestMethod http://127.0.0.1:18091/health
& $od -B scripts/validate_phase2.py --database $unit --mode fixtures --port 18091
foreach ($i in 1,2) {
    & $od -B scripts/import_fhir_bundles.py -d $sample data/synthea/fhir/p1000_seed42_n15 --dry-run --report "data/processed/fhir_import/p1000_seed42_n15_run$i.json"
}
& $od -B scripts/validate_phase2.py --database $sample --mode sample
```

Raportet e reja verifikojnë skedarët e gjeneruar lokalisht. Për përsëritjen e saktë të demonstrimit fillestar mungojnë versioni para korrigjimeve dhe regjistrat individualë. Kohët e ekzekutimit varen edhe nga pajisja. Pas provës ndalni shërbimet lokale.

### Raportet teknike

- [Verifikimi i integrimit në Odoo](docs/thesis_phase2_odoo_validation.md) përshkruan rastet e provës dhe kufizimet kohore të të dhënave.
- [Vlerësimi i modeleve](docs/thesis_phase3_ml_validation.md) dokumenton krahasimin e algoritmeve, pragjet dhe kufizimet e kalibrimit.
- [Analiza e Synthea-s](docs/thesis_phase4_synthea_validation.md) përshkruan përzgjedhjen e hospitalizimeve dhe ripranimet sintetike.
- [Raporti përfundimtar](docs/thesis_phase5_final_validation.md) jep intervalet e besimit dhe analizën e statusit të daljes.
