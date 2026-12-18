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

Mesazhi i pritur është `Verified 133 SHA-256 entries and parsed Python, XML and JSON.` Ky kontroll krahason skedarët me listën `SHA256SUMS`. Nëse del `Changed file`, kontrolloni kopjen dhe formatin e fundrreshtave para se të vazhdoni. Ngarkoni modelet `.joblib` vetëm nga një burim i besuar.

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

Dy komandat e fundit shfaqin rrugët që duhen vendosur te `addons_path`. Dega 19.0 mund të ndryshojë. Versioni i kontrolluar gjatë punimit dokumentohet në [udhëzuesin teknik, pjesa 5](docs/thesis_reproducibility_guide.md).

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

## Dokumentacioni dhe provat e zgjeruara

- [Udhëzuesi teknik](docs/thesis_reproducibility_guide.md) përmban hapat për gjenerimin e të dhënave me Synthea, rindërtimin e mostrave, testet në baza të izoluara dhe lidhjen e tabelave e figurave me burimet.
- [Verifikimi i integrimit në Odoo](docs/thesis_phase2_odoo_validation.md) përshkruan rastet e provës dhe kufizimet kohore të të dhënave.
- [Vlerësimi i modeleve](docs/thesis_phase3_ml_validation.md) dokumenton krahasimin e algoritmeve, pragjet dhe kufizimet e kalibrimit.
- [Analiza e Synthea-s](docs/thesis_phase4_synthea_validation.md) përshkruan përzgjedhjen e hospitalizimeve dhe ripranimet sintetike.
- [Raporti përfundimtar](docs/thesis_phase5_final_validation.md) jep intervalet e besimit dhe analizën e statusit të daljes.

Për përsëritjen e eksperimenteve përdorni një kopje të veçantë. Disa skripta rigjenerojnë skedarët e rezultateve. Të dhënat historike individuale dhe të gjitha mjediset origjinale nuk shpërndahen me projektin.
