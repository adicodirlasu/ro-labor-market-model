# RO-LaborCast 12–24M — Etapa 1: Auditul Master Feature Store, Rupturile Structurale și Asigurarea Calității (QA)

**Data raportului:** 29 decembrie 2026  
**Director proiect:** `ro_laborcast/` (complet autonom, non-distructiv față de sursele externe din OneDrive `Codex/Date macro`, Google Drive `AI/Data` și `date_ramase_completare_2026-12-27/`)  
**Mediu execuție:** Python 3.13.13 (`.venv` izolat prin `uv`), 29 pachete instalate (`numpy==2.6.0`, `pandas==3.1.2`, `scipy==1.18.1`, `pyarrow==27.0.0`, `openpyxl==3.1.5`, `pyyaml==6.0.5`, `statsmodels==0.15.0`, `scikit-learn==1.10.0`, `matplotlib==3.11.2`).

> [!IMPORTANT]
> **Rezultat QA Etapa 1:** **6 / 6 teste automate trecute (`PASS`)**, inclusiv zero *look-ahead bias* în construcția snapshot-urilor *ragged-edge*, neutralizarea rupturii **OUG nr. 79/2017** (diferență MoM față de net de doar **-0,29 pp** în ian. 2018), coerență contabilă exactă pe cele 5 blocuri sectoriale (**eroare max. 1,82 × 10⁻¹² RON**), validare *tax wedge* legal vs. empiric și identitate exactă Fisher pentru salariul real (**eroare 0,0**).

---

## 1. Inventarul surselor aduse în staging (`MANIFEST_SHA256.csv`)

Toate fișierele brute sunt stocate read-only în `ro_laborcast/data/raw_staged/` cu amprente SHA-256 verificate în [MANIFEST_SHA256.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/raw_staged/MANIFEST_SHA256.csv) (**69 intrări totale**):

| Subdirector staging | Nr. fișiere CSV | Conținut principal |
|---|---:|---|
| `date_suplimentare/` | **45** | Foile extrase din `RO_LaborCast_date_suplimentare.xlsx` (serii macro RO/CEE, facilități sectoriale, ECFIN, JVS, concedieri, BNR/CNSP vintages etc.) |
| `date_ramase/` | **15** | Pachetul completat `date_ramase_completare_2026-12-27` (matrice fiscală 2000–2028, bareme progresive 2000–2004, scenarii salariu minim, calendar publicări) |
| `external/` | **9** | Copii read-only din `Codex/Date macro`: `Date_macro_financiare.csv`, `Somaj_inregistrat_lunar_RO.csv`, `FOM106D/G.csv`, `FOM107D/G.csv`, `FOM105G.csv`, `baze_salariale_lunare_model.csv`, `panel_trimestrial_cee.csv` |
| **Total** | **69** | **100% autonom și reproductibil** |

---

## 2. Arhitectura seturilor procesate (`data/processed/`)

Configurațiile declarative sunt separate în `configs/` ([data_sources.yaml](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/configs/data_sources.yaml), [structural_breaks.yaml](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/configs/structural_breaks.yaml), [min_wage_scenarios.yaml](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/configs/min_wage_scenarios.yaml)).

| Fișier procesat | Dimensiuni (rânduri × coloane) | Acoperire temporală | Mărime Parquet | Rol |
|---|---:|---|---:|---|
| [master_ro_monthly.parquet](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/master_ro_monthly.parquet) (+ `.csv`) | **348 × 246** | `2000-01` .. `2028-12` | 499 KB | Tabel master lunar RO (ținte BIM/ILO & ANOFM, salarii 5 blocuri, *tax wedge*, inflație, concedieri, indicatori leading, scenarii viitoare) |
| [master_ro_quarterly.parquet](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/master_ro_quarterly.parquet) (+ `.csv`) | **108 × 46** | `2000-Q1` .. `2026-Q4` | 60 KB | Tabel master trimestrial RO (PIB real, JVS, gap **Hamilton 2018** one-sided) |
| [panel_cee_monthly.parquet](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/panel_cee_monthly.parquet) (+ `.csv`) | **3.880 × 90** | Panel lunar CEE | 392 KB | Panel lunar regional CEE pentru transfer learning / benchmark în Etapele 2–3 |
| [panel_cee_quarterly.parquet](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/panel_cee_quarterly.parquet) (+ `.csv`) | **1.171 × 45** | Panel trimestrial CEE | 149 KB | Panel trimestrial regional CEE (PIB, productivitate, ULC, tensiune piața muncii) |
| [feature_catalog.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/feature_catalog.csv) | **292 intrări** | Metadata completă | 25 KB | Catalog cu lag-ul de publicare (`pub_lag_days`) și flag-ul `is_known_future` |

> [!NOTE]
> În `master_ro_monthly` se păstrează strict **zero imputare pe coada ragged-edge**: valorile încă nepublicate rămân `NaN` până la termenul oficial de publicare. Pentru componenta ciclică a PIB se folosește **exclusiv filtrul one-sided Hamilton (2018)** (`h=8`, `p=4`, regresie OLS expansivă), nu filtrul bilateral HP.

---

## 3. Auditul tranziției CAEN Rev.2 → Rev.3 (suprapunerea 2025)

Tranziția INS din `FOM106D/107D` (CAEN Rev.2) în `FOM106G/107G` (CAEN Rev.3) a fost reconciliată multiplicativ pe cele **12 luni comune din 2025** ([caen_2025_overlap_audit.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/caen_2025_overlap_audit.csv)):

| Tip salariu | Sector | Luni suprapunere | Medie Rev.2 (RON) | Medie Rev.3 (RON) | Factor splice (Rev.3/Rev.2) | Dif. medie (%) | Dif. max. abs. (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| Net | `total` | 12 | 5.536,00 | 5.536,00 | `1,000000` | 0,000% | 0,000% |
| Net | `bugetar` (`O+P+Q` → `P+Q+R`) | 12 | 5.871,63 | 5.871,66 | `1,000007` | +0,001% | 0,008% |
| Net | `itc` (`J` → `0,88·K + 0,12·J`) | 12 | 10.801,00 | 11.019,80 | `1,020246` | +2,025% | 2,480% |
| Net | `constructii` (`F`) | 12 | 4.883,17 | 4.871,25 | `0,997558` | -0,244% | 0,572% |
| Net | `agro_alim` (`A+10+11`) | 12 | 4.379,78 | 4.379,78 | `1,000000` | 0,000% | 0,000% |
| Brut | `total` | 12 | 9.238,08 | 9.238,08 | `1,000000` | 0,000% | 0,000% |
| Brut | `bugetar` | 12 | 9.928,83 | 9.928,93 | `1,000010` | +0,001% | 0,005% |
| Brut | `itc` | 12 | 18.155,17 | 18.531,36 | `1,020700` | +2,070% | 2,523% |
| Brut | `constructii` | 12 | 8.172,42 | 8.151,33 | `0,997420` | -0,258% | 0,563% |
| Brut | `agro_alim` | 12 | 7.279,51 | 7.279,51 | `1,000000` | 0,000% | 0,000% |

Singurul decalaj notabil (+2,0%) apare în `itc`, unde maparea Rev.3 este corectată exact prin factorul de splice multiplicativ.

---

## 4. Retropolarea OUG nr. 79/2017 (ianuarie 2018) — corecții aplicate

Estimarea OLS *step-dummy* pe `ln(W_brut / W_net)` cu efecte fixe lunare a evidențiat și a permis corectarea a două aspecte critice în timpul auditului:

1. **Contaminarea ferestrei post-2018 în `constructii`:** Cu fereastra inițială `2015-01..2020-02`, introducerea scutirilor fiscale din **OUG nr. 114/2018** (`2019-01`) a distorsionat estimarea pentru construcții (`R² = 0,2303`, `γ = 1,0773`, salt rezidual `+12,70%`). Restrângerea ferestrei în [structural_breaks.yaml](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/configs/structural_breaks.yaml) și [structural_breaks.py](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/src/preprocess/structural_breaks.py) la **`2015-01..2018-12`** (48 observații curate, înainte de `OUG 114/2018`) a ridicat `R²` la **0,9995** și `γ` la **1,203952** (salt MoM ajustat `+0,84%` față de `+21,41%` brut oficial).
2. **Coerență contabilă exactă bottom-up:** Estimările independente pe sectoare generau un reziduu minor de **1,93 RON** (< 0,05%) la agregarea pre-2018 a `w_brut_adj2018_total`. În [build_master_store.py](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/src/ingest/build_master_store.py), agregatele `w_brut_adj2018_privat_total` și `w_brut_adj2018_total` sunt acum reconstruite exact *bottom-up* din cele 5 blocuri sectoriale retropolate (eroare maximă redusă la **1,82 × 10⁻¹² RON**).

Parametrii finali ([oug79_2017_retropolation_params.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/oug79_2017_retropolation_params.csv), fereastra `2015-01..2018-12`, `n=48`):

| Sector | `β_step` | `γ = exp(β_step)` | `R²` | MoM `2018-01` oficial (%) | MoM `2018-01` ajustat (%) |
|---|---:|---:|---:|---:|---:|
| `total` *(OLS diagnostic)* | 0,183478 | 1,201388 | **0,9990** | +13,13% | -5,83% *(bottom-up: -5,81%)* |
| `bugetar` | 0,186700 | 1,205266 | **0,9989** | +22,52% | +1,66% |
| `privat_total` *(OLS diagnostic)* | 0,182131 | 1,199771 | **0,9990** | +10,83% | -7,63% |
| `itc` | 0,199440 | 1,220719 | **0,9941** | +16,69% | -4,41% |
| `constructii` | 0,185609 | 1,203952 | **0,9995** | +21,41% | +0,84% |
| `agro_alim` | 0,180837 | 1,198220 | **0,9988** | +11,95% | -6,57% |
| `privat_rest` | 0,180525 | 1,197846 | **0,9987** | +8,95% | -9,05% |

*Notă sezonieră (efectul primelor din decembrie):* În `2018-01`, scăderea MoM ajustată pe total (`-5,81%`) reproduce aproape identic dinamica salariului mediu net (`-5,52%`, decalaj de doar **-0,29 pp**), fiind aliniată cu scăderile sezoniere normale ian./dec. din anii adiacenți (`2015: -6,74%`, `2016: -8,26%`, `2020: -4,39%`, `2021: -6,04%`). Pe ritm anual, saltul fals YoY din `2018-01` (**+30,78%**) este eliminat complet (**+8,87%** ajustat vs. **+8,00%** net).

---

## 5. Rezultatele suitei automate de QA (`stage1_qa_results.json`)

Toate cele 6 teste din [test_stage1_qa.py](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/tests/test_stage1_qa.py) au trecut (`6/6 PASS`, rezultat salvat în [stage1_qa_results.json](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage1_qa_results.json)):

| Test QA | Status | Metrici cheie verificate |
|---|---|---|
| **1. Zero look-ahead bias** (`as_of_2024-12-15`) | `PASS` | `ipc=2024-11`, `u_bim_sa=2024-10`, `w_net_total=2024-10`, `pib=2024-Q3`, `layoffs=2024-07`, `bnr=2024-11` |
| **2. Neutralizare OUG 79/2017** (`2018-01`) | `PASS` | MoM brut `+13,13%` → ajustat **`-5,81%`** vs. net **`-5,52%`** (decalaj `-0,29 pp`); YoY `+30,78%` → **`+8,87%`** vs. net **`+8,00%`** |
| **3. Coerență contabilă 5 sectoare** | `PASS` | `max_abs_err_ron = 1,82 × 10⁻¹² RON` pe toate seriile (`w_net`, `w_net_spliced`, `w_brut_raw`, `w_brut_spliced`, `w_brut_adj2018`) |
| **4. Tax wedge legal vs. empiric & OUG 156/2024** | `PASS` | MAE `2018-02..2026-10`: `bugetar=0,69 pp`, `privat_rest=2,09 pp`, `total=2,50 pp`; salt `2025-01` (legal vs. empiric): `itc +6,48 / +2,29 pp`, `constructii +11,25 / +7,35 pp`, `agro_alim +11,25 / +5,29 pp` |
| **5. Identitate exactă Fisher (salariu real)** | `PASS` | `max_abs_err = 0,0` |
| **6. Gap ciclic PIB Hamilton (2018) one-sided** | `PASS` | `n_obs = 73` (`2008-Q3` .. `2026-Q3`), ultima valoare **`-1,07%`** |

*Observație economică privind Tax Wedge (Test 4):* Diferența dintre saltul legal și cel empiric din `2025-01` (OUG nr. 156/2024) este consecința directă a eligibilității parțiale în interiorul codurilor CAEN (`itc` include angajați non-programatori; `agro_alim` include firme fără ponderea minimă de cifră de afaceri eligibilă), respectiv a deducerilor personale și veniturilor neimpozabile în `privat_rest` / `total`.

---

## 6. Snapshot-urile ragged-edge (`data/vintages/`)

Motorul [vintage_builder.py](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/src/ingest/vintage_builder.py) a generat și verificat 3 snapshot-uri istorice de producție (pregătite pentru backtest strict fără scurgere de informație în Etapele 3–4):

| Snapshot (`as_of`) | `ipc` | `u_bim_sa` | `w_net_total` | `layoffs` | `pib` / `jvs` | Ediție BNR | Vintage-uri CNSP disponibile |
|---|---|---|---|---|---|---|---|
| `as_of_2024-12-15` | `2024-11` | `2024-10` | `2024-10` | `2024-07` | `2024-Q3` | `2024-11` | *(niciunul)* |
| `as_of_2025-12-15` | `2025-11` | `2025-10` | `2025-10` | `2025-07` | `2025-Q3` | `2025-11` | `TOAMNA_2025`, `VARA_2025` |
| `as_of_2026-12-28` | `2026-11` | `2026-10` | `2026-10` | `2025-12` | `2026-Q3` | `2026-11` | `PRIMAVARA_2026`, `RECTIFICARE_OCT_2026`, `TOAMNA_2025`, `TOAMNA_2026`, `VARA_2025` |

---

## 7. Figuri diagnostice (300 DPI)

1. [fig1_retropolare_salariu_brut_2018.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig1_retropolare_salariu_brut_2018.png) — Eliminarea saltului mecanic OUG nr. 79/2017 din nivelul RON și din dinamica anuală YoY (%).
2. [fig2_descompunere_5_sectoare_si_tax_wedge.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig2_descompunere_5_sectoare_si_tax_wedge.png) — Comparația *tax wedge* legal vs. empiric pe `total`, `itc`, `constructii` și `agro_alim` (evidențiind OUG 114/2018, Legea 135/2022, Legea 296/2023 și OUG 156/2024).
3. [fig3_somaj_bim_vs_anofm_si_concedieri.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig3_somaj_bim_vs_anofm_si_concedieri.png) — Șomajul **BIM** (*Biroul Internațional al Muncii / ILO*, `une_rt_m`) vs. ANOFM înregistrat (STL SA + brut) și concedierile colective lunare (2018–2025).
4. [fig4_salariu_real_fisher_si_kaitz.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig4_salariu_real_fisher_si_kaitz.png) — Dinamica nominală vs. IPC vs. salariu real Fisher și indicele Kaitz lag 1 (general și construcții). *Notă:* vârful punctual al indicelui Kaitz general în `2018-01` (~52%) reflectă raportarea salariului minim post-transfer (`1.900 RON`) la salariul mediu brut pre-transfer din `2017-12`; în Etapa 2 se va evalua și varianta normalizată la `w_brut_adj2018`.

---

## 8. Note tehnice pentru etapele următoare

- **Dependență OpenMP (`lightgbm`) în macOS sandbox:** Pachetul `lightgbm==4.7.0` nu se poate încărca în sandbox-ul curent din cauza lipsei bibliotecii de sistem `libomp.dylib`. Pentru **Etapa 2** (econometrie, selecție de variabile, `statsmodels`, `scikit-learn`) nu există niciun impact. Pentru **Etapa 3** (ML tabular), recomandăm fie instalarea `catboost` (wheel auto-conținut cu OpenMP inclus), fie rularea `brew install libomp` în afara sandbox-ului pentru `lightgbm` / `xgboost`.
- **Avertisment Pandas `PerformanceWarning`:** Inserarea iterativă de coloane în `build_master_store.py` este necritică; va fi curățată opțional prin `pd.concat(axis=1)` odată cu extinderile din Etapa 2.

---

## 9. Propunere pentru Etapa 2 — Explorare econometrică și Feature Selection

Etapa 2 va utiliza direct `master_ro_monthly.parquet`, `master_ro_quarterly.parquet` și panelul CEE (fără re-ingestie):
1. Teste de staționaritate (ADF / KPSS) și ordine de integrare pentru toate țintele și predictorii principali.
2. Analiză de cauzalitate Granger și corelații încrucișate (*lead–lag* 1–12 luni) pentru indicatorii anticipatori (ECFIN, ANOFM concedieri, șomaj înregistrat, gap Hamilton, indicele Kaitz, IPC/așteptări BNR, Germania IFO/PMI/șomaj).
3. Diagnostic diferențiat **salariu privat vs. bugetar** (mecanisme de transmisie separate și *spillover* bugetar → privat).
4. Selecție de caracteristici robustă (LASSO / ElasticNet / corelație parțială / *variance inflation factor*) și înghețarea setului de feature-uri candidate pentru modelarea din Etapa 3 (SARIMAX, BVAR/ARDL, Ridge/ElasticNet, CatBoost/RF).
