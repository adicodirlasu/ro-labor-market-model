# RO-LaborCast 12–24M — Raport Executiv Final: Prognoza Pieței Muncii din România (2026–2028)

**Data publicării:** 29 decembrie 2026  
**Originea informațională (*ragged-edge*):** `as_of_2026-12-28` (salarii și șomaj realizate până în `2026-10`; inflație IPC până în `2026-11`; PIB real și locuri vacante JVS până în `2026-Q3`)  
**Arhitectură:** Pipeline complet autonom `ro_laborcast/` — **4 etape auditate (24 / 24 teste QA automate `PASS`)**, 10 familii de modele econometrice și de *machine learning*, ancoră regională **CEE Panel Pooling**, benzi de incertitudine **Conformal Prediction (`50% / 80% / 95%`)** și reconciliere contabilă exactă pe **5 blocuri sectoriale (`< 10⁻¹¹ RON`)**.

> [!IMPORTANT]
> **Mesajul executiv central (Scenariul Baseline 2027–2028):**  
> După contracția salarială reală și ajustarea ocupării din **2026** (salariu real net Fisher **`-2,04%`**, salariați **`-1,17%`**, șomaj **BIM** *Biroul Internațional al Muncii / ILO* **`6,49%`**), piața muncii intră într-un **platou de stabilizare în 2027** (net total **`6.145 RON`**, brut **`10.251 RON`**, șomaj BIM **`6,31%`**, salariu real încă ușor negativ **`-0,78%`**) urmat de **relansare moderată în 2028** (net total **`6.575 RON`**, brut **`10.969 RON`**, salariu real **`+1,39%`**, privat nominal **`+9,01%`**, bugetar nominal **`+5,56%`**).

---

## 1. Tabloul executiv anual (2025–2028): Baseline, Upside și Downside

Sursa: [annual_summary_table_2025_2028.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage4/annual_summary_table_2025_2028.csv). Perioada `2026-11..2027-06` respectă identic actele normative deja adoptate (`HG nr. 146/2026` — salariu minim **`4.325 RON`**, `OUG nr. 54/2026` — sumă netaxabilă **`200 RON`** → **`100 RON`**); scenariile diverg curat începând cu **`2027-07`**.

| An | Scenariu | Șomaj BIM SA (%) | Șomaj ANOFM SA (%) | Salariați YoY (%) | Net Total (RON) | Brut Total (RON) | Privat Net YoY (%) | Bugetar Net YoY (%) | Real Fisher YoY (%) | IPC YoY (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2025** | *Realizat (12M)* | 6,11 | 3,26 | +0,17 | **5.536** | **9.238** | +7,51 | +2,97 | **+0,81** | 5,75 |
| **2026** | *Estimare (10M+2M)* | 6,49 | 3,33 | -1,17 | **5.781** | **9.644** | +5,70 | -0,80 | **-2,04** | 6,55 |
| **2027** | **Baseline** | **6,31** | **3,49** | **-0,78** | **6.145** | **10.251** | **+7,10** | **+2,71** | **-0,78** | **5,43** |
| 2027 | Upside | 6,26 | 3,45 | -0,67 | 6.157 | 10.272 | +7,30 | +2,95 | -0,64 | 5,48 |
| 2027 | Downside | 6,38 | 3,54 | -0,92 | 6.131 | 10.228 | +6,87 | +2,44 | -0,95 | 5,38 |
| **2028** | **Baseline** *(ian–oct)* | **6,35** | **3,50** | **-0,11** | **6.575** | **10.969** | **+9,01** | **+5,56** | **+1,39** | **4,79** |
| 2028 | Upside *(ian–oct)* | 6,03 | 3,29 | +0,58 | 6.664 | 11.118 | +10,30 | +7,15 | +2,33 | 5,15 |
| 2028 | Downside *(ian–oct)* | 6,86 | 3,83 | -1,00 | 6.472 | 10.797 | +7,50 | +3,77 | +0,24 | 4,46 |

*Ipoteze salariu minim (`min_wage_scenarios.yaml`, din iulie 2027):* **Baseline** `4.600 → 4.900 RON`; **Upside** `4.700 → 5.100 RON` (cerere internă/externă mai robustă); **Downside** `4.325 → 4.550 RON` (încetinire economică și consolidare fiscală prelungită). Salariul brut total utilizează rata empirică post-OUG nr. 156/2024 (`τ_emp = 40,06%`, fără facilitățile fiscale eliminate).

---

## 2. Descompunerea salarială pe cele 5 blocuri sectoriale (net, RON / lună)

Reconciliere contabilă exactă (`eroare max. < 10⁻¹¹ RON`): `Total = 0,8144 × Privat + 0,1856 × Bugetar`, iar `Privat` este ponderat exact din cele 4 sub-blocuri (`IT&C: 4,57%`, `Construcții: 8,62%`, `Agro/Alim.: 6,03%`, `Privat rest: 62,22%`).

| Sector | 2025 Realizat | 2026 Est. | 2027 Baseline | 2028 Baseline (ian–oct) | 2028 Upside | 2028 Downside |
|---|---:|---:|---:|---:|---:|---:|
| **IT&C** (`CAEN J / Rev.3 J+K`) | 11.020 | 11.643 | 12.472 | **13.397** | 13.557 | 13.208 |
| **Privat rest** | 5.237 | 5.529 | 5.920 | **6.355** | 6.431 | 6.264 |
| **Bugetar** (`O+P+Q / P+Q+R`) | 5.872 | 5.824 | 5.982 | **6.292** | 6.395 | 6.176 |
| **Construcții** (`CAEN F`) | 4.871 | 5.225 | 5.631 | **6.077** | 6.213 | 5.936 |
| **Agro & Ind. alimentară** (`A+10+11`) | 4.380 | 4.593 | 4.897 | **5.253** | 5.316 | 5.178 |
| **Total Economie (net)** | **5.536** | **5.781** | **6.145** | **6.575** | **6.664** | **6.472** |

*Observație cheie:* După eliminarea facilităților fiscale (**OUG nr. 156/2024**), **IT&C** (compensare implicită ~100%) și **Agro/Alim.** (~86%) și-au conservat dinamica relativă, în timp ce **Construcțiile** (~27,5% compensare) și **sectorul bugetar** (înghețare salarială 2025–2026) au absorbit majoritatea ajustării. În 2028, salariul net mediu din **Privat rest** (`6.355 RON`) depășește ușor media **bugetară** (`6.292 RON`).

---

## 3. Sinteza metodologică și performanța validată Out-of-Sample (Etapele 1–4)

### A. Date, rupturi structurale și feature selection (Etapele 1–2)
- **Date autonome & audit SHA-256:** `69` surse brute (`master_ro_monthly`: `348 × 246`, `master_ro_quarterly`: `108 × 46`, panel regional CEE lunar `3.880 × 90` și trimestrial `1.171 × 45`).
- **Armonizări esențiale:** tranziție CAEN Rev.2 → Rev.3 (`2025`, splice multiplicativ); retropolare **OUG nr. 79/2017** pe fereastra curată `2015–2018-12` (`R² ≥ 0,9941`, `constructii R² = 0,9995`, decalaj MoM ajustat vs. net de doar `-0,29 pp`); indice Kaitz retropolat pe ambele componente (salt artificial `2018-01` redus de la `+0,0961` la **`+0,0092`**); filtru ciclic **Hamilton (2018)** *one-sided* pe PIB (`n=73`, `2026-Q3 = -1,07%`).
- **Relații structurale validate:** **Legea lui Okun** (`pib_qoq = -0,0914`, `R² = 0,314`), **Curba Beveridge** (`r_log = -0,701` pre-2020, `-0,656` post-2021) și **Curba Phillips salarială privată**, unde tensiunea **`V/U` (`beveridge_vu_bim`)** ridică **`R²` de la `0,474` la `0,778`**.
- **Feature Selection (`selected_features_stage3.yaml`):** 6 seturi `econometric_core` (8 predictori fiecare) cu **`max(VIF) ∈ [2,29; 7,26] < 10,0`**, plus `ml_extended` (16 features) și *overlay* modern (`anofm_layoffs_actual_ma3`, `r = -0,786` ex-COVID cu `salariati_yoy` la `k=1`).

### B. Ensemble optim pe orizont, ancora CEE și benzi Conformal Prediction (Etapele 3–4)
- **Backtest *expanding-window* (`2018–2026`, `35` origini, `12.804` predicții, 100% convergență):** `SARIMAX_Policy`, `AR_Benchmark` și `BVAR_Minnesota` domină orizontul scurt (`1–6M`), iar `HistGBDT_ML`, `ExtraTrees_ML`, `Ridge_ML` și `BVAR`/`Phillips` domină orizontul mediu–lung (`12–24M`, reducând RMSE cu până la **`-40%` vs. `Naive_RW`**).
- **Performanța `RO_LaborCast_Ensemble_Opt` (`mean rRMSE vs. Naive_RW` pe `h = 1..24M`, [ensemble_oos_evaluation.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage4/ensemble_oos_evaluation.csv)):**
  - `w_real_yoy_fisher_pct` *(Stacking SLSQP)*: **`0,880`** (**-12,0%** vs. RW)
  - `w_net_yoy_privat_total_pct` *(Trimmed InvMSE + ancoră CEE)*: **`0,893`** (**-10,7%** vs. RW)
  - `w_net_yoy_bugetar_pct` *(Trimmed InvMSE)*: **`0,913`** (**-8,7%** vs. RW)
  - `salariati_yoy_pct` *(Trimmed InvMSE)*: **`0,919`** (**-8,1%** vs. RW)
  - `u_anofm_sa_full` *(Trimmed InvMSE, `top_k=2`)*: `1,022` *(notă transparentă: seria `I(1)` este aproape un *random walk*; `AR_Benchmark` individual atinge `0,89–0,98`)*
  - `u_bim_sa` *(Trimmed InvMSE, `top_k=2`)*: `1,069` *(notă transparentă: idem, `AR_Benchmark` / `SARIMAX` ating `0,92–1,00`)*
- **Ancora regională CEE (`CEE_Pooled_Ridge`, 5 țări + FE):** a bătut `RO-Only Ridge` pe **4 / 4 orizonturi trimestriale** (`-14,2%` la `1T` → **`-42,8%`** la `8T`) și este integrată *soft* (`15%` la `h ≥ 12M`) pe salariul privat (proiecție `LCI`: `4,73%` la `1T`, `7,78%` la `4T`, `12,17%` la `8T`; spread median istoric `Privat - LCI = +0,30 pp`).
- **Acoperire empirică Conformal Prediction (strict cauzală OOS, [conformal_coverage_audit.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage4/conformal_coverage_audit.csv)):**
  - Nominal **`50%`** → Empiric **`57,9%`**
  - Nominal **`80%`** → Empiric **`88,5%`**
  - Nominal **`95%`** → Empiric **`95,8%`**

---

## 4. Riscuri cheie pentru prognoza 2027–2028

1. **Risc fiscal și de politică a veniturilor (bugetar & salariu minim):** deviațiile de la traectoria `4.600 → 4.900 RON` (sau noi măsuri de înghețare/consolidare fiscală în sectorul bugetar) sunt sursa principală a benzilor largi pe `w_net_yoy_bugetar_pct`.
2. **Risc inflaționist / șocuri de ofertă energie:** o inflație persistent peste `5,5%` în 2027 ar întârzia trecerea salariului real Fisher în teritoriu pozitiv până în 2028.
3. **Cerere externă (Germania / Zona Euro):** indicatorii `de_u_bim_sa`, `de_ipi_c_yoy` și `de_ecfin_esi` sunt printre cei mai puternici predictori Granger FDR pentru ocuparea și salariile private din România (`q < 0,001`).
4. **Incertitudine structurală post-OUG nr. 32/2026 (`WorkinRomania.gov.ro`):** regimul administrativ pentru lucrătorii extra-UE se schimbă din aprilie 2026, ceea ce poate modifica oferta de muncă în construcții și servicii.

---

## 5. Ghid operațional de actualizare lunară (reproductibilitate 100%)

La fiecare rundă lunară nouă de publicare INS/Eurostat/BNR (~ziua 15 a lunii):
1. Actualizează fișierele sursă și rulează staging-ul + `build_master_store.py` + `vintage_builder.py` (Etapa 1).
2. Rulează `prepare_stage2_dataset.py` (Etapa 2, fără a modifica `selected_features_stage3.yaml` decât trimestrial/anual).
3. Rulează `run_backtest.py` (trimestrial) și `build_optimal_ensemble.py` → `conformal_intervals.py` → `generate_scenarios_2027_2028.py` → `generate_stage4_figures.py` → `build_executive_pdf.py` (Etapa 4).
4. Verifică trecerea tuturor suitelor QA (`tests/test_stage{1,2,3,4}_qa.py`).

---

## 6. Figuri executive și artefacte finale

- [fig13_fan_charts_conformal_2027_2028.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig13_fan_charts_conformal_2027_2028.png) — Fan Charts Baseline (`50% / 80% / 95%` Conformal Prediction) pentru cele 6 ținte.
- [fig14_scenarii_politica_2027_2028.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig14_scenarii_politica_2027_2028.png) — Comparația scenariilor **Baseline / Upside / Downside** (divergență din `iulie 2027`).
- [fig15_ensemble_weights_and_conformal_coverage.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig15_ensemble_weights_and_conformal_coverage.png) — Ponderile optime pe orizont și auditul de acoperire conformală OOS.
- [fig16_salarii_ron_si_descompunere_sectoriala_2028.png](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/figures/fig16_salarii_ron_si_descompunere_sectoriala_2028.png) — Salarii net/brut (MM12, RON) și descompunerea pe 5 blocuri sectoriale `2025–2028`.
- **Serii complete prognozate:** [forecasts_2026_2028_scenarios.csv](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage4/forecasts_2026_2028_scenarios.csv) | [forecasts_2026_2028_scenarios.parquet](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/data/processed/stage4/forecasts_2026_2028_scenarios.parquet).
- **Rapoarte tehnice anterioare:** [Etapa 1](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/Etapa1_Audit_Master_Store_si_Rupturi.md) | [Etapa 2](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/Etapa2_Analiza_Econometrica_si_Feature_Selection.md) | [Etapa 3](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/Etapa3_Modelare_si_Backtest_Multi_Orizont.md).
