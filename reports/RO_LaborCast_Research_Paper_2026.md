# RO-LaborCast 12–24M: O Arhitectură Hibridă Econometrică–ML și Conformală pentru Prognoza Pieței Muncii din România

**Tip document:** Working Paper Aplicat · **Data:** 29 decembrie 2026 · **Origine:** `as_of_2026-12-28`  
**Coduri JEL:** `C53, E24, E27, J30, J64`

## Rezumat
Lucrarea prezintă **RO-LaborCast 12–24M**, un sistem complet de prognoză pe 1–24 luni pentru piața muncii din România (șomaj BIM — *Biroul Internațional al Muncii / ILO*, șomaj ANOFM, efectiv salariați, salarii nominale net/brut privat vs. bugetar reconciliate pe 5 blocuri sectoriale și salariu real Fisher). Pe un backtest *expanding-window* strict fără *look-ahead bias* (`35` origini, `12.804` predicții, `100%` convergență), modelele econometrice (`SARIMAX`, `AR(2)`, `BVAR_Minnesota`) domină pe `1–6M`, iar modelele ML (`HistGBDT`, `ExtraTrees`, `Ridge`) reduc RMSE cu până la **`-40%` vs. `Naive_RW`** pe `12–24M`. `CEE_Pooled_Ridge` câștigă pe `4/4` orizonturi trimestriale (`-14,2%` .. `-42,8%`). Benzile *Conformal Prediction* ating acoperire empirică **`57,9% / 88,5% / 95,8%`**.

## 1. Introducere și Particularitățile Pieței Muncii din România
1. Dualitatea șomajului BIM (ILO / `une_rt_m`) vs. ANOFM.
2. Bifurcația privat vs. bugetar (`std` 5,42 pp vs. 12,01 pp).
3. Rupturi fiscale și statistice (OUG 79/2017, COVID-19, AMIGO/IESS 2021, OUG 156/2024, CAEN Rev.3 2025).
4. Rolul salariului minim și al indicelui Kaitz (Legea 283/2024, HG 146/2026).
5. Structură *ragged-edge* asincronă și zero imputare pe coadă.

## 2. Revizuirea Literaturii de Specialitate
- **Macroeconometrie & Frecvențe Mixte:** Hamilton (2018), Giannone et al. (2015), Schorfheide & Song (2015), Lenza & Primiceri (2022), Pesaran et al. (2001), Bańbura & Modugno (2014), Foroni et al. (2015), Waggoner & Zha (1999), Primiceri (2005).
- **Machine Learning & Deep Learning:** Goulet Coulombe et al. (2022), Goulet Coulombe (2024), Medeiros et al. (2021), Lim et al. (2021), Challu et al. (2023).
- **Combinare, Reconciliere & Incertitudine:** Timmermann (2006), Wickramasuriya et al. (2019), Diebold & Mariano (1995), Harvey et al. (1997), Giacomini & White (2006), Hansen et al. (2011), Hyndman & Koehler (2006), Gibbs & Candès (2021).
- **România:** BNR (*Raportul asupra inflației*, LMCI, *Caiete de studii*), Caraiani, INS TEMPO-Online, Eurostat.

## 3. Soluția Propusă (`RO-LaborCast 12–24M`)
Arhitectură în 4 straturi: (1) *Pre-Modeling Shield* (69 surse SHA-256, splice CAEN Rev.3, OUG 79/2017, Tax Wedge, vintages); (2) *Screening & VIF* (Hamilton one-sided, ADF/KPSS, Granger BH-FDR, Okun/Beveridge/Phillips V/U, ElasticNet + VIF < 10); (3) *Model Zoo* (10 modele + CEE-5 Pooled Ridge); (4) *Combinare & Incertitudine* (SLSQP / Trimmed InvMSE + Conformal 50/80/95% + scenarii 2027–2028 + reconciliere exactă 5 sectoare).

## 4. Date și Ecuații de Armonizare
$$W_t^{\text{spl}} = W_t^{\text{Rev.2}} \cdot \kappa_s, \qquad \kappa_s = \frac{\sum_{t\in 2025} W_{t,s}^{\text{Rev.3}}}{\sum_{t\in 2025} W_{t,s}^{\text{Rev.2}}} \tag{1}$$
$$\ln\!\left(\frac{W_{t,s}^{\text{brut}}}{W_{t,s}^{\text{net}}}\right) = \alpha_s + \beta_s \mathbf{1}_{\{t \ge 2018\text{-}01\}} + \sum_{m=2}^{12} \delta_{s,m} D_{m,t} + \varepsilon_t, \qquad \gamma_s = e^{\beta_s} \tag{2}$$
$$y_t = \beta_{0,t} + \sum_{k=0}^{p-1} \beta_{k+1,t} y_{t-h-k} + c_t \quad (h=8, p=4) \tag{3}$$
$$K_t^{\text{adj}} = \frac{W_t^{\text{min,adj2018}}}{W_{t-1}^{\text{brut,adj2018}}}, \qquad g_t^{W,\text{real}} = \frac{1+g_t^{W,\text{net}}}{1+\pi_t^{\text{IPC}}} - 1 \tag{4,7}$$

## 5. Specificații Matematice ale Modelelor și Testelor
$$\text{SARIMAX}(1,d,0)(1,0,0)_{12}:\; (1-\phi_1 B)(1-\Phi_1 B^{12})(1-B)^d(y_t - \mathbf{x}_t^\top\boldsymbol{\beta}) = \varepsilon_t \tag{15}$$
$$\mathbf{b}_{\text{post},i} = (\mathbf{V}_{0,i}^{-1}+\sigma_i^{-2}\mathbf{X}^\top\mathbf{X})^{-1}(\mathbf{V}_{0,i}^{-1}\mathbf{b}_{0,i}+\sigma_i^{-2}\mathbf{X}^\top\mathbf{y}_i) \tag{16}$$
$$\min_{\mathbf{w}\in\Delta_M} \frac{1}{n}\|\mathbf{E}\mathbf{w}\|_2^2 + \gamma\|\mathbf{w}-\mathbf{w}_{\text{top4}}\|_2^2 \tag{18}$$
$$\text{DM-HLN} = \frac{\bar{d}}{\sqrt{\hat{V}_{\text{NW}}(L)/n}}\sqrt{\frac{n+1-2h+h(h-1)/n}{n}} \tag{19}$$
$$\hat{C}_{1-\alpha}(t+h) = [\hat{y}_{t+h}-\hat{q}_{1-\alpha,h},\;\hat{y}_{t+h}+\hat{q}_{1-\alpha,h}] \tag{20}$$

## 6. Rezultate Cheie și Prognoze Anuale 2025–2028
- **Phillips salarială privată cu `beveridge_vu_bim`:** `R² = 0.7777` (față de `0.4735` cu șomajul simplu).
- **CEE Panel Pooling (`LCI YoY`):** `h1Q=14.22%`, `h2Q=28.85%`, `h4Q=37.62%`, `h8Q=42.75%` câștig RMSE vs. RO-only.
- **`RO_LaborCast_Ensemble_Opt` mean rRMSE (1–24M):** `w_real=0.880`, `w_privat=0.893`, `w_bugetar=0.913`, `salariati=0.919`, `u_anofm=1.022`, `u_bim=1.069`.
- **Acoperire empirică Conformal Prediction:** 50% → **`57.9%`**, 80% → **`88.5%`**, 95% → **`95.8%`**.

| An | Scenariu | BIM (%) | ANOFM (%) | Salariați YoY (%) | Net Total (RON) | Brut Total (RON) | Privat YoY (%) | Bugetar YoY (%) | Real Fisher (%) | IPC (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2025 | realizat | 6.11 | 3.26 | +0.17 | 5536 | 9238 | +7.51 | +2.97 | +0.81 | 5.75 |
| 2026 | baseline_est | 6.49 | 3.33 | -1.17 | 5781 | 9644 | +5.70 | -0.80 | -2.04 | 6.55 |
| 2027 | baseline | 6.31 | 3.49 | -0.78 | 6145 | 10251 | +7.10 | +2.71 | -0.78 | 5.43 |
| 2027 | upside | 6.26 | 3.45 | -0.67 | 6157 | 10272 | +7.30 | +2.95 | -0.64 | 5.48 |
| 2027 | downside | 6.38 | 3.54 | -0.92 | 6131 | 10228 | +6.87 | +2.44 | -0.95 | 5.38 |
| 2028 | baseline | 6.35 | 3.50 | -0.11 | 6575 | 10969 | +9.01 | +5.56 | +1.39 | 4.79 |
| 2028 | upside | 6.03 | 3.29 | +0.58 | 6664 | 11118 | +10.30 | +7.15 | +2.33 | 5.15 |
| 2028 | downside | 6.86 | 3.83 | -1.00 | 6472 | 10797 | +7.50 | +3.77 | +0.24 | 4.46 |

## 7. Concluzii
Versiunea completă tip jurnal academic (21 ecuații randate, diagramă SVG, 12 figuri 300-DPI, 11 tabele și 34 referințe bibliografice) se află în [RO_LaborCast_Research_Paper_2026.pdf](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/RO_LaborCast_Research_Paper_2026.pdf).

## 8. Bibliografie Selectivă
Vezi secțiunea 8 din versiunea HTML/PDF (34 referințe complete: Hamilton 2018; Giannone et al. 2015; Schorfheide & Song 2015; Lenza & Primiceri 2022; Goulet Coulombe et al. 2022/2024; Lim et al. 2021; Challu et al. 2023; Gibbs & Candès 2021; Diebold & Mariano 1995; Harvey et al. 1997; Timmermann 2006; Wickramasuriya et al. 2019; BNR; INS; Eurostat).
