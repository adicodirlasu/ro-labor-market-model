# RO-LaborCast 12–24M — Model de Prognoză a Pieței Muncii din România

[![GitHub Pages](https://img.shields.io/badge/Dashboard_Live-GitHub_Pages-2563eb)](https://adicodirlasu.github.io/ro-labor-market-model/)
[![QA Status](https://img.shields.io/badge/QA_Pipeline-24%2F24_PASS-0d9488)](./data/processed/)

**Dashboard interactiv live:** [https://adicodirlasu.github.io/ro-labor-market-model/](https://adicodirlasu.github.io/ro-labor-market-model/)

Sistem integrat de prognoză pe termen scurt și mediu (12–24 luni) a pieței muncii din România, care combină econometria structurală (SARIMAX, ARDL, BVAR Minnesota, Curba Phillips `V/U`), algoritmi de Machine Learning regularizați (Ridge, ElasticNet, HistGBDT, ExtraTrees), panel european **CEE-5** (`RO, PL, CZ, HU, BG`) și intervale de incertitudine distribuție-libere (**Predicție Conformală** 50% / 80% / 95%), cu reconciliere contabilă exactă pe **5 sectoare salariale**.

---

## Rezumat Prognoze Anuale (Baseline / Upside / Downside)

| An | Scenariu | Acoperire | Șomaj BIM % | Șomaj ANOFM % | Salariați (mii) | Net Total (RON) | Brut Total (RON) | Real Fisher YoY % | IPC YoY % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2025 | Realizat | 12M realizat | 6,11% | 3,26% | 5.162,7 | 5.536 | 9.238 | +0,81% | 5,75% |
| 2026 | Baseline (est.) | 10M + 2M prog. | 6,49% | 3,33% | 5.102,4 | 5.781 | 9.644 | −2,04% | 6,55% |
| 2027 | Baseline | 12M prognoză | 6,31% | 3,49% | 5.062,7 | 6.145 | 10.251 | −0,78% | 5,43% |
| 2027 | Upside | 12M prognoză | 6,26% | 3,45% | 5.068,0 | 6.157 | 10.272 | −0,64% | 5,48% |
| 2027 | Downside | 12M prognoză | 6,38% | 3,54% | 5.055,7 | 6.131 | 10.228 | −0,95% | 5,38% |
| 2028 | Baseline | 10M (ian–oct) | 6,35% | 3,50% | 5.060,9 | 6.575 | 10.969 | +1,39% | 4,79% |
| 2028 | Upside | 10M (ian–oct) | 6,03% | 3,29% | 5.098,5 | 6.664 | 11.118 | +2,33% | 5,15% |
| 2028 | Downside | 10M (ian–oct) | 6,86% | 3,83% | 5.011,4 | 6.472 | 10.797 | +0,24% | 4,46% |

*(BIM = Biroul Internațional al Muncii / ILO. Brut ajustat pentru transferul contribuțiilor OUG 79/2017.)*

---

## Arhitectura în 4 Etape

1. **Etapa 1 — ETL & Corecții Fiscale:** Construcția panelurilor lunare (`348 × 246`) și trimestriale (`108 × 46`), retropolare OUG 79/2017 (`R² ≥ 0,9941`), armonizare CAEN Rev. 2 → Rev. 3 (2025) și panel european CEE-5.
2. **Etapa 2 — Diagnostice & Selecție:** Staționaritate ADF/KPSS (90 serii), cauzalitate Granger cu corecție FDR (`109/184` semnificative), curbe Okun, Beveridge și Phillips (`V/U`: `R² = 0,778` vs. `u`: `R² = 0,474`), asimetrie privat vs. bugetar, audit `VIF < 10`.
3. **Etapa 3 — Backtest OOS (10 familii + CEE-5):** `12.804` predicții expanding-window, `0` fallback-uri, teste Diebold–Mariano (HLN), audit ragged-edge pe vintage-uri reale și panel pooling CEE-5 (câștig RMSE `-14,2%` → `-42,8%` pe 4/4 orizonturi).
4. **Etapa 4 — Ensemble, Predicție Conformală & Scenarii:** `RO_LaborCast_Ensemble_Opt`, benzi conformale calibrate (acoperire empirică medie `57,9% / 88,5% / 95,8%`), identitate Fisher exactă pentru salariul real și reconciliere pe 5 blocuri sectoriale (`< 10⁻¹¹ RON`).

---

## Livrabile Incluse (`docs/downloads/` & `reports/`)

- [Lucrare de Cercetare RO-LaborCast (PDF, 17 pag.)](./docs/downloads/RO_LaborCast_Research_Paper_2026.pdf)
- [Prezentare Executivă (PPTX, 16 slide-uri)](./docs/downloads/RO_LaborCast_Prezentare_2026.pptx)
- [Raport Executiv 2027–2028 (PDF, 5 pag.)](./docs/downloads/Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf)
- [Arhivă completă Google Drive](https://drive.google.com/drive/folders/17MjrZIf7i6UOzkOvzxT4VFHRmIPiqpMJ)

---

## Structura Repository-ului

```text
ro-labor-market-model/
├── .github/workflows/pages.yml   # Deployment automat GitHub Pages (./docs)
├── configs/                      # Specificații înghețate și parametri pipeline
├── data/processed/               # Date armonizate și rezultate Etapele 1–4
├── docs/                         # Aplicația web interactivă (GitHub Pages)
│   ├── data/model_data.json      # Date compacte exportate pentru dashboard
│   ├── downloads/                # PDF-uri și PPTX descărcabile direct
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── reports/                      # Rapoarte sursă, prezentare și figuri 300 DPI
├── src/                          # Scripturi ETL, diagnostice, backtest, export web
└── tests/                        # Teste automate QA (Etapele 1–4 + Web QA)
```
