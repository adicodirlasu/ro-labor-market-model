# Buletin Lunar de Actualizare — RO-LaborCast 12–24M (2026-12)

- **Data rulării:** `2026-12-29`
- **Status QA complet:** `PASS`
- **Site live:** https://adicodirlasu.github.io/ro-labor-market-model/
- **Timp total execuție:** `0.0s`

## 1. Prospețime Baze de Date & API

| Serie | Ultima perioadă | Sursă | Verificare web necesară? |
|---|---|---|---|
| `u_bim_sa_ro` | `2026-10` | Eurostat une_rt_m | Nu |
| `u_anofm_ro` | `2026-10` | ANOFM / INS SOM101A | Nu |
| `w_net_insse_ro` | `2026-10` | INSSE FOM106G/FOM107G | Nu |
| `ipc_yoy_ro` | `2026-11` | INSSE IPC / Eurostat prc_hicp_manr | Nu |
| `eurron_ecb` | `2026-11` | ECB EXR API / BNR | Nu |
| `bcr_pmi_ro` | `2026-11` | S&P Global / BCR Romania PMI | Nu |
| `cee_lci_q_ro` | `2026-Q3` | Eurostat lc_lci_r2_q | Nu |

## 2. Tabel Executiv Anual Actualizat (2025–2028)

| An | Scenariu | Șomaj BIM % | Șomaj ANOFM % | Net Total (RON) | Brut Total (RON) | Real Fisher YoY % | IPC YoY % |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2025 | realizat | 6.11% | 3.26% | 5536 | 9238 | +0.81% | 5.75% |
| 2026 | baseline_est | 6.49% | 3.33% | 5781 | 9644 | -2.04% | 6.55% |
| 2027 | baseline | 6.31% | 3.49% | 6145 | 10251 | -0.78% | 5.43% |
| 2027 | upside | 6.26% | 3.45% | 6157 | 10272 | -0.64% | 5.48% |
| 2027 | downside | 6.38% | 3.54% | 6131 | 10228 | -0.95% | 5.38% |
| 2028 | baseline | 6.35% | 3.50% | 6575 | 10969 | +1.39% | 4.79% |
| 2028 | upside | 6.03% | 3.29% | 6664 | 11118 | +2.33% | 5.15% |
| 2028 | downside | 6.86% | 3.83% | 6472 | 10797 | +0.24% | 4.46% |

## 3. Etape Executate

- `dry_run_check` — 0.0s
