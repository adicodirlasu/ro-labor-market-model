#!/usr/bin/env python3
"""
Etapa 2, Pasul 1 — Pregătirea tabelului analitic Stage 2 (ro_laborcast).
Citește read-only outputurile Etapei 1, elimină coloanele 100% goale,
adaugă indicatori DE/EA20 din panel_cee_monthly.parquet, calculează
transformări staționare și Kaitz ajustat 2018, și mapează strict cauzal
seriile trimestriale la frecvență lunară (zero look-ahead).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_DIR = PROC / "stage2"

EMPTY_DROP_COLS = [
    "precip_mm",
    "de_ifo_climate",
    "de_ifo_situation",
    "de_ifo_expectations",
    "de_pmi_mfg_final",
    "de_pmi_comp_final",
    "de_pmi_serv_final",
    "de_zew_expectations",
    "ea_zew_expectations",
]

Q_BROADCAST_COLS = [
    "hamilton_gap_ro_pct",
    "pib_real_yoy_pct",
    "de_gdp_real_yoy_pct",
    "beveridge_vu_bim",
    "jvr_total_pct",
    "jvr_privat_pct",
    "jvr_public_pct",
    "ulc_nom_pers_yoy_pct",
    "lci_b_s_yoy_pct",
    "ecfin_fl_industrie_sa",
    "ecfin_fl_servicii_sa",
    "ecfin_fl_constructii_sa",
    "lfs_slack_pct_sa",
]


def _quarter_to_causal_months(q_str: str) -> list[str]:
    """
    Aliniere strict cauzală pentru Conturi Naționale (pub_lag=68 zile) / JVS (50 zile):
    trimestrul YYYY-Qk se termină în luna 3k și devine public în luna 3k+2.
    Mapează pe cele 3 luni [3k+2, 3k+3, 3k+4].
    Ex.: 2026-Q3 -> 2026-11, 2026-12, 2027-01.
    """
    year = int(q_str[:4])
    qnum = int(q_str[-1])
    end_month = 3 * qnum
    months = []
    for offset in (2, 3, 4):
        m_tot = end_month + offset
        y_out = year + (m_tot - 1) // 12
        m_out = ((m_tot - 1) % 12) + 1
        months.append(f"{y_out:04d}-{m_out:02d}")
    return months


def _yoy_pct(s: pd.Series) -> pd.Series:
    return (s / s.shift(12) - 1.0) * 100.0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    m = pd.read_parquet(PROC / "master_ro_monthly.parquet").copy()
    q = pd.read_parquet(PROC / "master_ro_quarterly.parquet").copy()
    pm = pd.read_parquet(PROC / "panel_cee_monthly.parquet").copy()

    # Validate (month, geo) uniqueness in panel_cee_monthly
    dup_cnt = int(pm.duplicated(subset=["month", "geo"]).sum())
    if dup_cnt > 0:
        raise ValueError(f"Duplicate (month, geo) rows found in panel_cee_monthly: {dup_cnt}")

    # 1. Drop 100%-empty columns (record both planned and any other 100% NaN columns)
    auto_empty = [c for c in m.columns if m[c].isna().all()]
    to_drop = sorted(set(EMPTY_DROP_COLS).intersection(m.columns).union(auto_empty))
    m_clean = m.drop(columns=to_drop)

    new_cols: dict[str, pd.Series] = {}

    # 2. Add DE & EA21 external monthly indicators from panel_cee_monthly
    # (EA21 has full 2000-01..2026-11 coverage incl. UNE_RT_SA_TOTAL; EA20 stops at 2025-12 and lacks unemployment)
    pm["month"] = pm["month"].astype(str).str.strip()
    de = pm[pm["geo"] == "DE"].set_index("month").sort_index()
    ea21 = pm[pm["geo"] == "EA21"].set_index("month").sort_index()

    ext_map_de = {
        "ECFIN_BS-ESI-I": "de_ecfin_esi",
        "ECFIN_BS-ICI-BAL": "de_ecfin_ici",
        "ECFIN_BS-EEI-I": "de_ecfin_eei",
        "UNE_RT_SA_TOTAL": "de_u_bim_sa",
    }
    for src, dst in ext_map_de.items():
        new_cols[dst] = pd.to_numeric(de[src], errors="coerce").reindex(m_clean.index)

    ext_map_ea = {
        "ECFIN_BS-ESI-I": "ea21_ecfin_esi",
        "UNE_RT_SA_TOTAL": "ea21_u_bim_sa",
    }
    for src, dst in ext_map_ea.items():
        new_cols[dst] = pd.to_numeric(ea21[src], errors="coerce").reindex(m_clean.index)

    # 3. Clean target variants & stationary transformations
    new_cols["d1_u_bim_sa"] = m_clean["u_bim_sa"].diff(1)
    new_cols["d12_u_bim_sa"] = m_clean["u_bim_sa"].diff(12)
    new_cols["d1_u_anofm_sa"] = m_clean["u_anofm_sa_full"].diff(1)
    new_cols["d12_u_anofm_sa"] = m_clean["u_anofm_sa_full"].diff(12)

    new_cols["salariati_yoy_pct"] = _yoy_pct(m_clean["salariati_efectiv_mii"])
    new_cols["d1_log_salariati_sa"] = 100.0 * np.log(m_clean["salariati_efectiv_sa_full"]).diff(1)
    new_cols["d1_log_w_net_sa_privat"] = 100.0 * np.log(m_clean["w_net_sa_full_privat_total"]).diff(1)
    new_cols["d1_log_w_net_sa_bugetar"] = 100.0 * np.log(m_clean["w_net_sa_full_bugetar"]).diff(1)

    new_cols["w_real_yoy_fisher_privat_pct"] = (
        (1.0 + m_clean["w_net_yoy_privat_total_pct"] / 100.0)
        / (1.0 + m_clean["ipc_yoy_pct"] / 100.0)
        - 1.0
    ) * 100.0

    # 4. Kaitz adjusted on retropolated 2018 gross basis (both numerator & denominator
    # put onto post-OUG 79/2017 gross RON, eliminating the artificial 2018-01 spike!)
    ret_ratio = (m_clean["w_brut_adj2018_total"] / m_clean["w_brut_raw_total"]).where(
        m_clean.index < "2018-01", 1.0
    ).fillna(1.0)
    min_wage_adj2018 = m_clean["min_wage_general_ron"] * ret_ratio
    kaitz_adj = min_wage_adj2018 / m_clean["w_brut_adj2018_total"].shift(1)
    d12_log_mw_adj = 100.0 * np.log(min_wage_adj2018).diff(12)
    new_cols["min_wage_general_adj2018_ron"] = min_wage_adj2018
    new_cols["kaitz_general_adj2018_lag1"] = kaitz_adj
    new_cols["kaitz_x_d12_min_wage_adj2018"] = kaitz_adj * (d12_log_mw_adj / 100.0)

    # 5. Stationary transformations of macro / financial / survey predictors
    yoy_sources = {
        "ro_ipi_index": "ro_ipi_yoy",
        "ro_retail_index": "ro_retail_yoy",
        "ro_construction_index": "ro_construction_yoy",
        "ro_services_pop_index": "ro_services_pop_yoy",
        "ro_new_orders_i21": "ro_new_orders_yoy",
        "ro_permits_bprm_sqm": "ro_permits_yoy",
        "de_ipi_c": "de_ipi_c_yoy",
        "de_ipi_b_d": "de_ipi_b_d_yoy",
        "eurron": "eurron_yoy",
        "ro_reer": "ro_reer_yoy",
        "brent_usd": "brent_yoy",
        "ttf_eur": "ttf_yoy",
    }
    for src, dst in yoy_sources.items():
        new_cols[dst] = _yoy_pct(m_clean[src])

    new_cols["d1_robor_3m"] = m_clean["robor_3m"].diff(1)
    new_cols["d1_ro_policy_rate"] = m_clean["ro_policy_rate"].diff(1)
    new_cols["d1_ipc_yoy"] = m_clean["ipc_yoy_pct"].diff(1)
    new_cols["d1_ro_core_yoy"] = m_clean["ro_core_yoy"].diff(1)
    new_cols["d1_ecfin_esi"] = m_clean["ecfin_esi"].diff(1)
    new_cols["d1_ecfin_eei"] = m_clean["ecfin_eei"].diff(1)
    new_cols["d1_ecfin_ici"] = m_clean["ecfin_ici"].diff(1)
    new_cols["d1_ecfin_ue_ny_sa"] = m_clean["ecfin_ue_ny_sa"].diff(1)
    new_cols["d1_de_ecfin_esi"] = new_cols["de_ecfin_esi"].diff(1)
    new_cols["d1_de_u_bim_sa"] = new_cols["de_u_bim_sa"].diff(1)
    new_cols["d12_gtrends_ajutor_somaj"] = m_clean["gtrends_common_ajutor_somaj"].diff(12)
    new_cols["d12_gtrends_locuri_munca"] = m_clean["gtrends_common_locuri_munca"].diff(12)

    # Smoothed modern indicators & rate spreads
    new_cols["anofm_layoffs_est_ma3"] = m_clean["anofm_layoffs_est"].rolling(3, min_periods=1).mean()
    new_cols["anofm_layoffs_actual_ma3"] = m_clean["anofm_layoffs_actual"].rolling(3, min_periods=1).mean()
    new_cols["real_rate_robor3m"] = m_clean["robor_3m"] - m_clean["ipc_yoy_pct"]
    new_cols["rate_spread_robor_policy"] = m_clean["robor_3m"] - m_clean["ro_policy_rate"]

    # 6. Strictly causal quarterly -> monthly broadcast (2-month publication lag)
    valid_months = set(m_clean.index)
    for col in Q_BROADCAST_COLS:
        s_q = pd.Series(np.nan, index=m_clean.index, dtype=float)
        if col not in q.columns:
            raise KeyError(f"Expected quarterly column missing: {col}")
        for q_str, val in q[col].items():
            if pd.isna(val):
                continue
            for m_str in _quarter_to_causal_months(str(q_str)):
                if m_str in valid_months:
                    s_q.at[m_str] = float(val)
        new_cols[f"q_{col}"] = s_q

    panel = pd.concat([m_clean, pd.DataFrame(new_cols, index=m_clean.index)], axis=1)

    # Verify zero 100%-empty columns remain
    rem_empty = [c for c in panel.columns if panel[c].isna().all()]
    if rem_empty:
        raise ValueError(f"Remaining 100%-empty columns in stage2_monthly_panel: {rem_empty}")

    out_parquet = OUT_DIR / "stage2_monthly_panel.parquet"
    panel.to_parquet(out_parquet)

    # Diagnostic checks for summary JSON
    kaitz_raw_jump = float(panel.at["2018-01", "kaitz_general_lag1"] - panel.at["2017-12", "kaitz_general_lag1"])
    kaitz_adj_jump = float(panel.at["2018-01", "kaitz_general_adj2018_lag1"] - panel.at["2017-12", "kaitz_general_adj2018_lag1"])

    summary = {
        "rows": int(panel.shape[0]),
        "cols": int(panel.shape[1]),
        "index_start": str(panel.index[0]),
        "index_end": str(panel.index[-1]),
        "dropped_empty_columns": to_drop,
        "added_external_de_ea21": list(ext_map_de.values()) + list(ext_map_ea.values()),
        "ea_geo_used": "EA21 (full coverage 2000-01..2026-11 incl. UNE_RT_SA_TOTAL)",
        "added_quarterly_causal_broadcast": [f"q_{c}" for c in Q_BROADCAST_COLS],
        "n_new_columns": len(new_cols),
        "remaining_all_nan_columns": rem_empty,
        "kaitz_201801_jump_raw": round(kaitz_raw_jump, 4),
        "kaitz_201801_jump_adj2018": round(kaitz_adj_jump, 4),
        "causal_q_check": {
            "q_2026Q2_pib_yoy": round(float(q.at["2026-Q2", "pib_real_yoy_pct"]), 4) if pd.notna(q.at["2026-Q2", "pib_real_yoy_pct"]) else None,
            "q_2026Q3_pib_yoy": round(float(q.at["2026-Q3", "pib_real_yoy_pct"]), 4) if pd.notna(q.at["2026-Q3", "pib_real_yoy_pct"]) else None,
            "m_202610_q_pib_yoy": round(float(panel.at["2026-10", "q_pib_real_yoy_pct"]), 4) if pd.notna(panel.at["2026-10", "q_pib_real_yoy_pct"]) else None,
            "m_202611_q_pib_yoy": round(float(panel.at["2026-11", "q_pib_real_yoy_pct"]), 4) if pd.notna(panel.at["2026-11", "q_pib_real_yoy_pct"]) else None,
        },
        "panel_cee_monthly_duplicates": dup_cnt,
    }
    with open(OUT_DIR / "stage2_dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"SAVED {out_parquet} ({panel.shape[0]} x {panel.shape[1]})")
    print(f"Dropped empty cols ({len(to_drop)}): {to_drop}")
    print(f"Kaitz 2018-01 jump: raw={kaitz_raw_jump:+.4f}, adj2018={kaitz_adj_jump:+.4f}")
    print(f"Causal Q check: {summary['causal_q_check']}")


if __name__ == "__main__":
    main()
