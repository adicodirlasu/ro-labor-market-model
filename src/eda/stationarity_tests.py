#!/usr/bin/env python3
"""
Etapa 2, Pasul 2 — Teste de staționaritate ADF și KPSS.
Evaluează toate țintele (nivel + variație) și predictorii candidați
pe fereastra 2007-01..2026-10 (lunare) și 2007-Q1..2026-Q3 (trimestriale).
"""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_DIR = PROC / "stage2"

MONTHLY_SERIES = [
    # Targets (level + stationary)
    ("u_bim_sa", "target"),
    ("d1_u_bim_sa", "target_diff"),
    ("d12_u_bim_sa", "target_diff"),
    ("u_anofm_sa_full", "target"),
    ("d1_u_anofm_sa", "target_diff"),
    ("d12_u_anofm_sa", "target_diff"),
    ("salariati_efectiv_sa_full", "target_level"),
    ("salariati_yoy_pct", "target"),
    ("d1_log_salariati_sa", "target_diff"),
    ("w_net_yoy_privat_total_pct", "target"),
    ("d1_log_w_net_sa_privat", "target_diff"),
    ("w_net_yoy_bugetar_pct", "target"),
    ("d1_log_w_net_sa_bugetar", "target_diff"),
    ("w_brut_adj2018_yoy_privat_total_pct", "target"),
    ("w_brut_adj2018_yoy_total_pct", "target"),
    ("w_real_yoy_fisher_pct", "target"),
    ("w_real_yoy_fisher_privat_pct", "target"),
    # Prices & policy & markets
    ("ipc_yoy_pct", "prices"),
    ("d1_ipc_yoy", "prices_diff"),
    ("ro_core_yoy", "prices"),
    ("d1_ro_core_yoy", "prices_diff"),
    ("ro_ppi_yoy", "prices"),
    ("ea_hicp_yoy", "prices"),
    ("bnr_exp_ipc_4q_ahead", "expectations"),
    ("ro_policy_rate", "monetary"),
    ("d1_ro_policy_rate", "monetary_diff"),
    ("robor_3m", "monetary"),
    ("d1_robor_3m", "monetary_diff"),
    ("real_rate_robor3m", "monetary"),
    ("rate_spread_robor_policy", "monetary"),
    ("eurron_yoy", "fx"),
    ("ro_reer_yoy", "fx"),
    ("brent_yoy", "energy"),
    ("ttf_yoy", "energy"),
    # Real activity (monthly)
    ("ro_ipi_yoy", "activity"),
    ("ro_retail_yoy", "activity"),
    ("ro_construction_yoy", "activity"),
    ("ro_services_pop_yoy", "activity"),
    ("ro_new_orders_yoy", "activity"),
    ("ro_permits_yoy", "activity"),
    ("de_ipi_c_yoy", "external"),
    ("de_ipi_b_d_yoy", "external"),
    # Surveys & labor leading indicators
    ("ecfin_esi", "survey"),
    ("d1_ecfin_esi", "survey_diff"),
    ("ecfin_eei", "survey"),
    ("d1_ecfin_eei", "survey_diff"),
    ("ecfin_ici", "survey"),
    ("d1_ecfin_ici", "survey_diff"),
    ("ecfin_sci", "survey"),
    ("ecfin_rci", "survey"),
    ("ecfin_csmci", "survey"),
    ("ecfin_ue_ny_sa", "survey"),
    ("d1_ecfin_ue_ny_sa", "survey_diff"),
    ("ecfin_buil_labour_limit_sa", "survey"),
    ("de_ecfin_esi", "external"),
    ("d1_de_ecfin_esi", "external_diff"),
    ("de_ecfin_ici", "external"),
    ("de_ecfin_eei", "external"),
    ("de_u_bim_sa", "external"),
    ("d1_de_u_bim_sa", "external_diff"),
    ("ea21_ecfin_esi", "external"),
    ("ea21_u_bim_sa", "external"),
    ("cfa_indicator_pct", "survey_modern"),
    ("bcr_pmi_headline_sa", "survey_modern"),
    # Fiscal / wage policy / Google Trends / layoffs
    ("kaitz_general_adj2018_lag1", "policy"),
    ("kaitz_x_d12_min_wage_adj2018", "policy"),
    ("d12_log_min_wage_general", "policy"),
    ("tax_wedge_shock_12m_total", "policy"),
    ("tax_wedge_shock_12m_privat_rest", "policy"),
    ("gtrends_common_ajutor_somaj", "gtrends"),
    ("d12_gtrends_ajutor_somaj", "gtrends_diff"),
    ("gtrends_common_locuri_munca", "gtrends"),
    ("d12_gtrends_locuri_munca", "gtrends_diff"),
    ("anofm_layoffs_est_ma3", "layoffs_modern"),
    ("anofm_layoffs_actual_ma3", "layoffs_modern"),
]

QUARTERLY_SERIES = [
    ("pib_real_qoq_pct", "quarterly_macro"),
    ("pib_real_yoy_pct", "quarterly_macro"),
    ("hamilton_gap_ro_pct", "quarterly_macro"),
    ("de_gdp_real_yoy_pct", "quarterly_external"),
    ("ea_gdp_real_yoy_pct", "quarterly_external"),
    ("jvr_total_pct", "quarterly_jvs"),
    ("jvr_privat_pct", "quarterly_jvs"),
    ("jvr_public_pct", "quarterly_jvs"),
    ("beveridge_vu_bim", "quarterly_jvs"),
    ("ulc_nom_pers_yoy_pct", "quarterly_costs"),
    ("lci_b_s_yoy_pct", "quarterly_costs"),
    ("lfs_slack_pct_sa", "quarterly_lfs"),
    ("ecfin_fl_industrie_sa", "quarterly_survey"),
    ("ecfin_fl_servicii_sa", "quarterly_survey"),
    ("ecfin_fl_constructii_sa", "quarterly_survey"),
]


def _safe_adf(vals: np.ndarray, reg: str) -> tuple[float, float, int]:
    res = adfuller(vals, regression=reg, autolag="AIC")
    return float(res[0]), float(res[1]), int(res[2])


def _safe_kpss(vals: np.ndarray, reg: str) -> tuple[float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, pval, _, _ = kpss(vals, regression=reg, nlags="auto")
    return float(stat), float(pval)


def _classify(s: pd.Series) -> dict:
    vals = s.dropna().to_numpy(dtype=float)
    if len(vals) < 36 or np.std(vals) < 1e-12:
        return {}
    adf_c_s, adf_c_p, adf_c_lags = _safe_adf(vals, "c")
    adf_ct_s, adf_ct_p, _ = _safe_adf(vals, "ct")
    kpss_c_s, kpss_c_p = _safe_kpss(vals, "c")
    kpss_ct_s, kpss_ct_p = _safe_kpss(vals, "ct")

    # Test first difference for I(1) confirmation
    d1 = np.diff(vals)
    d1_adf_p, d1_kpss_p = np.nan, np.nan
    if len(d1) >= 35 and np.std(d1) > 1e-12:
        _, d1_adf_p, _ = _safe_adf(d1, "c")
        _, d1_kpss_p = _safe_kpss(d1, "c")

    if adf_c_p < 0.05 and kpss_c_p >= 0.05:
        cls = "I(0)"
        rec = "level"
    elif adf_ct_p < 0.05 and kpss_ct_p >= 0.05:
        cls = "Trend-stationary"
        rec = "detrend_or_diff1"
    elif pd.notna(d1_adf_p) and d1_adf_p < 0.05 and pd.notna(d1_kpss_p) and d1_kpss_p >= 0.05:
        cls = "I(1)"
        rec = "diff1"
    else:
        cls = "Borderline / Near-I(1)"
        rec = "diff1_or_yoy"

    return {
        "n_obs": int(len(vals)),
        "start": str(s.dropna().index[0]),
        "end": str(s.dropna().index[-1]),
        "adf_c_stat": round(adf_c_s, 4),
        "adf_c_p": round(adf_c_p, 4),
        "adf_c_lags": adf_c_lags,
        "adf_ct_stat": round(adf_ct_s, 4),
        "adf_ct_p": round(adf_ct_p, 4),
        "kpss_c_stat": round(kpss_c_s, 4),
        "kpss_c_p": round(kpss_c_p, 4),
        "kpss_ct_stat": round(kpss_ct_s, 4),
        "kpss_ct_p": round(kpss_ct_p, 4),
        "d1_adf_c_p": round(d1_adf_p, 4) if pd.notna(d1_adf_p) else np.nan,
        "d1_kpss_c_p": round(d1_kpss_p, 4) if pd.notna(d1_kpss_p) else np.nan,
        "classification": cls,
        "recommended_transform": rec,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(OUT_DIR / "stage2_monthly_panel.parquet").loc["2007-01":"2026-10"]
    pq = pd.read_parquet(PROC / "master_ro_quarterly.parquet").loc["2007-Q1":"2026-Q3"]

    rows = []
    for col, grp in MONTHLY_SERIES:
        if col not in pm.columns:
            continue
        res = _classify(pm[col])
        if res:
            rows.append({"frequency": "monthly", "series": col, "group": grp, **res})

    for col, grp in QUARTERLY_SERIES:
        if col not in pq.columns:
            continue
        res = _classify(pq[col])
        if res:
            rows.append({"frequency": "quarterly", "series": col, "group": grp, **res})

    df_out = pd.DataFrame(rows)
    out_path = OUT_DIR / "stationarity_adf_kpss.csv"
    df_out.to_csv(out_path, index=False)

    print(f"SAVED {out_path} ({len(df_out)} series tested)")
    print("Classification counts:")
    print(df_out["classification"].value_counts().to_string())
    print("\nTargets summary:")
    t_sub = df_out[df_out["group"].str.startswith("target")][
        ["series", "n_obs", "adf_c_p", "kpss_c_p", "d1_adf_c_p", "d1_kpss_c_p", "classification"]
    ]
    print(t_sub.to_string(index=False))


if __name__ == "__main__":
    main()
