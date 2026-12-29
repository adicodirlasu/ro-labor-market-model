#!/usr/bin/env python3
"""
Etapa 2, Pasul 3 — Corelații Lead-Lag (k=1..12), Cauzalitate Granger (cu corecție
Benjamini-Hochberg FDR), curbe structurale trimestriale (Okun, Beveridge, Phillips)
și auditul co-mișcării României cu blocul CEE + DE + EA21.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import grangercausalitytests

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
OUT_DIR = PROC / "stage2"

COVID_MONTHS = {"2020-03", "2020-04", "2020-05", "2020-06"}

LEADLAG_TARGETS = [
    "u_bim_sa",
    "d1_u_bim_sa",
    "d1_u_anofm_sa",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "w_real_yoy_fisher_pct",
]

CORE_PREDICTORS = [
    "ecfin_esi",
    "ecfin_eei",
    "ecfin_ici",
    "ecfin_sci",
    "ecfin_rci",
    "ecfin_ue_ny_sa",
    "ro_ipi_yoy",
    "ro_retail_yoy",
    "ro_construction_yoy",
    "ro_new_orders_yoy",
    "ro_permits_yoy",
    "ipc_yoy_pct",
    "ro_core_yoy",
    "ro_ppi_yoy",
    "bnr_exp_ipc_4q_ahead",
    "robor_3m",
    "real_rate_robor3m",
    "eurron_yoy",
    "brent_yoy",
    "ttf_yoy",
    "de_ecfin_esi",
    "de_ecfin_ici",
    "de_ipi_c_yoy",
    "de_u_bim_sa",
    "ea21_ecfin_esi",
    "ea21_u_bim_sa",
    "d12_gtrends_ajutor_somaj",
    "d12_gtrends_locuri_munca",
    "kaitz_general_adj2018_lag1",
    "kaitz_x_d12_min_wage_adj2018",
    "tax_wedge_shock_12m_privat_rest",
    "u_anofm_sa_full",
    "q_hamilton_gap_ro_pct",
    "q_pib_real_yoy_pct",
    "q_beveridge_vu_bim",
    "q_jvr_total_pct",
    "q_ulc_nom_pers_yoy_pct",
]

MODERN_PREDICTORS = [
    ("anofm_layoffs_est_ma3", "2018-01", "2025-12", "modern_2018_2025"),
    ("anofm_layoffs_actual_ma3", "2018-01", "2025-12", "modern_2018_2025"),
    ("anofm_intrari_total", "2018-12", "2026-10", "modern_2018_2026"),
    ("cfa_indicator_pct", "2011-05", "2026-10", "modern_2011_2026"),
    ("bcr_pmi_headline_sa", "2023-07", "2026-10", "small_sample_n<=40"),
]

# Stationary pairs for Granger causality: (target_stat, predictor_stat)
GRANGER_TARGETS = [
    "d1_u_bim_sa",
    "d1_u_anofm_sa",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "d1_w_real_yoy_fisher",
]

GRANGER_PREDICTORS = [
    "ecfin_esi",
    "d1_ecfin_esi",
    "ecfin_eei",
    "d1_ecfin_eei",
    "ecfin_ici",
    "ecfin_ue_ny_sa",
    "d1_ecfin_ue_ny_sa",
    "ro_ipi_yoy",
    "ro_retail_yoy",
    "ro_construction_yoy",
    "ro_new_orders_yoy",
    "ro_permits_yoy",
    "d1_ipc_yoy",
    "d1_ro_core_yoy",
    "ro_ppi_yoy",
    "d1_robor_3m",
    "eurron_yoy",
    "brent_yoy",
    "de_ecfin_esi",
    "d1_de_ecfin_esi",
    "de_ipi_c_yoy",
    "d1_de_u_bim_sa",
    "d12_gtrends_ajutor_somaj",
    "d12_gtrends_locuri_munca",
    "kaitz_x_d12_min_wage_adj2018",
    "tax_wedge_shock_12m_privat_rest",
    "d1_u_anofm_sa",
    "d1_u_bim_sa",
    "q_hamilton_gap_ro_pct",
    "q_pib_real_yoy_pct",
    "q_ulc_nom_pers_yoy_pct",
]


def _best_leadlag(y: pd.Series, x: pd.Series, no_covid: bool = False) -> dict:
    best = {"k": 1, "r_pearson": np.nan, "r_spearman": np.nan, "n": 0}
    best_abs = -1.0
    for k in range(1, 13):
        df_pair = pd.concat([y.rename("y"), x.shift(k).rename("x")], axis=1).dropna()
        if no_covid:
            df_pair = df_pair.loc[~df_pair.index.isin(COVID_MONTHS)]
        if len(df_pair) < 20:
            continue
        rp = float(df_pair["y"].corr(df_pair["x"], method="pearson"))
        rs = float(df_pair["y"].corr(df_pair["x"], method="spearman"))
        if pd.notna(rp) and abs(rp) > best_abs:
            best_abs = abs(rp)
            best = {"k": k, "r_pearson": rp, "r_spearman": rs, "n": int(len(df_pair))}
    return best


def _run_granger_pair(df: pd.DataFrame, y_col: str, x_col: str) -> dict | None:
    if y_col == x_col:
        return None
    sub = df[[y_col, x_col]].dropna()
    if len(sub) < 60:
        return None
    lags_test = [1, 2, 3, 4, 6, 9, 12]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = grangercausalitytests(sub[[y_col, x_col]].to_numpy(dtype=float), maxlag=12)
    pvals = {l: float(res[l][0]["ssr_ftest"][1]) for l in lags_test}
    fstats = {l: float(res[l][0]["ssr_ftest"][0]) for l in lags_test}
    best_lag = min(pvals, key=pvals.get)
    return {
        "target": y_col,
        "predictor": x_col,
        "n_obs": int(len(sub)),
        "best_lag": int(best_lag),
        "best_fstat": round(fstats[best_lag], 4),
        "min_p_lag1_12": float(pvals[best_lag]),
        "p_lag1": round(pvals[1], 6),
        "p_lag3": round(pvals[3], 6),
        "p_lag6": round(pvals[6], 6),
        "p_lag12": round(pvals[12], 6),
    }


def _ols_hac(y: pd.Series, X: pd.DataFrame, maxlags: int = 4) -> dict:
    comb = pd.concat([y.rename("y"), X], axis=1).dropna()
    if len(comb) < 20:
        return {"n": int(len(comb)), "error": "too_few_obs"}
    Xc = sm.add_constant(comb[X.columns])
    model = sm.OLS(comb["y"], Xc).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "n": int(model.nobs),
        "r2": round(float(model.rsquared), 4),
        "r2_adj": round(float(model.rsquared_adj), 4),
        "params": {k: round(float(v), 4) for k, v in model.params.items()},
        "pvalues": {k: round(float(v), 4) for k, v in model.pvalues.items()},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(OUT_DIR / "stage2_monthly_panel.parquet").copy()
    panel["d1_w_real_yoy_fisher"] = panel["w_real_yoy_fisher_pct"].diff(1)

    core_win = panel.loc["2007-01":"2026-10"]

    # 1. Lead-lag correlations (full + ex-COVID + modern windows)
    ll_rows = []
    for t in LEADLAG_TARGETS:
        for p in CORE_PREDICTORS:
            if p not in core_win.columns or t == p:
                continue
            b_full = _best_leadlag(core_win[t], core_win[p], no_covid=False)
            b_nocov = _best_leadlag(core_win[t], core_win[p], no_covid=True)
            if b_full["n"] == 0:
                continue
            ll_rows.append({
                "target": t,
                "predictor": p,
                "window_label": "core_2007_2026",
                "n_obs": b_full["n"],
                "best_lag_k": b_full["k"],
                "r_pearson_full": round(b_full["r_pearson"], 4),
                "r_spearman_full": round(b_full["r_spearman"], 4),
                "best_lag_k_nocov": b_nocov["k"],
                "r_pearson_nocov": round(b_nocov["r_pearson"], 4) if pd.notna(b_nocov["r_pearson"]) else np.nan,
            })
        for p, ws, we, label in MODERN_PREDICTORS:
            if p not in panel.columns:
                continue
            sw = panel.loc[ws:we]
            b_mod = _best_leadlag(sw[t], sw[p], no_covid=False)
            b_mod_nc = _best_leadlag(sw[t], sw[p], no_covid=True)
            if b_mod["n"] == 0:
                continue
            ll_rows.append({
                "target": t,
                "predictor": p,
                "window_label": label,
                "n_obs": b_mod["n"],
                "best_lag_k": b_mod["k"],
                "r_pearson_full": round(b_mod["r_pearson"], 4),
                "r_spearman_full": round(b_mod["r_spearman"], 4),
                "best_lag_k_nocov": b_mod_nc["k"],
                "r_pearson_nocov": round(b_mod_nc["r_pearson"], 4) if pd.notna(b_mod_nc["r_pearson"]) else np.nan,
            })

    df_ll = pd.DataFrame(ll_rows)
    df_ll.to_csv(OUT_DIR / "leadlag_correlations.csv", index=False)

    # 2. Granger causality (stationary pairs, 2007-01..2026-10) + BH-FDR per target
    g_rows = []
    for t in GRANGER_TARGETS:
        t_rows = []
        for p in GRANGER_PREDICTORS:
            if p not in core_win.columns:
                continue
            r = _run_granger_pair(core_win, t, p)
            if r is not None:
                t_rows.append(r)
        if t_rows:
            p_min = [r["min_p_lag1_12"] for r in t_rows]
            p_l3 = [r["p_lag3"] for r in t_rows]
            p_l6 = [r["p_lag6"] for r in t_rows]
            p_l12 = [r["p_lag12"] for r in t_rows]
            _, q_min, _, _ = multipletests(p_min, method="fdr_bh")
            _, q_l3, _, _ = multipletests(p_l3, method="fdr_bh")
            _, q_l6, _, _ = multipletests(p_l6, method="fdr_bh")
            _, q_l12, _, _ = multipletests(p_l12, method="fdr_bh")
            for i, r in enumerate(t_rows):
                r["min_p_lag1_12"] = round(r["min_p_lag1_12"], 6)
                r["q_fdr_min_p"] = round(float(q_min[i]), 6)
                r["q_fdr_lag3"] = round(float(q_l3[i]), 6)
                r["q_fdr_lag6"] = round(float(q_l6[i]), 6)
                r["q_fdr_lag12"] = round(float(q_l12[i]), 6)
                r["sig_fdr_05"] = bool(q_min[i] < 0.05)
                r["sig_fdr_01"] = bool(q_min[i] < 0.01)
            g_rows.extend(t_rows)

    df_g = pd.DataFrame(g_rows)
    df_g.to_csv(OUT_DIR / "granger_causality_results.csv", index=False)

    # 3. Structural quarterly curves (Okun, Beveridge, Wage Phillips)
    q = pd.read_parquet(PROC / "master_ro_quarterly.parquet").loc["2007-Q1":"2026-Q3"].copy()
    # Add quarterly BNR expectations & private wage YoY & IPC YoY from monthly panel
    m_sub = panel.loc["2007-01":"2026-09"].copy()
    m_sub["quarter"] = [f"{idx[:4]}-Q{(int(idx[5:7]) - 1) // 3 + 1}" for idx in m_sub.index]
    qm_extra = m_sub.groupby("quarter").agg(
        q_w_net_yoy_privat=("w_net_yoy_privat_total_pct", "mean"),
        q_ipc_yoy=("ipc_yoy_pct", "mean"),
        q_bnr_exp_4q=("bnr_exp_ipc_4q_ahead", "mean"),
    )
    q = q.join(qm_extra, how="left")
    q["d_u_bim"] = q["qmean_u_bim_sa"].diff(1)
    q["pib_qoq_lag1"] = q["pib_real_qoq_pct"].shift(1)
    q["d_ln_u_bim"] = np.log(q["qmean_u_bim_sa"])
    q["ln_jvr"] = np.log(q["jvr_total_pct"].clip(lower=1e-4))
    q["u_bim_lag1"] = q["qmean_u_bim_sa"].shift(1)

    q_nocov = q.drop(index=["2020-Q2"], errors="ignore")

    okun_qoq_full = _ols_hac(q["d_u_bim"], q[["pib_real_qoq_pct", "pib_qoq_lag1"]], maxlags=4)
    okun_qoq_nocov = _ols_hac(q_nocov["d_u_bim"], q_nocov[["pib_real_qoq_pct", "pib_qoq_lag1"]], maxlags=4)
    okun_gap_full = _ols_hac(q["d_u_bim"], q[["hamilton_gap_ro_pct"]], maxlags=4)
    okun_gap_nocov = _ols_hac(q_nocov["d_u_bim"], q_nocov[["hamilton_gap_ro_pct"]], maxlags=4)

    # Beveridge shift pre-2020 vs post-2021
    bev_pre = q.loc["2007-Q1":"2019-Q4"][["qmean_u_bim_sa", "jvr_total_pct", "d_ln_u_bim", "ln_jvr"]].dropna()
    bev_post = q.loc["2021-Q1":"2026-Q3"][["qmean_u_bim_sa", "jvr_total_pct", "d_ln_u_bim", "ln_jvr"]].dropna()
    beveridge = {
        "pre_2020": {
            "n": int(len(bev_pre)),
            "corr_level": round(float(bev_pre["qmean_u_bim_sa"].corr(bev_pre["jvr_total_pct"])), 4),
            "corr_log": round(float(bev_pre["d_ln_u_bim"].corr(bev_pre["ln_jvr"])), 4),
            "ols_log": _ols_hac(bev_pre["d_ln_u_bim"], bev_pre[["ln_jvr"]], maxlags=2),
            "mean_u_bim": round(float(bev_pre["qmean_u_bim_sa"].mean()), 2),
            "mean_jvr": round(float(bev_pre["jvr_total_pct"].mean()), 2),
        },
        "post_2021": {
            "n": int(len(bev_post)),
            "corr_level": round(float(bev_post["qmean_u_bim_sa"].corr(bev_post["jvr_total_pct"])), 4),
            "corr_log": round(float(bev_post["d_ln_u_bim"].corr(bev_post["ln_jvr"])), 4),
            "ols_log": _ols_hac(bev_post["d_ln_u_bim"], bev_post[["ln_jvr"]], maxlags=2),
            "mean_u_bim": round(float(bev_post["qmean_u_bim_sa"].mean()), 2),
            "mean_jvr": round(float(bev_post["jvr_total_pct"].mean()), 2),
        },
    }

    # Wage Phillips curve (private)
    phillips_full = _ols_hac(
        q["q_w_net_yoy_privat"],
        q[["u_bim_lag1", "q_ipc_yoy", "q_bnr_exp_4q", "ulc_nom_pers_yoy_pct"]],
        maxlags=4,
    )
    phillips_vu = _ols_hac(
        q["q_w_net_yoy_privat"],
        q[["beveridge_vu_bim", "q_ipc_yoy", "q_bnr_exp_4q", "ulc_nom_pers_yoy_pct"]],
        maxlags=4,
    )

    # 4. CEE + DE + EA21 co-movement audit
    pm_cee = pd.read_parquet(PROC / "panel_cee_monthly.parquet")
    pq_cee = pd.read_parquet(PROC / "panel_cee_quarterly.parquet")
    peers = ["PL", "CZ", "HU", "BG", "DE", "EA21"]

    def _peer_corrs(df_p: pd.DataFrame, time_col: str, val_col: str, start_t: str, diff_it: bool = False) -> dict:
        piv = df_p.pivot(index=time_col, columns="geo", values=val_col).sort_index().loc[start_t:]
        if diff_it:
            piv = piv.diff(1)
        out_c = {}
        if "RO" not in piv.columns:
            return out_c
        ro = piv["RO"]
        for g in peers:
            if g not in piv.columns:
                continue
            best_k, best_r, r0 = 0, -2.0, np.nan
            for k in range(-3, 4):
                pair = pd.concat([ro, piv[g].shift(k)], axis=1).dropna()
                if len(pair) < 24:
                    continue
                rk = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
                if k == 0:
                    r0 = rk
                if abs(rk) > abs(best_r if best_r > -1.5 else 0.0):
                    best_r = rk
                    best_k = k
            out_c[g] = {"r_lag0": round(r0, 4) if pd.notna(r0) else None, "best_lag_peer_leads_if_pos": int(best_k), "best_r": round(best_r, 4) if best_r > -1.5 else None}
        return out_c

    cee_audit = {
        "monthly_d1_une_rt_sa_2007plus": _peer_corrs(pm_cee, "month", "UNE_RT_SA_TOTAL", "2007-01", diff_it=True),
        "monthly_ecfin_esi_2007plus": _peer_corrs(pm_cee, "month", "ECFIN_BS-ESI-I", "2007-01", diff_it=False),
        "quarterly_lci_yoy_2007plus": _peer_corrs(pq_cee, "quarter", "LCI_B_S_PCH_SM_SCA", "2007-Q1", diff_it=False),
    }

    macro_json = {
        "okun_qoq_full": okun_qoq_full,
        "okun_qoq_nocov": okun_qoq_nocov,
        "okun_hamilton_gap_full": okun_gap_full,
        "okun_hamilton_gap_nocov": okun_gap_nocov,
        "beveridge_curve": beveridge,
        "phillips_wage_private_u": phillips_full,
        "phillips_wage_private_vu": phillips_vu,
        "cee_comovement": cee_audit,
    }
    with open(OUT_DIR / "macro_curves_and_cee_audit.json", "w", encoding="utf-8") as f:
        json.dump(macro_json, f, indent=2, ensure_ascii=False)

    print(f"SAVED leadlag_correlations.csv ({len(df_ll)} rows)")
    print(f"SAVED granger_causality_results.csv ({len(df_g)} rows; {int(df_g['sig_fdr_05'].sum())} FDR q<0.05)")
    print("OKUN (ex-COVID) qoq:", okun_qoq_nocov["params"], "R2:", okun_qoq_nocov["r2"])
    print("OKUN (ex-COVID) hamilton gap:", okun_gap_nocov["params"], "R2:", okun_gap_nocov["r2"])
    print("BEVERIDGE pre2020 r_log:", beveridge["pre_2020"]["corr_log"], "| post2021 r_log:", beveridge["post_2021"]["corr_log"])
    print("PHILLIPS (u_bim_lag1):", phillips_full["params"], "R2:", phillips_full["r2"])
    print("CEE monthly ESI r_lag0:", {k: v["r_lag0"] for k, v in cee_audit["monthly_ecfin_esi_2007plus"].items()})
    print("CEE quarterly LCI YoY r_lag0:", {k: v["r_lag0"] for k, v in cee_audit["quarterly_lci_yoy_2007plus"].items()})


if __name__ == "__main__":
    main()
