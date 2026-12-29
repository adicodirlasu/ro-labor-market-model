#!/usr/bin/env python3
"""
Etapa 2, Pasul 4 — Diagnostic diferențiat Salariu Privat vs. Bugetar:
  1. Statistici comparative (2007-01..2026-10) și sub-blocuri private.
  2. Testare spillover bugetar <-> privat (CCF + Granger bidirecțional).
  3. Ecuații structurale comparative (WLS cu erori HAC Newey-West, ponderi COVID).
  4. Auditul transmisiei (pass-through) OUG nr. 156/2024 pe cele 5 sectoare.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "stage2"


def _stats_block(s: pd.Series) -> dict:
    v = s.dropna()
    return {
        "n": int(len(v)),
        "mean": round(float(v.mean()), 2),
        "std": round(float(v.std()), 2),
        "iqr": round(float(v.quantile(0.75) - v.quantile(0.25)), 2),
        "min": round(float(v.min()), 2),
        "min_month": str(v.idxmin()),
        "max": round(float(v.max()), 2),
        "max_month": str(v.idxmax()),
        "ac1": round(float(v.autocorr(1)), 3),
        "ac3": round(float(v.autocorr(3)), 3),
        "ac6": round(float(v.autocorr(6)), 3),
        "ac12": round(float(v.autocorr(12)), 3),
    }


def _bidir_granger(df: pd.DataFrame, col_a: str, col_b: str, lags=(1, 3, 6, 12)) -> dict:
    sub = df[[col_a, col_b]].dropna()
    out = {}
    for cause, eff in [(col_a, col_b), (col_b, col_a)]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = grangercausalitytests(sub[[eff, cause]].to_numpy(dtype=float), maxlag=max(lags))
        out[f"{cause}_to_{eff}"] = {
            f"lag{l}": {"F": round(float(res[l][0]["ssr_ftest"][0]), 3), "p": round(float(res[l][0]["ssr_ftest"][1]), 5)}
            for l in lags
        }
    return out


def _wls_hac(y: pd.Series, X: pd.DataFrame, w: pd.Series, maxlags: int = 6) -> dict:
    comb = pd.concat([y.rename("y"), X, w.rename("w")], axis=1).dropna()
    Xc = sm.add_constant(comb[X.columns])
    fit = sm.WLS(comb["y"], Xc, weights=comb["w"]).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})
    return {
        "n": int(fit.nobs),
        "r2": round(float(fit.rsquared), 4),
        "r2_adj": round(float(fit.rsquared_adj), 4),
        "params": {k: round(float(v), 4) for k, v in fit.params.items()},
        "pvalues": {k: round(float(v), 4) for k, v in fit.pvalues.items()},
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = pd.read_parquet(OUT_DIR / "stage2_monthly_panel.parquet").loc["2007-01":"2026-10"].copy()

    # 1. Comparative descriptive stats
    sectors = {
        "privat_total": "w_net_yoy_privat_total_pct",
        "bugetar": "w_net_yoy_bugetar_pct",
        "itc": "w_net_yoy_itc_pct",
        "constructii": "w_net_yoy_constructii_pct",
        "agro_alim": "w_net_yoy_agro_alim_pct",
        "privat_rest": "w_net_yoy_privat_rest_pct",
    }
    desc = {k: _stats_block(p[c]) for k, c in sectors.items()}

    # 2. Spillover CCF (k=-12..+12): positive k means bugetar(t-k) correlates with privat(t)
    ccf_yoy = {}
    ccf_dlog = {}
    for k in range(-12, 13):
        pair_y = pd.concat([p["w_net_yoy_privat_total_pct"], p["w_net_yoy_bugetar_pct"].shift(k)], axis=1).dropna()
        ccf_yoy[str(k)] = round(float(pair_y.iloc[:, 0].corr(pair_y.iloc[:, 1])), 4)
        pair_d = pd.concat([p["d1_log_w_net_sa_privat"], p["d1_log_w_net_sa_bugetar"].shift(k)], axis=1).dropna()
        ccf_dlog[str(k)] = round(float(pair_d.iloc[:, 0].corr(pair_d.iloc[:, 1])), 4)

    g_yoy_full = _bidir_granger(p, "w_net_yoy_bugetar_pct", "w_net_yoy_privat_total_pct")
    g_dlog_full = _bidir_granger(p, "d1_log_w_net_sa_bugetar", "d1_log_w_net_sa_privat")
    p_2015 = p.loc["2015-01":"2026-10"]
    g_yoy_2015 = _bidir_granger(p_2015, "w_net_yoy_bugetar_pct", "w_net_yoy_privat_total_pct")
    g_dlog_2015 = _bidir_granger(p_2015, "d1_log_w_net_sa_bugetar", "d1_log_w_net_sa_privat")

    # 3. Comparative structural equations (WLS HAC, same macro fundamentals)
    reg_df = pd.DataFrame(index=p.index)
    reg_df["ipc_lag1"] = p["ipc_yoy_pct"].shift(1)
    reg_df["bnr_exp_lag1"] = p["bnr_exp_ipc_4q_ahead"].shift(1)
    reg_df["u_bim_lag3"] = p["u_bim_sa"].shift(3)
    reg_df["ecfin_eei_lag3"] = p["ecfin_eei"].shift(3)
    reg_df["hamilton_gap"] = p["q_hamilton_gap_ro_pct"]
    reg_df["kaitz_x_d12_mw"] = p["kaitz_x_d12_min_wage_adj2018"]
    reg_df["tax_shock_12m"] = p["tax_wedge_shock_12m_privat_rest"]
    reg_df["bugetar_lag3"] = p["w_net_yoy_bugetar_pct"].shift(3)

    base_cols = ["ipc_lag1", "bnr_exp_lag1", "u_bim_lag3", "ecfin_eei_lag3", "hamilton_gap", "kaitz_x_d12_mw", "tax_shock_12m"]
    eq_priv_base = _wls_hac(p["w_net_yoy_privat_total_pct"], reg_df[base_cols], p["sample_weight_covid"])
    eq_pub_base = _wls_hac(p["w_net_yoy_bugetar_pct"], reg_df[base_cols], p["sample_weight_covid"])
    eq_priv_with_pub = _wls_hac(p["w_net_yoy_privat_total_pct"], reg_df[base_cols + ["bugetar_lag3"]], p["sample_weight_covid"])

    # 4. OUG 156/2024 pass-through audit (2025-01..2025-06 vs 2024-07..2024-12; plus 2025-Q1 vs 2024-Q4)
    p_full = pd.read_parquet(OUT_DIR / "stage2_monthly_panel.parquet")
    pt_rows = []
    for sec in ["itc", "constructii", "agro_alim", "privat_rest", "bugetar"]:
        pre_h = p_full.loc["2024-07":"2024-12"]
        post_h = p_full.loc["2025-01":"2025-06"]
        pre_q = p_full.loc["2024-10":"2024-12"]
        post_q = p_full.loc["2025-01":"2025-03"]

        d_tau_emp = (post_h[f"tau_emp_{sec}"].mean() - pre_h[f"tau_emp_{sec}"].mean()) * 100.0
        d_tau_leg = (post_h[f"tau_legal_{sec}"].mean() - pre_h[f"tau_legal_{sec}"].mean()) * 100.0
        d_net_yoy = post_h[f"w_net_yoy_{sec}_pct"].mean() - pre_h[f"w_net_yoy_{sec}_pct"].mean()
        d_brut_yoy = post_h[f"w_brut_adj2018_yoy_{sec}_pct"].mean() - pre_h[f"w_brut_adj2018_yoy_{sec}_pct"].mean()
        d_net_yoy_q = post_q[f"w_net_yoy_{sec}_pct"].mean() - pre_q[f"w_net_yoy_{sec}_pct"].mean()
        d_brut_yoy_q = post_q[f"w_brut_adj2018_yoy_{sec}_pct"].mean() - pre_q[f"w_brut_adj2018_yoy_{sec}_pct"].mean()

        # Compensation ratio: implied employer gross offset relative to required gross bump
        # Tax wedge jump from tau0 -> tau1 requires gross * (1-tau0)/(1-tau1) - 1 to keep net unchanged
        tau0 = float(pre_h[f"tau_emp_{sec}"].mean())
        tau1 = float(post_h[f"tau_emp_{sec}"].mean())
        req_gross_pct = ((1.0 - tau0) / (1.0 - tau1) - 1.0) * 100.0 if tau1 < 0.95 else np.nan
        # Estimate compensation vs absorption using level jump 2025-01..03 vs 2024-10..12
        brut_lvl_chg = (post_q[f"w_brut_spliced_{sec}"].mean() / pre_q[f"w_brut_spliced_{sec}"].mean() - 1.0) * 100.0
        net_lvl_chg = (post_q[f"w_net_spliced_{sec}"].mean() / pre_q[f"w_net_spliced_{sec}"].mean() - 1.0) * 100.0
        # Employee absorption share of empirical tax increase (using YoY shift relative to privat_rest baseline)
        pt_rows.append({
            "sector": sec,
            "tau_emp_pre_24h2_pct": round(tau0 * 100.0, 2),
            "tau_emp_post_25h1_pct": round(tau1 * 100.0, 2),
            "d_tau_emp_pp": round(float(d_tau_emp), 2),
            "d_tau_legal_pp": round(float(d_tau_leg), 2),
            "req_gross_offset_pct": round(float(req_gross_pct), 2),
            "net_yoy_pre_24h2_pct": round(float(pre_h[f"w_net_yoy_{sec}_pct"].mean()), 2),
            "net_yoy_post_25h1_pct": round(float(post_h[f"w_net_yoy_{sec}_pct"].mean()), 2),
            "d_net_yoy_pp": round(float(d_net_yoy), 2),
            "brut_yoy_pre_24h2_pct": round(float(pre_h[f"w_brut_adj2018_yoy_{sec}_pct"].mean()), 2),
            "brut_yoy_post_25h1_pct": round(float(post_h[f"w_brut_adj2018_yoy_{sec}_pct"].mean()), 2),
            "d_brut_yoy_pp": round(float(d_brut_yoy), 2),
            "d_net_yoy_25q1_vs_24q4_pp": round(float(d_net_yoy_q), 2),
            "d_brut_yoy_25q1_vs_24q4_pp": round(float(d_brut_yoy_q), 2),
            "brut_lvl_25q1_vs_24q4_pct": round(float(brut_lvl_chg), 2),
            "net_lvl_25q1_vs_24q4_pct": round(float(net_lvl_chg), 2),
        })
    df_pt = pd.DataFrame(pt_rows)
    # Compute counterfactual employer compensation share relative to privat_rest d_brut_yoy (benchmark without facility shock)
    bench_brut_d = float(df_pt.loc[df_pt["sector"] == "privat_rest", "d_brut_yoy_pp"].iloc[0])
    bench_net_d = float(df_pt.loc[df_pt["sector"] == "privat_rest", "d_net_yoy_pp"].iloc[0])
    df_pt["excess_d_brut_yoy_vs_rest_pp"] = (df_pt["d_brut_yoy_pp"] - bench_brut_d).round(2)
    df_pt["excess_d_net_yoy_vs_rest_pp"] = (df_pt["d_net_yoy_pp"] - bench_net_d).round(2)
    df_pt["implied_employer_offset_pct"] = np.where(
        df_pt["req_gross_offset_pct"] > 0.5,
        (df_pt["excess_d_brut_yoy_vs_rest_pp"] / df_pt["req_gross_offset_pct"] * 100.0).clip(0.0, 100.0).round(1),
        np.nan,
    )
    df_pt.to_csv(OUT_DIR / "sectoral_passthrough_oug156.csv", index=False)

    out_json = {
        "descriptive_stats_2007_2026": desc,
        "ccf_bugetar_to_privat_yoy": ccf_yoy,
        "ccf_bugetar_to_privat_dlog_sa": ccf_dlog,
        "granger_yoy_2007_2026": g_yoy_full,
        "granger_dlog_sa_2007_2026": g_dlog_full,
        "granger_yoy_2015_2026": g_yoy_2015,
        "granger_dlog_sa_2015_2026": g_dlog_2015,
        "structural_eq_private_base": eq_priv_base,
        "structural_eq_public_base": eq_pub_base,
        "structural_eq_private_with_public_lag3": eq_priv_with_pub,
    }
    with open(OUT_DIR / "private_vs_public_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2, ensure_ascii=False)

    print("SAVED private_vs_public_diagnostics.json & sectoral_passthrough_oug156.csv")
    print(f"WLS HAC R2_adj — Private (base): {eq_priv_base['r2_adj']} | Public (base): {eq_pub_base['r2_adj']} | Private (+pub_lag3): {eq_priv_with_pub['r2_adj']}")
    print("Granger YoY 2015-2026 pub->priv lag3/6:", g_yoy_2015["w_net_yoy_bugetar_pct_to_w_net_yoy_privat_total_pct"]["lag3"], g_yoy_2015["w_net_yoy_bugetar_pct_to_w_net_yoy_privat_total_pct"]["lag6"])
    print("\nOUG 156/2024 pass-through table:")
    print(df_pt[["sector", "d_tau_emp_pp", "req_gross_offset_pct", "d_net_yoy_pp", "d_brut_yoy_pp", "excess_d_brut_yoy_vs_rest_pp", "implied_employer_offset_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
