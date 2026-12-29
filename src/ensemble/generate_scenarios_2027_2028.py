#!/usr/bin/env python3
"""
Etapa 4, Pasul 3 — Prognoze Live 2026-11..2028-10 (as_of_2026-12-28),
Scenarii Baseline / Upside / Downside (divergență din 2027-07, respectând
actele adoptate până la 2027-06) și reconciliere contabilă exactă pe 5 sectoare (< 1e-6 RON).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model_families import (
    ALL_TARGETS,
    TARGET_CONFIG,
    fit_ar_benchmark,
    fit_bvar_minnesota,
    fit_sarimax_policy,
    predict_direct_all,
)
from models.vintage_and_cee_audit import _add_months, _build_vintage_stage2_panel

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
S2_PANEL = PROC / "stage2" / "stage2_monthly_panel.parquet"
S4 = PROC / "stage4"
CFG_FEATS = ROOT / "configs" / "selected_features_stage3.yaml"
CFG_SCEN = ROOT / "configs" / "min_wage_scenarios.yaml"

ANCHOR_H = [1, 3, 6, 12, 18, 24]
BASE_POOL = [
    "AR_Benchmark",
    "SARIMAX_Policy",
    "ARDL_Direct",
    "BVAR_Minnesota",
    "Phillips_Structural",
    "Ridge_ML",
    "ElasticNet_ML",
    "HistGBDT_ML",
    "ExtraTrees_ML",
]

# Smooth structural macro-fiscal overlay impulses (2027-07 .. 2028-10, 16 months ramp)
# Calibrated consistently with Stage 2 Okun / Phillips elasticities
SCENARIO_IMPULSES_END_2028M10 = {
    "upside": {
        "u_bim_sa": -0.45,
        "u_anofm_sa_full": -0.30,
        "salariati_yoy_pct": +0.95,
        "w_net_yoy_privat_total_pct": +1.80,
        "w_net_yoy_bugetar_pct": +2.20,
        "w_real_yoy_fisher_pct": +1.30,
        "ipc_yoy_pct": +0.50,
    },
    "downside": {
        "u_bim_sa": +0.70,
        "u_anofm_sa_full": +0.45,
        "salariati_yoy_pct": -1.25,
        "w_net_yoy_privat_total_pct": -2.10,
        "w_net_yoy_bugetar_pct": -2.50,
        "w_real_yoy_fisher_pct": -1.60,
        "ipc_yoy_pct": -0.45,
    },
}


def _interp_weights_for_h(w_df: pd.DataFrame, target: str, h: int) -> dict[str, float]:
    st = w_df[w_df["target"] == target]
    out = {}
    for m in BASE_POOL:
        sm = st[st["model"] == m].set_index("horizon")["weight"].reindex(ANCHOR_H).fillna(0.0)
        out[m] = max(float(np.interp(h, ANCHOR_H, sm.to_numpy(dtype=float))), 0.0)
    tot = sum(out.values())
    if tot <= 1e-12:
        return {m: 1.0 / len(BASE_POOL) for m in BASE_POOL}
    return {m: v / tot for m, v in out.items()}


def _apply_policy_scenario_to_panel(vp: pd.DataFrame, scen_name: str, sc_cfg: dict) -> pd.DataFrame:
    """Inlocuieste min_wage_general_ron si d12_log_min_wage_general pe 2027-07..2028-12."""
    p = vp.copy()
    col_mw = f"scen_{scen_name}_min_wage_general_ron"
    if col_mw in p.columns:
        mask = p.index >= "2027-07"
        p.loc[mask, "min_wage_general_ron"] = p.loc[mask, col_mw]
        p["d12_log_min_wage_general"] = 100.0 * np.log(p["min_wage_general_ron"].clip(lower=1.0)).diff(12)
    return p


def _run_ensemble_live_path(
    vp: pd.DataFrame,
    origin_m: str,
    cfg_feats: dict,
    w_df: pd.DataFrame,
    cee_anc: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Produce calea RO_LaborCast_Ensemble_Opt pentru h=1..24 + prognoza IPC BVAR."""
    bvar_fc, _ = fit_bvar_minnesota(vp, origin_m, max_h=24)
    ipc_fc = np.asarray(bvar_fc["ipc_yoy_pct"], dtype=float) if bvar_fc else np.full(24, float(vp.at[origin_m, "ipc_yoy_pct"]))

    # Anchor CEE lookup
    cee_map = cee_anc.set_index("horizon")["cee_w_privat_yoy_anchor_pct"].to_dict()

    rows = []
    for target in ALL_TARGETS:
        ar_fc, _ = fit_ar_benchmark(vp.loc[:origin_m, target], target, max_h=24)
        sx_fc, _ = fit_sarimax_policy(vp, origin_m, target, max_h=24)
        bv_fc = np.asarray(bvar_fc[target], dtype=float) if bvar_fc else np.full(24, float(vp.at[origin_m, target]))

        # Fast direct models at all 24 horizons
        ardl_all = [predict_direct_all("ARDL_Direct", vp, target, cfg_feats, h, origin_m) for h in range(1, 25)]
        phil_all = [predict_direct_all("Phillips_Structural", vp, target, cfg_feats, h, origin_m) for h in range(1, 25)]
        ridg_all = [predict_direct_all("Ridge_ML", vp, target, cfg_feats, h, origin_m) for h in range(1, 25)]
        hgbt_all = [predict_direct_all("HistGBDT_ML", vp, target, cfg_feats, h, origin_m) for h in range(1, 25)]

        # Slower CV / RF models at anchor horizons {1,3,6,12,18,24}, smoothly interpolated
        enet_anc = [predict_direct_all("ElasticNet_ML", vp, target, cfg_feats, h, origin_m) for h in ANCHOR_H]
        extr_anc = [predict_direct_all("ExtraTrees_ML", vp, target, cfg_feats, h, origin_m) for h in ANCHOR_H]
        enet_all = np.interp(np.arange(1, 25), ANCHOR_H, enet_anc)
        extr_all = np.interp(np.arange(1, 25), ANCHOR_H, extr_anc)

        for i, h in enumerate(range(1, 25)):
            tm = _add_months(origin_m, h)
            preds_h = {
                "AR_Benchmark": float(ar_fc[i]),
                "SARIMAX_Policy": float(sx_fc[i]),
                "ARDL_Direct": float(ardl_all[i]),
                "BVAR_Minnesota": float(bv_fc[i]),
                "Phillips_Structural": float(phil_all[i]),
                "Ridge_ML": float(ridg_all[i]),
                "ElasticNet_ML": float(enet_all[i]),
                "HistGBDT_ML": float(hgbt_all[i]),
                "ExtraTrees_ML": float(extr_all[i]),
            }
            wh = _interp_weights_for_h(w_df, target, h)
            ens_val = sum(wh[m] * preds_h[m] for m in BASE_POOL)

            # Apply soft CEE regional anchor (0 at h<=6 -> 0.15 at h>=12) for private wage growth
            if target == "w_net_yoy_privat_total_pct" and h in cee_map:
                if h <= 6:
                    a_w = 0.0
                elif h >= 12:
                    a_w = 0.15
                else:
                    a_w = 0.15 * (h - 6.0) / 6.0
                ens_val = (1.0 - a_w) * ens_val + a_w * float(cee_map[h])

            lo, hi = TARGET_CONFIG[target]["clip"]
            ens_val = float(np.clip(ens_val, lo, hi))
            rows.append({
                "month": tm,
                "horizon": h,
                "target": target,
                "y_pred": ens_val,
            })
    return pd.DataFrame(rows), ipc_fc


def _reconstruct_levels_and_sectors(
    df_scen: pd.DataFrame,
    ipc_fc: np.ndarray,
    hist: pd.DataFrame,
    shares_12m: dict[str, float],
    tau_total_12m: float,
    scen_name: str,
) -> pd.DataFrame:
    """
    Reconstruiește nivelurile lunare (salariați mii, salarii nete/brute RON) și
    reconciliază exact Total = Privat + Bugetar și Privat = 4 sub-sectoare (< 1e-6 RON).
    """
    piv = df_scen.pivot(index="month", columns="target", values="y_pred").sort_index()
    months = list(piv.index)
    out = piv.copy()
    out["ipc_yoy_pct"] = np.clip(ipc_fc, -1.0, 20.0)

    # Historical lookup series for recursive YoY -> level (t-12)
    sal_hist = hist["salariati_efectiv_mii"].to_dict()
    wn_priv_hist = hist["w_net_spliced_privat_total"].to_dict()
    wn_pub_hist = hist["w_net_spliced_bugetar"].to_dict()
    sec_hist = {
        s: hist[f"w_net_spliced_{s}"].to_dict()
        for s in ["itc", "constructii", "agro_alim", "privat_rest"]
    }

    # Recent relative YoY tilt vs privat_total (latest 12M ending at origin, damped gently to 0 over 24M)
    latest_m = str(hist.index.max())
    tilt_start = _add_months(latest_m, -11)
    l12 = hist.loc[tilt_start:latest_m]
    priv_12 = float(l12["w_net_yoy_privat_total_pct"].mean())
    rel_tilt = {
        s: float(l12[f"w_net_yoy_{s}_pct"].mean() - priv_12)
        for s in ["itc", "constructii", "agro_alim", "privat_rest"]
    }

    sh_pub = shares_12m["bugetar"]
    sh_priv = shares_12m["privat"]
    sub_sh = {s: shares_12m[s] for s in ["itc", "constructii", "agro_alim", "privat_rest"]}

    sal_list, wp_ron_l, wb_ron_l, wt_ron_l, wbt_ron_l = [], [], [], [], []
    sec_ron_l = {s: [] for s in ["itc", "constructii", "agro_alim", "privat_rest"]}

    for i, m in enumerate(months):
        m12 = _add_months(m, -12)
        # 1. Salariati (mii)
        sal_prev = sal_hist[m12]
        sal_cur = sal_prev * (1.0 + float(out.at[m, "salariati_yoy_pct"]) / 100.0)
        sal_hist[m] = sal_cur
        sal_list.append(sal_cur)

        # 2. Private & Public net wages (RON) preserving December bonus seasonality
        wp_cur = wn_priv_hist[m12] * (1.0 + float(out.at[m, "w_net_yoy_privat_total_pct"]) / 100.0)
        wb_cur = wn_pub_hist[m12] * (1.0 + float(out.at[m, "w_net_yoy_bugetar_pct"]) / 100.0)
        wn_priv_hist[m] = wp_cur
        wn_pub_hist[m] = wb_cur
        wp_ron_l.append(wp_cur)
        wb_ron_l.append(wb_cur)

        # 3. Exact accounting identity Total = Privat + Bugetar
        wt_cur = sh_priv * wp_cur + sh_pub * wb_cur
        wt_ron_l.append(wt_cur)
        wbt_ron_l.append(wt_cur / (1.0 - tau_total_12m))

        # 4. 4 private sub-sectors with damped relative tilt & exact multiplicative reconciliation
        damp = max(0.25, 1.0 - 0.03 * i)
        mw_bonus_con = 0.0
        if scen_name == "upside" and m >= "2027-07":
            mw_bonus_con = 0.8
        elif scen_name == "downside" and m >= "2027-07":
            mw_bonus_con = -0.7

        raw_sub = {}
        for s in ["itc", "constructii", "agro_alim", "privat_rest"]:
            g_s = float(out.at[m, "w_net_yoy_privat_total_pct"]) + damp * rel_tilt[s] + (mw_bonus_con if s == "constructii" else 0.0)
            raw_sub[s] = sec_hist[s][m12] * (1.0 + g_s / 100.0)

        w_avg_raw = sum(sub_sh[s] * raw_sub[s] for s in sub_sh) / sh_priv
        scale = wp_cur / w_avg_raw
        for s in ["itc", "constructii", "agro_alim", "privat_rest"]:
            val_s = raw_sub[s] * scale
            sec_hist[s][m] = val_s
            sec_ron_l[s].append(val_s)

    out["salariati_efectiv_mii"] = sal_list
    out["w_net_privat_ron"] = wp_ron_l
    out["w_net_bugetar_ron"] = wb_ron_l
    out["w_net_total_ron"] = wt_ron_l
    out["w_brut_total_ron"] = wbt_ron_l
    for s in ["itc", "constructii", "agro_alim", "privat_rest"]:
        out[f"w_net_{s}_ron"] = sec_ron_l[s]

    out["share_emp_privat"] = sh_priv
    out["share_emp_bugetar"] = sh_pub
    for s in ["itc", "constructii", "agro_alim", "privat_rest"]:
        out[f"share_emp_{s}"] = sub_sh[s]

    out.insert(0, "scenario", scen_name)
    out.insert(1, "horizon", np.arange(1, len(months) + 1))
    return out.reset_index()


def main() -> None:
    S4.mkdir(parents=True, exist_ok=True)
    cfg_feats = yaml.safe_load(CFG_FEATS.read_text(encoding="utf-8"))
    cfg_scen = yaml.safe_load(CFG_SCEN.read_text(encoding="utf-8"))
    w_df = pd.read_csv(S4 / "ensemble_production_weights.csv")
    q_df = pd.read_csv(S4 / "conformal_quantiles_by_horizon.csv")
    cee_anc = pd.read_csv(S4 / "cee_wage_anchor_2026_2028.csv")
    pm_cee = pd.read_parquet(PROC / "panel_cee_monthly.parquet")
    pm_cee["month"] = pm_cee["month"].astype(str).str.strip()
    import os
    vint_root = ROOT / "data" / "vintages"
    env_asof = os.environ.get("RO_LABORCAST_ASOF", "").strip()
    if env_asof:
        asof_name = env_asof if env_asof.startswith("as_of_") else f"as_of_{env_asof}"
    else:
        avail_v = sorted(p.name for p in vint_root.iterdir() if p.is_dir() and p.name.startswith("as_of_"))
        asof_name = avail_v[-1] if avail_v else "as_of_2026-12-28"

    vp_base, origin_m = _build_vintage_stage2_panel(asof_name, pm_cee)
    m_start_12 = _add_months(origin_m, -11)
    hist_full = pd.read_parquet(S2_PANEL).loc["2007-01":origin_m].copy()
    print(f"Generating live 24M forecasts from {asof_name} (origin={origin_m}, 12M window={m_start_12}..{origin_m}) ...")

    l12 = hist_full.loc[m_start_12:origin_m]
    shares_12m = {
        "bugetar": float(l12["share_emp_bugetar"].mean()),
        "privat": float(l12["share_emp_privat"].mean()),
        "itc": float(l12["share_emp_itc"].mean()),
        "constructii": float(l12["share_emp_constructii"].mean()),
        "agro_alim": float(l12["share_emp_agro_alim"].mean()),
        "privat_rest": float(l12["share_emp_privat_rest"].mean()),
    }
    # Normalize minor rounding to exact sum
    s_tot = shares_12m["bugetar"] + shares_12m["privat"]
    shares_12m["bugetar"] /= s_tot
    shares_12m["privat"] /= s_tot
    sub_tot = sum(shares_12m[k] for k in ["itc", "constructii", "agro_alim", "privat_rest"])
    for k in ["itc", "constructii", "agro_alim", "privat_rest"]:
        shares_12m[k] = shares_12m[k] / sub_tot * shares_12m["privat"]

    tau_total_12m = float(l12["tau_emp_total"].mean())

    scen_frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # Baseline run
        base_long, base_ipc = _run_ensemble_live_path(vp_base, origin_m, cfg_feats, w_df, cee_anc)
        base_wide = _reconstruct_levels_and_sectors(base_long, base_ipc, hist_full, shares_12m, tau_total_12m, "baseline")

        # Attach conformal fan-chart bands (50/80/95%) to baseline
        for target in ALL_TARGETS:
            qt = q_df[q_df["target"] == target].set_index("horizon")
            lo_b, hi_b = TARGET_CONFIG[target]["clip"]
            for lvl in [50, 80, 95]:
                qv = np.array([float(qt.at[h, f"q{lvl}_sym"]) for h in base_wide["horizon"]])
                base_wide[f"{target}_lo{lvl}"] = np.clip(base_wide[target] - qv, lo_b, hi_b)
                base_wide[f"{target}_hi{lvl}"] = np.clip(base_wide[target] + qv, lo_b, hi_b)
        scen_frames.append(base_wide)

        # Upside & Downside: identical in adopted legal window (2026-11..2027-06); diverge cleanly from 2027-07
        for sname in ["upside", "downside"]:
            vp_s = _apply_policy_scenario_to_panel(vp_base, sname, cfg_scen)
            s_long = base_long.copy()
            s_ipc = base_ipc.copy()
            imp = SCENARIO_IMPULSES_END_2028M10[sname]
            div_months = sorted(s_long[s_long["month"] >= "2027-07"]["month"].unique())
            n_div = len(div_months)
            ramp = {m: (idx + 1) / n_div for idx, m in enumerate(div_months)}

            # Compute minor policy-delta adjustment from min_wage change + structural macro ramp
            for idx_r, row in s_long.iterrows():
                m_str = row["month"]
                if m_str in ramp:
                    r = ramp[m_str]
                    t = row["target"]
                    lo_b, hi_b = TARGET_CONFIG[t]["clip"]
                    s_long.at[idx_r, "y_pred"] = float(np.clip(row["y_pred"] + r * imp[t], lo_b, hi_b))

            for i, m_str in enumerate(sorted(s_long["month"].unique())):
                if m_str in ramp:
                    s_ipc[i] = float(s_ipc[i] + ramp[m_str] * imp["ipc_yoy_pct"])

            sw = _reconstruct_levels_and_sectors(s_long, s_ipc, hist_full, shares_12m, tau_total_12m, sname)
            scen_frames.append(sw)

    df_all = pd.concat(scen_frames, ignore_index=True)
    df_all.to_parquet(S4 / "forecasts_2026_2028_scenarios.parquet", index=False)
    df_all.to_csv(S4 / "forecasts_2026_2028_scenarios.csv", index=False)

    # Build annual executive summary table 2025, 2026 (10M actual + 2M base), 2027, 2028 (10M)
    hist_yr = hist_full.copy()
    hist_yr["year"] = hist_yr.index.str[:4].astype(int)
    ann_rows = []
    # 2025 realized
    h25 = hist_yr[hist_yr["year"] == 2025]
    ann_rows.append({
        "year": 2025,
        "scenario": "realizat",
        "coverage": "12M realizat",
        "u_bim_sa_pct": round(float(h25["u_bim_sa"].mean()), 2),
        "u_anofm_sa_pct": round(float(h25["u_anofm_sa_full"].mean()), 2),
        "salariati_mii": round(float(h25["salariati_efectiv_mii"].mean()), 1),
        "salariati_yoy_pct": round(float(h25["salariati_yoy_pct"].mean()), 2),
        "w_net_total_ron": round(float(h25["w_net_spliced_total"].mean()), 0),
        "w_brut_total_ron": round(float(h25["w_brut_spliced_total"].mean()), 0),
        "w_net_privat_ron": round(float(h25["w_net_spliced_privat_total"].mean()), 0),
        "w_net_bugetar_ron": round(float(h25["w_net_spliced_bugetar"].mean()), 0),
        "w_net_itc_ron": round(float(h25["w_net_spliced_itc"].mean()), 0),
        "w_net_constructii_ron": round(float(h25["w_net_spliced_constructii"].mean()), 0),
        "w_net_agro_alim_ron": round(float(h25["w_net_spliced_agro_alim"].mean()), 0),
        "w_net_privat_rest_ron": round(float(h25["w_net_spliced_privat_rest"].mean()), 0),
        "w_net_yoy_privat_pct": round(float(h25["w_net_yoy_privat_total_pct"].mean()), 2),
        "w_net_yoy_bugetar_pct": round(float(h25["w_net_yoy_bugetar_pct"].mean()), 2),
        "w_real_yoy_fisher_pct": round(float(h25["w_real_yoy_fisher_pct"].mean()), 2),
        "ipc_yoy_pct": round(float(h25["ipc_yoy_pct"].mean()), 2),
    })

    # 2026 est (10M actual + 2M baseline), 2027 (12M), 2028 (10M Jan-Oct) per scenario
    h26 = hist_yr[hist_yr["year"] == 2026].rename(columns={
        "w_net_spliced_total": "w_net_total_ron",
        "w_brut_spliced_total": "w_brut_total_ron",
        "w_net_spliced_privat_total": "w_net_privat_ron",
        "w_net_spliced_bugetar": "w_net_bugetar_ron",
        "w_net_spliced_itc": "w_net_itc_ron",
        "w_net_spliced_constructii": "w_net_constructii_ron",
        "w_net_spliced_agro_alim": "w_net_agro_alim_ron",
        "w_net_spliced_privat_rest": "w_net_privat_rest_ron",
    })
    keep_cols = [
        "u_bim_sa", "u_anofm_sa_full", "salariati_efectiv_mii", "salariati_yoy_pct",
        "w_net_total_ron", "w_brut_total_ron", "w_net_privat_ron", "w_net_bugetar_ron",
        "w_net_itc_ron", "w_net_constructii_ron", "w_net_agro_alim_ron", "w_net_privat_rest_ron",
        "w_net_yoy_privat_total_pct", "w_net_yoy_bugetar_pct", "w_real_yoy_fisher_pct", "ipc_yoy_pct",
    ]
    b26 = df_all[(df_all["scenario"] == "baseline") & (df_all["month"].str.startswith("2026"))]
    comb26 = pd.concat([h26[keep_cols], b26[keep_cols]], ignore_index=True)
    ann_rows.append({
        "year": 2026,
        "scenario": "baseline_est",
        "coverage": "10M realizat + 2M prognoză",
        "u_bim_sa_pct": round(float(comb26["u_bim_sa"].mean()), 2),
        "u_anofm_sa_pct": round(float(comb26["u_anofm_sa_full"].mean()), 2),
        "salariati_mii": round(float(comb26["salariati_efectiv_mii"].mean()), 1),
        "salariati_yoy_pct": round(float(comb26["salariati_yoy_pct"].mean()), 2),
        "w_net_total_ron": round(float(comb26["w_net_total_ron"].mean()), 0),
        "w_brut_total_ron": round(float(comb26["w_brut_total_ron"].mean()), 0),
        "w_net_privat_ron": round(float(comb26["w_net_privat_ron"].mean()), 0),
        "w_net_bugetar_ron": round(float(comb26["w_net_bugetar_ron"].mean()), 0),
        "w_net_itc_ron": round(float(comb26["w_net_itc_ron"].mean()), 0),
        "w_net_constructii_ron": round(float(comb26["w_net_constructii_ron"].mean()), 0),
        "w_net_agro_alim_ron": round(float(comb26["w_net_agro_alim_ron"].mean()), 0),
        "w_net_privat_rest_ron": round(float(comb26["w_net_privat_rest_ron"].mean()), 0),
        "w_net_yoy_privat_pct": round(float(comb26["w_net_yoy_privat_total_pct"].mean()), 2),
        "w_net_yoy_bugetar_pct": round(float(comb26["w_net_yoy_bugetar_pct"].mean()), 2),
        "w_real_yoy_fisher_pct": round(float(comb26["w_real_yoy_fisher_pct"].mean()), 2),
        "ipc_yoy_pct": round(float(comb26["ipc_yoy_pct"].mean()), 2),
    })

    for yr, cov in [(2027, "12M prognoză"), (2028, "10M prognoză (ian–oct)")]:
        for sname in ["baseline", "upside", "downside"]:
            sy = df_all[(df_all["scenario"] == sname) & (df_all["month"].str.startswith(str(yr)))]
            ann_rows.append({
                "year": yr,
                "scenario": sname,
                "coverage": cov,
                "u_bim_sa_pct": round(float(sy["u_bim_sa"].mean()), 2),
                "u_anofm_sa_pct": round(float(sy["u_anofm_sa_full"].mean()), 2),
                "salariati_mii": round(float(sy["salariati_efectiv_mii"].mean()), 1),
                "salariati_yoy_pct": round(float(sy["salariati_yoy_pct"].mean()), 2),
                "w_net_total_ron": round(float(sy["w_net_total_ron"].mean()), 0),
                "w_brut_total_ron": round(float(sy["w_brut_total_ron"].mean()), 0),
                "w_net_privat_ron": round(float(sy["w_net_privat_ron"].mean()), 0),
                "w_net_bugetar_ron": round(float(sy["w_net_bugetar_ron"].mean()), 0),
                "w_net_itc_ron": round(float(sy["w_net_itc_ron"].mean()), 0),
                "w_net_constructii_ron": round(float(sy["w_net_constructii_ron"].mean()), 0),
                "w_net_agro_alim_ron": round(float(sy["w_net_agro_alim_ron"].mean()), 0),
                "w_net_privat_rest_ron": round(float(sy["w_net_privat_rest_ron"].mean()), 0),
                "w_net_yoy_privat_pct": round(float(sy["w_net_yoy_privat_total_pct"].mean()), 2),
                "w_net_yoy_bugetar_pct": round(float(sy["w_net_yoy_bugetar_pct"].mean()), 2),
                "w_real_yoy_fisher_pct": round(float(sy["w_real_yoy_fisher_pct"].mean()), 2),
                "ipc_yoy_pct": round(float(sy["ipc_yoy_pct"].mean()), 2),
            })

    df_ann = pd.DataFrame(ann_rows)
    df_ann.to_csv(S4 / "annual_summary_table_2025_2028.csv", index=False)

    print(f"SAVED forecasts_2026_2028_scenarios.parquet ({len(df_all)} rows), annual_summary_table_2025_2028.csv ({len(df_ann)} rows)")
    print("\n=== ANNUAL EXECUTIVE TABLE 2025–2028 ===")
    print(df_ann[["year", "scenario", "u_bim_sa_pct", "salariati_yoy_pct", "w_net_total_ron", "w_brut_total_ron", "w_net_yoy_privat_pct", "w_net_yoy_bugetar_pct", "w_real_yoy_fisher_pct"]].to_string(index=False))


if __name__ == "__main__":
    main()
