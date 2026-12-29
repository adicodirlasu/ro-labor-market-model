#!/usr/bin/env python3
"""
Etapa 3, Pasul 3 — Auditul Real-Time pe Vintage-urile Ragged-Edge
(as_of_2024-12-15, as_of_2025-12-15, as_of_2026-12-28) și Experimentul
de Panel Pooling CEE (RO_Only_Ridge vs. CEE_Pooled_Ridge pe LCI YoY).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model_families import ALL_TARGETS, TARGET_CONFIG, fit_bvar_minnesota, predict_direct_all

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
S2_PANEL = PROC / "stage2" / "stage2_monthly_panel.parquet"
VINT_DIR = ROOT / "data" / "vintages"
CFG_PATH = ROOT / "configs" / "selected_features_stage3.yaml"
OUT_DIR = PROC / "stage3"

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


def _add_months(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    tot = y * 12 + (m - 1) + k
    return f"{tot // 12:04d}-{(tot % 12) + 1:02d}"


def _quarter_to_causal_months(q_str: str) -> list[str]:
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


def _build_vintage_stage2_panel(v_name: str, pm_cee: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Reconstruiește feature-urile Stage 2 strict din snapshot-ul vintage (zero look-ahead)."""
    vd = VINT_DIR / v_name
    vm = pd.read_parquet(vd / "master_ro_monthly.parquet").copy()
    # Use strictly causal one-sided STL SA series provided by vintage_builder (zero look-ahead!)
    if "u_anofm_sa_onesided" in vm.columns and vm["u_anofm_sa_onesided"].notna().any():
        vm["u_anofm_sa_full"] = vm["u_anofm_sa_onesided"]
    vq = pd.read_parquet(vd / "master_ro_quarterly.parquet").copy()
    meta = json.loads((vd / "metadata.json").read_text(encoding="utf-8"))
    as_of = meta["as_of_date"]  # YYYY-MM-DD
    as_of_ym = as_of[:7]
    max_ecfin_ym = _add_months(as_of_ym, -1)  # ECFIN available next month
    max_une_ym = _add_months(as_of_ym, -2)    # UNE_RT_SA lags ~33-45 days

    # Truncate external DE/EA21 strictly according to as_of publication lag
    de = pm_cee[(pm_cee["geo"] == "DE")].set_index("month").sort_index()
    ea21 = pm_cee[(pm_cee["geo"] == "EA21")].set_index("month").sort_index()

    new_cols: dict[str, pd.Series] = {}
    for src, dst, cap_ym in [
        ("ECFIN_BS-ESI-I", "de_ecfin_esi", max_ecfin_ym),
        ("ECFIN_BS-ICI-BAL", "de_ecfin_ici", max_ecfin_ym),
        ("ECFIN_BS-EEI-I", "de_ecfin_eei", max_ecfin_ym),
        ("UNE_RT_SA_TOTAL", "de_u_bim_sa", max_une_ym),
    ]:
        s = pd.to_numeric(de[src], errors="coerce").reindex(vm.index)
        s.loc[s.index > cap_ym] = np.nan
        new_cols[dst] = s

    for src, dst, cap_ym in [
        ("ECFIN_BS-ESI-I", "ea21_ecfin_esi", max_ecfin_ym),
        ("UNE_RT_SA_TOTAL", "ea21_u_bim_sa", max_une_ym),
    ]:
        s = pd.to_numeric(ea21[src], errors="coerce").reindex(vm.index)
        s.loc[s.index > cap_ym] = np.nan
        new_cols[dst] = s

    # Target diffs & YoY
    new_cols["d1_u_bim_sa"] = vm["u_bim_sa"].diff(1)
    new_cols["d1_u_anofm_sa"] = vm["u_anofm_sa_full"].diff(1)
    new_cols["salariati_yoy_pct"] = _yoy_pct(vm["salariati_efectiv_mii"])
    new_cols["w_real_yoy_fisher_privat_pct"] = (
        (1.0 + vm["w_net_yoy_privat_total_pct"] / 100.0) / (1.0 + vm["ipc_yoy_pct"] / 100.0) - 1.0
    ) * 100.0

    # Retropolated Kaitz 2018
    ret_ratio = (vm["w_brut_adj2018_total"] / vm["w_brut_raw_total"]).where(vm.index < "2018-01", 1.0).fillna(1.0)
    min_w_adj = vm["min_wage_general_ron"] * ret_ratio
    kaitz_adj = min_w_adj / vm["w_brut_adj2018_total"].shift(1)
    new_cols["min_wage_general_adj2018_ron"] = min_w_adj
    new_cols["kaitz_general_adj2018_lag1"] = kaitz_adj
    new_cols["kaitz_x_d12_min_wage_adj2018"] = kaitz_adj * np.log(min_w_adj).diff(12)

    for src, dst in {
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
    }.items():
        new_cols[dst] = _yoy_pct(vm[src])

    new_cols["d12_gtrends_ajutor_somaj"] = vm["gtrends_common_ajutor_somaj"].diff(12)
    new_cols["d12_gtrends_locuri_munca"] = vm["gtrends_common_locuri_munca"].diff(12)
    new_cols["real_rate_robor3m"] = vm["robor_3m"] - vm["ipc_yoy_pct"]
    new_cols["rate_spread_robor_policy"] = vm["robor_3m"] - vm["ro_policy_rate"]

    # Causal quarterly broadcast strictly from vintage vq
    valid_months = set(vm.index)
    for col in Q_BROADCAST_COLS:
        s_q = pd.Series(np.nan, index=vm.index, dtype=float)
        if col in vq.columns:
            for q_str, val in vq[col].items():
                if pd.isna(val):
                    continue
                for m_str in _quarter_to_causal_months(str(q_str)):
                    if m_str in valid_months:
                        s_q.at[m_str] = float(val)
        new_cols[f"q_{col}"] = s_q

    vp = pd.concat([vm, pd.DataFrame(new_cols, index=vm.index)], axis=1)
    # Use 2007-01 onward
    vp = vp.loc["2007-01":"2028-12"].copy()
    last_target_obs = meta["last_u_bim_sa"]
    return vp, last_target_obs


def run_vintage_audit() -> None:
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))
    pm_cee = pd.read_parquet(PROC / "panel_cee_monthly.parquet")
    pm_cee["month"] = pm_cee["month"].astype(str).str.strip()
    truth_panel = pd.read_parquet(S2_PANEL)

    vintages = ["as_of_2024-12-15", "as_of_2025-12-15", "as_of_2026-12-28"]
    v_models = ["Naive_RW", "ARDL_Direct", "BVAR_Minnesota", "Ridge_ML", "HistGBDT_ML"]
    path_rows = []
    res_rows = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for vn in vintages:
            vp, origin_m = _build_vintage_stage2_panel(vn, pm_cee)
            print(f"Running vintage {vn} (last observed labor target={origin_m}) ...")
            bvar_fc, _ = fit_bvar_minnesota(vp, origin_m, max_h=24)

            for target in ALL_TARGETS:
                y0 = float(vp.at[origin_m, target])
                preds_by_model: dict[str, list[float]] = {m: [] for m in v_models}
                for h in range(1, 25):
                    tm = _add_months(origin_m, h)
                    yt = float(truth_panel.at[tm, target]) if (tm in truth_panel.index and pd.notna(truth_panel.at[tm, target])) else np.nan
                    preds_by_model["Naive_RW"].append(y0)
                    preds_by_model["BVAR_Minnesota"].append(float(bvar_fc[target][h - 1]) if bvar_fc else y0)
                    preds_by_model["ARDL_Direct"].append(predict_direct_all("ARDL_Direct", vp, target, cfg, h, origin_m))
                    preds_by_model["Ridge_ML"].append(predict_direct_all("Ridge_ML", vp, target, cfg, h, origin_m))
                    preds_by_model["HistGBDT_ML"].append(predict_direct_all("HistGBDT_ML", vp, target, cfg, h, origin_m))

                    # Ensemble_Top3 equal-weighted of ARDL, BVAR, Ridge
                    p_ens = float(np.mean([
                        preds_by_model["ARDL_Direct"][-1],
                        preds_by_model["BVAR_Minnesota"][-1],
                        preds_by_model["Ridge_ML"][-1],
                    ]))
                    for m in v_models:
                        path_rows.append({
                            "vintage": vn,
                            "origin_month": origin_m,
                            "horizon": h,
                            "target_month": tm,
                            "target": target,
                            "model": m,
                            "y_origin": y0,
                            "y_pred": preds_by_model[m][-1],
                            "y_true": yt,
                        })
                    path_rows.append({
                        "vintage": vn,
                        "origin_month": origin_m,
                        "horizon": h,
                        "target_month": tm,
                        "target": target,
                        "model": "Ensemble_Core3",
                        "y_origin": y0,
                        "y_pred": p_ens,
                        "y_true": yt,
                    })

    df_paths = pd.DataFrame(path_rows)
    df_paths.to_parquet(OUT_DIR / "vintage_backtest_paths.parquet", index=False)

    # Evaluate realized vintage accuracy (as_of_2024-12-15 = 24M realized; as_of_2025-12-15 = 12M realized)
    for vn in ["as_of_2024-12-15", "as_of_2025-12-15"]:
        sub_v = df_paths[(df_paths["vintage"] == vn) & (df_paths["y_true"].notna())]
        for (target, model), grp in sub_v.groupby(["target", "model"]):
            err = grp["y_pred"] - grp["y_true"]
            rmse_all = float(np.sqrt(np.mean(err ** 2)))
            mae_all = float(np.mean(np.abs(err)))
            g12 = grp[grp["horizon"] <= 12]
            rmse_12 = float(np.sqrt(np.mean((g12["y_pred"] - g12["y_true"]) ** 2))) if len(g12) else np.nan
            res_rows.append({
                "vintage": vn,
                "origin_month": str(grp["origin_month"].iloc[0]),
                "target": target,
                "model": model,
                "n_realized_months": int(len(grp)),
                "rmse_all": round(rmse_all, 4),
                "mae_all": round(mae_all, 4),
                "rmse_1_12m": round(rmse_12, 4) if pd.notna(rmse_12) else np.nan,
            })
    df_vres = pd.DataFrame(res_rows)
    df_vres.to_csv(OUT_DIR / "vintage_backtest_results.csv", index=False)

    # Extract clean live preview 2026-11..2028-10 (Ensemble_Core3 + BVAR + ARDL + Ridge)
    live = df_paths[df_paths["vintage"] == "as_of_2026-12-28"].copy()
    live_piv = live[live["model"] == "Ensemble_Core3"].pivot(index="target_month", columns="target", values="y_pred").sort_index()
    live_piv.index.name = "month"
    live_piv = live_piv.round(2)
    live_piv.to_csv(OUT_DIR / "live_preview_forecasts_2026_2028.csv")

    print(f"SAVED vintage_backtest_paths.parquet ({len(df_paths)} rows), vintage_backtest_results.csv ({len(df_vres)} rows)")
    print(f"SAVED live_preview_forecasts_2026_2028.csv ({len(live_piv)} months: {live_piv.index[0]}..{live_piv.index[-1]})")
    print("\nLive Preview (Ensemble_Core3, as_of_2026-12-28) snapshots:")
    for sm in ["2026-12", "2027-06", "2027-12", "2028-06", "2028-10"]:
        if sm in live_piv.index:
            print(f"  {sm}:", live_piv.loc[sm].to_dict())


def run_cee_pooling_audit() -> None:
    """
    Experiment Panel Pooling CEE pe LCI_B_S_PCH_SM_SCA (ritm anual trimestrial al costului muncii)
    Compară RO_Only_Ridge vs. CEE_Pooled_Ridge (cu efecte fixe de țară) vs. Naive_RW_RO
    pe ferestre expansive 2018-Q1..2026-Q3 pentru h ∈ {1, 2, 4, 8} trimestre.
    """
    pq = pd.read_parquet(PROC / "panel_cee_quarterly.parquet").copy()
    peers = ["RO", "BG", "PL", "CZ", "HU"]
    pq = pq[(pq["geo"].isin(peers)) & (pq["quarter"] >= "2007-Q1") & (pq["quarter"] <= "2026-Q3")].copy()
    pq = pq.sort_values(["geo", "quarter"])

    # Build causal features within each country
    feat_parts = []
    for g, grp in pq.groupby("geo"):
        grp = grp.set_index("quarter").sort_index()
        f = pd.DataFrame(index=grp.index)
        f["geo"] = g
        f["lci_yoy"] = pd.to_numeric(grp["LCI_B_S_PCH_SM_SCA"], errors="coerce")
        f["lci_lag1"] = f["lci_yoy"].shift(1)
        f["lci_lag4"] = f["lci_yoy"].shift(4)
        f["une_sa"] = pd.to_numeric(grp["UNE_RT_SA_medie_trim_DERIVAT"], errors="coerce")
        f["gdp_yoy"] = pd.to_numeric(grp["GDP_B1GQ_CLV_PCH_SM_SCA"], errors="coerce")
        f["ulc_yoy"] = pd.to_numeric(grp["ULC_nominal_pers_PCH_SM_SCA"], errors="coerce")
        f["jvr"] = pd.to_numeric(grp["jvs_q_r21|B-T|JVR|SA"], errors="coerce")
        f = f.reset_index()
        feat_parts.append(f)
    panel_q = pd.concat(feat_parts, ignore_index=True)

    # One-hot country fixed effects
    for g in peers:
        if g != "RO":
            panel_q[f"fe_{g}"] = (panel_q["geo"] == g).astype(float)

    base_feats = ["lci_yoy", "lci_lag1", "lci_lag4", "une_sa", "gdp_yoy", "ulc_yoy", "jvr"]
    fe_cols = [f"fe_{g}" for g in peers if g != "RO"]

    ro_only = panel_q[panel_q["geo"] == "RO"].set_index("quarter").sort_index()
    all_q = list(ro_only.index)
    origins_q = [q for q in all_q if "2018-Q1" <= q <= "2026-Q2"]
    horizons_q = [1, 2, 4, 8]

    results = {"target": "LCI_B_S_PCH_SM_SCA (YoY %)", "peers": peers, "horizons": {}}
    for h in horizons_q:
        errs_rw, errs_ro, errs_pool = [], [], []
        # Add horizon target inside each country cleanly
        ph = panel_q.copy().sort_values(["geo", "quarter"])
        ph["y_fut"] = ph.groupby("geo")["lci_yoy"].shift(-h)
        ph_ro = ph[ph["geo"] == "RO"].set_index("quarter").sort_index()

        for oq in origins_q:
            o_pos = all_q.index(oq)
            if o_pos + h >= len(all_q):
                continue
            tq = all_q[o_pos + h]
            if pd.isna(ph_ro.at[tq, "lci_yoy"]) or pd.isna(ph_ro.at[oq, "lci_yoy"]):
                continue
            y_true = float(ph_ro.at[tq, "lci_yoy"])
            y0 = float(ph_ro.at[oq, "lci_yoy"])
            errs_rw.append(y0 - y_true)

            train_max_q = all_q[o_pos - h] if o_pos >= h else None
            if train_max_q is None:
                continue

            # RO_Only_Ridge
            tr_ro = ph_ro.loc[:train_max_q].dropna(subset=["y_fut", "lci_yoy"])
            if len(tr_ro) < 20:
                continue
            med_ro = tr_ro[base_feats].median()
            Xtr_r = tr_ro[base_feats].fillna(med_ro).fillna(0.0).to_numpy(dtype=float)
            Xpr_r = ph_ro.loc[[oq], base_feats].fillna(med_ro).fillna(0.0).to_numpy(dtype=float)
            sc_r = StandardScaler()
            m_ro = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(sc_r.fit_transform(Xtr_r), tr_ro["y_fut"].to_numpy(dtype=float))
            errs_ro.append(float(m_ro.predict(sc_r.transform(Xpr_r))[0]) - y_true)

            # CEE_Pooled_Ridge (with country fixed effects)
            tr_p = ph[ph["quarter"] <= train_max_q].dropna(subset=["y_fut", "lci_yoy"])
            p_cols = base_feats + fe_cols
            med_p = tr_p[base_feats].median()
            Xtr_p = tr_p[p_cols].fillna(med_p).fillna(0.0).to_numpy(dtype=float)
            Xpr_p = ph_ro.loc[[oq], p_cols].fillna(med_p).fillna(0.0).to_numpy(dtype=float)
            sc_p = StandardScaler()
            m_pool = RidgeCV(alphas=np.logspace(-1, 3, 20)).fit(sc_p.fit_transform(Xtr_p), tr_p["y_fut"].to_numpy(dtype=float))
            errs_pool.append(float(m_pool.predict(sc_p.transform(Xpr_p))[0]) - y_true)

        rmse_rw = float(np.sqrt(np.mean(np.square(errs_rw))))
        rmse_ro = float(np.sqrt(np.mean(np.square(errs_ro))))
        rmse_pool = float(np.sqrt(np.mean(np.square(errs_pool))))
        results["horizons"][f"h{h}Q"] = {
            "n_eval": int(len(errs_ro)),
            "rmse_naive_rw": round(rmse_rw, 4),
            "rmse_ro_only_ridge": round(rmse_ro, 4),
            "rmse_cee_pooled_ridge": round(rmse_pool, 4),
            "pool_gain_vs_ro_only_pct": round((1.0 - rmse_pool / rmse_ro) * 100.0, 2),
            "winner": "CEE_Pooled_Ridge" if rmse_pool < rmse_ro else "RO_Only_Ridge",
        }

    wins_pool = sum(1 for v in results["horizons"].values() if v["winner"] == "CEE_Pooled_Ridge")
    results["verdict"] = (
        f"CEE_Pooled_Ridge câștigă pe {wins_pool}/4 orizonturi trimestriale."
        + (" Recomandat ca model suplimentar în ansamblul pentru costul muncii/salarii." if wins_pool >= 2 else " Modelul RO-only rămâne preferabil.")
    )
    out_p = OUT_DIR / "cee_panel_pooling_audit.json"
    out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SAVED {out_p}")
    print("CEE Pooling:", results["horizons"])
    print("Verdict:", results["verdict"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_vintage_audit()
    run_cee_pooling_audit()


if __name__ == "__main__":
    main()
