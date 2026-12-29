#!/usr/bin/env python3
"""
Etapa 4, Pasul 1 — Ensemble optim pe orizont (SLSQP simplex regularizat L2)
și ancora regională CEE_Pooled_Ridge pentru dinamica salarială 2026–2028.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
S2_PANEL = PROC / "stage2" / "stage2_monthly_panel.parquet"
S3_PREDS = PROC / "stage3" / "backtest_predictions.parquet"
OUT_DIR = PROC / "stage4"

ALL_TARGETS = [
    "u_bim_sa",
    "u_anofm_sa_full",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "w_real_yoy_fisher_pct",
]
HORIZONS = [1, 3, 6, 12, 18, 24]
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


def _dm_test_hln(e_model: np.ndarray, e_bench: np.ndarray, h: int) -> tuple[float, float, float]:
    d = e_model ** 2 - e_bench ** 2
    n = len(d)
    if n < 6 or np.std(d) < 1e-12:
        return np.nan, np.nan, np.nan
    d_mean = float(np.mean(d))
    dc = d - d_mean
    gamma0 = float(np.dot(dc, dc) / n)
    L = min(max(h - 1, 1), n - 2)
    var_lr = gamma0
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        var_lr += 2.0 * w * float(np.dot(dc[lag:], dc[:-lag]) / n)
    if var_lr <= 1e-14:
        return np.nan, np.nan, np.nan
    dm = d_mean / np.sqrt(var_lr / n)
    hln = np.sqrt(max((n + 1 - 2 * h + (h * (h - 1)) / n) / n, 1e-6))
    dm_hln = float(dm * hln)
    df = max(n - 1, 1)
    p_two = float(2.0 * stats.t.sf(abs(dm_hln), df=df))
    p_better = float(stats.t.cdf(dm_hln, df=df))
    return round(dm_hln, 4), round(p_two, 5), round(p_better, 5)


def _solve_simplex_weights(err_mat: np.ndarray, gamma_scale: float = 0.25, top_k: int = 4) -> np.ndarray:
    """
    Rezolvă min_w mean((E @ w)^2) + gamma * ||w - w_top4||^2 s.t. w >= 0, sum(w) = 1.
    """
    n, M = err_mat.shape
    mses = np.mean(err_mat ** 2, axis=0)
    top_idx = np.argsort(mses)[: min(top_k, M)]
    w_prior = np.zeros(M, dtype=float)
    w_prior[top_idx] = 1.0 / len(top_idx)

    var_scale = max(float(np.min(mses)), 1e-6)
    gamma = gamma_scale * var_scale

    def obj(w: np.ndarray) -> float:
        r = err_mat @ w
        return float(np.mean(r ** 2) + gamma * np.sum((w - w_prior) ** 2))

    def grad(w: np.ndarray) -> np.ndarray:
        r = err_mat @ w
        return (2.0 / n) * (err_mat.T @ r) + 2.0 * gamma * (w - w_prior)

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(M)},)
    bounds = [(0.0, 1.0)] * M
    res = minimize(obj, w_prior.copy(), jac=grad, method="SLSQP", bounds=bounds, constraints=cons, options={"ftol": 1e-10, "maxiter": 200})
    w_opt = np.clip(res.x if res.success else w_prior, 0.0, None)
    s = float(w_opt.sum())
    if s <= 1e-12:
        return w_prior
    return w_opt / s


def _trimmed_invmse_weights(err_mat: np.ndarray, top_k: int = 4) -> np.ndarray:
    _, M = err_mat.shape
    mses = np.mean(err_mat ** 2, axis=0)
    top_idx = np.argsort(mses)[: min(top_k, M)]
    w = np.zeros(M, dtype=float)
    inv = 1.0 / np.maximum(mses[top_idx], 1e-6)
    w[top_idx] = inv / inv.sum()
    return w


def _prior_weights(h: int, target: str = "") -> np.ndarray:
    w = np.zeros(len(BASE_POOL), dtype=float)
    if target in ("u_bim_sa", "u_anofm_sa_full"):
        names = ["AR_Benchmark", "SARIMAX_Policy"]
    elif h <= 6:
        names = ["SARIMAX_Policy", "AR_Benchmark", "BVAR_Minnesota"]
    else:
        names = ["BVAR_Minnesota", "HistGBDT_ML", "ExtraTrees_ML", "Ridge_ML"]
    for nm in names:
        w[BASE_POOL.index(nm)] = 1.0 / len(names)
    return w


def _build_cee_wage_anchor() -> pd.DataFrame:
    """
    Antrenează CEE_Pooled_Ridge pe întregul panel panel_cee_quarterly.parquet
    (RO + BG + PL + CZ + HU, 2007-Q1..2026-Q3) pentru h ∈ {1,2,4,8} trimestre
    și produce ancora lunară netezită 2026-11..2028-10 ajustată cu diferențialul
    mediu istoric (w_net_privat_total_pct - LCI_B_S_PCH_SM_SCA) pe 2018–2026.
    """
    pq = pd.read_parquet(PROC / "panel_cee_quarterly.parquet").copy()
    peers = ["RO", "BG", "PL", "CZ", "HU"]
    pq = pq[(pq["geo"].isin(peers)) & (pq["quarter"] >= "2007-Q1") & (pq["quarter"] <= "2026-Q3")].copy()
    pq = pq.sort_values(["geo", "quarter"])

    parts = []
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
        parts.append(f.reset_index())
    panel_q = pd.concat(parts, ignore_index=True)

    for g in peers:
        if g != "RO":
            panel_q[f"fe_{g}"] = (panel_q["geo"] == g).astype(float)

    base_feats = ["lci_yoy", "lci_lag1", "lci_lag4", "une_sa", "gdp_yoy", "ulc_yoy", "jvr"]
    fe_cols = [f"fe_{g}" for g in peers if g != "RO"]
    p_cols = base_feats + fe_cols

    ro_last_q = "2026-Q3"
    ro_row = panel_q[(panel_q["geo"] == "RO") & (panel_q["quarter"] == ro_last_q)]
    lci_pred_q: dict[int, float] = {}
    for hq in [1, 2, 4, 8]:
        ph = panel_q.copy().sort_values(["geo", "quarter"])
        ph["y_fut"] = ph.groupby("geo")["lci_yoy"].shift(-hq)
        tr = ph.dropna(subset=["y_fut", "lci_yoy"])
        med = tr[base_feats].median()
        Xtr = tr[p_cols].fillna(med).fillna(0.0).to_numpy(dtype=float)
        Xpr = ro_row[p_cols].fillna(med).fillna(0.0).to_numpy(dtype=float)
        sc = StandardScaler()
        reg = RidgeCV(alphas=np.logspace(-1, 3, 25)).fit(sc.fit_transform(Xtr), tr["y_fut"].to_numpy(dtype=float))
        lci_pred_q[hq] = float(reg.predict(sc.transform(Xpr))[0])

    # Interpolate quarterly steps h=1..8
    q_labels = ["2026-Q4", "2027-Q1", "2027-Q2", "2027-Q3", "2027-Q4", "2028-Q1", "2028-Q2", "2028-Q3"]
    hq_all = np.arange(1, 9)
    lci_interp = np.interp(hq_all, [1, 2, 4, 8], [lci_pred_q[1], lci_pred_q[2], lci_pred_q[4], lci_pred_q[8]])

    # Compute historical spread (w_net_yoy_privat_total_pct - LCI) on 2018-Q1..2026-Q3
    mp = pd.read_parquet(S2_PANEL).loc["2018-01":"2026-09"].copy()
    mp["quarter"] = [f"{idx[:4]}-Q{(int(idx[5:7]) - 1) // 3 + 1}" for idx in mp.index]
    wp_q = mp.groupby("quarter")["w_net_yoy_privat_total_pct"].mean()
    ro_lci_hist = panel_q[panel_q["geo"] == "RO"].set_index("quarter")["lci_yoy"]
    spread_s = (wp_q - ro_lci_hist).dropna()
    hist_spread = float(spread_s.median())  # robust median spread

    # Map quarterly anchors to monthly grid 2026-11..2028-10 (midpoint of each quarter)
    q_mid_h = np.array([1.5, 4.0, 7.0, 10.0, 13.0, 16.0, 19.0, 22.0])
    months_24 = [f"{(2026*12 + 10 + i)//12:04d}-{((2026*12 + 10 + i)%12)+1:02d}" for i in range(24)]
    h_24 = np.arange(1, 25, dtype=float)
    lci_m = np.interp(h_24, q_mid_h, lci_interp)
    wp_anchor_m = lci_m + hist_spread

    # Quarter mapping for saving informative columns
    q_map_m = [q_labels[min(int((i + 1) // 3), 7)] for i in range(24)]
    df_anc = pd.DataFrame({
        "month": months_24,
        "horizon": np.arange(1, 25),
        "quarter_ref": q_map_m,
        "cee_lci_yoy_anchor_pct": np.round(lci_m, 3),
        "hist_median_spread_priv_minus_lci_pp": round(hist_spread, 3),
        "cee_w_privat_yoy_anchor_pct": np.round(wp_anchor_m, 3),
    })
    df_anc.to_csv(OUT_DIR / "cee_wage_anchor_2026_2028.csv", index=False)
    print(f"SAVED cee_wage_anchor_2026_2028.csv | hist_spread={hist_spread:+.2f} pp | LCI h1Q={lci_pred_q[1]:.2f}%, h4Q={lci_pred_q[4]:.2f}%, h8Q={lci_pred_q[8]:.2f}%")
    return df_anc


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.read_parquet(S3_PREDS)

    ens_rows = []
    prod_w_rows = []
    eval_rows = []

    for target in ALL_TARGETS:
        # Parsimonious top_k=2 for near-unit-root I(1) unemployment rates; top_k=4 for cyclical wages/employment
        k_use = 2 if target in ("u_bim_sa", "u_anofm_sa_full") else 4
        sub_t = preds[preds["target"] == target]
        for h in HORIZONS:
            sub_th = sub_t[sub_t["horizon"] == h]
            piv_p = sub_th.pivot(index="origin_month", columns="model", values="y_pred").sort_index()
            meta = sub_th.groupby("origin_month").first()[["target_month", "y_origin", "y_true"]].sort_index()
            origins = list(piv_p.index)

            # Strictly causal OOS evaluation of Ensemble_Stacking_Causal & Ensemble_Trimmed_InvMSE_Causal
            for o_m in origins:
                y_true = float(meta.at[o_m, "y_true"])
                y0 = float(meta.at[o_m, "y_origin"])
                t_m = str(meta.at[o_m, "target_month"])
                p_cur = piv_p.loc[o_m, BASE_POOL].to_numpy(dtype=float)

                # Strictly realized history up to origin o_m
                real_mask = meta["target_month"] <= o_m
                if int(real_mask.sum()) >= 4:
                    E_hist = piv_p.loc[real_mask, BASE_POOL].to_numpy(dtype=float) - meta.loc[real_mask, "y_true"].to_numpy(dtype=float)[:, None]
                    w_stk = _solve_simplex_weights(E_hist, gamma_scale=0.25, top_k=k_use)
                    w_inv = _trimmed_invmse_weights(E_hist, top_k=k_use)
                else:
                    w_stk = _prior_weights(h, target)
                    w_inv = _prior_weights(h, target)

                ens_rows.append({"origin_month": o_m, "target_month": t_m, "horizon": h, "target": target, "model": "Ensemble_Stacking_Causal", "y_origin": y0, "y_true": y_true, "y_pred": float(p_cur @ w_stk)})
                ens_rows.append({"origin_month": o_m, "target_month": t_m, "horizon": h, "target": target, "model": "Ensemble_Trimmed_InvMSE_Causal", "y_origin": y0, "y_true": y_true, "y_pred": float(p_cur @ w_inv)})

            # Production frozen weights (fit on ALL realized OOS 2018..2026-10)
            E_all = piv_p[BASE_POOL].to_numpy(dtype=float) - meta["y_true"].to_numpy(dtype=float)[:, None]
            w_prod = _solve_simplex_weights(E_all, gamma_scale=0.25, top_k=4)
            # Final strict simplex guard
            w_prod = np.clip(w_prod, 0.0, None)
            w_prod /= w_prod.sum()
            for nm, wv in zip(BASE_POOL, w_prod):
                prod_w_rows.append({"target": target, "horizon": h, "model": nm, "weight": round(float(wv), 6)})

    df_ens = pd.DataFrame(ens_rows)
    # Build unified RO_LaborCast_Ensemble_Opt (choose better OOS method per target: Stacking vs Trimmed InvMSE)
    rw_sub = preds[preds["model"] == "Naive_RW"]
    et3_sub = preds[preds["model"] == "Ensemble_Top3_Causal"]

    # Determine winner per target across h=1..24
    opt_parts = []
    chosen_method = {}
    for target in ALL_TARGETS:
        s_stk = df_ens[(df_ens["target"] == target) & (df_ens["model"] == "Ensemble_Stacking_Causal")]
        s_inv = df_ens[(df_ens["target"] == target) & (df_ens["model"] == "Ensemble_Trimmed_InvMSE_Causal")]
        r_stk = float(np.mean([np.sqrt(np.mean((g["y_pred"] - g["y_true"]) ** 2)) for _, g in s_stk.groupby("horizon")]))
        r_inv = float(np.mean([np.sqrt(np.mean((g["y_pred"] - g["y_true"]) ** 2)) for _, g in s_inv.groupby("horizon")]))
        win_df = s_stk.copy() if r_stk <= r_inv else s_inv.copy()
        chosen_method[target] = "Stacking_SLSQP" if r_stk <= r_inv else "Trimmed_InvMSE"
        win_df["model"] = "RO_LaborCast_Ensemble_Opt"
        opt_parts.append(win_df)

    df_ens_all = pd.concat([df_ens] + opt_parts, ignore_index=True)
    df_ens_all.to_parquet(OUT_DIR / "ensemble_oos_predictions.parquet", index=False)

    # Also update production weights using the chosen method per target
    prod_w_final_rows = []
    for target in ALL_TARGETS:
        k_use = 2 if target in ("u_bim_sa", "u_anofm_sa_full") else 4
        sub_t = preds[preds["target"] == target]
        for h in HORIZONS:
            sub_th = sub_t[sub_t["horizon"] == h]
            piv_p = sub_th.pivot(index="origin_month", columns="model", values="y_pred").sort_index()
            meta = sub_th.groupby("origin_month").first()[["y_true"]].sort_index()
            E_all = piv_p[BASE_POOL].to_numpy(dtype=float) - meta["y_true"].to_numpy(dtype=float)[:, None]
            if chosen_method[target] == "Stacking_SLSQP":
                w_p = _solve_simplex_weights(E_all, gamma_scale=0.25, top_k=k_use)
            else:
                w_p = _trimmed_invmse_weights(E_all, top_k=k_use)
            w_p = np.clip(w_p, 0.0, None)
            w_p /= w_p.sum()
            for nm, wv in zip(BASE_POOL, w_p):
                prod_w_final_rows.append({
                    "target": target,
                    "horizon": h,
                    "method": chosen_method[target],
                    "model": nm,
                    "weight": round(float(wv), 6),
                })

    df_w = pd.DataFrame(prod_w_final_rows)
    df_w.to_csv(OUT_DIR / "ensemble_production_weights.csv", index=False)

    # Evaluate OOS metrics & DM tests comparing ensembles vs Naive_RW & Stage 3 Ensemble_Top3_Causal
    combined = pd.concat([preds[preds["model"].isin(["Naive_RW", "Ensemble_Top3_Causal"] + BASE_POOL)], df_ens_all], ignore_index=True)
    eval_models = ["Naive_RW", "Ensemble_Top3_Causal", "Ensemble_Stacking_Causal", "Ensemble_Trimmed_InvMSE_Causal", "RO_LaborCast_Ensemble_Opt"]
    for target in ALL_TARGETS:
        for h in HORIZONS:
            sub_th = combined[(combined["target"] == target) & (combined["horizon"] == h)]
            rw = sub_th[sub_th["model"] == "Naive_RW"].set_index("origin_month")
            rw_err = rw["y_pred"] - rw["y_true"]
            rw_rmse = float(np.sqrt(np.mean(rw_err ** 2)))
            for m in eval_models:
                mdf = sub_th[sub_th["model"] == m].set_index("origin_month").reindex(rw.index).dropna()
                e_m = (mdf["y_pred"] - mdf["y_true"]).to_numpy(dtype=float)
                rmse = float(np.sqrt(np.mean(e_m ** 2)))
                mae = float(np.mean(np.abs(e_m)))
                dm_s, p_two, p_bet = _dm_test_hln(e_m, rw_err.reindex(mdf.index).to_numpy(dtype=float), h) if m != "Naive_RW" else (np.nan, np.nan, np.nan)
                eval_rows.append({
                    "target": target,
                    "horizon": h,
                    "model": m,
                    "n_eval": int(len(mdf)),
                    "rmse": round(rmse, 4),
                    "mae": round(mae, 4),
                    "rrmse_vs_rw": round(rmse / rw_rmse, 4),
                    "dm_stat": dm_s,
                    "dm_pval_better": p_bet,
                    "beats_rw_05": bool(pd.notna(p_bet) and p_bet < 0.05),
                })

    df_eval = pd.DataFrame(eval_rows)
    df_eval.to_csv(OUT_DIR / "ensemble_oos_evaluation.csv", index=False)

    print("Chosen production method per target:", chosen_method)
    print("\nRO_LaborCast_Ensemble_Opt rRMSE vs Naive_RW:")
    opt_ev = df_eval[df_eval["model"] == "RO_LaborCast_Ensemble_Opt"].pivot(index="target", columns="horizon", values="rrmse_vs_rw")
    print(opt_ev.round(3).to_string())
    print("\nMean rRMSE (h=1..24) vs Naive_RW:")
    print(opt_ev.mean(axis=1).round(3).to_string())

    _build_cee_wage_anchor()
    print(f"\nSAVED Stage 4 ensemble artifacts in {OUT_DIR}")


if __name__ == "__main__":
    main()
