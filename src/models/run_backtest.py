#!/usr/bin/env python3
"""
Etapa 3, Pasul 2 — Motorul de Backtest Expanding-Window (1–24M),
Ensemble_Top3_Causal, Audit Fisher Indirect vs. Direct și teste Diebold-Mariano
(cu corecția Harvey-Leybourne-Newbold 1997 și varianță HAC Newey-West).
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.model_families import (
    ALL_TARGETS,
    BASE_MODELS,
    fit_ar_benchmark,
    fit_bvar_minnesota,
    fit_sarimax_policy,
    predict_direct_all,
)

ROOT = Path(__file__).resolve().parents[2]
S2_PANEL = ROOT / "data" / "processed" / "stage2" / "stage2_monthly_panel.parquet"
CFG_PATH = ROOT / "configs" / "selected_features_stage3.yaml"
OUT_DIR = ROOT / "data" / "processed" / "stage3"

HORIZONS = [1, 3, 6, 12, 18, 24]
COVID_MONTHS = {"2020-03", "2020-04", "2020-05", "2020-06"}
DIRECT_MODELS = ["ARDL_Direct", "Phillips_Structural", "Ridge_ML", "ElasticNet_ML", "HistGBDT_ML", "ExtraTrees_ML"]


def _add_months(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    tot = y * 12 + (m - 1) + k
    return f"{tot // 12:04d}-{(tot % 12) + 1:02d}"


def _diff_months(ym_a: str, ym_b: str) -> int:
    """Returns ym_a - ym_b in months."""
    ya, ma = int(ym_a[:4]), int(ym_a[5:7])
    yb, mb = int(ym_b[:4]), int(ym_b[5:7])
    return (ya - yb) * 12 + (ma - mb)


def _dm_test_hln(e_model: np.ndarray, e_bench: np.ndarray, h: int) -> tuple[float, float, float]:
    """
    Diebold-Mariano test pe pierdere pătratică d_t = e_model^2 - e_bench^2
    cu varianță HAC Newey-West (lag = max(h-1, 1)) și corecție HLN (1997).
    dm_stat < 0 => modelul are eroare medie pătratică mai mică decât benchmark-ul.
    """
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
        w = 1.0 - lag / (L + 1.0)  # Bartlett / Newey-West kernel
        g_l = float(np.dot(dc[lag:], dc[:-lag]) / n)
        var_lr += 2.0 * w * g_l
    if var_lr <= 1e-14:
        return np.nan, np.nan, np.nan
    dm = d_mean / np.sqrt(var_lr / n)
    # Harvey-Leybourne-Newbold (1997) finite-sample factor
    hln_factor = np.sqrt(max((n + 1 - 2 * h + (h * (h - 1)) / n) / n, 1e-6))
    dm_hln = float(dm * hln_factor)
    df = max(n - 1, 1)
    p_two = float(2.0 * stats.t.sf(abs(dm_hln), df=df))
    p_better = float(stats.t.cdf(dm_hln, df=df))  # P(T <= dm_hln); small when dm_hln << 0
    return round(dm_hln, 4), round(p_two, 5), round(p_better, 5)


def _compute_metrics(df_grp: pd.DataFrame, rw_rmse: float, mase_scale: float) -> dict:
    yt = df_grp["y_true"].to_numpy(dtype=float)
    yp = df_grp["y_pred"].to_numpy(dtype=float)
    y0 = df_grp["y_origin"].to_numpy(dtype=float)
    err = yp - yt
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    denom = np.maximum(np.abs(yt) + np.abs(yp), 1e-6)
    smape = float(np.mean(200.0 * np.abs(err) / denom))
    mase = mae / mase_scale if mase_scale > 1e-9 else np.nan
    # Directional accuracy: sign(y_pred - y_origin) == sign(y_true - y_origin)
    act_dir = np.sign(yt - y0)
    pred_dir = np.sign(yp - y0)
    valid_d = act_dir != 0
    dir_acc = float(np.mean(pred_dir[valid_d] == act_dir[valid_d]) * 100.0) if np.any(valid_d) else np.nan
    return {
        "n_eval": int(len(df_grp)),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "smape": round(smape, 2),
        "mase": round(mase, 4) if pd.notna(mase) else np.nan,
        "dir_acc_pct": round(dir_acc, 1) if pd.notna(dir_acc) else np.nan,
        "rrmse_vs_rw": round(rmse / rw_rmse, 4) if rw_rmse > 1e-9 else np.nan,
    }


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(S2_PANEL).loc["2007-01":"2028-12"].copy()
    cfg = yaml.safe_load(CFG_PATH.read_text(encoding="utf-8"))

    # Quarterly expanding origins: 2018-01 .. 2026-07 (35 origins)
    origins = [
        f"{y:04d}-{m:02d}"
        for y in range(2018, 2027)
        for m in (1, 4, 7, 10)
        if f"{y:04d}-{m:02d}" <= "2026-07"
    ]
    last_real = "2026-10"
    print(f"Running Stage 3 backtest: {len(origins)} origins ({origins[0]}..{origins[-1]}), {len(ALL_TARGETS)} targets, {len(HORIZONS)} horizons, {len(BASE_MODELS)} base models")

    # Also track IPC forecasts (AR_IPC & BVAR_ipc & BNR 4Q expectations) for Fisher Indirect audit
    ipc_fc_store: dict[str, dict[str, dict[int, float]]] = {}
    records: list[dict] = []
    conv_stats = {"ar_fallback": 0, "ar_total": 0, "sarimax_fallback": 0, "sarimax_total": 0, "bvar_fallback": 0, "bvar_total": 0}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for oi, o_m in enumerate(origins):
            # 1. Iterative BVAR_Minnesota (estimated ONCE per origin)
            conv_stats["bvar_total"] += 1
            bvar_fc, bvar_fb = fit_bvar_minnesota(panel, o_m, max_h=24)
            if bvar_fb:
                conv_stats["bvar_fallback"] += 1

            # 2. AR(2) on IPC for Fisher indirect audit
            ipc_ar_fc, _ = fit_ar_benchmark(panel.loc[:o_m, "ipc_yoy_pct"], "w_net_yoy_privat_total_pct", max_h=24)
            ipc_fc_store[o_m] = {
                "AR_IPC": {h: float(ipc_ar_fc[h - 1]) for h in HORIZONS},
                "BVAR_IPC": {h: float(bvar_fc["ipc_yoy_pct"][h - 1]) if bvar_fc else float(ipc_ar_fc[h - 1]) for h in HORIZONS},
                "BNR_EXP": {h: float(panel.at[o_m, "bnr_exp_ipc_4q_ahead"]) if pd.notna(panel.at[o_m, "bnr_exp_ipc_4q_ahead"]) else float(panel.at[o_m, "ipc_yoy_pct"]) for h in HORIZONS},
            }

            for target in ALL_TARGETS:
                y0 = float(panel.at[o_m, target])
                # Iterative univariate models (ONCE per origin, target)
                conv_stats["ar_total"] += 1
                ar_fc, ar_fb = fit_ar_benchmark(panel.loc[:o_m, target], target, max_h=24)
                if ar_fb:
                    conv_stats["ar_fallback"] += 1

                conv_stats["sarimax_total"] += 1
                sx_fc, sx_fb = fit_sarimax_policy(panel, o_m, target, max_h=24)
                if sx_fb:
                    conv_stats["sarimax_fallback"] += 1

                for h in HORIZONS:
                    t_m = _add_months(o_m, h)
                    if t_m > last_real:
                        continue
                    y_true = panel.at[t_m, target] if t_m in panel.index else np.nan
                    if pd.isna(y_true):
                        continue
                    y_true = float(y_true)

                    base_preds = {
                        "Naive_RW": y0,
                        "AR_Benchmark": float(ar_fc[h - 1]),
                        "SARIMAX_Policy": float(sx_fc[h - 1]),
                        "BVAR_Minnesota": float(bvar_fc[target][h - 1]) if bvar_fc else y0,
                    }
                    for dm in DIRECT_MODELS:
                        base_preds[dm] = predict_direct_all(dm, panel, target, cfg, h, o_m)

                    for mname, ypred in base_preds.items():
                        records.append({
                            "origin_month": o_m,
                            "target_month": t_m,
                            "horizon": h,
                            "target": target,
                            "model": mname,
                            "y_origin": y0,
                            "y_true": y_true,
                            "y_pred": float(ypred),
                        })

            if (oi + 1) % 7 == 0 or (oi + 1) == len(origins):
                print(f"  completed origin {oi+1}/{len(origins)} ({o_m}) in {time.time()-t_start:.1f}s")

    df_base = pd.DataFrame(records)

    # 3. Build strictly causal Ensemble_Top3_Causal (ranks models ONLY on target_month <= origin_month)
    ens_records = []
    pool_models = [m for m in BASE_MODELS if m != "Naive_RW"]
    fallback_top3 = ["ARDL_Direct", "BVAR_Minnesota", "Ridge_ML"]

    for target in ALL_TARGETS:
        sub_t = df_base[df_base["target"] == target]
        for h in HORIZONS:
            sub_th = sub_t[sub_t["horizon"] == h]
            orig_list = sorted(sub_th["origin_month"].unique())
            for o_m in orig_list:
                # Strictly realized prior OOS predictions at origin o_m
                hist = sub_th[(sub_th["target_month"] <= o_m) & (sub_th["model"].isin(pool_models))]
                if len(hist["origin_month"].unique()) >= 4:
                    rmses = (
                        hist.assign(se=(hist["y_pred"] - hist["y_true"]) ** 2)
                        .groupby("model")["se"]
                        .mean()
                        .pow(0.5)
                        .sort_values()
                    )
                    top3 = rmses.head(3)
                    inv = 1.0 / np.maximum(top3.to_numpy(dtype=float), 1e-4)
                    weights = dict(zip(top3.index.tolist(), (inv / inv.sum()).tolist()))
                else:
                    weights = {m: 1.0 / 3.0 for m in fallback_top3}

                cur = sub_th[sub_th["origin_month"] == o_m].set_index("model")
                y_ens = sum(w * float(cur.at[m, "y_pred"]) for m, w in weights.items() if m in cur.index)
                ref = cur.iloc[0]
                ens_records.append({
                    "origin_month": o_m,
                    "target_month": str(ref["target_month"]),
                    "horizon": h,
                    "target": target,
                    "model": "Ensemble_Top3_Causal",
                    "y_origin": float(ref["y_origin"]),
                    "y_true": float(ref["y_true"]),
                    "y_pred": float(y_ens),
                })

    df_all = pd.concat([df_base, pd.DataFrame(ens_records)], ignore_index=True)
    df_all.to_parquet(OUT_DIR / "backtest_predictions.parquet", index=False)

    # 4. Compute metrics summary & Diebold-Mariano tests (Full OOS + Ex-COVID)
    metric_rows = []
    dm_rows = []
    all_models = BASE_MODELS + ["Ensemble_Top3_Causal"]

    for target in ALL_TARGETS:
        # In-sample naive RW MAE scale per horizon for MASE (computed on 2008-01..2017-12)
        y_is = panel.loc["2008-01":"2017-12", target].dropna()
        for h in HORIZONS:
            mase_scale = float((y_is - y_is.shift(h)).dropna().abs().mean())
            sub_th = df_all[(df_all["target"] == target) & (df_all["horizon"] == h)]
            if sub_th.empty:
                continue

            for sample_lbl, mask_fn in [
                ("full_oos", lambda d: d),
                ("ex_covid", lambda d: d[~d["target_month"].isin(COVID_MONTHS)]),
            ]:
                sdf = mask_fn(sub_th)
                rw_df = sdf[sdf["model"] == "Naive_RW"].set_index("origin_month")
                rw_rmse = float(np.sqrt(np.mean((rw_df["y_pred"] - rw_df["y_true"]) ** 2)))
                rw_err = rw_df["y_pred"] - rw_df["y_true"]

                for mname in all_models:
                    mdf = sdf[sdf["model"] == mname].set_index("origin_month").reindex(rw_df.index).dropna()
                    if mdf.empty:
                        continue
                    mets = _compute_metrics(mdf, rw_rmse, mase_scale)
                    metric_rows.append({
                        "target": target,
                        "horizon": h,
                        "sample": sample_lbl,
                        "model": mname,
                        **mets,
                    })
                    if mname != "Naive_RW":
                        e_m = (mdf["y_pred"] - mdf["y_true"]).to_numpy(dtype=float)
                        e_b = rw_err.reindex(mdf.index).to_numpy(dtype=float)
                        dm_s, p_two, p_bet = _dm_test_hln(e_m, e_b, h)
                        dm_rows.append({
                            "target": target,
                            "horizon": h,
                            "sample": sample_lbl,
                            "model": mname,
                            "n_eval": int(len(mdf)),
                            "dm_stat": dm_s,
                            "dm_pval_twosided": p_two,
                            "dm_pval_better": p_bet,
                            "beats_rw_05": bool(pd.notna(p_bet) and p_bet < 0.05),
                            "beats_rw_10": bool(pd.notna(p_bet) and p_bet < 0.10),
                        })

    df_met = pd.DataFrame(metric_rows)
    df_dm = pd.DataFrame(dm_rows)
    df_met.to_csv(OUT_DIR / "backtest_metrics_summary.csv", index=False)
    df_dm.to_csv(OUT_DIR / "diebold_mariano_tests.csv", index=False)

    # 5. Fisher Indirect vs. Direct Audit on w_real_yoy_fisher_pct
    fisher_rows = []
    for h in HORIZONS:
        real_df = df_all[(df_all["target"] == "w_real_yoy_fisher_pct") & (df_all["horizon"] == h)]
        rw_r = real_df[real_df["model"] == "Naive_RW"].set_index("origin_month")
        rw_rmse = float(np.sqrt(np.mean((rw_r["y_pred"] - rw_r["y_true"]) ** 2)))
        # Best direct model at horizon h
        sub_m = df_met[(df_met["target"] == "w_real_yoy_fisher_pct") & (df_met["horizon"] == h) & (df_met["sample"] == "full_oos")]
        best_direct_row = sub_m.sort_values("rmse").iloc[0]
        fisher_rows.append({
            "horizon": h,
            "method": f"Best_Direct ({best_direct_row['model']})",
            "kind": "direct",
            "n_eval": int(best_direct_row["n_eval"]),
            "rmse": float(best_direct_row["rmse"]),
            "mae": float(best_direct_row["mae"]),
            "rrmse_vs_rw": float(best_direct_row["rrmse_vs_rw"]),
        })
        fisher_rows.append({
            "horizon": h,
            "method": "Naive_RW",
            "kind": "benchmark",
            "n_eval": int(len(rw_r)),
            "rmse": round(rw_rmse, 4),
            "mae": round(float(np.mean(np.abs(rw_r["y_pred"] - rw_r["y_true"]))), 4),
            "rrmse_vs_rw": 1.0,
        })

        for w_model, pi_key in [
            ("ARDL_Direct", "AR_IPC"),
            ("ARDL_Direct", "BNR_EXP"),
            ("BVAR_Minnesota", "BVAR_IPC"),
            ("Ridge_ML", "AR_IPC"),
            ("Ensemble_Top3_Causal", "AR_IPC"),
        ]:
            wp = df_all[(df_all["target"] == "w_net_yoy_privat_total_pct") & (df_all["horizon"] == h) & (df_all["model"] == w_model)].set_index("origin_month")
            wb = df_all[(df_all["target"] == "w_net_yoy_bugetar_pct") & (df_all["horizon"] == h) & (df_all["model"] == w_model)].set_index("origin_month")
            common = rw_r.index.intersection(wp.index).intersection(wb.index)
            errs = []
            for o_m in common:
                sh_p = float(panel.at[o_m, "share_emp_privat"]) if pd.notna(panel.at[o_m, "share_emp_privat"]) else 0.77
                sh_b = float(panel.at[o_m, "share_emp_bugetar"]) if pd.notna(panel.at[o_m, "share_emp_bugetar"]) else 0.23
                wn_hat = sh_p * float(wp.at[o_m, "y_pred"]) + sh_b * float(wb.at[o_m, "y_pred"])
                pi_hat = ipc_fc_store[o_m][pi_key][h]
                wr_hat = ((1.0 + wn_hat / 100.0) / max(1.0 + pi_hat / 100.0, 0.5) - 1.0) * 100.0
                errs.append(wr_hat - float(rw_r.at[o_m, "y_true"]))
            ea = np.asarray(errs, dtype=float)
            rmse_f = float(np.sqrt(np.mean(ea ** 2)))
            fisher_rows.append({
                "horizon": h,
                "method": f"Fisher({w_model}+{pi_key})",
                "kind": "indirect_fisher",
                "n_eval": int(len(ea)),
                "rmse": round(rmse_f, 4),
                "mae": round(float(np.mean(np.abs(ea))), 4),
                "rrmse_vs_rw": round(rmse_f / rw_rmse, 4),
            })

    df_fish = pd.DataFrame(fisher_rows)
    df_fish.to_csv(OUT_DIR / "fisher_vs_direct_audit.csv", index=False)

    print(f"\nDONE in {time.time()-t_start:.1f}s | conv_stats={conv_stats}")
    print(f"SAVED backtest_predictions.parquet ({len(df_all)} rows), metrics ({len(df_met)}), dm ({len(df_dm)}), fisher ({len(df_fish)})")

    print("\n=== CHAMPIONS BY TARGET & HORIZON (full_oos RMSE / rRMSE vs RW) ===")
    fo = df_met[df_met["sample"] == "full_oos"]
    for t in ALL_TARGETS:
        line = []
        for h in HORIZONS:
            sh = fo[(fo["target"] == t) & (fo["horizon"] == h)].sort_values("rmse")
            if len(sh):
                b = sh.iloc[0]
                line.append(f"h{h}={b['model'].replace('_Direct','').replace('_Minnesota','').replace('_Structural','').replace('_Policy','').replace('_Causal','')}:{b['rrmse_vs_rw']:.2f}")
        print(f"  {t:28s}: " + " | ".join(line))


if __name__ == "__main__":
    main()
