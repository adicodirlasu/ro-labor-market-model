#!/usr/bin/env python3
"""
Etapa 4, Pasul 2 — Intervale de predicție Conformal Prediction (50% / 80% / 95%)
și audit strict cauzal de acoperire OOS (cu scor Winkler / Interval Score).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S4 = ROOT / "data" / "processed" / "stage4"

ALL_TARGETS = [
    "u_bim_sa",
    "u_anofm_sa_full",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "w_real_yoy_fisher_pct",
]
ANCHOR_H = [1, 3, 6, 12, 18, 24]
LEVELS = [(50, 0.50), (80, 0.20), (95, 0.05)]


def _conformal_q(abs_errs: np.ndarray, alpha: float) -> float:
    n = len(abs_errs)
    if n == 0:
        return 0.0
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    k = min(max(k, 1), n)
    return float(np.sort(abs_errs)[k - 1])


def _winkler_score(y_true: float, lo: float, hi: float, alpha: float) -> float:
    width = hi - lo
    if y_true < lo:
        return width + (2.0 / alpha) * (lo - y_true)
    if y_true > hi:
        return width + (2.0 / alpha) * (y_true - hi)
    return width


def main() -> None:
    ens = pd.read_parquet(S4 / "ensemble_oos_predictions.parquet")
    opt = ens[ens["model"] == "RO_LaborCast_Ensemble_Opt"].copy()

    cov_rows = []
    q_anchor_rows = []

    for target in ALL_TARGETS:
        sub_t = opt[opt["target"] == target]
        # 1. Strictly causal OOS coverage audit
        for h in ANCHOR_H:
            sh = sub_t[sub_t["horizon"] == h].sort_values("origin_month")
            for pct, alpha in LEVELS:
                covered = []
                widths = []
                winklers = []
                for _, row in sh.iterrows():
                    o_m = str(row["origin_month"])
                    hist = sh[sh["target_month"] <= o_m]
                    if len(hist) < 8:
                        continue
                    abs_e = np.abs((hist["y_true"] - hist["y_pred"]).to_numpy(dtype=float))
                    q_val = _conformal_q(abs_e, alpha)
                    lo = float(row["y_pred"]) - q_val
                    hi = float(row["y_pred"]) + q_val
                    yt = float(row["y_true"])
                    covered.append(1.0 if (lo <= yt <= hi) else 0.0)
                    widths.append(2.0 * q_val)
                    winklers.append(_winkler_score(yt, lo, hi, alpha))
                cov_rows.append({
                    "target": target,
                    "horizon": h,
                    "nominal_pct": pct,
                    "n_eval": int(len(covered)),
                    "empirical_coverage_pct": round(float(np.mean(covered) * 100.0), 1) if covered else np.nan,
                    "coverage_gap_pp": round(float(np.mean(covered) * 100.0 - pct), 1) if covered else np.nan,
                    "mean_width": round(float(np.mean(widths)), 3) if widths else np.nan,
                    "mean_winkler": round(float(np.mean(winklers)), 3) if winklers else np.nan,
                })

        # 2. Production conformal quantiles at anchor horizons (monotone non-decreasing in h & level)
        q_raw = {pct: [] for pct, _ in LEVELS}
        asym_raw = {p: [] for p in ["p025", "p10", "p25", "p75", "p90", "p975"]}
        for h in ANCHOR_H:
            sh = sub_t[sub_t["horizon"] == h]
            errs = (sh["y_true"] - sh["y_pred"]).to_numpy(dtype=float)
            abs_e = np.abs(errs)
            for pct, alpha in LEVELS:
                q_raw[pct].append(_conformal_q(abs_e, alpha))
            asym_raw["p025"].append(float(np.quantile(errs, 0.025)))
            asym_raw["p10"].append(float(np.quantile(errs, 0.10)))
            asym_raw["p25"].append(float(np.quantile(errs, 0.25)))
            asym_raw["p75"].append(float(np.quantile(errs, 0.75)))
            asym_raw["p90"].append(float(np.quantile(errs, 0.90)))
            asym_raw["p975"].append(float(np.quantile(errs, 0.975)))

        # Enforce monotonicity with horizon & nesting q50 <= q80 <= q95
        q50 = np.maximum.accumulate(q_raw[50])
        q80 = np.maximum(np.maximum.accumulate(q_raw[80]), q50)
        q95 = np.maximum(np.maximum.accumulate(q_raw[95]), q80)

        # Interpolate cleanly to all h = 1..24
        h_all = np.arange(1, 25, dtype=float)
        q50_m = np.interp(h_all, ANCHOR_H, q50)
        q80_m = np.interp(h_all, ANCHOR_H, q80)
        q95_m = np.interp(h_all, ANCHOR_H, q95)
        # Re-assert strict ordering after interpolation
        q80_m = np.maximum(q80_m, q50_m)
        q95_m = np.maximum(q95_m, q80_m)

        asym_m = {k: np.interp(h_all, ANCHOR_H, v) for k, v in asym_raw.items()}
        for i, h in enumerate(range(1, 25)):
            q_anchor_rows.append({
                "target": target,
                "horizon": h,
                "q50_sym": round(float(q50_m[i]), 4),
                "q80_sym": round(float(q80_m[i]), 4),
                "q95_sym": round(float(q95_m[i]), 4),
                "err_p025": round(float(asym_m["p025"][i]), 4),
                "err_p10": round(float(asym_m["p10"][i]), 4),
                "err_p25": round(float(asym_m["p25"][i]), 4),
                "err_p75": round(float(asym_m["p75"][i]), 4),
                "err_p90": round(float(asym_m["p90"][i]), 4),
                "err_p975": round(float(asym_m["p975"][i]), 4),
            })

    df_cov = pd.DataFrame(cov_rows)
    df_q = pd.DataFrame(q_anchor_rows)
    df_cov.to_csv(S4 / "conformal_coverage_audit.csv", index=False)
    df_q.to_csv(S4 / "conformal_quantiles_by_horizon.csv", index=False)

    print(f"SAVED conformal_coverage_audit.csv ({len(df_cov)} rows), conformal_quantiles_by_horizon.csv ({len(df_q)} rows)")
    print("\nMean Empirical Coverage (%) across horizons vs nominal:")
    print(df_cov.groupby("nominal_pct")["empirical_coverage_pct"].mean().round(1).to_string())


if __name__ == "__main__":
    main()
