#!/usr/bin/env python3
"""
Suita automată de asigurare a calității (QA) — Etapa 3 RO-LaborCast 12-24M.
Verifică:
  1. Completitudine și zero leakage temporal (target_month - origin_month == horizon) în backtest_predictions.parquet.
  2. Validitate metrici (RMSE/MAE/MASE/rRMSE finite > 0) și p-valori Diebold-Mariano în [0, 1].
  3. Cel puțin 5 din 6 ținte bat Naive_RW (mean rRMSE < 1.0 pe h ∈ {1, 3, 6, 12}).
  4. Integritate vintage ragged-edge (as_of_2024-12-15, as_of_2025-12-15) și preview live 24 luni (2026-11..2028-10).
  5. Validitate audituri Fisher indirect vs. direct și CEE panel pooling.
  6. Existență și mărime (> 30 KB) pentru fig9..fig12.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S3 = ROOT / "data" / "processed" / "stage3"
FIG = ROOT / "reports" / "figures"


def _diff_months(a: str, b: str) -> int:
    return (int(a[:4]) - int(b[:4])) * 12 + (int(a[5:7]) - int(b[5:7]))


def run_all_tests() -> dict:
    results = {}

    # ---------------------------------------------------------------
    # TEST 1: Backtest completeness & strict zero-leakage horizon alignment
    # ---------------------------------------------------------------
    preds = pd.read_parquet(S3 / "backtest_predictions.parquet")
    assert preds["target"].nunique() == 6, f"Expected 6 targets, got {preds['target'].nunique()}"
    assert sorted(preds["horizon"].unique().tolist()) == [1, 3, 6, 12, 18, 24], "Missing horizons"
    assert preds["model"].nunique() >= 10, f"Expected >=10 models, got {preds['model'].nunique()}"
    assert np.isfinite(preds["y_pred"].to_numpy(dtype=float)).all(), "Non-finite y_pred found"
    assert preds["y_pred"].isna().sum() == 0, "NaN y_pred found"

    diffs = [_diff_months(t, o) for t, o in zip(preds["target_month"], preds["origin_month"])]
    assert np.array_equal(np.asarray(diffs), preds["horizon"].to_numpy(dtype=int)), "Horizon mismatch detected!"

    results["test1_backtest_completeness_and_zero_leakage"] = {
        "status": "PASS",
        "rows": int(len(preds)),
        "n_targets": int(preds["target"].nunique()),
        "n_models": int(preds["model"].nunique()),
        "n_origins": int(preds["origin_month"].nunique()),
    }
    print("PASS [1/6] Backtest completeness & zero-leakage:", results["test1_backtest_completeness_and_zero_leakage"])

    # ---------------------------------------------------------------
    # TEST 2: Metrics summary & Diebold-Mariano validity
    # ---------------------------------------------------------------
    met = pd.read_csv(S3 / "backtest_metrics_summary.csv")
    dm = pd.read_csv(S3 / "diebold_mariano_tests.csv")
    for col in ["rmse", "mae", "rrmse_vs_rw"]:
        vals = met[col].dropna()
        assert np.isfinite(vals).all() and (vals >= 0).all(), f"Invalid metric values in {col}"
    for pcol in ["dm_pval_twosided", "dm_pval_better"]:
        vals = dm[pcol].dropna()
        assert ((vals >= 0.0) & (vals <= 1.0)).all(), f"Out-of-range DM p-values in {pcol}"
    results["test2_metrics_and_dm_tests"] = {
        "status": "PASS",
        "metrics_rows": int(len(met)),
        "dm_rows": int(len(dm)),
        "dm_beats_rw_05_full_oos": int(dm[dm["sample"] == "full_oos"]["beats_rw_05"].sum()),
    }
    print("PASS [2/6] Metrics & DM validity:", results["test2_metrics_and_dm_tests"])

    # ---------------------------------------------------------------
    # TEST 3: Forecast skill beats Naive_RW on >= 5/6 targets (mean rRMSE h=1,3,6,12 < 1.0)
    # ---------------------------------------------------------------
    fo = met[(met["sample"] == "full_oos") & (met["horizon"].isin([1, 3, 6, 12])) & (met["model"] != "Naive_RW")]
    best_by_target = {}
    n_beat = 0
    for t, grp in fo.groupby("target"):
        mean_r = grp.groupby("model")["rrmse_vs_rw"].mean().sort_values()
        bm = str(mean_r.index[0])
        bv = float(mean_r.iloc[0])
        best_by_target[t] = {"best_model": bm, "mean_rrmse_1_12m": round(bv, 4)}
        if bv < 1.0:
            n_beat += 1
    assert n_beat >= 5, f"Only {n_beat}/6 targets beat Naive_RW: {best_by_target}"
    results["test3_skill_beats_naive"] = {"status": "PASS", "n_targets_beat_rw": n_beat, "best_by_target": best_by_target}
    print("PASS [3/6] Skill beats Naive_RW:", results["test3_skill_beats_naive"])

    # ---------------------------------------------------------------
    # TEST 4: Ragged-edge vintage integrity & live 24M preview
    # ---------------------------------------------------------------
    vr = pd.read_csv(S3 / "vintage_backtest_results.csv")
    live = pd.read_csv(S3 / "live_preview_forecasts_2026_2028.csv")
    assert {"as_of_2024-12-15", "as_of_2025-12-15"}.issubset(set(vr["vintage"])), "Missing realized vintages"
    assert np.isfinite(vr["rmse_all"].to_numpy(dtype=float)).all(), "Non-finite vintage RMSE"
    assert len(live) == 24, f"Expected 24 live months, got {len(live)}"
    assert str(live["month"].iloc[0]) == "2026-11" and str(live["month"].iloc[-1]) == "2028-10", "Unexpected live preview range"
    num_cols = [c for c in live.columns if c != "month"]
    assert np.isfinite(live[num_cols].to_numpy(dtype=float)).all(), "Non-finite live preview values"
    results["test4_ragged_edge_vintage_integrity"] = {
        "status": "PASS",
        "vintage_eval_rows": int(len(vr)),
        "live_months": int(len(live)),
        "live_range": f"{live['month'].iloc[0]}..{live['month'].iloc[-1]}",
    }
    print("PASS [4/6] Ragged-edge vintage integrity:", results["test4_ragged_edge_vintage_integrity"])

    # ---------------------------------------------------------------
    # TEST 5: Fisher & CEE pooling audits valid
    # ---------------------------------------------------------------
    fish = pd.read_csv(S3 / "fisher_vs_direct_audit.csv")
    cee = json.loads((S3 / "cee_panel_pooling_audit.json").read_text(encoding="utf-8"))
    assert len(fish) >= 24 and np.isfinite(fish["rmse"].to_numpy(dtype=float)).all(), "Invalid Fisher audit"
    assert len(cee["horizons"]) == 4, "Expected 4 horizons in CEE pooling audit"
    results["test5_fisher_and_cee_verdicts"] = {
        "status": "PASS",
        "fisher_rows": int(len(fish)),
        "cee_verdict": cee["verdict"],
    }
    print("PASS [5/6] Fisher & CEE audits:", results["test5_fisher_and_cee_verdicts"])

    # ---------------------------------------------------------------
    # TEST 6: Figures exist and > 30 KB
    # ---------------------------------------------------------------
    expected_figs = [
        "fig9_backtest_rrmse_heatmap.png",
        "fig10_forecast_paths_oos_2024_2026.png",
        "fig11_econometric_vs_ml_horizon_profile.png",
        "fig12_fisher_indirect_vs_direct_and_cee.png",
    ]
    sizes = {}
    for fn in expected_figs:
        fp = FIG / fn
        assert fp.exists(), f"Missing figure: {fp}"
        sz = fp.stat().st_size
        assert sz > 30_000, f"Figure too small ({sz} bytes): {fp}"
        sizes[fn] = int(sz)
    results["test6_figures_generated"] = {"status": "PASS", "sizes_bytes": sizes}
    print("PASS [6/6] Figures generated (>30 KB):", results["test6_figures_generated"])

    out_path = S3 / "stage3_qa_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 6 STAGE 3 QA TESTS PASSED! Saved {out_path}")
    return results


if __name__ == "__main__":
    run_all_tests()
