#!/usr/bin/env python3
"""
Suita automată de asigurare a calității (QA) — Etapa 2 RO-LaborCast 12-24M.
Verifică:
  1. Zero coloane 100%-NaN, Kaitz ajustat 2018 fără salt artificial și aliniere trimestrială strict cauzală.
  2. Completitudine teste staționaritate ADF/KPSS (>= 40 serii, p-valori în [0,1]).
  3. Validitate corelații lead-lag (k >= 1) și cauzalitate Granger FDR (q_value în [0,1]).
  4. Completitudine diagnostic privat vs. bugetar și pass-through OUG 156/2024 (5 sectoare).
  5. Validitate configs/selected_features_stage3.yaml și max(VIF) < 10.0 pe fiecare set econometric_core.
  6. Existență și mărime (> 30 KB) pentru cele 4 figuri fig5..fig8.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
S2 = PROC / "stage2"
CFG = ROOT / "configs" / "selected_features_stage3.yaml"
FIG = ROOT / "reports" / "figures"


def run_all_tests() -> dict:
    results = {}
    panel = pd.read_parquet(S2 / "stage2_monthly_panel.parquet")
    q = pd.read_parquet(PROC / "master_ro_quarterly.parquet")

    # ---------------------------------------------------------------
    # TEST 1: No empty columns, Kaitz 2018-01 smoothness, causal Q->M
    # ---------------------------------------------------------------
    empty_cols = [c for c in panel.columns if panel[c].isna().all()]
    assert len(empty_cols) == 0, f"Found 100%-NaN columns: {empty_cols}"

    k_raw_jump = abs(float(panel.at["2018-01", "kaitz_general_lag1"] - panel.at["2017-12", "kaitz_general_lag1"]))
    k_adj_jump = abs(float(panel.at["2018-01", "kaitz_general_adj2018_lag1"] - panel.at["2017-12", "kaitz_general_adj2018_lag1"]))
    assert k_adj_jump < 0.08, f"Kaitz adj2018 2018-01 jump too large: {k_adj_jump:.4f}"

    q2_val = float(q.at["2026-Q2", "pib_real_yoy_pct"])
    q3_val = float(q.at["2026-Q3", "pib_real_yoy_pct"])
    m10_val = float(panel.at["2026-10", "q_pib_real_yoy_pct"])
    m11_val = float(panel.at["2026-11", "q_pib_real_yoy_pct"])
    assert abs(m10_val - q2_val) < 1e-9, f"Causal leakage at 2026-10: {m10_val} != {q2_val}"
    assert abs(m10_val - q3_val) > 1e-6, f"2026-10 wrongly equals 2026-Q3 ({q3_val})"
    assert abs(m11_val - q3_val) < 1e-9, f"2026-Q3 missing at 2026-11: {m11_val} != {q3_val}"

    results["test1_no_empty_or_leaked_columns"] = {
        "status": "PASS",
        "empty_cols_count": 0,
        "kaitz_201801_abs_jump_raw": round(k_raw_jump, 4),
        "kaitz_201801_abs_jump_adj2018": round(k_adj_jump, 4),
        "m_202610_equals_q2": True,
        "m_202611_equals_q3": True,
    }
    print("PASS [1/6] No empty / leaked columns:", results["test1_no_empty_or_leaked_columns"])

    # ---------------------------------------------------------------
    # TEST 2: Stationarity completeness
    # ---------------------------------------------------------------
    st = pd.read_csv(S2 / "stationarity_adf_kpss.csv")
    assert len(st) >= 40, f"Too few stationarity rows: {len(st)}"
    assert st["classification"].isna().sum() == 0, "NaN found in classification"
    for pcol in ["adf_c_p", "adf_ct_p", "kpss_c_p", "kpss_ct_p"]:
        vals = st[pcol].dropna()
        assert ((vals >= 0.0) & (vals <= 1.0)).all(), f"Out-of-range p-values in {pcol}"
    results["test2_stationarity_completeness"] = {
        "status": "PASS",
        "n_series": int(len(st)),
        "counts": st["classification"].value_counts().to_dict(),
    }
    print("PASS [2/6] Stationarity ADF/KPSS completeness:", results["test2_stationarity_completeness"])

    # ---------------------------------------------------------------
    # TEST 3: Granger and lead-lag validity
    # ---------------------------------------------------------------
    ll = pd.read_csv(S2 / "leadlag_correlations.csv")
    gr = pd.read_csv(S2 / "granger_causality_results.csv")
    assert (ll["best_lag_k"] >= 1).all() and (ll["best_lag_k_nocov"] >= 1).all(), "Non-causal lag found in leadlag"
    assert np.isfinite(ll["r_pearson_full"].to_numpy(dtype=float)).all(), "Non-finite correlation in leadlag"
    for qcol in ["q_fdr_min_p", "q_fdr_lag3", "q_fdr_lag6", "q_fdr_lag12"]:
        qv = gr[qcol].dropna()
        assert ((qv >= 0.0) & (qv <= 1.0)).all(), f"Out-of-range FDR q-values in {qcol}"
    results["test3_granger_and_leadlag_validity"] = {
        "status": "PASS",
        "leadlag_rows": int(len(ll)),
        "granger_rows": int(len(gr)),
        "granger_fdr_sig05": int(gr["sig_fdr_05"].sum()),
    }
    print("PASS [3/6] Granger FDR & lead-lag validity:", results["test3_granger_and_leadlag_validity"])

    # ---------------------------------------------------------------
    # TEST 4: Private vs. public diagnostics & OUG 156/2024
    # ---------------------------------------------------------------
    pp = json.loads((S2 / "private_vs_public_diagnostics.json").read_text(encoding="utf-8"))
    pt = pd.read_csv(S2 / "sectoral_passthrough_oug156.csv")
    r2_priv = float(pp["structural_eq_private_base"]["r2"])
    r2_pub = float(pp["structural_eq_public_base"]["r2"])
    assert np.isfinite(r2_priv) and np.isfinite(r2_pub), "Non-finite R2 in private/public eqs"
    exp_secs = {"itc", "constructii", "agro_alim", "privat_rest", "bugetar"}
    assert set(pt["sector"]) == exp_secs, f"Missing sectors in OUG 156 table: {set(pt['sector'])}"
    results["test4_private_vs_public_diagnostics"] = {
        "status": "PASS",
        "r2_private_base": r2_priv,
        "r2_public_base": r2_pub,
        "r2_adj_private_base": float(pp["structural_eq_private_base"]["r2_adj"]),
        "r2_adj_public_base": float(pp["structural_eq_public_base"]["r2_adj"]),
        "sectors_audited": sorted(pt["sector"].tolist()),
    }
    print("PASS [4/6] Private vs. public diagnostics:", results["test4_private_vs_public_diagnostics"])

    # ---------------------------------------------------------------
    # TEST 5: VIF < 10.0 and frozen Stage 3 YAML validity
    # ---------------------------------------------------------------
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    vif_df = pd.read_csv(S2 / "vif_audit.csv")
    panel_cols = set(panel.columns)
    max_vifs = {}
    for target, spec in cfg["targets"].items():
        ec = spec["econometric_core"]
        ml = spec["ml_extended"]
        assert all(c in panel_cols for c in ec), f"Missing core feature for {target}"
        assert all(c in panel_cols for c in ml), f"Missing ML feature for {target}"
        tv = float(vif_df[vif_df["target"] == target]["vif"].max())
        assert tv < 10.0, f"VIF >= 10 for {target}: {tv:.3f}"
        max_vifs[target] = round(tv, 2)
    for k in ["modern_nowcast_overlay", "known_future_policy"]:
        assert all(c in panel_cols for c in cfg[k]), f"Missing column in {k}"
    results["test5_vif_and_frozen_config"] = {
        "status": "PASS",
        "n_targets": int(len(cfg["targets"])),
        "max_vif_by_target": max_vifs,
    }
    print("PASS [5/6] VIF < 10 & frozen YAML valid:", results["test5_vif_and_frozen_config"])

    # ---------------------------------------------------------------
    # TEST 6: Figures exist and > 30 KB
    # ---------------------------------------------------------------
    expected_figs = [
        "fig5_leadlag_heatmap_economie.png",
        "fig6_privat_vs_bugetar_spillover.png",
        "fig7_curbe_okun_beveridge_phillips.png",
        "fig8_feature_importance_si_vif.png",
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

    out_path = S2 / "stage2_qa_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 6 STAGE 2 QA TESTS PASSED! Saved {out_path}")
    return results


if __name__ == "__main__":
    run_all_tests()
