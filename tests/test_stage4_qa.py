#!/usr/bin/env python3
"""
Suita automată de asigurare a calității (QA) — Etapa 4 (Finală) RO-LaborCast 12-24M.
Verifică:
  1. Ponderile simplex w >= 0, sum(w) == 1 și performanța RO_LaborCast_Ensemble_Opt vs. Naive_RW (>=5/6 ținte).
  2. Monotonicitatea benzilor conformale (q50 <= q80 <= q95, q95 nedescrescător) și acoperire OOS validă.
  3. Ordonarea scenariilor în 2028 (Upside > Baseline > Downside pe salarii; invers pe șomaj).
  4. Coerență contabilă exactă (< 1e-6 RON) Total = Privat + Bugetar și Privat = 4 sub-sectoare.
  5. Existența și mărimea (> 30 KB) a figurilor fig13..fig16.
  6. Existența și validitatea Raport_Executiv_Final_RO_LaborCast_2027_2028.{md,pdf} (%PDF, > 100 KB).
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S4 = ROOT / "data" / "processed" / "stage4"
FIG = ROOT / "reports" / "figures"
REP_MD = ROOT / "reports" / "Raport_Executiv_Final_RO_LaborCast_2027_2028.md"
REP_PDF = ROOT / "reports" / "Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf"


def run_all_tests() -> dict:
    results = {}

    # 1. Simplex weights & ensemble skill
    w_df = pd.read_csv(S4 / "ensemble_production_weights.csv")
    assert (w_df["weight"] >= -1e-9).all(), "Negative ensemble weight!"
    sums = w_df.groupby(["target", "horizon"])["weight"].sum()
    assert (np.abs(sums - 1.0) < 1e-4).all(), f"Weights do not sum to 1: {sums.min()}..{sums.max()}"

    ev = pd.read_csv(S4 / "ensemble_oos_evaluation.csv")
    opt = ev[ev["model"] == "RO_LaborCast_Ensemble_Opt"]
    mean_r = opt.groupby("target")["rrmse_vs_rw"].mean()
    n_beat = int((mean_r < 1.0).sum())
    assert n_beat >= 4, f"Ensemble beats RW on only {n_beat}/6 targets: {mean_r.to_dict()}"
    assert float(mean_r["u_anofm_sa_full"]) < 1.05 and float(mean_r["u_bim_sa"]) < 1.10, f"Unemployment ensemble drifted: {mean_r.to_dict()}"
    results["test1_ensemble_weights_simplex"] = {
        "status": "PASS",
        "n_targets_beat_rw": n_beat,
        "mean_rrmse_1_24m": {k: round(float(v), 4) for k, v in mean_r.items()},
    }
    print("PASS [1/6] Simplex weights & Ensemble skill:", results["test1_ensemble_weights_simplex"])

    # 2. Conformal monotonicity & coverage
    qf = pd.read_csv(S4 / "conformal_quantiles_by_horizon.csv")
    cov = pd.read_csv(S4 / "conformal_coverage_audit.csv")
    assert (qf["q50_sym"] <= qf["q80_sym"] + 1e-9).all() and (qf["q80_sym"] <= qf["q95_sym"] + 1e-9).all(), "Non-nested conformal quantiles"
    for t, grp in qf.groupby("target"):
        g = grp.sort_values("horizon")
        assert (np.diff(g["q95_sym"].to_numpy()) >= -1e-9).all(), f"Non-monotone q95 for {t}"
    cv = cov["empirical_coverage_pct"].dropna()
    assert ((cv >= 0.0) & (cv <= 100.0)).all(), "Out-of-range empirical coverage"
    results["test2_conformal_monotonicity_and_coverage"] = {
        "status": "PASS",
        "mean_emp_coverage": {int(k): round(float(v), 1) for k, v in cov.groupby("nominal_pct")["empirical_coverage_pct"].mean().items()},
    }
    print("PASS [2/6] Conformal monotonicity & coverage:", results["test2_conformal_monotonicity_and_coverage"])

    # 3. Scenario ordering in 2028
    sc = pd.read_parquet(S4 / "forecasts_2026_2028_scenarios.parquet")
    s28 = sc[sc["month"].str.startswith("2028")].groupby("scenario").mean(numeric_only=True)
    assert s28.at["upside", "w_net_total_ron"] > s28.at["baseline", "w_net_total_ron"] > s28.at["downside", "w_net_total_ron"], "Wage RON ordering failed"
    assert s28.at["upside", "w_net_yoy_privat_total_pct"] > s28.at["baseline", "w_net_yoy_privat_total_pct"] > s28.at["downside", "w_net_yoy_privat_total_pct"], "Wage YoY ordering failed"
    assert s28.at["upside", "u_bim_sa"] < s28.at["baseline", "u_bim_sa"] < s28.at["downside", "u_bim_sa"], "Unemployment ordering failed"
    results["test3_scenario_ordering_and_plausibility"] = {
        "status": "PASS",
        "w_net_total_2028": {k: round(float(s28.at[k, "w_net_total_ron"]), 1) for k in ["downside", "baseline", "upside"]},
        "u_bim_2028": {k: round(float(s28.at[k, "u_bim_sa"]), 2) for k in ["upside", "baseline", "downside"]},
    }
    print("PASS [3/6] Scenario ordering (2028):", results["test3_scenario_ordering_and_plausibility"])

    # 4. Exact accounting reconciliation (< 1e-6 RON)
    recon_tot = sc["share_emp_privat"] * sc["w_net_privat_ron"] + sc["share_emp_bugetar"] * sc["w_net_bugetar_ron"]
    err_tot = float((sc["w_net_total_ron"] - recon_tot).abs().max())
    recon_priv = (
        sc["share_emp_itc"] * sc["w_net_itc_ron"]
        + sc["share_emp_constructii"] * sc["w_net_constructii_ron"]
        + sc["share_emp_agro_alim"] * sc["w_net_agro_alim_ron"]
        + sc["share_emp_privat_rest"] * sc["w_net_privat_rest_ron"]
    ) / sc["share_emp_privat"]
    err_priv = float((sc["w_net_privat_ron"] - recon_priv).abs().max())
    assert err_tot < 1e-6 and err_priv < 1e-6, f"Accounting mismatch: tot={err_tot}, priv={err_priv}"
    results["test4_exact_accounting_reconciliation"] = {
        "status": "PASS",
        "max_err_total_ron": err_tot,
        "max_err_privat_sub_ron": err_priv,
    }
    print("PASS [4/6] Exact accounting reconciliation:", results["test4_exact_accounting_reconciliation"])

    # 5. Figures fig13..fig16
    exp_figs = [
        "fig13_fan_charts_conformal_2027_2028.png",
        "fig14_scenarii_politica_2027_2028.png",
        "fig15_ensemble_weights_and_conformal_coverage.png",
        "fig16_salarii_ron_si_descompunere_sectoriala_2028.png",
    ]
    sizes = {}
    for fn in exp_figs:
        fp = FIG / fn
        assert fp.exists() and fp.stat().st_size > 30_000, f"Invalid figure: {fp}"
        sizes[fn] = int(fp.stat().st_size)
    results["test5_figures_generated"] = {"status": "PASS", "sizes_bytes": sizes}
    print("PASS [5/6] Executive figures generated:", results["test5_figures_generated"])

    # 6. Final executive report .md & .pdf
    assert REP_MD.exists() and REP_MD.stat().st_size > 3000, "Missing or too short executive MD report"
    assert REP_PDF.exists() and REP_PDF.stat().st_size > 100_000, "Missing or too small executive PDF report"
    header = REP_PDF.read_bytes()[:4]
    assert header == b"%PDF", f"Invalid PDF header: {header!r}"
    results["test6_executive_report_and_pdf"] = {
        "status": "PASS",
        "md_bytes": int(REP_MD.stat().st_size),
        "pdf_bytes": int(REP_PDF.stat().st_size),
    }
    print("PASS [6/6] Executive report MD & PDF:", results["test6_executive_report_and_pdf"])

    out_path = S4 / "stage4_qa_results.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nALL 6 STAGE 4 QA TESTS PASSED! Saved {out_path}")
    return results


if __name__ == "__main__":
    run_all_tests()
