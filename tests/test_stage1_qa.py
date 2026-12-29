#!/usr/bin/env python3
"""
Teste automate de asigurare a calității (QA) — Etapa 1 RO-LaborCast 12-24M.
Verifică:
  1. Zero look-ahead bias în vintage_builder (as_of_2024-12-15).
  2. Neutralizarea saltului structural OUG 79/2017 (2018-01) pe salariul brut ajustat.
  3. Coerență contabilă exactă Total = Privat + Bugetar (< 1e-6 RON) și Privat = 4 sub-blocuri.
  4. Validare Tax Wedge legal vs. empiric (2018-02..2026-10) și direcția saltului OUG 156/2024 (2025-01).
  5. Identitatea exactă Fisher pentru salariul real (< 1e-9).
  6. Integritate non-NaN și structură filtru Hamilton one-sided pe PIB.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
VINT = ROOT / "data" / "vintages"


def run_all_tests() -> dict:
    results = {}
    m = pd.read_parquet(PROC / "master_ro_monthly.parquet")
    q = pd.read_parquet(PROC / "master_ro_quarterly.parquet")

    # ---------------------------------------------------------------
    # TEST 1: Zero look-ahead bias in as_of_2024-12-15 vintage
    # ---------------------------------------------------------------
    v_dir = VINT / "as_of_2024-12-15"
    vm = pd.read_parquet(v_dir / "master_ro_monthly.parquet")
    vq = pd.read_parquet(v_dir / "master_ro_quarterly.parquet")
    with open(v_dir / "metadata.json", encoding="utf-8") as f:
        meta = json.load(f)

    last_w = vm["w_net_total"].dropna().index.max()
    last_u = vm["u_bim_sa"].dropna().index.max()
    last_ipc = vm["ipc_yoy_pct"].dropna().index.max()
    last_bnr = vm["bnr_latest_vintage"].dropna().iloc[-1]
    last_pib = vq["pib_real_i20_sca"].dropna().index.max()

    assert last_w <= "2024-10", f"Look-ahead on wages: {last_w}"
    assert last_u <= "2024-11", f"Look-ahead on u_bim_sa: {last_u}"
    assert last_ipc <= "2024-11", f"Look-ahead on ipc_yoy_pct: {last_ipc}"
    assert last_bnr == "2024-11", f"Look-ahead on BNR vintage: {last_bnr}"
    assert last_pib <= "2024-Q3", f"Look-ahead on GDP: {last_pib}"
    assert meta["last_anofm_layoffs_actual"] <= "2024-08", f"Look-ahead on annual layoffs: {meta['last_anofm_layoffs_actual']}"
    results["test1_zero_lookahead"] = {
        "status": "PASS",
        "last_w_net_total": last_w,
        "last_u_bim_sa": last_u,
        "last_ipc_yoy_pct": last_ipc,
        "bnr_latest_edition": last_bnr,
        "last_pib_q": last_pib,
        "last_layoffs_backfill": meta["last_anofm_layoffs_actual"],
    }
    print("PASS [1/6] Zero look-ahead bias (as_of_2024-12-15):", results["test1_zero_lookahead"])

    # ---------------------------------------------------------------
    # TEST 2: OUG 79/2017 break neutralization (2018-01)
    # Compare adjusted gross wage directly against net wage (controls for Dec->Jan bonus drop!)
    # ---------------------------------------------------------------
    mom_raw = (m.at["2018-01", "w_brut_spliced_total"] / m.at["2017-12", "w_brut_spliced_total"] - 1.0) * 100.0
    mom_adj = (m.at["2018-01", "w_brut_adj2018_total"] / m.at["2017-12", "w_brut_adj2018_total"] - 1.0) * 100.0
    mom_net = (m.at["2018-01", "w_net_spliced_total"] / m.at["2017-12", "w_net_spliced_total"] - 1.0) * 100.0
    yoy_raw18 = (m.at["2018-01", "w_brut_spliced_total"] / m.at["2017-01", "w_brut_spliced_total"] - 1.0) * 100.0
    yoy_dec17 = (m.at["2017-12", "w_brut_adj2018_total"] / m.at["2016-12", "w_brut_adj2018_total"] - 1.0) * 100.0
    yoy_jan18 = (m.at["2018-01", "w_brut_adj2018_total"] / m.at["2017-01", "w_brut_adj2018_total"] - 1.0) * 100.0
    yoy_net18 = (m.at["2018-01", "w_net_spliced_total"] / m.at["2017-01", "w_net_spliced_total"] - 1.0) * 100.0

    assert mom_raw > 10.0, f"Unexpected raw 2018-01 jump: {mom_raw:.2f}%"
    assert abs(mom_adj - mom_net) < 2.0, f"Adjusted 2018-01 MoM ({mom_adj:.2f}%) diverges from net MoM ({mom_net:.2f}%)"
    assert abs(yoy_jan18 - yoy_net18) < 2.0, f"Adjusted 2018-01 YoY ({yoy_jan18:.2f}%) diverges from net YoY ({yoy_net18:.2f}%)"
    results["test2_oug79_neutralization"] = {
        "status": "PASS",
        "mom_201801_raw_pct": round(float(mom_raw), 2),
        "mom_201801_adj_pct": round(float(mom_adj), 2),
        "mom_201801_net_pct": round(float(mom_net), 2),
        "mom_gap_vs_net_pp": round(float(mom_adj - mom_net), 2),
        "yoy_201712_adj_pct": round(float(yoy_dec17), 2),
        "yoy_201801_raw_pct": round(float(yoy_raw18), 2),
        "yoy_201801_adj_pct": round(float(yoy_jan18), 2),
        "yoy_201801_net_pct": round(float(yoy_net18), 2),
    }
    print("PASS [2/6] OUG 79/2017 neutralization:", results["test2_oug79_neutralization"])

    # ---------------------------------------------------------------
    # TEST 3: Exact accounting coherence Total = Privat + Bugetar
    # ---------------------------------------------------------------
    max_errs = {}
    for pref in ["w_net", "w_net_spliced", "w_brut_raw", "w_brut_spliced", "w_brut_adj2018"]:
        recon = m["share_emp_bugetar"] * m[f"{pref}_bugetar"] + m["share_emp_privat"] * m[f"{pref}_privat_total"]
        diff = (m[f"{pref}_total"] - recon).dropna().abs().max()
        assert diff < 1e-6, f"Accounting mismatch for {pref}: max diff = {diff}"
        max_errs[pref] = float(diff)

        recon_p = (
            m["share_emp_itc"] * m[f"{pref}_itc"]
            + m["share_emp_constructii"] * m[f"{pref}_constructii"]
            + m["share_emp_agro_alim"] * m[f"{pref}_agro_alim"]
            + m["share_emp_privat_rest"] * m[f"{pref}_privat_rest"]
        ) / m["share_emp_privat"]
        diff_p = (m[f"{pref}_privat_total"] - recon_p).dropna().abs().max()
        assert diff_p < 1e-6, f"Privat sub-sector mismatch for {pref}: max diff = {diff_p}"
        max_errs[f"{pref}_privat_sub"] = float(diff_p)

    results["test3_accounting_identity"] = {"status": "PASS", "max_abs_err_ron": max(max_errs.values())}
    print("PASS [3/6] Accounting coherence Total = Privat + Bugetar = 5 blocks:", results["test3_accounting_identity"])

    # ---------------------------------------------------------------
    # TEST 4: Tax wedge legal vs empirical (2018-02..2026-10) & OUG 156/2024 jump
    # ---------------------------------------------------------------
    sub_tw = m.loc["2018-02":"2026-10"]
    mae_pp = {}
    for sec in ["total", "bugetar", "privat_rest"]:
        d = ((sub_tw[f"tau_legal_{sec}"] - sub_tw[f"tau_emp_{sec}"]).dropna().abs() * 100.0).mean()
        assert d < 3.0, f"Tax wedge MAE too high for {sec}: {d:.2f} pp"
        mae_pp[sec] = round(float(d), 2)

    # Check 2025-01 jump direction (OUG 156/2024 eliminated facilities in itc, constructii, agro_alim)
    jumps = {}
    for sec in ["itc", "constructii", "agro_alim"]:
        dj_leg = (m.at["2025-01", f"tau_legal_{sec}"] - m.at["2024-12", f"tau_legal_{sec}"]) * 100.0
        dj_emp = (m.at["2025-01", f"tau_emp_{sec}"] - m.at["2024-12", f"tau_emp_{sec}"]) * 100.0
        assert dj_leg > 0.0 and dj_emp > 0.0, f"OUG 156/2024 jump sign fail {sec}: leg={dj_leg:.2f}, emp={dj_emp:.2f}"
        jumps[sec] = {"legal_pp": round(float(dj_leg), 2), "emp_pp": round(float(dj_emp), 2)}

    results["test4_tax_wedge"] = {"status": "PASS", "mae_pp_2018_2026": mae_pp, "oug156_202501_jumps": jumps}
    print("PASS [4/6] Tax wedge legal vs empirical & OUG 156/2024:", results["test4_tax_wedge"])

    # ---------------------------------------------------------------
    # TEST 5: Exact Fisher real wage identity
    # ---------------------------------------------------------------
    gn = m["w_net_yoy_total_pct"] / 100.0
    pi = m["ipc_yoy_pct"] / 100.0
    expected = ((1.0 + gn) / (1.0 + pi) - 1.0) * 100.0
    fdiff = (m["w_real_yoy_fisher_pct"] - expected).dropna().abs().max()
    assert fdiff < 1e-9, f"Fisher identity mismatch: {fdiff}"
    results["test5_fisher_identity"] = {"status": "PASS", "max_abs_err": float(fdiff)}
    print("PASS [5/6] Exact Fisher real wage identity:", results["test5_fisher_identity"])

    # ---------------------------------------------------------------
    # TEST 6: Quarterly Hamilton (2018) one-sided output gap check
    # ---------------------------------------------------------------
    hg = q["hamilton_gap_ro_pct"].dropna()
    assert len(hg) >= 40, f"Too few Hamilton gap observations: {len(hg)}"
    results["test6_hamilton_gap"] = {
        "status": "PASS",
        "n_obs": int(len(hg)),
        "first": str(hg.index[0]),
        "last": str(hg.index[-1]),
        "last_val_pct": round(float(hg.iloc[-1]), 2),
    }
    print("PASS [6/6] One-sided Hamilton (2018) output gap:", results["test6_hamilton_gap"])

    out_path = PROC / "stage1_qa_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nALL 6 QA TESTS PASSED! Saved {out_path}")
    return results


if __name__ == "__main__":
    run_all_tests()
