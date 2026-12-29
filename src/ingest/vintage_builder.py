#!/usr/bin/env python3
"""
Motorul Ragged-Edge / Vintage Builder pentru RO-LaborCast 12-24M.
Garantează zero look-ahead bias:
  - Pentru o dată de referință `as_of_date` (YYYY-MM-DD), maschează cu NaN
    orice observație a lunii/trimestrului pentru care:
        end_of_period + pub_lag_days > as_of_date
    (exceptând variabilele `is_known_future: true` deja legiferate).
  - Re-mapează așteptările BNR strict la ultima ediție <= as_of_date[:7].
  - Recalculează `u_anofm_sa_onesided` și `hamilton_gap_ro_pct_onesided`
    STRICT pe datele rămase vizibile după mascare!
"""
from __future__ import annotations

import calendar
import datetime as dt
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.ingest.build_master_store import lookup_pub_lag, build_bnr_asof_monthly
from src.preprocess.structural_breaks import stl_one_sided, hamilton_filter_one_sided

STAGED = ROOT / "data" / "raw_staged"
PROC = ROOT / "data" / "processed"
CFG = ROOT / "configs"
VINTAGES_DIR = ROOT / "data" / "vintages"


def end_of_month(ym: str) -> dt.date:
    y, m = int(ym[:4]), int(ym[5:7])
    last_day = calendar.monthrange(y, m)[1]
    return dt.date(y, m, last_day)


def end_of_quarter(yq: str) -> dt.date:
    y = int(yq[:4])
    q = int(yq[-1])
    m = q * 3
    return dt.date(y, m, calendar.monthrange(y, m)[1])


def build_vintage_snapshot(as_of_date: str, out_dir: Path | None = None) -> dict:
    as_of = dt.date.fromisoformat(as_of_date)
    as_of_ym = as_of_date[:7]

    with open(CFG / "data_sources.yaml", encoding="utf-8") as f:
        ds_cfg = yaml.safe_load(f)

    m_full = pd.read_parquet(PROC / "master_ro_monthly.parquet")
    q_full = pd.read_parquet(PROC / "master_ro_quarterly.parquet")

    m_v = m_full.copy()
    # Mask monthly columns strictly by pub_lag_days
    for col in m_v.columns:
        grp, lag, is_kf = lookup_pub_lag(col, ds_cfg)
        if is_kf or col.startswith("bnr_"):
            continue
        if col == "u_anofm_sa_full" or col.startswith("w_net_sa_full_") or col.startswith("w_brut_adj2018_sa_full_") or col == "salariati_efectiv_sa_full":
            # Recompute causal SA below for u_anofm; drop full-sample SA from vintage!
            m_v[col] = np.nan
            continue
        # Mask months where end_of_month(m) + lag > as_of
        mask_future = [end_of_month(ym) + dt.timedelta(days=lag) > as_of for ym in m_v.index]
        m_v.loc[mask_future, col] = np.nan

    # Mask BNR vintages strictly to editions <= as_of_ym
    bnr_df = pd.read_csv(STAGED / "date_ramase" / "07_BNR_vintages" / "07_Prognoza_IPC_pe_editii_2005_2026_COMPLETAT.csv")
    bnr_avail = bnr_df[bnr_df["editie"] <= as_of_ym].copy()
    bnr_m = build_bnr_asof_monthly(m_v.index, bnr_avail)
    m_v["bnr_latest_vintage"] = bnr_m["bnr_latest_vintage"]
    m_v["bnr_exp_ipc_4q_ahead"] = bnr_m["bnr_exp_ipc_4q_ahead"]
    m_v["bnr_exp_ipc_cur_y_q4"] = bnr_m["bnr_exp_ipc_cur_y_q4"]
    m_v["bnr_inflation_surprise_12m"] = m_v["ipc_yoy_pct"].shift(1) - m_v["bnr_exp_ipc_4q_ahead"].shift(13)

    # Recompute causal one-sided STL SA for key series using ONLY masked visible observations
    last_anofm = m_v["u_anofm_nsa"].dropna().index.max() if m_v["u_anofm_nsa"].notna().any() else None
    if last_anofm:
        sa_a = stl_one_sided(m_v["u_anofm_nsa"], last_anofm, period=12, log_transform=False)
        m_v["u_anofm_sa_onesided"] = sa_a.reindex(m_v.index)
        m_v["spread_u_bim_minus_anofm"] = m_v["u_bim_sa"] - m_v["u_anofm_sa_onesided"]

    # Quarterly vintage masking
    q_v = q_full.copy()
    for col in q_v.columns:
        if col.startswith(("hamilton_gap_", "hamilton_trend_")):
            q_v[col] = np.nan
            continue
        if col.startswith(("jvs_", "jvr_", "beveridge_", "ecfin_fl_")):
            lag = 50
        elif col.startswith("qmean_"):
            lag = 45
        else:
            lag = 68
        mask_q = [end_of_quarter(yq) + dt.timedelta(days=lag) > as_of for yq in q_v.index]
        q_v.loc[mask_q, col] = np.nan

    # Recompute Hamilton (2018) one-sided output gap strictly on visible GDP
    if q_v["pib_real_i20_sca"].notna().sum() >= 32:
        log_gdp = np.log(q_v["pib_real_i20_sca"].where(q_v["pib_real_i20_sca"] > 0)) * 100.0
        cyc, trd = hamilton_filter_one_sided(log_gdp, h=8, p=4)
        q_v["hamilton_gap_ro_pct_onesided"] = cyc
        q_v["hamilton_trend_ro_log100_onesided"] = trd

    # CNSP latest available vintage metadata
    cnsp_df = pd.read_csv(STAGED / "date_ramase" / "13_Benchmarkuri_CNSP_CE_si_IPC" / "13_CNSP_prognoze_vintages_2025_2030_piata_muncii.csv")
    cnsp_avail = cnsp_df[cnsp_df["vintage_data"].astype(str).str[:7] <= as_of_ym]
    cnsp_latest = sorted(cnsp_avail["vintage_cod"].unique()) if len(cnsp_avail) else []

    if out_dir is None:
        out_dir = VINTAGES_DIR / f"as_of_{as_of_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    m_v.to_parquet(out_dir / "master_ro_monthly.parquet")
    q_v.to_parquet(out_dir / "master_ro_quarterly.parquet")

    meta = {
        "as_of_date": as_of_date,
        "last_ipc_yoy_pct": str(m_v["ipc_yoy_pct"].dropna().index.max()) if m_v["ipc_yoy_pct"].notna().any() else None,
        "last_u_bim_sa": str(m_v["u_bim_sa"].dropna().index.max()) if m_v["u_bim_sa"].notna().any() else None,
        "last_u_anofm_nsa": str(m_v["u_anofm_nsa"].dropna().index.max()) if m_v["u_anofm_nsa"].notna().any() else None,
        "last_w_net_total": str(m_v["w_net_total"].dropna().index.max()) if m_v["w_net_total"].notna().any() else None,
        "last_w_brut_raw_total": str(m_v["w_brut_raw_total"].dropna().index.max()) if m_v["w_brut_raw_total"].notna().any() else None,
        "last_anofm_layoffs_actual": str(m_v["anofm_layoffs_actual"].dropna().index.max()) if m_v["anofm_layoffs_actual"].notna().any() else None,
        "last_pib_real_q": str(q_v["pib_real_i20_sca"].dropna().index.max()) if q_v["pib_real_i20_sca"].notna().any() else None,
        "last_jvs_q": str(q_v["jvr_total_pct"].dropna().index.max()) if q_v["jvr_total_pct"].notna().any() else None,
        "bnr_latest_edition": str(bnr_avail["editie"].max()) if len(bnr_avail) else None,
        "cnsp_available_vintages": cnsp_latest,
    }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"BUILT VINTAGE {as_of_date} -> {out_dir.name}: {meta}")
    return meta


def main():
    for d in ["2024-12-15", "2025-12-15", "2026-12-28"]:
        build_vintage_snapshot(d)


if __name__ == "__main__":
    main()
