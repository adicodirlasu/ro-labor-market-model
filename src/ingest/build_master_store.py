#!/usr/bin/env python3
"""
Asamblează Master Feature Store pentru RO-LaborCast 12-24M:
  - data/processed/master_ro_monthly.parquet (+ .csv)      [2000-01 .. 2028-12]
  - data/processed/master_ro_quarterly.parquet (+ .csv)    [2000-Q1 .. 2026-Q4]
  - data/processed/panel_cee_monthly.parquet (+ .csv)      [RO, BG, CZ, HU, PL, SK, ...]
  - data/processed/panel_cee_quarterly.parquet (+ .csv)    [RO, BG, CZ, HU, PL, SK, DE, EA]
  - data/processed/caen_2025_overlap_audit.csv
  - data/processed/oug79_2017_retropolation_params.csv
  - data/processed/feature_catalog.csv
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.preprocess.ins_fom_sectoral import build_sectoral_wages, SECTORS
from src.preprocess.structural_breaks import (
    retropolate_oug79_2017,
    stl_adjust_full,
    hamilton_filter_one_sided,
)
from src.preprocess.tax_wedge import TaxWedgeEngine

STAGED = ROOT / "data" / "raw_staged"
PROC = ROOT / "data" / "processed"
CFG = ROOT / "configs"


def load_yaml(name: str) -> dict:
    with open(CFG / name, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_scenario_columns(df: pd.DataFrame, scen_cfg: dict) -> pd.DataFrame:
    """Adaugă coloane scen_* pentru 2027-07..2028-12 fără a altera valorile adoptate."""
    idx = df.index
    for scen_name, sc in scen_cfg["scenarios_2027h2_2028"].items():
        s_gen = df["min_wage_general_ron"].copy()
        s_con = df["min_wage_constructii_ron"].copy()
        s_allow = df["suma_netaxabila_ron"].copy()
        for rng, val in sc["general_ron"].items():
            a, b = rng.split("..")
            s_gen.loc[(idx >= a) & (idx <= b)] = float(val)
        for rng, val in sc["constructii_ron"].items():
            a, b = rng.split("..")
            s_con.loc[(idx >= a) & (idx <= b)] = float(val)
        for rng, obj in sc["suma_netaxabila_ron"].items():
            a, b = rng.split("..")
            s_allow.loc[(idx >= a) & (idx <= b)] = float(obj["suma"])
        df[f"scen_{scen_name}_min_wage_general_ron"] = s_gen
        df[f"scen_{scen_name}_min_wage_constructii_ron"] = s_con
        df[f"scen_{scen_name}_suma_netaxabila_ron"] = s_allow
    return df


def build_bnr_asof_monthly(months: pd.Index, bnr_df: pd.DataFrame) -> pd.DataFrame:
    """
    Mapează strict cauzal așteptările inflaționiste BNR (orizont 4 trimestre ahead)
    din edițiile trimestriale publicate <= luna curentă.
    """
    # Compute 4Q-ahead projection per vintage edition
    ed_4q = {}
    ed_end_y = {}
    for ed, g in bnr_df.groupby("editie"):
        g = g.copy()
        g["ipc_num"] = pd.to_numeric(g["ipc_annual_pct"], errors="coerce")
        g["oq"] = pd.to_numeric(g["orizont_q"], errors="coerce")
        # Prefer exact horizon 4 quarters ahead; fallback to midpoint of interval for 2005-08/2005-11
        g4 = g[g["oq"] == 4].dropna(subset=["ipc_num"])
        if len(g4) > 0:
            ed_4q[ed] = float(g4["ipc_num"].iloc[0])
        else:
            lo = pd.to_numeric(g["interval_min_pct"], errors="coerce")
            hi = pd.to_numeric(g["interval_max_pct"], errors="coerce")
            mid = ((lo + hi) / 2.0).dropna()
            if len(mid) > 0:
                ed_4q[ed] = float(mid.iloc[0])
            else:
                v_any = g["ipc_num"].dropna()
                if len(v_any) > 0:
                    ed_4q[ed] = float(v_any.iloc[-1])
        # Nearest Q4 target
        gq4 = g[g["trimestru"].astype(str).str.endswith("-Q4")].dropna(subset=["ipc_num"])
        if len(gq4) > 0:
            ed_end_y[ed] = float(gq4["ipc_num"].iloc[0])

    eds_sorted = sorted(ed_4q.keys())
    out = pd.DataFrame(index=months)
    exp_4q = []
    exp_ed = []
    exp_q4 = []
    for m in months:
        avail = [e for e in eds_sorted if e <= m]
        if avail:
            latest = avail[-1]
            exp_ed.append(latest)
            exp_4q.append(ed_4q[latest])
            exp_q4.append(ed_end_y.get(latest, np.nan))
        else:
            exp_ed.append(None)
            exp_4q.append(np.nan)
            exp_q4.append(np.nan)
    out["bnr_latest_vintage"] = exp_ed
    out["bnr_exp_ipc_4q_ahead"] = exp_4q
    out["bnr_exp_ipc_cur_y_q4"] = exp_q4
    return out


def lookup_pub_lag(col: str, cfg: dict) -> tuple[str, int, bool]:
    for grp_name, grp in cfg["monthly_groups"].items():
        if "columns" in grp and col in grp["columns"]:
            return grp_name, int(grp["pub_lag_days"]), bool(grp.get("is_known_future", False))
        for pref in grp.get("columns_prefix", []):
            if col.startswith(pref):
                return grp_name, int(grp["pub_lag_days"]), bool(grp.get("is_known_future", False))
    if col.startswith("scen_"):
        return "fiscal_scenarios", 0, True
    if col.startswith("bnr_"):
        return "bnr_vintages", 0, False
    return "other_derived", 45, False


def build_monthly_master() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ds_cfg = load_yaml("data_sources.yaml")
    br_cfg = load_yaml("structural_breaks.yaml")
    sc_cfg = load_yaml("min_wage_scenarios.yaml")

    idx = pd.Index(
        [f"{y:04d}-{m:02d}" for y in range(2000, 2029) for m in range(1, 13)],
        name="month",
    )
    df = pd.DataFrame(index=idx)

    # 1. Sectoral wages (FOM106D/G, FOM107D/G, FOM105G)
    wages_df, caen_audit = build_sectoral_wages(STAGED)
    df = df.join(wages_df, how="left")

    # 2. Retropolate OUG 79/2017 (2018-01) on ALL gross wage blocks (using spliced gross & net)
    b_info = br_cfg["breaks"]["oug79_2017_transfer_contributii"]
    retro_rows = []
    for sec in SECTORS:
        wb_adj, info = retropolate_oug79_2017(
            df[f"w_brut_spliced_{sec}"],
            df[f"w_net_spliced_{sec}"],
            break_month=b_info["date"],
            est_start=b_info["estimation_window_start"],
            est_end=b_info["estimation_window_end"],
        )
        df[f"w_brut_adj2018_{sec}"] = wb_adj
        info["sector"] = sec
        retro_rows.append(info)
    # Bottom-up accounting reconciliation for w_brut_adj2018 aggregates
    # (eliminates ~1.9 RON pre-2018 residual from independent sector gamma factors)
    df["w_brut_adj2018_privat_total"] = (
        df["share_emp_itc"] * df["w_brut_adj2018_itc"]
        + df["share_emp_constructii"] * df["w_brut_adj2018_constructii"]
        + df["share_emp_agro_alim"] * df["w_brut_adj2018_agro_alim"]
        + df["share_emp_privat_rest"] * df["w_brut_adj2018_privat_rest"]
    ) / df["share_emp_privat"]
    df["w_brut_adj2018_total"] = (
        df["share_emp_bugetar"] * df["w_brut_adj2018_bugetar"]
        + df["share_emp_privat"] * df["w_brut_adj2018_privat_total"]
    )

    retro_df = pd.DataFrame(retro_rows)[
        ["sector", "beta_step", "gamma_factor", "r2", "n_obs", "mom_201801_raw_pct", "mom_201801_adj_pct"]
    ]

    # 3. Monthly employees count (FOM105E / baze_salariale_lunare_model.csv)
    baze = pd.read_csv(STAGED / "external" / "baze_salariale_lunare_model.csv")
    baze["month"] = baze["period"].astype(str).str.strip()
    baze = baze.set_index("month")
    df["salariati_efectiv_mii"] = pd.to_numeric(baze["salariati_sfarsit_luna_persoane"], errors="coerce").reindex(idx) / 1000.0
    df["salariati_efectiv_bugetar_mii"] = df["salariati_efectiv_mii"] * df["share_emp_bugetar"]
    df["salariati_efectiv_privat_mii"] = df["salariati_efectiv_mii"] * df["share_emp_privat"]

    # 4. Macro/financial/activity from OneDrive Date_macro_financiare.csv
    dm = pd.read_csv(STAGED / "external" / "Date_macro_financiare.csv")
    dm["month"] = dm["Luna"].astype(str).str.strip()
    dm = dm.set_index("month")
    dm_map = {
        "RO_POLICY": "ro_policy_rate",
        "ROBOR_3M": "robor_3m",
        "EURRON": "eurron",
        "ECB_POLICY": "ecb_policy_rate",
        "EURIBOR_3M": "euribor_3m",
        "BRENT": "brent_usd",
        "TTF": "ttf_eur",
        "RO_REER": "ro_reer",
        "RO_CORE": "ro_core_yoy",
        "RO_PPI": "ro_ppi_yoy",
        "RO_HICP": "ro_hicp_yoy",
        "RO_HICP_INDEX": "ro_hicp_index_dm",
        "EA_HICP": "ea_hicp_yoy",
        "EA_HICP_INDEX": "ea_hicp_index",
        "RO_CPI_YOY": "ro_cpi_yoy_dm",
        "RO_CPI_INDEX": "ro_cpi_index_dm",
        "RO_IPI_INDEX": "ro_ipi_index",
        "RO_RETAIL_INDEX": "ro_retail_index",
        "RO_SERVICES_POP_INDEX": "ro_services_pop_index",
        "RO_CONSTRUCTION_INDEX": "ro_construction_index",
        "RO_UNEMPLOYMENT_SA": "u_bim_sa_dm",
        "RO_IMO_ASK_PRICE": "ro_imo_ask_price",
    }
    for src, dst in dm_map.items():
        if src in dm.columns:
            df[dst] = pd.to_numeric(dm[src], errors="coerce").reindex(idx)

    # 5. Panel lunar CEE COMPLETAT (RO rows + DE industrial/sentiment proxies)
    pcee = pd.read_csv(STAGED / "date_suplimentare" / "36_lunar_cee_COMPLETAT.csv")
    ro_p = pcee[pcee["geo"] == "RO"].set_index("month").sort_index()
    ro_map = {
        "ECFIN_BS-ESI-I": "ecfin_esi",
        "ECFIN_BS-CCI-BAL": "ecfin_cci",
        "ECFIN_BS-CSMCI-BAL": "ecfin_csmci",
        "ECFIN_BS-ICI-BAL": "ecfin_ici",
        "ECFIN_BS-RCI-BAL": "ecfin_rci",
        "ECFIN_BS-SCI-BAL": "ecfin_sci",
        "ECFIN_EEI": "ecfin_eei",
        "ECFIN_BS-CEME-BAL": "ecfin_ceme_bal",
        "ECFIN_BS-IEME-BAL": "ecfin_ieme_bal",
        "ECFIN_BS-REM-BAL": "ecfin_rem_bal",
        "ECFIN_BS-SEEM-BAL": "ecfin_seem_bal",
        "ECFIN_BS-UE-NY_SA": "ecfin_ue_ny_sa",
        "UNE_RT_SA_TOTAL": "u_bim_sa_eurostat",
        "UNE_RT_SA_Y25_74": "u_bim_25_74_sa",
        "UNE_RT_SA_Y_LT25": "u_bim_youth_sa",
        "ipc_2020_100": "ipc_2020_100_panel",
        "inflatie_12l_pct": "ipc_yoy_panel",
        "PERMITS_I21_BPRM_SQM": "ro_permits_bprm_sqm",
        "RO_NEW_ORDERS_I21": "ro_new_orders_i21",
        "RO_TOURISM_NIGHTS": "ro_tourism_nights",
        "RO_IRCC_APPLICABLE": "ro_ircc_applicable",
        "load_mwh": "load_mwh",
        "temp_c": "temp_c",
        "precip_mm": "precip_mm",
        "hdd18": "hdd18",
        "cdd18": "cdd18",
        "autoturisme_noi": "ro_new_cars",
        "indicator_cfa_puncte": "cfa_indicator_pct",
        "eurron_6l": "cfa_eurron_6m",
        "eurron_12l": "cfa_eurron_12m",
        "inflatie_12l_pct": "ipc_yoy_panel",
        "DE_IFO_BUSINESS_CLIMATE": "de_ifo_climate",
        "DE_IFO_BUSINESS_SITUATION": "de_ifo_situation",
        "DE_IFO_EXPECTATIONS": "de_ifo_expectations",
        "DE_PMI_MANUFACTURING_FINAL": "de_pmi_mfg_final",
        "DE_PMI_COMPOSITE_FINAL": "de_pmi_comp_final",
        "DE_PMI_SERVICES_FINAL": "de_pmi_serv_final",
        "DE_ZEW_EXPECTATIONS": "de_zew_expectations",
        "EA_ZEW_EXPECTATIONS": "ea_zew_expectations",
    }
    for src, dst in ro_map.items():
        if src in ro_p.columns:
            df[dst] = pd.to_numeric(ro_p[src], errors="coerce").reindex(idx)

    # DE IPI for external cycle channel
    de_p = pcee[pcee["geo"] == "DE"].set_index("month").sort_index()
    if len(de_p) > 0:
        for src, dst in [("IPI_I21_B-D", "de_ipi_b_d"), ("IPI_I21_C", "de_ipi_c")]:
            if src in de_p.columns:
                df[dst] = pd.to_numeric(de_p[src], errors="coerce").reindex(idx)

    # DG ECFIN Construction labour shortage (monthly)
    buil = pd.read_csv(STAGED / "date_suplimentare" / "26_DG_ECFIN_constructii_Q2_fact.csv").set_index("luna")
    if "RO|BUIL.Q2.F4S|SA" in buil.columns:
        df["ecfin_buil_labour_limit_sa"] = pd.to_numeric(buil["RO|BUIL.Q2.F4S|SA"], errors="coerce").reindex(idx)

    # 6. Monthly price deflator (Date_ramase 13_IPC_HICP + panel + Date_macro_financiare)
    cpi_r = pd.read_csv(STAGED / "date_ramase" / "13_Benchmarkuri_CNSP_CE_si_IPC" / "13_IPC_HICP_lunar_deflator_salarii_reale_RO_2000_2026.csv").set_index("month")
    df["ro_hicp_index_2015_100"] = pd.to_numeric(cpi_r["hicp_midx_2015_100"], errors="coerce").reindex(idx)
    df["ro_hicp_mom_pct"] = pd.to_numeric(cpi_r["hicp_mom_pct"], errors="coerce").reindex(idx)
    df["ro_hicp_yoy_estat"] = pd.to_numeric(cpi_r["hicp_yoy_pct"], errors="coerce").reindex(idx)
    df["ro_hicp_yoy"] = df["ro_hicp_yoy"].combine_first(df["ro_hicp_yoy_estat"])

    # Unified IPC 2020=100: prefer panel_lunar_cee (2007-01..2026-10), splice pre-2007 backwards from HICP index ratio
    ipc_base = df["ipc_2020_100_panel"].combine_first(df["ro_cpi_index_dm"])
    # Back-splice 2000-01..2006-12 using HICP (2007-01 exact overlap)
    if pd.notna(ipc_base.at["2007-01"]) and pd.notna(df.at["2007-01", "ro_hicp_index_2015_100"]):
        h_ratio = ipc_base.at["2007-01"] / df.at["2007-01", "ro_hicp_index_2015_100"]
        pre_mask = (idx < "2007-01") & ipc_base.isna() & df["ro_hicp_index_2015_100"].notna()
        ipc_base.loc[pre_mask] = df.loc[pre_mask, "ro_hicp_index_2015_100"] * h_ratio
    df["ipc_index_2020_100"] = ipc_base

    # Consistent YoY inflation derived from unified IPC index (prefer official CPI YoY where available)
    ipc_yoy_calc = (df["ipc_index_2020_100"] / df["ipc_index_2020_100"].shift(12) - 1.0) * 100.0
    df["ipc_yoy_pct"] = df["ipc_yoy_panel"].combine_first(df["ro_cpi_yoy_dm"]).combine_first(ipc_yoy_calc)

    # 7. Unemployment: BIM (Eurostat une_rt_m primary + INS AMIGO) & ANOFM registered
    amigo = pd.read_csv(STAGED / "date_suplimentare" / "10_INS_AMIGO_lunar_varsta.csv").set_index("luna")
    df["u_bim_sa"] = df["u_bim_sa_eurostat"].combine_first(df["u_bim_sa_dm"]).combine_first(
        pd.to_numeric(amigo["rata_somaj_BIM_pct_SA_15-74ani"], errors="coerce").reindex(idx)
    )
    df["u_bim_nsa"] = pd.to_numeric(amigo["rata_somaj_BIM_pct_bruta_15-74ani"], errors="coerce").reindex(idx)
    df["someri_bim_sa_mii"] = pd.to_numeric(amigo["someri_BIM_SA_15-74ani"], errors="coerce").reindex(idx) / 1000.0

    # ANOFM registered unemployment stock & rate
    som = pd.read_csv(STAGED / "external" / "Somaj_inregistrat_lunar_RO.csv").set_index("period")
    df["u_anofm_nsa"] = pd.to_numeric(som["rata_procente"], errors="coerce").reindex(idx)
    df["someri_anofm_total"] = pd.to_numeric(som["someri_total"], errors="coerce").reindex(idx)
    df["someri_anofm_indemnizati"] = pd.to_numeric(som["indemnizati_calculat"], errors="coerce").reindex(idx)
    df["someri_anofm_neindemnizati"] = pd.to_numeric(som["neindemnizati"], errors="coerce").reindex(idx)

    # ANOFM flows & monthly collective layoffs (from date_ramase)
    fl = pd.read_csv(STAGED / "date_ramase" / "01_somaj_inregistrat_ANOFM" / "01_ANOFM_fluxuri_lunare_COMPLETAT.csv").set_index("perioada")
    df["anofm_intrari_total"] = pd.to_numeric(fl["intrari_total"], errors="coerce").reindex(idx)
    df["anofm_intrari_noi"] = pd.to_numeric(fl["intrari_inscrieri_noi"], errors="coerce").reindex(idx)
    df["anofm_intrari_noi_indemnizati"] = pd.to_numeric(fl["intrari_noi_indemnizati_din_activitate"], errors="coerce").reindex(idx)
    df["anofm_intrari_reinnoiri"] = pd.to_numeric(fl["intrari_reinnoiri_reactivari"], errors="coerce").reindex(idx)
    df["anofm_iesiri_total"] = pd.to_numeric(fl["iesiri_total"], errors="coerce").reindex(idx)
    df["anofm_iesiri_incadrare"] = pd.to_numeric(fl["iesiri_prin_incadrare"], errors="coerce").reindex(idx)

    lay = pd.read_csv(STAGED / "date_ramase" / "01_somaj_inregistrat_ANOFM" / "01_ANOFM_concedieri_colective_lunar_2018_2025.csv").set_index("perioada")
    df["anofm_layoffs_est"] = pd.to_numeric(lay["disponibilizari_colective_estimate_lunar"], errors="coerce").reindex(idx)
    df["anofm_layoffs_actual"] = pd.to_numeric(lay["disponibilizari_colective_efective_lunar"], errors="coerce").reindex(idx)
    df["anofm_layoffs_ratio_pct"] = pd.to_numeric(lay["pct_efective_din_estimate"], errors="coerce").reindex(idx)

    # 8. BCR Romania Manufacturing PMI (public headline)
    pmi = pd.read_csv(STAGED / "date_ramase" / "08_BCR_PMI" / "08_BCR_PMI_public_headline_si_subindici_2023_2026.csv").set_index("month")
    df["bcr_pmi_headline_sa"] = pd.to_numeric(pmi["bcr_pmi_headline_sa"], errors="coerce").reindex(idx)
    df["bcr_pmi_dev_50"] = pd.to_numeric(pmi["dev_prag_50"], errors="coerce").reindex(idx)
    df["bcr_pmi_mom"] = pd.to_numeric(pmi["mom_change"], errors="coerce").reindex(idx)
    df["bcr_pmi_expansion"] = pd.to_numeric(pmi["regim_expansiune_1_0"], errors="coerce").reindex(idx)

    # 9. Google Trends (historical monthly baskets)
    def load_gt(fname: str, cmap: dict[str, str]):
        gt = pd.read_csv(STAGED / "date_suplimentare" / fname)
        gt["month"] = gt["date"].astype(str).str[:7]
        gt = gt.set_index("month")
        for s_c, d_c in cmap.items():
            if s_c in gt.columns:
                df[d_c] = pd.to_numeric(gt[s_c], errors="coerce").reindex(idx)

    load_gt("37_trends_comun_istoric.csv", {
        "ajutor somaj": "gtrends_common_ajutor_somaj",
        "anofm": "gtrends_common_anofm",
        "locuri de munca": "gtrends_common_locuri_munca",
    })
    load_gt("38_trends_joburi_istoric.csv", {
        "locuri de munca": "gtrends_jobs_locuri_munca",
        "anofm": "gtrends_jobs_anofm",
    })
    load_gt("40_trends_somaj_istoric.csv", {
        "ajutor somaj": "gtrends_unemp_ajutor_somaj",
        "anofm": "gtrends_unemp_anofm",
    })

    # 10. IGI non-EU contingent (annual -> monthly step, contingent is known_future)
    igi = pd.read_csv(STAGED / "date_ramase" / "12_IGI_si_CIM_nonUE" / "12_IGI_WorkinRomania_contingente_avize_vize_permise_2017_2027_COMPLETAT.csv")
    igi_by_y = igi.set_index("an")
    for yr in igi_by_y.index:
        m_mask = idx.str.startswith(f"{int(yr)}-")
        for sc, dc in [
            ("contingent_total", "igi_contingent_total"),
            ("avize_emise_IGI", "igi_avize_emise_an"),
            ("cereri_aviz_IGI", "igi_cereri_aviz_an"),
            ("vize_DAM_eliberate_MAE_WR", "igi_vize_dam_eliberate_an"),
            ("permise_sedere_angajare_WR", "igi_permise_angajare_an"),
        ]:
            val = pd.to_numeric(igi_by_y.at[yr, sc], errors="coerce")
            if pd.notna(val):
                # For 2026 avize_emise_IGI is only Jan-Apr cumulative, leave NaN in annual column
                if yr == 2026 and sc == "avize_emise_IGI":
                    continue
                df.loc[m_mask, dc] = float(val)

    # 11. Tax Wedge Engine (2000-01 .. 2028-12)
    twe = TaxWedgeEngine(STAGED)
    tw_df = twe.build_tax_wedge_frame(wages_df)
    df = df.join(tw_df, how="left")
    df = apply_scenario_columns(df, sc_cfg)

    # 12. Real wages & exact Fisher identity
    deflator = df["ipc_index_2020_100"] / 100.0
    for sec in ["total", "privat_total", "bugetar", "itc", "constructii", "agro_alim", "privat_rest"]:
        wn = df[f"w_net_spliced_{sec}"]
        df[f"w_real_{sec}_2020ron"] = wn / deflator
        df[f"w_net_yoy_{sec}_pct"] = (wn / wn.shift(12) - 1.0) * 100.0
        wb = df[f"w_brut_adj2018_{sec}"]
        df[f"w_brut_adj2018_yoy_{sec}_pct"] = (wb / wb.shift(12) - 1.0) * 100.0

    # Exact Fisher identity for total economy real wage YoY %:
    # (1 + g_real) = (1 + g_net) / (1 + ipc_yoy)
    g_net = df["w_net_yoy_total_pct"] / 100.0
    pi = df["ipc_yoy_pct"] / 100.0
    df["w_real_yoy_fisher_pct"] = ((1.0 + g_net) / (1.0 + pi) - 1.0) * 100.0

    # 13. Full-sample STL SA columns (for descriptive analysis; vintage_builder uses stl_one_sided!)
    df["u_anofm_sa_full"] = stl_adjust_full(df["u_anofm_nsa"], period=12, log_transform=False)
    df["salariati_efectiv_sa_full"] = stl_adjust_full(df["salariati_efectiv_mii"], period=12, log_transform=True)
    for sec in ["total", "privat_total", "bugetar"]:
        df[f"w_net_sa_full_{sec}"] = stl_adjust_full(df[f"w_net_spliced_{sec}"], period=12, log_transform=True)
        df[f"w_brut_adj2018_sa_full_{sec}"] = stl_adjust_full(df[f"w_brut_adj2018_{sec}"], period=12, log_transform=True)

    # 14. Causal derived features (Arhitectura §4.2)
    df["kaitz_general_lag1"] = df["min_wage_general_ron"] / df["w_brut_raw_total"].shift(1)
    df["kaitz_constructii_lag1"] = df["min_wage_constructii_ron"] / df["w_brut_raw_constructii"].shift(1)
    d12_mw = np.log(df["min_wage_general_ron"] / df["min_wage_general_ron"].shift(12))
    df["d12_log_min_wage_general"] = d12_mw
    df["kaitz_x_d12_min_wage"] = df["kaitz_general_lag1"] * d12_mw

    u_ma3 = df["u_bim_sa"].rolling(3, min_periods=3).mean()
    df["sahm_rule_ro_bim"] = u_ma3 - u_ma3.rolling(12, min_periods=12).min()
    df["spread_u_bim_minus_anofm"] = df["u_bim_sa"] - df["u_anofm_sa_full"]

    # Sectoral wage dispersion & public-private differential
    disp_cols = [f"w_brut_adj2018_yoy_{s}_pct" for s in ["itc", "constructii", "agro_alim", "privat_rest", "bugetar"]]
    df["disp_wage_sectoral_std"] = df[disp_cols].std(axis=1)
    df["diff_yoy_pub_minus_priv"] = df["w_brut_adj2018_yoy_bugetar_pct"] - df["w_brut_adj2018_yoy_privat_total_pct"]

    # 15. BNR inflation forecast vintages & inflation surprise (strictly causal)
    bnr_df = pd.read_csv(STAGED / "date_ramase" / "07_BNR_vintages" / "07_Prognoza_IPC_pe_editii_2005_2026_COMPLETAT.csv")
    bnr_m = build_bnr_asof_monthly(idx, bnr_df)
    df = df.join(bnr_m, how="left")
    df["bnr_inflation_surprise_12m"] = df["ipc_yoy_pct"].shift(1) - df["bnr_exp_ipc_4q_ahead"].shift(13)

    # 16. Structural break dummies & COVID sample weight
    df["brk_oug79_2018"] = (idx >= "2018-01").astype(int)
    df["brk_amigo_iess_2021"] = (idx >= "2021-01").astype(int)
    df["brk_covid_2020m3_m6"] = ((idx >= "2020-03") & (idx <= "2020-06")).astype(int)
    df["brk_oug156_2025"] = (idx >= "2025-01").astype(int)
    df["brk_caen_rev3_2025"] = (idx >= "2025-01").astype(int)
    df["brk_igi_oug32_2026"] = (idx >= "2026-04").astype(int)
    covid_w = float(br_cfg["breaks"]["covid19_shock"]["ml_sample_weight"])
    df["sample_weight_covid"] = np.where(df["brk_covid_2020m3_m6"] == 1, covid_w, 1.0)

    # Clean up temp helper columns
    df = df.drop(columns=[c for c in ["ro_cpi_yoy_dm", "ro_cpi_index_dm", "ro_hicp_index_dm", "ro_hicp_yoy_estat",
                                      "u_bim_sa_dm", "u_bim_sa_eurostat", "ipc_2020_100_panel", "ipc_yoy_panel"] if c in df.columns])
    return df, caen_audit, retro_df


def build_quarterly_master(monthly_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Construiește master_ro_quarterly (2000-Q1..2026-Q4) și panel_cee_quarterly."""
    # CEE quarterly labor panel
    p33 = pd.read_csv(STAGED / "date_suplimentare" / "33_panel_CEE_trimestrial_piata.csv")
    p33 = p33.rename(columns={"trimestru": "quarter"})
    # Merge GDP / GVA from external panel_trimestrial_cee.csv
    pgdp = pd.read_csv(STAGED / "external" / "panel_trimestrial_cee.csv")
    gdp_keep = [c for c in [
        "quarter", "geo",
        "GDP_B1GQ_CLV_I20_SCA", "GDP_B1GQ_CLV_PCH_PRE_SCA", "GDP_B1GQ_CLV_PCH_SM_SCA",
        "GDP_P31_S14_S15_CLV_I20_SCA", "GDP_P51G_CLV_I20_SCA",
        "GVA_C_CLV_I20_SCA", "GVA_F_CLV_I20_SCA", "GVA_J_CLV_I20_SCA", "GVA_O-Q_CLV_I20_SCA",
        "LCI_B-S_D1_D4_MD5_I20_SCA", "LCI_B-S_D1_D4_MD5_PCH_SM_SCA",
    ] if c in pgdp.columns]
    panel_q = p33.merge(pgdp[gdp_keep], on=["quarter", "geo"], how="outer").sort_values(["geo", "quarter"])

    # Compute one-sided Hamilton (2018) output gap on log real GDP for RO, DE, EA20
    q_idx = pd.Index([f"{y:04d}-Q{q}" for y in range(2000, 2027) for q in range(1, 5)], name="quarter")
    rq = pd.DataFrame(index=q_idx)

    ro_pq = panel_q[panel_q["geo"] == "RO"].set_index("quarter").sort_index()
    for src, dst in [
        ("GDP_B1GQ_CLV_I20_SCA", "pib_real_i20_sca"),
        ("GDP_B1GQ_CLV_PCH_PRE_SCA", "pib_real_qoq_pct"),
        ("GDP_B1GQ_CLV_PCH_SM_SCA", "pib_real_yoy_pct"),
        ("GDP_P31_S14_S15_CLV_I20_SCA", "pib_consum_privat_i20_sca"),
        ("GDP_P51G_CLV_I20_SCA", "pib_fbcf_i20_sca"),
        ("GVA_C_CLV_I20_SCA", "gva_industrie_i20_sca"),
        ("GVA_F_CLV_I20_SCA", "gva_constructii_i20_sca"),
        ("GVA_J_CLV_I20_SCA", "gva_itc_i20_sca"),
        ("GVA_O-Q_CLV_I20_SCA", "gva_bugetar_i20_sca"),
        ("ULC_nominal_pers_I20_SCA", "ulc_nom_pers_i20_sca"),
        ("ULC_nominal_pers_PCH_SM_SCA", "ulc_nom_pers_yoy_pct"),
        ("LCI_B_S_I20_SCA", "lci_b_s_i20_sca"),
        ("LCI_B_S_PCH_SM_SCA", "lci_b_s_yoy_pct"),
        ("LFS_SLACK_pct_fortei_extinse_SA", "lfs_slack_pct_sa"),
        ("LFS_ACT_Y15-64_pct_pop_SA", "lfs_act_15_64_pct_sa"),
        ("LFS_EMP_LFS_Y20-64_pct_pop_SA", "lfs_emp_20_64_pct_sa"),
        ("jvs_q_r21|B-T|JOBVAC|SA", "jvs_r21_bt_jobvac_sa"),
        ("jvs_q_r21|B-T|JVR|SA", "jvs_r21_bt_jvr_sa"),
        ("jvs_q_nace2|B-S|JVR|SA", "jvs_nace2_bs_jvr_sa"),
    ]:
        if src in ro_pq.columns:
            rq[dst] = pd.to_numeric(ro_pq[src], errors="coerce").reindex(q_idx)

    # DE & EA20 real GDP
    for g_code, pref in [("DE", "de_gdp"), ("EA20", "ea_gdp")]:
        gp = panel_q[panel_q["geo"] == g_code].set_index("quarter").sort_index()
        if "GDP_B1GQ_CLV_I20_SCA" in gp.columns:
            rq[f"{pref}_real_i20_sca"] = pd.to_numeric(gp["GDP_B1GQ_CLV_I20_SCA"], errors="coerce").reindex(q_idx)
            rq[f"{pref}_real_yoy_pct"] = pd.to_numeric(gp["GDP_B1GQ_CLV_PCH_SM_SCA"], errors="coerce").reindex(q_idx)

    # One-sided Hamilton (2018) output gap (h=8, p=4) in % log-deviation
    if "pib_real_i20_sca" in rq.columns:
        log_gdp = np.log(rq["pib_real_i20_sca"].where(rq["pib_real_i20_sca"] > 0)) * 100.0
        cyc, trd = hamilton_filter_one_sided(log_gdp, h=8, p=4)
        rq["hamilton_gap_ro_pct"] = cyc
        rq["hamilton_trend_ro_log100"] = trd

    # Beveridge V/U & JVR private vs public
    bev = pd.read_csv(STAGED / "date_suplimentare" / "06_Beveridge_VU_DERIVAT.csv")
    bev_ro = bev[bev["geo"] == "RO"].set_index("perioada")
    for sc, dc in [
        ("V_jobvac_BT", "beveridge_v_jobvac_bt"),
        ("VU_ILO_DERIVAT", "beveridge_vu_bim"),
        ("VU_inregistrat_DERIVAT", "beveridge_vu_anofm"),
    ]:
        if sc in bev_ro.columns:
            rq[dc] = pd.to_numeric(bev_ro[sc], errors="coerce").reindex(q_idx)

    jvs_pp = pd.read_csv(STAGED / "date_suplimentare" / "09_JVS_privat_vs_bugetar_DERIVA.csv")
    jvs_ro = jvs_pp[jvs_pp["geo"] == "RO"].drop_duplicates(subset=["perioada"], keep="last").set_index("perioada")
    for sc, dc in [
        ("JVR_total_pct", "jvr_total_pct"),
        ("JVR_public_pct", "jvr_public_pct"),
        ("JVR_privat_derivat_pct", "jvr_privat_pct"),
    ]:
        if sc in jvs_ro.columns:
            rq[dc] = pd.to_numeric(jvs_ro[sc], errors="coerce").reindex(q_idx)

    # ECFIN quarterly labour shortage (industry, services, construction)
    fl28 = pd.read_csv(STAGED / "date_suplimentare" / "28_lipsa_forta_munca_factor_lim.csv").set_index("trimestru")
    for sc, dc in [
        ("RO|BS-FLP3-PC|SA", "ecfin_fl_industrie_sa"),
        ("RO|BS-FLB3-PC|SA", "ecfin_fl_servicii_sa"),
        ("RO|BUIL.Q2.F4S|SA_medie_trimestriala_DERIVAT", "ecfin_fl_constructii_sa"),
    ]:
        if sc in fl28.columns:
            rq[dc] = pd.to_numeric(fl28[sc], errors="coerce").reindex(q_idx)

    # Quarterly averages of core monthly targets
    m_sub = monthly_df.loc[(monthly_df.index >= "2000-01") & (monthly_df.index <= "2026-12")].copy()
    m_sub["quarter"] = [f"{m[:4]}-Q{(int(m[5:7]) - 1)//3 + 1}" for m in m_sub.index]
    agg_cols = [
        "u_bim_sa", "u_anofm_nsa", "ipc_yoy_pct",
        "w_net_spliced_total", "w_net_spliced_privat_total", "w_net_spliced_bugetar",
        "w_brut_adj2018_total", "w_real_yoy_fisher_pct", "salariati_efectiv_mii",
        "ecfin_esi", "ecfin_eei", "bcr_pmi_headline_sa",
    ]
    agg_cols = [c for c in agg_cols if c in m_sub.columns]
    q_means = m_sub.groupby("quarter")[agg_cols].mean()
    q_means.columns = [f"qmean_{c}" for c in q_means.columns]
    rq = rq.join(q_means, how="left")

    return rq, panel_q


def build_feature_catalog(m_df: pd.DataFrame, q_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for freq, frame in [("monthly", m_df), ("quarterly", q_df)]:
        for col in frame.columns:
            s = frame[col]
            non_na = s.dropna()
            n_obs = len(non_na)
            first_d = str(non_na.index[0]) if n_obs else ""
            last_d = str(non_na.index[-1]) if n_obs else ""
            pct_miss = round(100.0 * (1.0 - n_obs / len(frame)), 1)
            if freq == "monthly":
                grp, lag, kf = lookup_pub_lag(col, cfg)
            else:
                if col.startswith(("jvs_", "jvr_", "beveridge_", "ecfin_fl_")):
                    grp, lag, kf = "jvs_beveridge", 50, False
                elif col.startswith("qmean_"):
                    grp, lag, kf = "monthly_target_qmean", 45, False
                else:
                    grp, lag, kf = "national_accounts_lfs", 68, False
            rows.append({
                "frequency": freq,
                "column": col,
                "group": grp,
                "dtype": str(s.dtype),
                "n_obs": n_obs,
                "pct_missing": pct_miss,
                "first_period": first_d,
                "last_period": last_d,
                "pub_lag_days": lag,
                "is_known_future": kf,
            })
    return pd.DataFrame(rows)


def main():
    PROC.mkdir(parents=True, exist_ok=True)
    ds_cfg = load_yaml("data_sources.yaml")

    print("Building master_ro_monthly ...")
    m_df, caen_audit, retro_df = build_monthly_master()
    m_df.to_parquet(PROC / "master_ro_monthly.parquet")
    m_df.to_csv(PROC / "master_ro_monthly.csv")
    caen_audit.to_csv(PROC / "caen_2025_overlap_audit.csv", index=False)
    retro_df.to_csv(PROC / "oug79_2017_retropolation_params.csv", index=False)
    print(f"  master_ro_monthly: {m_df.shape[0]} rows x {m_df.shape[1]} cols")

    print("Building master_ro_quarterly & panel_cee_quarterly ...")
    q_df, panel_q = build_quarterly_master(m_df)
    q_df.to_parquet(PROC / "master_ro_quarterly.parquet")
    q_df.to_csv(PROC / "master_ro_quarterly.csv")
    panel_q.to_parquet(PROC / "panel_cee_quarterly.parquet", index=False)
    panel_q.to_csv(PROC / "panel_cee_quarterly.csv", index=False)
    print(f"  master_ro_quarterly: {q_df.shape[0]} rows x {q_df.shape[1]} cols")
    print(f"  panel_cee_quarterly: {panel_q.shape[0]} rows x {panel_q.shape[1]} cols")

    print("Saving panel_cee_monthly ...")
    p_m = pd.read_csv(STAGED / "date_suplimentare" / "36_lunar_cee_COMPLETAT.csv")
    p_m.to_parquet(PROC / "panel_cee_monthly.parquet", index=False)
    p_m.to_csv(PROC / "panel_cee_monthly.csv", index=False)
    print(f"  panel_cee_monthly: {p_m.shape[0]} rows x {p_m.shape[1]} cols")

    print("Writing feature_catalog.csv ...")
    cat = build_feature_catalog(m_df, q_df, ds_cfg)
    cat.to_csv(PROC / "feature_catalog.csv", index=False)
    print(f"  feature_catalog: {len(cat)} entries")

    print("\n=== CAEN Rev.2 vs Rev.3 2025 OVERLAP AUDIT ===")
    print(caen_audit.to_string(index=False))
    print("\n=== OUG 79/2017 RETROPOLATION PARAMS ===")
    print(retro_df.to_string(index=False))


if __name__ == "__main__":
    main()
