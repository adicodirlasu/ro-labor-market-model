#!/usr/bin/env python3
"""
Motorul Tax Wedge România (2000-01 .. 2028-12):
  - 2000-01..2004-12: CAS + CASS + șomaj angajat, deducere personală de bază
    și cele 5 tranșe progresive 18%–40% (ROL; 1 RON = 10.000 ROL).
    Notă: pentru 2000-07..2000-12 (unde tabelul HG 611/2000 lipsește din sursele primare)
    se aplică carry-forward tehnic al tranșelor HG 1065/1999 cu flag explicit.
  - 2005-01..2017-12: cota unică 16% (scutire impozit pentru IT din 2002-01).
  - 2018-01..2028-12: CAS=25%, CASS=10%, impozit=10%, CAM=2.25%, plus facilitățile
    sectoriale exacte (OUG 114/2018, Legea 135/2022, OG 16/2022 plafon 10.000 RON,
    Legea 296/2023 + OUG 93/2023, eliminarea OUG 156/2024 la 2025-01) și suma
    netaxabilă la salariul minim (2022-06..2027-12).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def _progressive_tax_rol(taxable_rol: float, brackets: pd.DataFrame) -> float:
    if taxable_rol <= 0:
        return 0.0
    for _, br in brackets.iterrows():
        lo = float(br["venit_lunar_impozabil_min_ROL"])
        hi_raw = br["venit_lunar_impozabil_max_ROL"]
        hi = float(hi_raw) if pd.notna(hi_raw) and str(hi_raw).strip() != "" else np.inf
        if lo <= taxable_rol <= hi:
            fix = float(br["suma_fixa_ROL"])
            rate = float(br["cota_marginala_pct"]) / 100.0
            base = lo - 1.0 if lo > 0 else 0.0
            return fix + rate * (taxable_rol - base)
    # Fallback above last bracket
    last = brackets.iloc[-1]
    lo = float(last["venit_lunar_impozabil_min_ROL"])
    fix = float(last["suma_fixa_ROL"])
    rate = float(last["cota_marginala_pct"]) / 100.0
    return fix + rate * (taxable_rol - (lo - 1.0))


class TaxWedgeEngine:
    def __init__(self, staged_dir: Path):
        p_mat = staged_dir / "date_ramase" / "04_salariu_minim_fiscalitate" / "04_Matrice_fiscala_salarii_RO_lunar_2000_2028_COMPLETAT.csv"
        p_bar = staged_dir / "date_ramase" / "04_salariu_minim_fiscalitate" / "04_barem_impozit_progresiv_2000_2004_COMPLETAT.csv"
        p_fac = staged_dir / "date_suplimentare" / "20_facilitati_sectoriale_lunar.csv"

        self.mat = pd.read_csv(p_mat).set_index("luna").sort_index()
        bar = pd.read_csv(p_bar)
        self.bar = bar.dropna(subset=["transa"]).sort_values(["perioada_start", "transa"]).copy()

        fac = pd.read_csv(p_fac)
        sec_map = {
            "IT_creare_programe_calculator": "itc",
            "constructii": "constructii",
            "agricultura_industrie_alimentara": "agro_alim",
        }
        fac["sec_key"] = fac["sector"].map(sec_map)
        self.fac = {}
        for sk, g in fac.groupby("sec_key"):
            self.fac[sk] = g.set_index("luna").sort_index()

    def _get_brackets(self, month: str) -> tuple[pd.DataFrame, bool]:
        if "2000-07" <= month <= "2000-12":
            # HG 611/2000 table unavailable publicly -> technical carry-forward flagged
            return self.bar[(self.bar["perioada_start"] <= "2000-06") & (self.bar["perioada_sfarsit"] >= "2000-01")], True
        sub = self.bar[(self.bar["perioada_start"] <= month) & (self.bar["perioada_sfarsit"] >= month)]
        return sub, False

    def compute_net_from_gross(
        self,
        gross_ron: float,
        month: str,
        sector: str = "total",
        apply_min_wage_allowance: bool = False,
        override_min_wage: float | None = None,
        override_allowance: float | None = None,
        override_threshold: float | None = None,
    ) -> dict:
        if pd.isna(gross_ron) or gross_ron <= 0 or month not in self.mat.index:
            return {"net_ron": np.nan, "tau_employee": np.nan, "tau_total_cost": np.nan, "employer_cost_ron": np.nan, "flag": "NA"}

        r = self.mat.loc[month]
        cas_ee = float(r["CAS_angajat_pct"]) / 100.0
        cass_ee = float(r["CASS_angajat_pct"]) / 100.0
        unemp_ee = float(r["somaj_angajat_pct"]) / 100.0 if pd.notna(r["somaj_angajat_pct"]) else 0.0

        cas_er = float(r["CAS_angajator_pct"]) / 100.0
        cass_er = float(r["CASS_angajator_pct"]) / 100.0
        unemp_er = float(r["somaj_angajator_pct"]) / 100.0 if pd.notna(r["somaj_angajator_pct"]) else 0.0
        cci_er = float(r["CCI_concedii_indemnizatii_angajator_pct"]) / 100.0 if pd.notna(r["CCI_concedii_indemnizatii_angajator_pct"]) else 0.0
        fgcs_er = float(r["FGCS_angajator_pct"]) / 100.0 if pd.notna(r["FGCS_angajator_pct"]) else 0.0
        acc_min = float(r["accidente_munca_angajator_min_pct"]) / 100.0 if pd.notna(r["accidente_munca_angajator_min_pct"]) else 0.0
        acc_max = float(r["accidente_munca_angajator_max_pct"]) / 100.0 if pd.notna(r["accidente_munca_angajator_max_pct"]) else 0.0
        acc_mid = 0.5 * (acc_min + acc_max)
        cam_er = float(r["CAM_angajator_pct"]) / 100.0 if pd.notna(r["CAM_angajator_pct"]) else 0.0

        er_rate = cas_er + cass_er + unemp_er + cci_er + fgcs_er + acc_mid + cam_er
        flag = "OK"

        # Determine non-taxable minimum wage allowance
        allow = 0.0
        if apply_min_wage_allowance:
            a_val = override_allowance if override_allowance is not None else (float(r["suma_netaxabila_RON"]) if pd.notna(r["suma_netaxabila_RON"]) else 0.0)
            p_val = override_threshold if override_threshold is not None else (float(r["prag_brut_suma_netaxabila_RON"]) if pd.notna(r["prag_brut_suma_netaxabila_RON"]) else np.inf)
            if a_val > 0 and gross_ron <= p_val:
                allow = min(a_val, gross_ron)

        # Check sectoral facilities
        fac_active = False
        fac_row = None
        if sector in self.fac and month in self.fac[sector].index:
            fr = self.fac[sector].loc[month]
            if pd.notna(fr["facilitate_activa"]) and int(fr["facilitate_activa"]) == 1:
                fac_active = True
                fac_row = fr

        if month <= "2004-12":
            # Progressive income tax in ROL (1 RON = 10,000 ROL)
            ee_contrib = gross_ron * (cas_ee + cass_ee + unemp_ee)
            net_after_sc = gross_ron - ee_contrib
            brackets, is_cf = self._get_brackets(month)
            if is_cf:
                flag = "CF_HG1065_FOR_HG611"
            ded_rol = float(brackets["deducere_personala_baza_ROL"].iloc[0])
            taxable_rol = max(0.0, net_after_sc * 10000.0 - ded_rol)
            if fac_active and sector == "itc":
                tax_ron = 0.0
            else:
                tax_ron = _progressive_tax_rol(taxable_rol, brackets) / 10000.0
            net_ron = net_after_sc - tax_ron
            er_cost = gross_ron * (1.0 + er_rate)
        else:
            pit_std = float(r["impozit_venit_pct"]) / 100.0
            if fac_active and fac_row is not None:
                # Apply cap if defined (e.g., 10,000 RON in OG 16/2022 & Legea 296/2023)
                cap_raw = fac_row["plafon_brut_scutire_RON"]
                cap = float(cap_raw) if pd.notna(cap_raw) and str(cap_raw).strip() != "" else np.inf
                elig_gross = min(gross_ron, cap)
                excess_gross = max(0.0, gross_ron - cap)

                cas_elig = float(fac_row["CAS_eligibili_pct"]) / 100.0 if pd.notna(fac_row["CAS_eligibili_pct"]) else cas_ee
                cass_elig = float(fac_row["CASS_eligibili_pct"]) / 100.0 if pd.notna(fac_row["CASS_eligibili_pct"]) else cass_ee
                pit_elig = float(fac_row["impozit_venit_eligibili_pct"]) / 100.0 if pd.notna(fac_row["impozit_venit_eligibili_pct"]) else pit_std

                sc_elig = elig_gross * (cas_elig + cass_elig + unemp_ee)
                sc_exc = excess_gross * (cas_ee + cass_ee + unemp_ee)
                tax_elig = max(0.0, elig_gross - sc_elig) * pit_elig
                tax_exc = max(0.0, excess_gross - sc_exc) * pit_std
                net_ron = gross_ron - (sc_elig + sc_exc + tax_elig + tax_exc)
                er_cost = gross_ron * (1.0 + er_rate)
            else:
                taxable_base = max(0.0, gross_ron - allow)
                sc = taxable_base * (cas_ee + cass_ee + unemp_ee)
                pit = max(0.0, taxable_base - sc) * pit_std
                net_ron = gross_ron - sc - pit
                er_cost = gross_ron + taxable_base * er_rate

        tau_ee = 1.0 - (net_ron / gross_ron)
        tau_tot = 1.0 - (net_ron / er_cost)
        return {
            "net_ron": net_ron,
            "tau_employee": tau_ee,
            "tau_total_cost": tau_tot,
            "employer_cost_ron": er_cost,
            "flag": flag,
        }

    def build_tax_wedge_frame(self, wages_df: pd.DataFrame) -> pd.DataFrame:
        """
        Construiește matricea lunară tax wedge legal vs. empiric (2000-01 .. 2028-12).
        """
        idx = self.mat.index
        out = pd.DataFrame(index=idx)

        # Copy key statutory parameters (clean snake_case names)
        col_map = {
            "CAS_angajat_pct": "cas_angajat_pct",
            "CAS_angajator_pct": "cas_angajator_pct",
            "CASS_angajat_pct": "cass_angajat_pct",
            "CASS_angajator_pct": "cass_angajator_pct",
            "somaj_angajat_pct": "somaj_pct_angajat",
            "somaj_angajator_pct": "somaj_pct_angajator",
            "CCI_concedii_indemnizatii_angajator_pct": "cci_pct_angajator",
            "FGCS_angajator_pct": "fgcs_pct_angajator",
            "CAM_angajator_pct": "cam_pct_angajator",
            "impozit_venit_pct": "impozit_venit_pct",
            "suma_netaxabila_RON": "suma_netaxabila_ron",
            "prag_brut_suma_netaxabila_RON": "prag_brut_suma_netaxabila_ron",
            "salariu_minim_general_RON": "min_wage_general_ron",
            "salariu_minim_constructii_RON": "min_wage_constructii_ron",
            "salariu_minim_agricultura_alimentara_RON": "min_wage_agro_ron",
            "regim_impozit_venit": "regim_impozit_venit",
        }
        for src_c, dst_c in col_map.items():
            if src_c in self.mat.columns:
                out[dst_c] = self.mat[src_c]

        # Sectoral active facility flags
        for sk in ["itc", "constructii", "agro_alim"]:
            s_fac = self.fac[sk]["facilitate_activa"].reindex(idx).fillna(0).astype(int)
            out[f"facilitate_activa_{sk}"] = s_fac

        # Compute statutory tau_legal and employer total wedge across all months 2000-01..2028-12
        # For future months (> last observed wage), hold last observed nominal wage constant
        # (purely to isolate pure statutory policy changes in tau_legal and tax_wedge_shock!)
        sectors_eval = ["total", "bugetar", "privat_rest", "itc", "constructii", "agro_alim"]
        for sec in sectors_eval:
            w_col = f"w_brut_raw_{sec}"
            w_series = wages_df[w_col].reindex(idx).ffill()
            tau_ee_list = []
            tau_tot_list = []
            flag_list = []
            for m in idx:
                res = self.compute_net_from_gross(w_series.at[m], m, sector=sec, apply_min_wage_allowance=False)
                tau_ee_list.append(res["tau_employee"])
                tau_tot_list.append(res["tau_total_cost"])
                flag_list.append(res["flag"])
            out[f"tau_legal_{sec}"] = tau_ee_list
            out[f"tax_wedge_total_cost_{sec}"] = tau_tot_list
            # Shock metric from Arhitectura §4.2: delta ln(1 / (1 - tau_legal))
            inv_wedge = np.log(1.0 / (1.0 - out[f"tau_legal_{sec}"].clip(upper=0.95)))
            out[f"tax_wedge_shock_1m_{sec}"] = inv_wedge.diff(1)
            out[f"tax_wedge_shock_12m_{sec}"] = inv_wedge.diff(12)

        # Minimum wage net (exact with non-taxable allowance!)
        mw_net = []
        mw_tau = []
        for m in idx:
            mw_g = out.at[m, "min_wage_general_ron"]
            res = self.compute_net_from_gross(mw_g, m, sector="total", apply_min_wage_allowance=True)
            mw_net.append(res["net_ron"])
            mw_tau.append(res["tau_employee"])
        out["min_wage_general_net_ron"] = mw_net
        out["tau_legal_min_wage"] = mw_tau

        # Empirical tau_emp = 1 - w_net / w_brut_raw (for observed wage months)
        for sec in ["total", "bugetar", "privat_total", "privat_rest", "itc", "constructii", "agro_alim"]:
            wn = wages_df[f"w_net_{sec}"].reindex(idx)
            wb = wages_df[f"w_brut_raw_{sec}"].reindex(idx)
            out[f"tau_emp_{sec}"] = 1.0 - (wn / wb)

        return out
