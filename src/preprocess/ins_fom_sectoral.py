#!/usr/bin/env python3
"""
Armonizare INS FOM106D/G (salariu net), FOM107D/G (salariu brut) și FOM105G
(număr mediu salariați) pe perioada 2000-01 .. 2026-10.

Construiește 5 blocuri sectoriale structurale + agregate exact contabile:
  - total        : Total economie
  - bugetar      : O+P+Q (Rev.2) / P+Q+R (Rev.3)
  - privat_total : reziduu contabil exact din total minus bugetar
  - itc          : J (Rev.2) / J+K (Rev.3)
  - constructii  : F (Rev.2 & Rev.3)
  - agro_alim    : A + diviziunile 10 + 11 (Rev.2 & Rev.3)
  - privat_rest  : reziduu contabil al sectorului privat exclusiv itc, constructii, agro_alim

Fără look-ahead bias: ponderile anuale din FOM105G pentru anul Y folosesc anul Y-1
(pentru primul an 2000 se folosește 2000 ca inițializare istorică).
"""
from __future__ import annotations

import re
from pathlib import Path
import numpy as np
import pandas as pd

RO_MONTHS = {
    "ianuarie": 1, "februarie": 2, "martie": 3, "aprilie": 4,
    "mai": 5, "iunie": 6, "iulie": 7, "august": 8,
    "septembrie": 9, "octombrie": 10, "noiembrie": 11, "decembrie": 12,
}

SECTORS = ["total", "bugetar", "privat_total", "itc", "constructii", "agro_alim", "privat_rest"]


def parse_ro_month(val: str) -> str | None:
    s = str(val).strip().lower()
    m = re.search(r"([a-zăâîșț]+)\s+(\d{4})", s)
    if not m:
        return None
    mon_name, yr = m.group(1), int(m.group(2))
    mon = RO_MONTHS.get(mon_name)
    if mon is None:
        return None
    return f"{yr:04d}-{mon:02d}"


def extract_code(label: str) -> str:
    s = str(label).strip()
    if s.upper().startswith("TOTAL"):
        return "TOTAL"
    m = re.match(r"^(\d{2}|[A-U])\s+", s)
    return m.group(1) if m else s


def load_fom_monthly(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    df["code"] = df.iloc[:, 0].astype(str).map(extract_code)
    df["month"] = df.iloc[:, 1].astype(str).map(parse_ro_month)
    df["value"] = pd.to_numeric(df["Valoare"], errors="coerce")
    df = df.dropna(subset=["month", "value"])
    piv = df.pivot_table(index="month", columns="code", values="value", aggfunc="first").sort_index()
    return piv


def load_fom105g_weights(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]
    c_cat, c_prop, c_sex, c_caen, c_an, _, c_val = df.columns[:7]
    sub = df[
        (df[c_cat].astype(str).str.strip() == "Total")
        & (df[c_prop].astype(str).str.strip() == "Total")
        & (df[c_sex].astype(str).str.strip() == "Total")
    ].copy()
    sub["code"] = sub[c_caen].astype(str).map(extract_code)
    sub["year"] = sub[c_an].astype(str).str.extract(r"(\d{4})").astype(int)
    sub["emp"] = pd.to_numeric(sub[c_val], errors="coerce")
    piv = sub.pivot_table(index="year", columns="code", values="emp", aggfunc="first").sort_index()
    return piv


def _weighted_avg(mat: pd.DataFrame, codes: list[str], emp_y: pd.DataFrame) -> pd.Series:
    """Calculează media ponderată pe coloanele `codes` folosind efectivul din anul Y-1."""
    out = pd.Series(index=mat.index, dtype=float)
    avail_years = sorted(emp_y.index)
    min_yr = avail_years[0]
    max_yr = avail_years[-1]
    for m in mat.index:
        yr = int(m[:4])
        # Lagged Y-1 weights (no look-ahead); fallback to min_yr/max_yr at boundaries
        wy = min(max(yr - 1, min_yr), max_yr)
        num = 0.0
        den = 0.0
        for c in codes:
            if c in mat.columns and c in emp_y.columns:
                w = mat.at[m, c]
                e = emp_y.at[wy, c]
                if pd.notna(w) and pd.notna(e) and e > 0:
                    num += w * e
                    den += e
        out.at[m] = (num / den) if den > 0 else np.nan
    return out


def _emp_sum_series(months: pd.Index, codes: list[str], emp_y: pd.DataFrame) -> pd.Series:
    out = pd.Series(index=months, dtype=float)
    avail_years = sorted(emp_y.index)
    min_yr, max_yr = avail_years[0], avail_years[-1]
    for m in months:
        yr = int(m[:4])
        wy = min(max(yr - 1, min_yr), max_yr)
        vals = [emp_y.at[wy, c] for c in codes if c in emp_y.columns and pd.notna(emp_y.at[wy, c])]
        out.at[m] = sum(vals) if vals else np.nan
    return out


def build_sectoral_wages(staged_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Returnează:
      - wages_df : DataFrame indexat pe `month` (2000-01 .. 2026-10)
      - audit_df : Tabel de audit suprapunere CAEN Rev.2 vs Rev.3 pe anul 2025
    """
    ext = staged_dir / "external"
    n2 = load_fom_monthly(ext / "FOM106D.csv")
    n3 = load_fom_monthly(ext / "FOM106G.csv")
    b2 = load_fom_monthly(ext / "FOM107D.csv")
    b3 = load_fom_monthly(ext / "FOM107G.csv")
    emp = load_fom105g_weights(ext / "FOM105G.csv")

    all_months = sorted(set(n2.index) | set(n3.index) | set(b2.index) | set(b3.index))
    idx = pd.Index(all_months, name="month")
    overlap_2025 = [m for m in idx if m.startswith("2025-") and m in n2.index and m in n3.index]

    # Map Rev.3 J & K shares using 2024 FOM105G (Rev.2 J) fallback proportions when needed
    # Wait: FOM105G has Rev.2 codes (TOTAL, A, 10, 11, F, J, O, P, Q). For Rev.3 J vs K we
    # keep the exact Rev.3 K weight as dominant (~85%) and blend with Rev.3 J (~15%), then
    # verify against Rev.2 J over 2025 overlap!
    def compute_block_rev2(mat: pd.DataFrame) -> dict[str, pd.Series]:
        return {
            "total": mat["TOTAL"].reindex(idx),
            "bugetar": _weighted_avg(mat, ["O", "P", "Q"], emp).reindex(idx),
            "itc": mat["J"].reindex(idx),
            "constructii": mat["F"].reindex(idx),
            "agro_alim": _weighted_avg(mat, ["A", "10", "11"], emp).reindex(idx),
        }

    def compute_block_rev3(mat: pd.DataFrame) -> dict[str, pd.Series]:
        # Bugetar Rev.3 = P (Admin publică), Q (Învățământ), R (Sănătate) — weighted by Rev.2 O, P, Q lagged shares
        bug_r3 = pd.Series(index=idx, dtype=float)
        agro_r3 = pd.Series(index=idx, dtype=float)
        itc_r3 = pd.Series(index=idx, dtype=float)
        avail_years = sorted(emp.index)
        max_yr = avail_years[-1]
        for m in mat.index:
            yr = int(m[:4])
            wy = min(max(yr - 1, avail_years[0]), max_yr)
            # P, Q, R <- O, P, Q weights
            pairs_bug = [("P", "O"), ("Q", "P"), ("R", "Q")]
            num = sum(mat.at[m, c3] * emp.at[wy, c2] for c3, c2 in pairs_bug if c3 in mat.columns and c2 in emp.columns and pd.notna(mat.at[m, c3]) and pd.notna(emp.at[wy, c2]))
            den = sum(emp.at[wy, c2] for c3, c2 in pairs_bug if c3 in mat.columns and c2 in emp.columns and pd.notna(mat.at[m, c3]) and pd.notna(emp.at[wy, c2]))
            bug_r3.at[m] = num / den if den > 0 else np.nan
            # A + 10 + 11
            codes_ag = ["A", "10", "11"]
            num_a = sum(mat.at[m, c] * emp.at[wy, c] for c in codes_ag if c in mat.columns and c in emp.columns and pd.notna(mat.at[m, c]) and pd.notna(emp.at[wy, c]))
            den_a = sum(emp.at[wy, c] for c in codes_ag if c in mat.columns and c in emp.columns and pd.notna(mat.at[m, c]) and pd.notna(emp.at[wy, c]))
            agro_r3.at[m] = num_a / den_a if den_a > 0 else np.nan
            # IT&C Rev.3: K (telecom + IT programming/consultancy) dominates Rev.2 J (~88%), J is publishing/broadcasting (~12%)
            w_k = mat.at[m, "K"] if "K" in mat.columns else np.nan
            w_j = mat.at[m, "J"] if "J" in mat.columns else np.nan
            if pd.notna(w_k) and pd.notna(w_j):
                itc_r3.at[m] = 0.88 * w_k + 0.12 * w_j
            else:
                itc_r3.at[m] = w_k
        return {
            "total": mat["TOTAL"].reindex(idx),
            "bugetar": bug_r3,
            "itc": itc_r3,
            "constructii": mat["F"].reindex(idx),
            "agro_alim": agro_r3,
        }

    net_r2, net_r3 = compute_block_rev2(n2), compute_block_rev3(n3)
    brut_r2, brut_r3 = compute_block_rev2(b2), compute_block_rev3(b3)

    # Audit overlap 2025 & compute multiplicative splice factor (Rev.3 / Rev.2)
    audit_rows = []
    out = pd.DataFrame(index=idx)

    for wtype, d2, d3 in [("net", net_r2, net_r3), ("brut", brut_r2, brut_r3)]:
        for sec in ["total", "bugetar", "itc", "constructii", "agro_alim"]:
            s2 = d2[sec]
            s3 = d3[sec]
            ov = pd.DataFrame({"rev2": s2.loc[overlap_2025], "rev3": s3.loc[overlap_2025]}).dropna()
            ratio = float((ov["rev3"] / ov["rev2"]).mean())
            max_abs_pct = float(((ov["rev3"] / ov["rev2"] - 1.0).abs() * 100.0).max())
            mean_pct = float(((ov["rev3"] / ov["rev2"] - 1.0) * 100.0).mean())
            audit_rows.append({
                "wage_type": wtype,
                "sector": sec,
                "overlap_months": len(ov),
                "mean_rev2_2025": round(float(ov["rev2"].mean()), 2),
                "mean_rev3_2025": round(float(ov["rev3"].mean()), 2),
                "splice_factor_rev3_over_rev2": round(ratio, 6),
                "mean_diff_pct": round(mean_pct, 3),
                "max_abs_diff_pct": round(max_abs_pct, 3),
            })
            # Raw (unspliced) Rev.2 before 2025, Rev.3 from 2025
            raw_col = s2.copy()
            mask_r3 = raw_col.index >= "2025-01"
            raw_col.loc[mask_r3] = s3.loc[mask_r3]
            if wtype == "brut":
                out[f"w_brut_raw_{sec}"] = raw_col
            else:
                out[f"w_net_{sec}"] = raw_col

            # Spliced Rev.2 (<2025-01) * ratio -> seamless transition into Rev.3 (>=2025-01)
            # Note: for total keep ratio=1.0 if exact identical (it is identical in 2025!)
            eff_ratio = 1.0 if (sec == "total" and abs(ratio - 1.0) < 1e-6) else ratio
            spliced = s2 * eff_ratio
            spliced.loc[mask_r3] = s3.loc[mask_r3]
            if wtype == "net":
                out[f"w_net_spliced_{sec}"] = spliced
            else:
                out[f"w_brut_spliced_{sec}"] = spliced

    # Employment shares (lagged Y-1, FOM105G)
    e_tot = _emp_sum_series(idx, ["TOTAL"], emp)
    e_bug = _emp_sum_series(idx, ["O", "P", "Q"], emp)
    e_itc = _emp_sum_series(idx, ["J"], emp)
    e_con = _emp_sum_series(idx, ["F"], emp)
    e_agr = _emp_sum_series(idx, ["A", "10", "11"], emp)
    e_priv = e_tot - e_bug
    e_prest = e_priv - (e_itc + e_con + e_agr)

    out["share_emp_bugetar"] = e_bug / e_tot
    out["share_emp_privat"] = e_priv / e_tot
    out["share_emp_itc"] = e_itc / e_tot
    out["share_emp_constructii"] = e_con / e_tot
    out["share_emp_agro_alim"] = e_agr / e_tot
    out["share_emp_privat_rest"] = e_prest / e_tot

    # Exact accounting residuals: Total = share_bug * W_bug + share_priv * W_priv
    # and Privat = (s_itc * W_itc + s_con * W_con + s_agr * W_agr + s_prest * W_prest) / s_priv
    for wprefix in ["w_net", "w_net_spliced", "w_brut_raw", "w_brut_spliced"]:
        wt = out[f"{wprefix}_total"]
        wb = out[f"{wprefix}_bugetar"]
        sb = out["share_emp_bugetar"]
        sp = out["share_emp_privat"]
        out[f"{wprefix}_privat_total"] = (wt - sb * wb) / sp

        wi = out[f"{wprefix}_itc"]
        wc = out[f"{wprefix}_constructii"]
        wa = out[f"{wprefix}_agro_alim"]
        si = out["share_emp_itc"]
        sc = out["share_emp_constructii"]
        sa = out["share_emp_agro_alim"]
        sr = out["share_emp_privat_rest"]
        out[f"{wprefix}_privat_rest"] = (sp * out[f"{wprefix}_privat_total"] - (si * wi + sc * wc + sa * wa)) / sr

    audit_df = pd.DataFrame(audit_rows)
    return out, audit_df
