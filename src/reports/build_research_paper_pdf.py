#!/usr/bin/env python3
"""
Generează lucrarea științifică completă (working paper academic) RO-LaborCast 12–24M:
  - ro_laborcast/reports/RO_LaborCast_Research_Paper_2026.md (cu formule LaTeX curate)
  - ro_laborcast/reports/RO_LaborCast_Research_Paper_2026.html (ecuații HTML+CSS+Unicode
    fără LaTeX brut, diagramă arhitecturală SVG inline, 12 figuri 300-DPI base64,
    11 tabele generate dinamic din datele Etapelor 1–4, 34 referințe bibliografice)
Conversia HTML -> PDF se execută ulterior cu Google Chrome headless.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
S2 = PROC / "stage2"
S3 = PROC / "stage3"
S4 = PROC / "stage4"
FIG = ROOT / "reports" / "figures"
MD_OUT = ROOT / "reports" / "RO_LaborCast_Research_Paper_2026.md"
HTML_OUT = ROOT / "reports" / "RO_LaborCast_Research_Paper_2026.html"


def _b64(fname: str) -> str:
    return base64.b64encode((FIG / fname).read_bytes()).decode("ascii")


def _fmt(v: float, d: int = 2, sign: bool = False) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    s = f"{v:+.{d}f}" if sign else f"{v:,.{d}f}"
    return s.replace(".", ",") if sign else s.replace(",", " ").replace(".", ",")


def _eq(html_expr: str, num: int) -> str:
    return f'<div class="eq-row"><div class="eq-body">{html_expr}</div><div class="eq-num">({num})</div></div>'


def _frac(top: str, bot: str) -> str:
    return f'<span class="frac"><span class="top">{top}</span><span class="bot">{bot}</span></span>'


def load_all_data() -> dict:
    return {
        "caen": pd.read_csv(PROC / "caen_2025_overlap_audit.csv"),
        "oug79": pd.read_csv(PROC / "oug79_2017_retropolation_params.csv"),
        "stat": pd.read_csv(S2 / "stationarity_adf_kpss.csv"),
        "gr": pd.read_csv(S2 / "granger_causality_results.csv"),
        "mc": json.loads((S2 / "macro_curves_and_cee_audit.json").read_text(encoding="utf-8")),
        "pp": json.loads((S2 / "private_vs_public_diagnostics.json").read_text(encoding="utf-8")),
        "pt": pd.read_csv(S2 / "sectoral_passthrough_oug156.csv"),
        "vif": pd.read_csv(S2 / "vif_audit.csv"),
        "met": pd.read_csv(S3 / "backtest_metrics_summary.csv"),
        "dm": pd.read_csv(S3 / "diebold_mariano_tests.csv"),
        "fish": pd.read_csv(S3 / "fisher_vs_direct_audit.csv"),
        "vint": pd.read_csv(S3 / "vintage_backtest_results.csv"),
        "cee": json.loads((S3 / "cee_panel_pooling_audit.json").read_text(encoding="utf-8")),
        "ens": pd.read_csv(S4 / "ensemble_oos_evaluation.csv"),
        "cov": pd.read_csv(S4 / "conformal_coverage_audit.csv"),
        "ann": pd.read_csv(S4 / "annual_summary_table_2025_2028.csv"),
    }


def _table_rows_caen(df: pd.DataFrame) -> str:
    out = ""
    for _, r in df.iterrows():
        out += f"<tr><td>{r['wage_type'].capitalize()}</td><td><code>{r['sector']}</code></td><td class='num'>{int(r['overlap_months'])}</td><td class='num'>{_fmt(r['mean_rev2_2025'],2)}</td><td class='num'>{_fmt(r['mean_rev3_2025'],2)}</td><td class='num'>{r['splice_factor_rev3_over_rev2']:.6f}</td><td class='num'>{_fmt(r['mean_diff_pct'],3,True)}%</td><td class='num'>{_fmt(r['max_abs_diff_pct'],3)}%</td></tr>"
    return out


def _table_rows_oug79(df: pd.DataFrame) -> str:
    out = ""
    for _, r in df.iterrows():
        out += f"<tr><td><code>{r['sector']}</code></td><td class='num'>{r['beta_step']:.6f}</td><td class='num'>{r['gamma_factor']:.6f}</td><td class='num'><strong>{_fmt(r['r2'],4)}</strong></td><td class='num'>{int(r['n_obs'])}</td><td class='num'>{_fmt(r['mom_201801_raw_pct'],2,True)}%</td><td class='num'>{_fmt(r['mom_201801_adj_pct'],2,True)}%</td></tr>"
    return out


def _table_rows_stat(df: pd.DataFrame) -> str:
    keep = [
        "u_bim_sa", "d1_u_bim_sa", "u_anofm_sa_full", "d1_u_anofm_sa",
        "salariati_efectiv_sa_full", "salariati_yoy_pct", "w_net_yoy_privat_total_pct",
        "w_net_yoy_bugetar_pct", "w_brut_adj2018_yoy_privat_total_pct", "w_real_yoy_fisher_pct",
        "ipc_yoy_pct", "ecfin_eei", "hamilton_gap_ro_pct", "jvr_total_pct", "beveridge_vu_bim",
    ]
    sub = df[df["series"].isin(keep)].set_index("series").reindex([k for k in keep if k in set(df["series"])]).reset_index()
    out = ""
    for _, r in sub.iterrows():
        out += f"<tr><td><code>{r['series']}</code></td><td>{r['frequency']}</td><td class='num'>{int(r['n_obs'])}</td><td class='num'>{_fmt(r['adf_c_p'],4)}</td><td class='num'>{_fmt(r['kpss_c_p'],2)}</td><td class='num'>{_fmt(r['d1_adf_c_p'],4)}</td><td class='num'>{_fmt(r['d1_kpss_c_p'],2)}</td><td><strong>{r['classification']}</strong></td><td>{r['recommended_transform']}</td></tr>"
    return out


def _table_rows_pt(df: pd.DataFrame) -> str:
    out = ""
    names = {"itc": "IT&amp;C (CAEN J / Rev.3 J+K)", "agro_alim": "Agro &amp; Ind. alimentară", "constructii": "Construcții (CAEN F)", "privat_rest": "Privat rest (benchmark)", "bugetar": "Bugetar (O+P+Q)"}
    for _, r in df.iterrows():
        imp = "—" if pd.isna(r["implied_employer_offset_pct"]) else f"~{_fmt(r['implied_employer_offset_pct'],1)}%"
        out += f"<tr><td>{names.get(r['sector'], r['sector'])}</td><td class='num'>{_fmt(r['tau_emp_pre_24h2_pct'],2)}%</td><td class='num'>{_fmt(r['tau_emp_post_25h1_pct'],2)}%</td><td class='num'>{_fmt(r['d_tau_emp_pp'],2,True)}</td><td class='num'>{_fmt(r['req_gross_offset_pct'],2,True)}%</td><td class='num'>{_fmt(r['d_net_yoy_pp'],2,True)}</td><td class='num'>{_fmt(r['d_brut_yoy_pp'],2,True)}</td><td class='num'><strong>{imp}</strong></td></tr>"
    return out


def _table_rows_bt_champions(met: pd.DataFrame, dm: pd.DataFrame) -> str:
    fo = met[met["sample"] == "full_oos"]
    dfo = dm[dm["sample"] == "full_oos"]
    labels = {
        "u_bim_sa": "Șomaj BIM SA (pp)",
        "u_anofm_sa_full": "Șomaj ANOFM SA (pp)",
        "salariati_yoy_pct": "Salariați (YoY %)",
        "w_net_yoy_privat_total_pct": "Salariu net privat (YoY %)",
        "w_net_yoy_bugetar_pct": "Salariu net bugetar (YoY %)",
        "w_real_yoy_fisher_pct": "Salariu real Fisher (YoY %)",
    }
    short = {
        "Naive_RW": "RW", "AR_Benchmark": "AR(2)", "SARIMAX_Policy": "SARIMAX",
        "ARDL_Direct": "ARDL", "BVAR_Minnesota": "BVAR", "Phillips_Structural": "Phillips",
        "Ridge_ML": "Ridge", "ElasticNet_ML": "ENet", "HistGBDT_ML": "HistGBDT",
        "ExtraTrees_ML": "ETrees", "Ensemble_Top3_Causal": "Ens3",
    }
    out = ""
    for t, lbl in labels.items():
        cells = f"<td><strong>{lbl}</strong></td>"
        for h in [1, 3, 6, 12, 18, 24]:
            b = fo[(fo["target"] == t) & (fo["horizon"] == h)].sort_values("rmse").iloc[0]
            dr = dfo[(dfo["target"] == t) & (dfo["horizon"] == h) & (dfo["model"] == b["model"])]
            star = "*" if (len(dr) and bool(dr["beats_rw_05"].iloc[0])) else ""
            cells += f"<td class='num'>{short.get(b['model'], b['model'])}<br><span class='muted'>{_fmt(b['rmse'],3)} ({_fmt(b['rrmse_vs_rw'],2)}{star})</span></td>"
        out += f"<tr>{cells}</tr>"
    return out


def _table_rows_fisher(df: pd.DataFrame) -> str:
    piv = df.pivot(index="method", columns="horizon", values="rrmse_vs_rw")
    # Collapse Best_Direct rows into one clean line
    bd = df[df["kind"] == "direct"].set_index("horizon")["rrmse_vs_rw"]
    order = [
        ("Best Direct Model (per orizont)", [float(bd[h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Fisher(BVAR + BVAR_IPC)", [float(piv.at["Fisher(BVAR_Minnesota+BVAR_IPC)", h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Fisher(Ensemble + AR_IPC)", [float(piv.at["Fisher(Ensemble_Top3_Causal+AR_IPC)", h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Fisher(Ridge + AR_IPC)", [float(piv.at["Fisher(Ridge_ML+AR_IPC)", h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Fisher(ARDL + AR_IPC)", [float(piv.at["Fisher(ARDL_Direct+AR_IPC)", h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Fisher(ARDL + BNR_EXP)", [float(piv.at["Fisher(ARDL_Direct+BNR_EXP)", h]) for h in [1, 3, 6, 12, 18, 24]]),
        ("Naive RW (benchmark)", [1.0] * 6),
    ]
    out = ""
    for i, (lbl, vals) in enumerate(order):
        cls = " class='highlight'" if i == 0 else ""
        tds = "".join(f"<td class='num'>{_fmt(v,3)}</td>" for v in vals)
        out += f"<tr{cls}><td>{lbl}</td>{tds}</tr>"
    return out


def _table_rows_vintage(df: pd.DataFrame) -> str:
    out = ""
    for vn, lbl in [("as_of_2024-12-15", "2024-12-15 (24L)"), ("as_of_2025-12-15", "2025-12-15 (12L)")]:
        pv = df[df["vintage"] == vn].pivot(index="model", columns="target", values="rmse_all")
        for m in ["Naive_RW", "ARDL_Direct", "BVAR_Minnesota", "Ridge_ML", "HistGBDT_ML", "Ensemble_Core3"]:
            if m not in pv.index:
                continue
            r = pv.loc[m]
            out += f"<tr><td>{lbl}</td><td><code>{m}</code></td><td class='num'>{_fmt(r['u_bim_sa'],3)}</td><td class='num'>{_fmt(r['u_anofm_sa_full'],3)}</td><td class='num'>{_fmt(r['salariati_yoy_pct'],3)}</td><td class='num'>{_fmt(r['w_net_yoy_privat_total_pct'],3)}</td><td class='num'>{_fmt(r['w_net_yoy_bugetar_pct'],3)}</td><td class='num'>{_fmt(r['w_real_yoy_fisher_pct'],3)}</td></tr>"
    return out


def _table_rows_ann(ann: pd.DataFrame) -> str:
    sc_map = {"realizat": "Realizat (12M)", "baseline_est": "Est. (10M+2M)", "baseline": "Baseline", "upside": "Upside", "downside": "Downside"}
    out = ""
    for _, r in ann.iterrows():
        cls = " class='highlight'" if r["scenario"] == "baseline" else ""
        out += f"<tr{cls}><td><strong>{int(r['year'])}</strong></td><td>{sc_map.get(r['scenario'], r['scenario'])}</td><td class='num'>{_fmt(r['u_bim_sa_pct'],2)}</td><td class='num'>{_fmt(r['u_anofm_sa_pct'],2)}</td><td class='num'>{_fmt(r['salariati_yoy_pct'],2,True)}</td><td class='num'><strong>{_fmt(r['w_net_total_ron'],0)}</strong></td><td class='num'>{_fmt(r['w_brut_total_ron'],0)}</td><td class='num'>{_fmt(r['w_net_yoy_privat_pct'],2,True)}</td><td class='num'>{_fmt(r['w_net_yoy_bugetar_pct'],2,True)}</td><td class='num'>{_fmt(r['w_real_yoy_fisher_pct'],2,True)}</td><td class='num'>{_fmt(r['ipc_yoy_pct'],2)}</td></tr>"
    return out


def _table_rows_sectors(ann: pd.DataFrame) -> str:
    r25 = ann[(ann["year"] == 2025) & (ann["scenario"] == "realizat")].iloc[0]
    r26 = ann[(ann["year"] == 2026) & (ann["scenario"] == "baseline_est")].iloc[0]
    r27 = ann[(ann["year"] == 2027) & (ann["scenario"] == "baseline")].iloc[0]
    r28b = ann[(ann["year"] == 2028) & (ann["scenario"] == "baseline")].iloc[0]
    r28u = ann[(ann["year"] == 2028) & (ann["scenario"] == "upside")].iloc[0]
    r28d = ann[(ann["year"] == 2028) & (ann["scenario"] == "downside")].iloc[0]
    secs = [
        ("IT&amp;C (4,57%)", "w_net_itc_ron"),
        ("Privat rest (62,22%)", "w_net_privat_rest_ron"),
        ("Bugetar (18,56%)", "w_net_bugetar_ron"),
        ("Construcții (8,62%)", "w_net_constructii_ron"),
        ("Agro &amp; Ind. alimentară (6,03%)", "w_net_agro_alim_ron"),
        ("Total Economie (net)", "w_net_total_ron"),
    ]
    out = ""
    for lbl, c in secs:
        cls = " class='highlight'" if c == "w_net_total_ron" else ""
        out += f"<tr{cls}><td>{lbl}</td><td class='num'>{_fmt(r25[c],0)}</td><td class='num'>{_fmt(r26[c],0)}</td><td class='num'>{_fmt(r27[c],0)}</td><td class='num'><strong>{_fmt(r28b[c],0)}</strong></td><td class='num'>{_fmt(r28u[c],0)}</td><td class='num'>{_fmt(r28d[c],0)}</td></tr>"
    return out


def build_svg_arch() -> str:
    return """
    <svg viewBox="0 0 860 155" width="100%" xmlns="http://www.w3.org/2000/svg" style="margin:8px 0;">
      <defs>
        <marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto">
          <path d="M0,0 L0,6 L8,3 z" fill="#1f4e78"/>
        </marker>
      </defs>
      <rect x="6" y="14" width="192" height="126" rx="6" fill="#eef4f9" stroke="#1f4e78" stroke-width="1.5"/>
      <rect x="6" y="14" width="192" height="25" rx="6" fill="#163a5f"/>
      <text x="102" y="31" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#fff" text-anchor="middle">STRATUL 1: PRE-MODELING SHIELD</text>
      <text x="16" y="56" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• 69 surse SHA-256 (INS/Eurostat/</text>
      <text x="22" y="68" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">ANOFM/BNR/CNSP/IGI)</text>
      <text x="16" y="84" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Splice CAEN Rev.2 → Rev.3 (2025)</text>
      <text x="16" y="99" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Retropolare OUG 79/2017 (R²≥0,994)</text>
      <text x="16" y="114" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Motor Tax Wedge 2000–2028</text>
      <text x="16" y="129" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Snapshot-uri ragged-edge</text>

      <line x1="198" y1="77" x2="220" y2="77" stroke="#1f4e78" stroke-width="1.8" marker-end="url(#arr)"/>

      <rect x="224" y="14" width="192" height="126" rx="6" fill="#eef4f9" stroke="#1f4e78" stroke-width="1.5"/>
      <rect x="224" y="14" width="192" height="25" rx="6" fill="#1f4e78"/>
      <text x="320" y="31" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#fff" text-anchor="middle">STRATUL 2: SCREENING &amp; VIF</text>
      <text x="234" y="56" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Hamilton (2018) one-sided PIB</text>
      <text x="234" y="71" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• ADF &amp; KPSS (90 serii clasificate)</text>
      <text x="234" y="86" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Granger BH-FDR (109/184 q&lt;0,05)</text>
      <text x="234" y="101" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Okun / Beveridge / Phillips V/U</text>
      <text x="234" y="116" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• ElasticNet + Stability Selection</text>
      <text x="234" y="131" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Core înghețat VIF ∈ [2,29; 7,26]</text>

      <line x1="416" y1="77" x2="438" y2="77" stroke="#1f4e78" stroke-width="1.8" marker-end="url(#arr)"/>

      <rect x="442" y="14" width="192" height="126" rx="6" fill="#eef4f9" stroke="#1f4e78" stroke-width="1.5"/>
      <rect x="442" y="14" width="192" height="25" rx="6" fill="#2e6fa3"/>
      <text x="538" y="31" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#fff" text-anchor="middle">STRATUL 3: MODEL ZOO (1–24M)</text>
      <text x="452" y="56" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Econometrie: RW, AR(2), SARIMAX,</text>
      <text x="458" y="68" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">ARDL, BVAR Minn., Phillips V/U</text>
      <text x="452" y="84" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• ML: Ridge, ElasticNet, HistGBDT,</text>
      <text x="458" y="96" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">ExtraTrees (sample_weight COVID)</text>
      <text x="452" y="112" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Panel CEE-5 Pooled Ridge (LCI)</text>
      <text x="452" y="128" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• 12.804 predicții OOS (0 fallback)</text>

      <line x1="634" y1="77" x2="656" y2="77" stroke="#1f4e78" stroke-width="1.8" marker-end="url(#arr)"/>

      <rect x="660" y="14" width="194" height="126" rx="6" fill="#eafaf1" stroke="#27ae60" stroke-width="1.5"/>
      <rect x="660" y="14" width="194" height="25" rx="6" fill="#1e8449"/>
      <text x="757" y="31" font-family="Arial,sans-serif" font-size="9.5" font-weight="bold" fill="#fff" text-anchor="middle">STRATUL 4: COMBINARE &amp; RISCURI</text>
      <text x="670" y="56" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• SLSQP Stacking / Trimmed InvMSE</text>
      <text x="670" y="71" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Ancoră soft CEE (15% h≥12M)</text>
      <text x="670" y="86" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Conformal 50%/80%/95% cauzal</text>
      <text x="670" y="101" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Scenarii Base / Upside / Downside</text>
      <text x="670" y="116" font-family="Arial,sans-serif" font-size="8.2" fill="#1b2631">• Reconciliere exactă 5 sectoare</text>
      <text x="670" y="131" font-family="Arial,sans-serif" font-size="8.2" font-weight="bold" fill="#1e8449">• Audit QA: 24 / 24 PASS</text>
    </svg>
    """


def build_html(d: dict) -> str:
    mc = d["mc"]
    pp = d["pp"]
    cee = d["cee"]
    opt_ev = d["ens"][d["ens"]["model"] == "RO_LaborCast_Ensemble_Opt"].groupby("target")["rrmse_vs_rw"].mean()
    cov_m = d["cov"].groupby("nominal_pct")["empirical_coverage_pct"].mean()

    n_fdr = int(d["gr"]["sig_fdr_05"].sum())
    n_gr = int(len(d["gr"]))
    cls_cnt = d["stat"]["classification"].value_counts().to_dict()

    b1 = _b64("fig1_retropolare_salariu_brut_2018.png")
    b2 = _b64("fig2_descompunere_5_sectoare_si_tax_wedge.png")
    b5 = _b64("fig5_leadlag_heatmap_economie.png")
    b6 = _b64("fig6_privat_vs_bugetar_spillover.png")
    b7 = _b64("fig7_curbe_okun_beveridge_phillips.png")
    b9 = _b64("fig9_backtest_rrmse_heatmap.png")
    b10 = _b64("fig10_forecast_paths_oos_2024_2026.png")
    b11 = _b64("fig11_econometric_vs_ml_horizon_profile.png")
    b12 = _b64("fig12_fisher_indirect_vs_direct_and_cee.png")
    b13 = _b64("fig13_fan_charts_conformal_2027_2028.png")
    b14 = _b64("fig14_scenarii_politica_2027_2028.png")
    b16 = _b64("fig16_salarii_ron_si_descompunere_sectoriala_2028.png")

    eqs_html = {
        1: _eq('<i>W<sub>t</sub></i><sup>spl</sup> = <i>W<sub>t</sub></i><sup>Rev.2</sup> · <i>κ<sub>s</sub></i>, &nbsp; cu &nbsp; <i>κ<sub>s</sub></i> = ' + _frac('∑<sub><i>t</i>∈2025</sub> <i>W<sub>t,s</sub></i><sup>Rev.3</sup>', '∑<sub><i>t</i>∈2025</sub> <i>W<sub>t,s</sub></i><sup>Rev.2</sup>') + ' &nbsp; pentru <i>t</i> &lt; 2025-01', 1),
        2: _eq('ln(' + _frac('<i>W<sub>t,s</sub></i><sup>brut</sup>', '<i>W<sub>t,s</sub></i><sup>net</sup>') + ') = <i>α<sub>s</sub></i> + <i>β<sub>s</sub></i> · <b>1</b><sub>{<i>t</i> ≥ 2018-01}</sub> + ∑<sub><i>m</i>=2</sub><sup>12</sup> <i>δ<sub>s,m</sub></i> · <i>D<sub>m,t</sub></i> + <i>ε<sub>t</sub></i>, &nbsp; <i>γ<sub>s</sub></i> = exp(<i>β<sub>s</sub></i>)', 2),
        3: _eq('<i>y<sub>t</sub></i> = <i>β</i><sub>0,<i>t</i></sub> + ∑<sub><i>k</i>=0</sub><sup><i>p</i>−1</sup> <i>β</i><sub><i>k</i>+1,<i>t</i></sub> · <i>y</i><sub><i>t</i>−<i>h</i>−<i>k</i></sub> + <i>c<sub>t</sub></i>, &nbsp; (<i>h</i> = 8, <i>p</i> = 4, OLS expansiv <i>τ</i> ≤ <i>t</i>)', 3),
        4: _eq('<i>K<sub>t</sub></i><sup>adj</sup> = ' + _frac('<i>W<sub>t</sub></i><sup>min, adj2018</sup>', '<i>W</i><sub><i>t</i>−1</sub><sup>brut, adj2018</sup>') + ', &nbsp; <i>I<sub>t</sub></i><sup>MW</sup> = <i>K<sub>t</sub></i><sup>adj</sup> · Δ<sub>12</sub> ln(<i>W<sub>t</sub></i><sup>min, adj2018</sup>)', 4),
        5: _eq('<i>W<sub>t</sub></i><sup>tot</sup> = <i>s<sub>t</sub></i><sup>priv</sup> · <i>W<sub>t</sub></i><sup>priv</sup> + <i>s<sub>t</sub></i><sup>bug</sup> · <i>W<sub>t</sub></i><sup>bug</sup>, &nbsp; <i>W<sub>t</sub></i><sup>priv</sup> = ' + _frac('∑<sub><i>j</i>∈{IT&amp;C, Constr., Agro, Rest}</sub> <i>s<sub>t,j</sub></i> · <i>W<sub>t,j</sub></i>', '<i>s<sub>t</sub></i><sup>priv</sup>'), 5),
        6: _eq('<i>τ<sub>t,s</sub></i><sup>emp</sup> = 1 − ' + _frac('<i>W<sub>t,s</sub></i><sup>net</sup>', '<i>W<sub>t,s</sub></i><sup>brut</sup>') + ', &nbsp; <i>S<sub>t,s</sub></i><sup>tax</sup> = Δ<sub>12</sub> ln(' + _frac('1', '1 − <i>τ<sub>t,s</sub></i><sup>legal</sup>') + ')', 6),
        7: _eq('<i>g<sub>t</sub></i><sup><i>W</i>,real</sup> = ' + _frac('1 + <i>g<sub>t</sub></i><sup><i>W</i>,net</sup>', '1 + <i>π<sub>t</sub></i><sup>IPC</sup>') + ' − 1', 7),
        8: _eq('ADF: &nbsp; Δ<i>y<sub>t</sub></i> = <i>α</i> + <i>βt</i> + <i>ρy</i><sub><i>t</i>−1</sub> + ∑<sub><i>i</i>=1</sub><sup><i>k</i></sup> <i>γ<sub>i</sub></i> Δ<i>y</i><sub><i>t</i>−<i>i</i></sub> + <i>ε<sub>t</sub></i> &nbsp; (<i>H</i><sub>0</sub>: <i>ρ</i> = 0, rădăcină unitară)', 8),
        9: _eq('KPSS: &nbsp; <i>η</i> = <i>T</i><sup>−2</sup> ∑<sub><i>t</i>=1</sub><sup><i>T</i></sup> <i>S<sub>t</sub></i><sup>2</sup> / <i>s</i><sup>2</sup>(<i>l</i>), &nbsp; <i>S<sub>t</sub></i> = ∑<sub><i>i</i>=1</sub><sup><i>t</i></sup> <i>ê<sub>i</sub></i> &nbsp; (<i>H</i><sub>0</sub>: staționaritate)', 9),
        10: _eq('<i>F</i><sub><i>X</i>→<i>Y</i></sub>(<i>L</i>) = ' + _frac('(<i>RSS<sub>R</sub></i> − <i>RSS<sub>U</sub></i>) / <i>L</i>', '<i>RSS<sub>U</sub></i> / (<i>T</i> − 2<i>L</i> − 1)') + ', &nbsp; ajustare BH-FDR: <i>q</i><sub>(<i>i</i>)</sub> = min<sub><i>j</i>≥<i>i</i></sub> min(' + _frac('<i>m</i> · <i>p</i><sub>(<i>j</i>)</sub>', '<i>j</i>') + ', 1)', 10),
        11: _eq('Okun: &nbsp; Δ<i>u<sub>t</sub></i><sup>BIM</sup> = <i>α</i> + <i>β</i><sub>0</sub> <i>g<sub>t</sub></i><sup>PIB</sup> + <i>β</i><sub>1</sub> <i>g</i><sub><i>t</i>−1</sub><sup>PIB</sup> + <i>ε<sub>t</sub></i> &nbsp; | &nbsp; Δ<i>u<sub>t</sub></i><sup>BIM</sup> = <i>α</i> + <i>φ</i> · <i>c<sub>t</sub></i><sup>Ham</sup> + <i>ε<sub>t</sub></i>', 11),
        12: _eq('Beveridge: &nbsp; ln(<i>u<sub>t</sub></i><sup>BIM</sup>) = <i>α<sub>r</sub></i> + <i>η<sub>r</sub></i> · ln(<i>JVR<sub>t</sub></i>) + <i>ε<sub>t</sub></i>, &nbsp; <i>r</i> ∈ {pre-2020, post-2021}', 12),
        13: _eq('Phillips (V/U): &nbsp; <i>g<sub>t</sub></i><sup><i>W</i>,priv</sup> = <i>α</i> + <i>θ</i> · (<i>V<sub>t</sub></i>/<i>U<sub>t</sub></i><sup>BIM</sup>) + <i>γ<sub>b</sub> π<sub>t</sub></i><sup>IPC</sup> + <i>γ<sub>f</sub></i> 𝔼<sub><i>t</i></sub>[<i>π</i><sub><i>t</i>+4</sub><sup>BNR</sup>] + <i>λ</i> · <i>g<sub>t</sub></i><sup>ULC</sup> + <i>ε<sub>t</sub></i>', 13),
        14: _eq('VIF<sub><i>j</i></sub> = ' + _frac('1', '1 − <i>R<sub>j</sub></i><sup>2</sup>') + ' &lt; 10,0 &nbsp; pentru toți predictorii din <i>econometric_core</i>', 14),
        15: _eq('SARIMAX(1,<i>d</i>,0)(1,0,0)<sub>12</sub>: &nbsp; (1 − <i>φ</i><sub>1</sub><i>B</i>)(1 − Φ<sub>1</sub><i>B</i><sup>12</sup>)(1 − <i>B</i>)<sup><i>d</i></sup> (<i>y<sub>t</sub></i> − <b>x</b><sub><i>t</i></sub><sup>⊤</sup><b><i>β</i></b>) = <i>ε<sub>t</sub></i>', 15),
        16: _eq('<b>b</b><sub>post,<i>i</i></sub> = (<b>V</b><sub>0,<i>i</i></sub><sup>−1</sup> + <i>σ<sub>i</sub></i><sup>−2</sup> <b>X</b><sup>⊤</sup><b>X</b>)<sup>−1</sup> (<b>V</b><sub>0,<i>i</i></sub><sup>−1</sup> <b>b</b><sub>0,<i>i</i></sub> + <i>σ<sub>i</sub></i><sup>−2</sup> <b>X</b><sup>⊤</sup><b>y</b><sub><i>i</i></sub>), &nbsp; <i>v</i><sub>0,<i>ijl</i></sub> = (' + _frac('<i>λ</i><sub>1</sub> <i>λ</i><sub>2</sub><sup><b>1</b>{<i>i</i>≠<i>j</i>}</sup>', '<i>l</i><sup><i>λ</i><sub>3</sub></sup>') + ' · ' + _frac('<i>σ<sub>i</sub></i>', '<i>σ<sub>j</sub></i>') + ')<sup>2</sup>', 16),
        17: _eq('CEE-Pooled Ridge: &nbsp; min<sub><b><i>β</i></b>,<b><i>α</i></b></sub> ∑<sub><i>c</i>∈CEE-5</sub> ∑<sub><i>t</i></sub> (<i>LCI</i><sub><i>c</i>,<i>t</i>+<i>h</i></sub> − <i>α<sub>c</sub></i> − <b>z</b><sub><i>c</i>,<i>t</i></sub><sup>⊤</sup><b><i>β</i></b>)<sup>2</sup> + <i>λ</i> ‖<b><i>β</i></b>‖<sub>2</sub><sup>2</sup>', 17),
        18: _eq('min<sub><b>w</b>∈Δ<sub><i>M</i></sub></sub> ' + _frac('1', '<i>n</i>') + ' ‖<b>E w</b>‖<sub>2</sub><sup>2</sup> + <i>γ</i> ‖<b>w</b> − <b>w</b><sub>top4</sub>‖<sub>2</sub><sup>2</sup>, &nbsp; <i>w<sub>m</sub></i> ≥ 0, &nbsp; ∑<sub><i>m</i>=1</sub><sup><i>M</i></sup> <i>w<sub>m</sub></i> = 1', 18),
        19: _eq('DM-HLN = ' + _frac('<i>d̄</i>', '√(<i>V̂</i><sub>NW</sub>(<i>L</i>) / <i>n</i>)') + ' · √(' + _frac('<i>n</i> + 1 − 2<i>h</i> + <i>h</i>(<i>h</i>−1)/<i>n</i>', '<i>n</i>') + '), &nbsp; <i>d<sub>t</sub></i> = <i>e</i><sub><i>m</i>,<i>t</i></sub><sup>2</sup> − <i>e</i><sub><i>b</i>,<i>t</i></sub><sup>2</sup>', 19),
        20: _eq('<i>Ĉ</i><sub>1−<i>α</i></sub>(<i>t</i>+<i>h</i>) = [<i>ŷ</i><sub><i>t</i>+<i>h</i></sub> − <i>q̂</i><sub>1−<i>α</i>,<i>h</i></sub>, &nbsp; <i>ŷ</i><sub><i>t</i>+<i>h</i></sub> + <i>q̂</i><sub>1−<i>α</i>,<i>h</i></sub>], &nbsp; <i>q̂</i><sub>1−<i>α</i>,<i>h</i></sub> = Quantile(|<i>e</i>|; ⌈(<i>n</i>+1)(1−<i>α</i>)⌉ / <i>n</i>)', 20),
        21: _eq('Winkler<sub><i>α</i></sub> = (<i>U</i> − <i>L</i>) + ' + _frac('2', '<i>α</i>') + '(<i>L</i> − <i>y</i>)·<b>1</b><sub>{<i>y</i>&lt;<i>L</i>}</sub> + ' + _frac('2', '<i>α</i>') + '(<i>y</i> − <i>U</i>)·<b>1</b><sub>{<i>y</i>&gt;<i>U</i>}</sub>', 21),
    }

    html = f"""<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="UTF-8">
<title>RO-LaborCast 12–24M: Prognoza Pieței Muncii din România — Research Paper (2026)</title>
<style>
  @page {{ size: A4; margin: 16mm 16mm 17mm 16mm; }}
  body {{ font-family: Georgia, "Times New Roman", serif; color: #1a232b; font-size: 9.6pt; line-height: 1.46; margin: 0; text-align: justify; hyphens: auto; }}
  h1, h2, h3, h4, th, .meta-box, .cap, .eq-num, .sans {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; }}
  .title-page {{ text-align: center; padding: 18px 18px 14px 18px; border-top: 4px solid #163a5f; border-bottom: 1.5px solid #163a5f; margin-bottom: 16px; }}
  .paper-tag {{ font-family: -apple-system, Arial, sans-serif; font-size: 8pt; font-weight: 700; letter-spacing: 1.2px; color: #2e6fa3; text-transform: uppercase; margin-bottom: 8px; }}
  .title-page h1 {{ font-size: 16.5pt; color: #163a5f; margin: 4px 0 8px 0; line-height: 1.25; }}
  .title-page .authors {{ font-size: 10pt; font-weight: 600; color: #2c3e50; margin-bottom: 4px; }}
  .title-page .affil {{ font-size: 8.6pt; color: #566573; margin-bottom: 6px; }}
  .abstract-box {{ background: #f4f7fa; border-left: 3.5px solid #1f4e78; padding: 10px 14px; margin: 10px 0 12px 0; font-size: 8.7pt; line-height: 1.42; }}
  .abstract-box strong.hd {{ color: #163a5f; font-family: -apple-system, Arial, sans-serif; text-transform: uppercase; font-size: 8pt; letter-spacing: 0.5px; }}
  .jel {{ font-size: 8.2pt; color: #34495e; margin-top: 6px; }}
  h2 {{ color: #163a5f; font-size: 12pt; border-bottom: 1.2px solid #1f4e78; padding-bottom: 2px; margin: 16px 0 7px 0; text-align: left; page-break-after: avoid; }}
  h3 {{ color: #2e6fa3; font-size: 10pt; margin: 11px 0 4px 0; text-align: left; page-break-after: avoid; }}
  p {{ margin: 0 0 6.5px 0; }}
  ul, ol {{ margin: 3px 0 7px 18px; padding: 0; }}
  li {{ margin-bottom: 2.5px; }}
  code {{ font-family: Menlo, Consolas, monospace; font-size: 8pt; background: #f2f4f4; padding: 0 2.5px; border-radius: 2px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 10px 0; font-size: 7.45pt; text-align: left; page-break-inside: avoid; }}
  th {{ background: #1f4e78; color: #fff; font-weight: 600; padding: 4.5px 4px; border-bottom: 1.2px solid #163a5f; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td {{ padding: 3.3px 4px; border-bottom: 0.5px solid #d6dbdf; vertical-align: top; }}
  tr.highlight {{ background: #eaf2f8; }}
  .muted {{ color: #566573; font-size: 6.9pt; }}
  .tbl-cap {{ font-family: -apple-system, Arial, sans-serif; font-size: 8pt; font-weight: 700; color: #163a5f; margin: 8px 0 2px 0; text-align: left; page-break-after: avoid; }}
  .eq-row {{ display: flex; align-items: center; justify-content: space-between; background: #f8fafc; border-left: 2.5px solid #2e6fa3; padding: 6px 10px; margin: 6px 0 7px 0; page-break-inside: avoid; }}
  .eq-body {{ font-family: Georgia, "Times New Roman", serif; font-size: 9.2pt; color: #1a232b; text-align: center; flex: 1; }}
  .eq-num {{ font-size: 8.4pt; color: #566573; min-width: 28px; text-align: right; font-weight: 600; }}
  .frac {{ display: inline-flex; flex-direction: column; align-items: center; vertical-align: middle; margin: 0 2px; font-size: 0.88em; line-height: 1.05; }}
  .frac .top {{ border-bottom: 0.9px solid #1a232b; padding: 0 3px 1px 3px; }}
  .frac .bot {{ padding: 1px 3px 0 3px; }}
  .fig {{ margin: 9px 0 11px 0; text-align: center; page-break-inside: avoid; }}
  .fig img {{ width: 86%; height: auto; border: 0.5px solid #d5dbdb; border-radius: 2px; }}
  .cap {{ font-size: 7.5pt; color: #4d5656; text-align: left; margin-top: 3px; line-height: 1.3; }}
  .refs {{ font-size: 7.45pt; line-height: 1.28; text-align: left; }}
  .refs p {{ margin: 0 0 2.6px 0; padding-left: 16px; text-indent: -16px; }}
  .note-box {{ background: #fef9e7; border-left: 3px solid #d4ac0d; padding: 6px 10px; font-size: 8.3pt; margin: 6px 0 8px 0; page-break-inside: avoid; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<div class="title-page">
  <div class="paper-tag">Working Paper Aplicat · Econometria și Învățarea Automată a Pieței Muncii</div>
  <h1>RO-LaborCast 12–24M: O Arhitectură Hibridă Econometrică–ML și Conformală pentru Prognoza Pieței Muncii din România</h1>
  <div class="authors">Proiectul de Cercetare Aplicată RO-LaborCast</div>
  <div class="affil">București, România · Origine informațională: <em>as_of_2026-12-28</em> · 29 decembrie 2026</div>
</div>

<div class="abstract-box">
  <strong class="hd">Rezumat</strong><br>
  Această lucrare dezvoltă, fundamentează formal și validează empiric <strong>RO-LaborCast 12–24M</strong>, un sistem integrat de prognoză pe termen scurt și mediu (1–24 luni) pentru piața muncii din România, acoperind rata șomajului BIM (<em>Biroul Internațional al Muncii / ILO</em>), rata șomajului înregistrat ANOFM, efectivul de salariați, salariul nominal net și brut (separat sector privat vs. bugetar, descompus pe 5 blocuri sectoriale) și salariul real calculat prin identitatea exactă Fisher. Sistemul tratează riguros rupturile structurale ale României (transferul contribuțiilor OUG nr. 79/2017, pandemia COVID-19, reforma AMIGO/IESS din 2021, eliminarea facilităților fiscale sectoriale prin OUG nr. 156/2024 și tranziția CAEN Rev.2→Rev.3 din 2025), compară <strong>10 familii de modele econometrice și de <em>machine learning</em></strong> printr-un backtest <em>expanding-window</em> strict fără <em>look-ahead bias</em> (35 origini, 12.804 predicții, 100% convergență) și integrează un experiment de <em>panel pooling</em> regional CEE-5. Rezultatele demonstrează o complementaritate clară: modelele econometrice parsimonioase (<code>SARIMAX_Policy</code>, <code>AR(2)</code>, <code>BVAR_Minnesota</code>) domină pe 1–6 luni, iar metodele ML regularizate și arborii (<code>HistGBDT</code>, <code>ExtraTrees</code>, <code>Ridge</code>) reduc RMSE cu până la <strong>−40%</strong> față de <em>random walk</em> pe 12–24 luni. Pooling-ul regional CEE-5 reduce RMSE pe costul muncii (<code>LCI</code>) pe toate cele 4 orizonturi trimestriale (<strong>−14,2%</strong> la 1T până la <strong>−42,8%</strong> la 8T). Benzile <em>Conformal Prediction</em> ating o acoperire empirică cauzală de <strong>57,9% / 88,5% / 95,8%</strong> pentru nivelurile nominale 50%/80%/95%. Pentru 2027–2028, scenariul <em>Baseline</em> indică stabilizare în 2027 (net total 6.145 RON, șomaj BIM 6,31%, salariu real −0,78%) și revenire reală în 2028 (net total 6.575 RON, șomaj BIM 6,35%, salariu real +1,39%).
  <div class="jel"><strong>Coduri JEL:</strong> C53, E24, E27, J30, J64 · <strong>Cuvinte-cheie:</strong> prognoză macroeconomică, piața muncii, România, BVAR Minnesota, machine learning, Conformal Prediction, OUG 79/2017, OUG 156/2024, panel CEE.</div>
</div>

<div class="abstract-box" style="background:#f9fafb; border-left-color:#566573;">
  <strong class="hd">Abstract (English)</strong><br>
  This paper proposes and empirically validates <strong>RO-LaborCast 12–24M</strong>, an end-to-end hybrid econometric and machine learning forecasting system for the Romanian labor market over 1–24 months. It covers ILO and registered (ANOFM) unemployment rates, payroll employment, private versus public nominal wages (reconciled exactly across five sectoral blocks), and Fisher-exact real wages. The pipeline systematically addresses Romania's major structural breaks (OUG 79/2017 tax-shift retropolation, COVID-19 downweighting, 2021 LFS/IESS revision, OUG 156/2024 sectoral tax-exemption repeal, and the 2025 NACE Rev.2→Rev.3 splice), evaluates 10 model families across 35 strictly causal expanding-window origins (12,804 forecasts, zero convergence failures), introduces a CEE-5 cross-country panel pooling anchor for labor costs (winning 4/4 quarterly horizons, −14.2% to −42.8% RMSE vs. Romania-only), and calibrates distribution-free Conformal Prediction intervals (57.9% / 88.5% / 95.8% empirical OOS coverage for 50%/80%/95% targets).
</div>

<h2>1. Introducere</h2>
<p>Prognoza pieței muncii pe orizontul de <strong>12–24 de luni</strong> reprezintă una dintre cele mai dificile provocări din macroeconometria aplicată, fiind denumită în literatura de specialitate <em>„zona de tranziție”</em> dintre <em>nowcasting</em> (dominat de indicatori de frecvență înaltă și inerție) și proiecțiile structurale de termen mediu. Pentru o economie emergentă din Europa Centrală și de Est precum România, aplicarea mecanică a modelelor calibrate pe economii mature (SUA sau zona euro agregată) produce erori sistematice din cauza a cinci particularități instituționale majore:</p>
<ol>
  <li><strong>Dualitatea șomajului:</strong> decalajul persistent dintre rata șomajului BIM (<em>Biroul Internațional al Muncii / ILO</em>, din ancheta AMIGO / Eurostat <code>une_rt_m</code>) și rata șomajului înregistrat ANOFM (indicator administrativ afectat de stimulentul de înregistrare și de plafonul indemnizației).</li>
  <li><strong>Bifurcația structurală privat vs. bugetar:</strong> salariile private răspund la tensiunea pieței muncii, așteptări inflaționiste și productivitate, în timp ce salariile bugetare evoluează în trepte discrete dictate de legislația unică de salarizare și consolidarea fiscală.</li>
  <li><strong>Rupturi fiscale și statistice frecvente:</strong> transferul contribuțiilor sociale din ianuarie 2018 (<strong>OUG nr. 79/2017</strong>), facilitățile sectoriale din construcții/agro/IT și eliminarea lor bruscă din ianuarie 2025 (<strong>OUG nr. 156/2024</strong>), reforma AMIGO/IESS din 2021 și trecerea INS la <strong>CAEN Rev.3</strong> în 2025.</li>
  <li><strong>Rolul salariului minim și indicele Kaitz:</strong> transpunerea Directivei UE privind salariul minim adecvat prin <strong>Legea nr. 283/2024</strong> și majorările succesive (până la 4.325 RON din iulie 2026 prin HG nr. 146/2026) creează efecte de transmisie neliniare în distribuția salarială.</li>
  <li><strong>Ragged-edge și revizuiri asincrone:</strong> decalajele de publicare diferă substanțial (ECFIN ~2 zile, IPC ~14 zile, șomaj/salarii ~33–45 zile, Conturi Naționale/JVS ~50–68 zile, rapoarte anuale concedieri ANOFM ~90–120 zile).</li>
</ol>
<p><strong>Contribuțiile principale ale studiului</strong> sunt: (i) construirea unui depozit de date complet reproductibil și auditat SHA-256 (69 fișiere sursă, zero imputări pe coada <em>ragged-edge</em>); (ii) retropolarea econometrică curată a OUG nr. 79/2017 (excluzând contaminarea OUG nr. 114/2018 în construcții) și reconcilierea contabilă exactă pe 5 sectoare; (iii) dovada empirică că raportul de tensiune Beveridge <em>V/U</em> crește <em>R²</em> al Curbei Phillips salariale private de la 0,474 la <strong>0,778</strong>; (iv) o comparație sistematică <em>expanding-window</em> între 10 familii econometrice și ML plus un test de <em>panel pooling</em> CEE-5; și (v) prognoze probabilistice 2026–2028 cu benzi <em>Conformal Prediction</em> auditate strict cauzal.</p>

<h2>2. Revizuirea Literaturii de Specialitate</h2>
<h3>2.1 Macroeconometrie, curbe structurale, BVAR și frecvențe mixte</h3>
<p>Literatura clasică privind prognoza pieței muncii se sprijină pe relațiile structurale fundamentale: <strong>Legea lui Okun</strong> (relația dinamică dintre dinamica PIB sau gap-ul de producție și variația șomajului), <strong>Curba Beveridge</strong> (relația inversă dintre locurile vacante și șomaj) și <strong>Curba Phillips salarială</strong> (hibridă, cu componente <em>backward-looking</em>, așteptări inflaționiste și presiuni ale costului salarial unitar). Pentru estimarea componentei ciclice a PIB în timp real, <strong>Hamilton (2018)</strong> demonstrează matematic că filtrul bilateral Hodrick–Prescott generează cicluri false și suferă sever de <em>end-point bias</em>, propunând filtrul de regresie <em>one-sided</em> ca alternativă complet cauzală.</p>
<p>În zona modelelor multivariate, <strong>Giannone, Lenza &amp; Primiceri (2015)</strong> au impus standardul modern al <em>Bayesian VAR</em> (BVAR) cu prior Litterman–Minnesota și selecție ierarhică a gradului de strângere (<em>shrinkage</em>), extins de <strong>Schorfheide &amp; Song (2015)</strong> la frecvențe mixte (MF-BVAR) și adaptat la șocul pandemic de <strong>Lenza &amp; Primiceri (2022)</strong> prin reponderarea varianței lunilor martie–iunie 2020. Complementar, <strong>Pesaran, Shin &amp; Smith (2001)</strong> formalizează cadrul ARDL-ECM capabil să gestioneze serii mixte <em>I(0)</em> și <em>I(1)</em>, în timp ce <strong>Bańbura &amp; Modugno (2014)</strong>, <strong>Ghysels et al. (2004/2007)</strong> și <strong>Foroni, Marcellino &amp; Schumacher (2015)</strong> arată că pentru raportul de frecvențe mic (<em>m = 3</em> luni/trimestru), specificațiile U-MIDAS și modelele cu factori dinamici valorifică eficient datele <em>ragged-edge</em>. Pentru scenarii condiționate de politică economică, fundamentul rămâne <strong>Waggoner &amp; Zha (1999)</strong>, iar pentru evoluția parametrilor în timp, <strong>Primiceri (2005)</strong>.</p>

<h3>2.2 Machine Learning, regularizare și învățare profundă macroeconomică</h3>
<p>Evaluările empirice recente pe medii bogate în date arată câștiguri consistente ale metodelor ML atunci când regularizarea și controlul supra-ajustării sunt tratate riguros. <strong>Goulet Coulombe et al. (2022)</strong> descompun avantajul ML în prognoza macroeconomică în patru canale (neliniaritate, regularizare, validare încrucișată temporală și selecția funcției de pierdere), arătând că regularizarea L2/ElasticNet stabilizează puternic orizonturile medii, iar neliniaritatea ajută în special în apropierea punctelor de cotitură. <strong>Medeiros et al. (2021)</strong> confirmă superioritatea pădurilor aleatorii și a metodelor penalizate față de benchmark-urile liniare pe inflație, iar <strong>Goulet Coulombe (2024)</strong> introduce <em>Macroeconomic Random Forest</em> (MRF), care plasează regresii liniare regularizate în nodurile terminale ale arborilor.</p>
<p>În zona <em>deep learning</em>, <strong>Lim et al. (2021)</strong> (<em>Temporal Fusion Transformer</em> — TFT) și <strong>Challu et al. (2023)</strong> (<em>N-HiTS</em>) propun arhitecturi dedicate prognozei multi-orizont cu variabile exogene cunoscute în viitor (<em>known future inputs</em>). Totuși, pe serii naționale unice de dimensiune redusă (<em>T ≈ 240</em> luni), literatura avertizează că rețelele neuronale adânci tind să supra-ajusteze fără <em>transfer learning</em> în panel regional, motiv pentru care în această lucrare exploatăm atât arbori boosted constrânși (<code>HistGBDT</code>, <code>ExtraTrees</code>), cât și <em>panel pooling</em> pe economiile CEE-5.</p>

<h3>2.3 Combinarea prognozelor, reconciliere ierarhică și evaluare statistică</h3>
<p>Așa cum sintetizează <strong>Timmermann (2006)</strong>, combinarea prognozelor reduce varianța și protejează împotriva instabilității structurale — faimosul <em>forecast combination puzzle</em> favorizează schemele regularizate pe simplex către medii simple sau ponderate invers-MSE. Pentru coerența contabilă între agregate și sub-sectoare, <strong>Wickramasuriya, Athanasopoulos &amp; Hyndman (2019)</strong> propun reconcilierea optimală <em>MinT</em>. Evaluarea statistică riguroasă la orizont lung (unde erorile sunt autocorelate de ordin <em>h − 1</em>) impune testul <strong>Diebold–Mariano (1995)</strong> cu corecția de eșantion finit <strong>Harvey, Leybourne &amp; Newbold (1997)</strong> și varianță HAC, completat de <strong>Giacomini &amp; White (2006)</strong>, <em>Model Confidence Set</em> (<strong>Hansen, Lunde &amp; Nason, 2011</strong>) și metrica <strong>MASE</strong> (<strong>Hyndman &amp; Koehler, 2006</strong>). Pentru incertitudine <em>distribution-free</em> sub rupturi de regim, <strong>Gibbs &amp; Candès (2021)</strong> formalizează inferența conformală adaptivă (ACI), care elimină ipoteza de normalitate a reziduurilor.</p>

<h3>2.4 Cercetare aplicată pe România și sursele instituționale</h3>
<p>În literatura dedicată României, <strong>Banca Națională a României (BNR)</strong> publică periodic în <em>Raportul asupra inflației</em> și în <em>Caiete de studii</em> evaluări privind <em>Indicatorul condițiilor de pe piața muncii (LMCI)</em>, modele DSGE cu fricțiuni <em>search-and-matching</em> și <em>nowcasting</em> cu metode de <em>shrinkage</em> și date Google Trends. <strong>Caraiani</strong> analizează dinamica macroeconomică a României prin BVAR și modele structurale. Datele oficiale sunt gestionate prin <strong>INS TEMPO-Online</strong> (cercetările <code>FOM</code>, <code>AMIGO</code>, <code>SOM</code>, <code>LMV</code>), <strong>Eurostat</strong> (<code>une_rt_m</code>, <code>lc_lci_r2_q</code>, <code>jvs_q_nace2</code>, <code>namq_10_gdp</code>) și instituțiile naționale administrative (<strong>ANOFM</strong>, <strong>CNSP</strong>, <strong>IGI</strong>).</p>

<div class="tbl-cap">Tabelul 1. Sinteza comparativă a principalelor direcții din literatura de specialitate</div>
<table>
  <thead><tr><th>Direcție / Autor cheie</th><th>Metodologie principală</th><th>Orizont optim</th><th>Avantaje majore</th><th>Limitări pe date RO</th></tr></thead>
  <tbody>
    <tr><td><strong>Hamilton (2018)</strong></td><td>Filtru regresie <em>one-sided</em></td><td>Ciclic / structural</td><td>Zero <em>look-ahead bias</em>, fără <em>end-point distortion</em></td><td>Pierde primele <em>h+p−1</em> observații</td></tr>
    <tr><td><strong>Giannone et al. (2015); Lenza &amp; Primiceri (2022)</strong></td><td>BVAR Minnesota / GLP + ajustare COVID</td><td>1–24 luni</td><td>Coerență multivariată, robust la <em>overfitting</em></td><td>Liniar; sensibil la rupturi fiscale neincluse</td></tr>
    <tr><td><strong>Pesaran et al. (2001); Foroni et al. (2015)</strong></td><td>ARDL-ECM &amp; U-MIDAS</td><td>1–12 luni</td><td>Mix <em>I(0)/I(1)</em>, frecvențe mixte <em>m=3</em></td><td>Poate acumula varianță la 18–24M</td></tr>
    <tr><td><strong>Goulet Coulombe et al. (2022, 2024)</strong></td><td>ElasticNet, RF/GBDT, MRF</td><td>6–24 luni</td><td>Captează neliniarități și interacțiuni complexe</td><td>Necesită regularizare și sample-weights stricte</td></tr>
    <tr><td><strong>Lim et al. (2021); Challu et al. (2023)</strong></td><td>TFT, N-HiTS (Deep Learning)</td><td>6–24 luni</td><td><em>Known future inputs</em>, multi-orizont nativ</td><td>Risc mare de supra-ajustare fără panel mare</td></tr>
    <tr><td><strong>Timmermann (2006); Gibbs &amp; Candès (2021)</strong></td><td>Stacking regularizat &amp; Conformal</td><td>1–24 luni</td><td>Stabilitate și acoperire probabilistică garantată</td><td>Benzi largi în perioade cu șocuri majore</td></tr>
  </tbody>
</table>

<h2>3. Soluția Propusă: Arhitectura Integrată <code>RO-LaborCast 12–24M</code></h2>
<p>Pentru a îmbina rigoarea contabilă a modelelor econometrice cu puterea predictivă a metodelor de <em>machine learning</em> pe orizonturile medii–lungi, am proiectat și implementat o arhitectură modulară în <strong>4 straturi succesive</strong> (Figura arhitecturală de mai jos), complet autonomă și validată prin <strong>24 de teste QA automate (6 per etapă, 24/24 PASS)</strong>:</p>
{build_svg_arch()}
<p><strong>Disciplina strictă zero data leakage:</strong> la fiecare origine istorică <em>t<sub>0</sub></em>, (i) seriile trimestriale devin disponibile lunar abia după lagul real de publicare (2 luni), (ii) ajustarea sezonieră STL pe snapshot-urile <em>vintage</em> este strict <em>one-sided</em> (<code>u_anofm_sa_onesided</code>), (iii) filtrul ciclic Hamilton este estimat expansiv doar pe trecut, (iv) în regresii directe se folosesc exclusiv rânduri <em>t</em> cu <em>t + h ≤ t<sub>0</sub></em>, iar standardizarea/imputarea se estimează exclusiv pe <em>train</em>, (v) ponderea <code>Ensemble_Opt</code> și cuantilele conformale cauzale sunt calibrate exclusiv pe predicțiile deja realizate <code>target_month ≤ t<sub>0</sub></code>.</p>

<h2>4. Date, Rupturi Structurale și Identități Contabile</h2>
<p>Baza de date consolidată în <code>ro_laborcast/data/raw_staged/</code> reunește <strong>69 de fișiere sursă verificate cu amprentă SHA-256</strong> (45 foi din <code>RO_LaborCast_date_suplimentare.xlsx</code>, 15 CSV-uri din pachetul <code>date_ramase_completare_2026-12-27</code> și 9 fișiere externe din <code>Codex/Date macro</code>). Acestea generează <code>master_ro_monthly.parquet</code> (<strong>348 × 246</strong>, 2000-01..2028-12), <code>master_ro_quarterly.parquet</code> (<strong>108 × 46</strong>, 2000-Q1..2026-Q4), <code>panel_cee_monthly.parquet</code> (<strong>3.880 × 90</strong>) și <code>panel_cee_quarterly.parquet</code> (<strong>1.171 × 45</strong>). Lagurile de publicare din snapshot-ul de producție <code>as_of_2026-12-28</code> respectă exact calendarul real: salarii/șomaj până în <code>2026-10</code>, inflație IPC până în <code>2026-11</code>, PIB real și locuri vacante JVS până în <code>2026-Q3</code>, concedieri ANOFM până în <code>2025-12</code>. Nouă coloane 100% goale din sursele brute (<code>precip_mm</code>, <code>de_ifo_*</code>, <code>de_pmi_*</code>, <code>de_zew_*</code>, <code>ea_zew_*</code>) au fost eliminate explicit, fiind înlocuite cu serii complete Germania și Zona Euro (<code>EA21</code>) din panelul CEE.</p>

<h3>4.1 Armonizarea CAEN Rev.2 → Rev.3 (suprapunerea 2025)</h3>
{eqs_html[1]}
<div class="tbl-cap">Tabelul 2. Auditul tranziției INS FOM106D/107D (CAEN Rev.2) → FOM106G/107G (CAEN Rev.3) pe anul 2025</div>
<table>
  <thead><tr><th>Tip</th><th>Sector</th><th class="num">Luni</th><th class="num">Medie Rev.2 (RON)</th><th class="num">Medie Rev.3 (RON)</th><th class="num">Factor κ</th><th class="num">Dif. medie</th><th class="num">Dif. max.</th></tr></thead>
  <tbody>{_table_rows_caen(d['caen'])}</tbody>
</table>

<h3>4.2 Retropolarea OUG nr. 79/2017, filtrul Hamilton și indicele Kaitz</h3>
<p>Transferul contribuțiilor CAS/CASS în sarcina angajatului din ianuarie 2018 a produs un salt mecanic de +13%..+22% în salariul brut oficial. Estimăm saltul pe log-raportul brut/net cu efecte fixe lunare:</p>
{eqs_html[2]}
<div class="note-box"><strong>Corecție critică de identificare:</strong> includerea lunilor din 2019 în fereastra post-transfer contaminează estimarea pentru <code>constructii</code> din cauza facilităților <strong>OUG nr. 114/2018</strong> (ian. 2019), degradând <em>R²</em> la 0,2303. Restrângerea ferestrei la <strong><code>2015-01..2018-12</code></strong> (<em>n = 48</em> luni curate) ridică <em>R²</em> la <strong>0,9995</strong> pentru construcții și la ≥ <strong>0,9941</strong> pe toate sectoarele (Tabelul 3). Pentru coerență contabilă exactă, agregatele <code>w_brut_adj2018_privat_total</code> și <code>total</code> sunt reconstruite <em>bottom-up</em> din cele 5 sectoare retropolate (eroare max. <strong>1,82 × 10<sup>−12</sup> RON</strong>).</div>
<div class="tbl-cap">Tabelul 3. Parametrii retropolării OUG nr. 79/2017 (fereastra 2015-01..2018-12, <em>n = 48</em>)</div>
<table>
  <thead><tr><th>Sector</th><th class="num">β<sub>step</sub></th><th class="num">γ = exp(β)</th><th class="num">R²</th><th class="num">n</th><th class="num">MoM 2018-01 brut</th><th class="num">MoM 2018-01 ajustat</th></tr></thead>
  <tbody>{_table_rows_oug79(d['oug79'])}</tbody>
</table>
{eqs_html[3]}
{eqs_html[4]}
<p>Prin retropolarea ambelor componente ale indicelui Kaitz (salariul minim general pre-2018 și salariul mediu brut) pe baza post-OUG nr. 79/2017, saltul artificial din ianuarie 2018 scade de la <strong>+0,0961</strong> la doar <strong>+0,0092</strong>. Sistemul contabil complet leagă exact cele 5 sectoare, pana fiscală (<em>tax wedge</em>) și salariul real Fisher:</p>
{eqs_html[5]}
{eqs_html[6]}
{eqs_html[7]}

<div class="fig"><img src="data:image/png;base64,{b1}"><div class="cap"><strong>Figura 1.</strong> Retropolarea salariului mediu brut total (OUG nr. 79/2017): eliminarea saltului fals YoY din 2018 (+30,78% oficial → +8,87% ajustat vs. +8,00% net).</div></div>
<div class="fig"><img src="data:image/png;base64,{b2}"><div class="cap"><strong>Figura 2.</strong> Comparația <em>tax wedge</em> legal vs. empiric pe sectoare (2017–2026), evidențiind regimurile OUG 114/2018, Legea 135/2022, Legea 296/2023 și eliminarea facilităților prin OUG nr. 156/2024.</div></div>

<div class="page-break"></div>

<h2>5. Metodologie: Ecuații, Modele și Teste Statistice</h2>
<h3>5.1 Teste preliminare, cauzalitate Granger și selecția caracteristicilor</h3>
<p>Ordinul de integrare al fiecărei serii este evaluat prin aplicarea simultană a testelor <strong>ADF</strong> (ipoteză nulă: rădăcină unitară) și <strong>KPSS</strong> (ipoteză nulă: staționaritate):</p>
{eqs_html[8]}
{eqs_html[9]}
<p>Capacitatea anticipatoare a indicatorilor candidați este verificată pe perechi staționare prin testul de <strong>cauzalitate Granger</strong> (laguri 1, 2, 3, 4, 6, 9, 12) cu ajustare pentru testări multiple <strong>Benjamini–Hochberg FDR</strong>:</p>
{eqs_html[10]}
<p>Relațiile structurale trimestriale (Okun, Beveridge și Curba Phillips salarială privată augmentată cu raportul de tensiune <em>V/U</em>) sunt estimate prin OLS cu erori standard HAC Newey–West:</p>
{eqs_html[11]}
{eqs_html[12]}
{eqs_html[13]}
<p>Selecția finală a variabilelor combină <code>ElasticNetCV</code>, <code>LassoCV</code>, <em>Stability Selection</em> pe 5 ferestre expansive (2018–2026), corelația parțială controlată pentru lagurile proprii și filtrul iterativ de multicoliniaritate <strong>VIF &lt; 10,0</strong>:</p>
{eqs_html[14]}

<h3>5.2 Modelele econometrice și de Machine Learning</h3>
<p>Modelul <code>Naive_RW</code> servește drept benchmark universal (<em>ŷ<sub>t+h</sub> = y<sub>t</sub></em>), alături de <code>AR_Benchmark</code> (<code>ARIMA(2,d,0)</code>, cu <em>d = 1</em> pentru seriile <em>I(1)</em> și <em>d = 0</em> pentru cele <em>I(0)</em>). Pentru a încorpora explicit politica fiscală și salarială cunoscută în viitor (<code>d12_log_min_wage_general</code>, <code>tax_wedge_shock_12m_privat_rest</code>), estimăm modelul sezonier cu exogene:</p>
{eqs_html[15]}
<p><code>ARDL_Direct</code> și <code>Phillips_Structural</code> sunt estimate prin WLS direct pe orizont (cu pondere pandemică <em>w<sub>t</sub> = 0,15</em> în 2020-03..2020-06). Nucleul multivariat îl constituie <strong>Bayesian VAR cu prior Litterman–Minnesota în formă închisă</strong> (<em>p = 6</em> laguri, <em>λ<sub>1</sub> = 0,20</em>, <em>λ<sub>2</sub> = 0,50</em>, <em>λ<sub>3</sub> = 1,0</em>) estimat pe sistemul de 8 variabile staționare [<code>d1_u_bim_sa</code>, <code>d1_u_anofm_sa</code>, <code>salariati_yoy_pct</code>, <code>w_net_yoy_privat_total_pct</code>, <code>w_net_yoy_bugetar_pct</code>, <code>ipc_yoy_pct</code>, <code>ecfin_eei</code>, <code>q_hamilton_gap_ro_pct</code>], iterat 24 pași înainte și re-integrat în nivel:</p>
{eqs_html[16]}
<p>Familiile ML includ <code>RidgeCV</code>, <code>ElasticNetCV</code>, <code>HistGradientBoostingRegressor</code> (implementare nativă Cython echivalentă LightGBM, adâncime 3, regularizare L2 = 2,0) și <code>ExtraTreesRegressor</code> (150 arbori, adâncime 6) pe setul extins de 16 predictori plus laguri proprii și exogene viitoare. Pentru valorificarea sincronizării regionale din Europa Centrală și de Est, estimăm modelul <strong>panel pooling CEE-5</strong> (RO, BG, PL, CZ, HU) cu efecte fixe de țară <em>α<sub>c</sub></em>:</p>
{eqs_html[17]}

<h3>5.3 Combinarea prognozelor, testul Diebold–Mariano și Conformal Prediction</h3>
<p>Combinarea optimă pe orizont rezolvă la fiecare origine <em>t<sub>0</sub></em> (folosind exclusiv reziduuri deja realizate) un program pătratic convex pe simplex cu regularizare L2 către media top-<em>k</em> modele (<em>k = 2</em> pentru șomaj <em>I(1)</em>, <em>k = 4</em> pentru seriile ciclice), comparat cu schema <code>Trimmed_InvMSE</code>:</p>
{eqs_html[18]}
<p>Diferențele de acuratețe față de benchmark sunt testate prin statistica <strong>Diebold–Mariano cu corecția Harvey–Leybourne–Newbold (1997)</strong> și varianță HAC Bartlett cu lățime <em>L = max(h − 1, 1)</em>:</p>
{eqs_html[19]}
<p>Cuantificarea <em>distribution-free</em> a incertitudinii utilizează <strong>Conformal Prediction</strong> pe reziduurile absolute OOS, impunând monotonicitate nedescrescătoare pe orizont și imbricare <em>q<sub>50</sub> ≤ q<sub>80</sub> ≤ q<sub>95</sub></em>; calitatea intervalelor este auditată atât prin rata empirică de acoperire, cât și prin <strong>scorul Winkler</strong>:</p>
{eqs_html[20]}
{eqs_html[21]}

<div class="page-break"></div>

<h2>6. Rezultate Empirice și Prognoze 2026–2028</h2>
<h3>6.1 Staționaritate, cauzalitate Granger și curbe structurale</h3>
<p>Dintre cele <strong>90 de serii testate</strong> (2007-01..2026-10 lunar, 2007-Q1..2026-Q3 trimestrial), <strong>{cls_cnt.get('I(0)',0)} sunt <em>I(0)</em></strong>, <strong>{cls_cnt.get('I(1)',0)} sunt <em>I(1)</em></strong>, <strong>{cls_cnt.get('Trend-stationary',0)} trend-staționare</strong> și <strong>{cls_cnt.get('Borderline / Near-I(1)',0)} borderline</strong>. Testele Granger staționare identifică <strong>{n_fdr} / {n_gr} relații semnificative după corecția BH-FDR (<em>q &lt; 0,05</em>)</strong>.</p>
<div class="tbl-cap">Tabelul 4. Rezultatele testelor ADF și KPSS pentru țintele și variabilele macro cheie</div>
<table>
  <thead><tr><th>Serie</th><th>Frec.</th><th class="num">n</th><th class="num">ADF(c) p</th><th class="num">KPSS(c) p</th><th class="num">Δ1 ADF p</th><th class="num">Δ1 KPSS p</th><th>Clasificare</th><th>Transformare</th></tr></thead>
  <tbody>{_table_rows_stat(d['stat'])}</tbody>
</table>
<div class="tbl-cap">Tabelul 5. Estimările HAC ale curbelor structurale trimestriale (România, 2007-Q1..2026-Q3)</div>
<table>
  <thead><tr><th>Relație structurală</th><th class="num">n</th><th>Parametri cheie (erori HAC)</th><th class="num">R²</th><th class="num">R²<sub>adj</sub></th></tr></thead>
  <tbody>
    <tr><td><strong>Legea lui Okun</strong> (PIB QoQ, ex-2020Q2)</td><td class="num">{mc['okun_qoq_nocov']['n']}</td><td><code>pib_qoq = {_fmt(mc['okun_qoq_nocov']['params']['pib_real_qoq_pct'],4)}</code> (p={_fmt(mc['okun_qoq_nocov']['pvalues']['pib_real_qoq_pct'],4)}); lag1 = {_fmt(mc['okun_qoq_nocov']['params']['pib_qoq_lag1'],4)}</td><td class="num">{_fmt(mc['okun_qoq_nocov']['r2'],4)}</td><td class="num">{_fmt(mc['okun_qoq_nocov']['r2_adj'],4)}</td></tr>
    <tr><td><strong>Legea lui Okun</strong> (Hamilton gap, ex-2020Q2)</td><td class="num">{mc['okun_hamilton_gap_nocov']['n']}</td><td><code>hamilton_gap = {_fmt(mc['okun_hamilton_gap_nocov']['params']['hamilton_gap_ro_pct'],4)}</code> (p={_fmt(mc['okun_hamilton_gap_nocov']['pvalues']['hamilton_gap_ro_pct'],4)})</td><td class="num">{_fmt(mc['okun_hamilton_gap_nocov']['r2'],4)}</td><td class="num">{_fmt(mc['okun_hamilton_gap_nocov']['r2_adj'],4)}</td></tr>
    <tr><td><strong>Curba Beveridge</strong> (pre-2020 vs. post-2021)</td><td class="num">52 / 23</td><td><code>r_log = {_fmt(mc['beveridge_curve']['pre_2020']['corr_log'],3)}</code> (ū=7,43%) → <code>{_fmt(mc['beveridge_curve']['post_2021']['corr_log'],3)}</code> (ū=5,78%)</td><td class="num">—</td><td class="num">—</td></tr>
    <tr><td><strong>Phillips salarială privată</strong> (<code>u_bim_lag1</code>)</td><td class="num">{mc['phillips_wage_private_u']['n']}</td><td><code>u_lag1 = {_fmt(mc['phillips_wage_private_u']['params']['u_bim_lag1'],2)}</code> (p=0,0005); <code>bnr_exp = {_fmt(mc['phillips_wage_private_u']['params']['q_bnr_exp_4q'],2)}</code></td><td class="num">{_fmt(mc['phillips_wage_private_u']['r2'],4)}</td><td class="num">{_fmt(mc['phillips_wage_private_u']['r2_adj'],4)}</td></tr>
    <tr class="highlight"><td><strong>Phillips salarială privată</strong> (<code>V/U Beveridge</code>)</td><td class="num">{mc['phillips_wage_private_vu']['n']}</td><td><code>beveridge_vu = {_fmt(mc['phillips_wage_private_vu']['params']['beveridge_vu_bim'],2)}</code> (p&lt;0,0001); <code>ipc = {_fmt(mc['phillips_wage_private_vu']['params']['q_ipc_yoy'],2)}</code></td><td class="num"><strong>{_fmt(mc['phillips_wage_private_vu']['r2'],4)}</strong></td><td class="num"><strong>{_fmt(mc['phillips_wage_private_vu']['r2_adj'],4)}</strong></td></tr>
  </tbody>
</table>
<p>Pe ferestre moderne (2018–2025, ex-COVID), <code>anofm_layoffs_actual_ma3</code> la lag <em>k=1</em> este cel mai puternic semnal timpuriu pentru decelerarea ocupării (<em>r = −0,786</em> cu <code>salariati_yoy_pct</code>) și a salariilor private (<em>r = −0,643</em>). Toate cele 6 seturi <code>econometric_core</code> înghețate respectă strict pragul de multicoliniaritate, cu <strong>VIF maxim</strong> între <strong>2,29</strong> (<code>w_net_yoy_privat</code>) și <strong>7,26</strong> (<code>u_bim_sa</code>).</p>
<div class="fig"><img src="data:image/png;base64,{b7}"><div class="cap"><strong>Figura 3.</strong> Curbele structurale macroeconomice ale României (2007-Q1..2026-Q3): Legea lui Okun (Hamilton one-sided), deplasarea spre stânga-jos a Curbei Beveridge după 2021 și Curba Phillips salarială privată.</div></div>
<div class="fig"><img src="data:image/png;base64,{b5}"><div class="cap"><strong>Figura 4.</strong> Harta corelațiilor optime <em>lead–lag</em> cauzale (<em>k = 1..12</em> luni, ex-COVID) și semnificația Granger BH-FDR (* <em>q &lt; 0,05</em>, ** <em>q &lt; 0,01</em>).</div></div>

<h3>6.2 Bifurcația privat vs. bugetar și transmisia OUG nr. 156/2024</h3>
<p>Sectorul bugetar prezintă o volatilitate de peste <strong>2,2 ori mai mare</strong> decât sectorul privat (dev. std. <code>{_fmt(pp['descriptive_stats_2007_2026']['bugetar']['std'],2)} pp</code> vs. <code>{_fmt(pp['descriptive_stats_2007_2026']['privat_total']['std'],2)} pp</code>; IQR 17,14 pp vs. 7,88 pp). Deși pe 2007–2026 există transmisie Granger bidirecțională pe <em>dlog SA</em>, în perioada recentă 2015–2026 efectul direct <em>bugetar → privat</em> dispare (<em>p = 0,884</em> la lag 3 YoY), iar ecuațiile WLS HAC confirmă că adăugarea salariului bugetar ridică <em>R²<sub>adj</sub></em> al sectorului privat cu doar +0,004 (de la 0,6615 la 0,6655). Aceasta justifică modelarea lor complet separată.</p>
<div class="tbl-cap">Tabelul 6. Auditul transmisiei (<em>pass-through</em>) eliminării facilităților fiscale OUG nr. 156/2024 (2025 H1 vs. 2024 H2)</div>
<table>
  <thead><tr><th>Sector</th><th class="num">τ<sub>emp</sub> pre</th><th class="num">τ<sub>emp</sub> post</th><th class="num">Δτ<sub>emp</sub> (pp)</th><th class="num">Brut necesar</th><th class="num">ΔNet YoY</th><th class="num">ΔBrut YoY</th><th class="num">Compensare angaj.</th></tr></thead>
  <tbody>{_table_rows_pt(d['pt'])}</tbody>
</table>
<div class="fig"><img src="data:image/png;base64,{b6}"><div class="cap"><strong>Figura 5.</strong> Dinamica comparativă privat vs. bugetar (2007–2026), funcția CCF de spillover și transmisia sectorială a șocului fiscal OUG nr. 156/2024.</div></div>

<div class="page-break"></div>

<h3>6.3 Rezultatele backtest-ului <em>expanding-window</em> (1–24M)</h3>
<p>Pe cele <strong>35 de origini trimestriale (2018-01..2026-07)</strong>, toate modelele iterative au atins o rată de convergență de <strong>100% (0 fallback-uri</strong> din 210 <code>AR</code>, 210 <code>SARIMAX</code> și 35 <code>BVAR</code>). Toate cele <strong>6 ținte bat benchmark-ul <code>Naive_RW</code></strong> pe media orizonturilor 1–12 luni. Pe orizonturi scurte (1–6M) domină econometria parsimonioasă; pe 12–24M domină modelele ML (<code>HistGBDT</code>, <code>ExtraTrees</code>, <code>Ridge</code>) și <code>BVAR</code>/<code>Phillips</code>, reducând eroarea cu până la <strong>−40%</strong>.</p>
<div class="tbl-cap">Tabelul 7. Campionii out-of-sample (<em>full_oos</em> 2018–2026): RMSE și (rRMSE vs. Naive RW; * DM-HLN <em>p &lt; 0,05</em>)</div>
<table>
  <thead><tr><th>Țintă</th><th class="num">h = 1M</th><th class="num">h = 3M</th><th class="num">h = 6M</th><th class="num">h = 12M</th><th class="num">h = 18M</th><th class="num">h = 24M</th></tr></thead>
  <tbody>{_table_rows_bt_champions(d['met'], d['dm'])}</tbody>
</table>
<div class="fig"><img src="data:image/png;base64,{b9}"><div class="cap"><strong>Figura 6.</strong> Harta rRMSE relativ față de <code>Naive_RW</code> pentru 10 modele × 6 orizonturi × 4 ținte (* = Diebold–Mariano HLN <em>p &lt; 0,05</em> mai bun decât RW).</div></div>
<div class="fig"><img src="data:image/png;base64,{b11}"><div class="cap"><strong>Figura 7.</strong> Profilul erorii RMSE pe orizonturile 1–24 luni: complementaritatea dintre econometrie (1–6M), ML și <code>Ensemble_Top3</code> (12–24M).</div></div>

<h3>6.4 Audituri: Fisher Direct vs. Indirect, Panel Pooling CEE și Vintage Ragged-Edge</h3>
<div class="tbl-cap">Tabelul 8. Salariu real Fisher YoY — Prognoza directă vs. reconstrucția indirectă (rRMSE vs. Naive RW)</div>
<table>
  <thead><tr><th>Metodă</th><th class="num">h = 1M</th><th class="num">h = 3M</th><th class="num">h = 6M</th><th class="num">h = 12M</th><th class="num">h = 18M</th><th class="num">h = 24M</th></tr></thead>
  <tbody>{_table_rows_fisher(d['fish'])}</tbody>
</table>
<p>Pe <code>h = 1..18M</code>, prognoza <strong>directă</strong> surclasează reconstrucțiile indirecte din modele separate de salariu și inflație (unde varianțele erorilor se cumulează); doar <code>BVAR</code> coerent egalează directul la 24M (0,693). În experimentul de <strong>panel pooling CEE-5</strong> pe <code>LCI_B_S_PCH_SM_SCA</code> (2018-Q1..2026-Q3), <code>CEE_Pooled_Ridge</code> câștigă pe <strong>4/4 orizonturi trimestriale</strong>: h=1T <code>1,866</code> vs. <code>2,175</code> (<strong>−14,2%</strong>), h=2T <code>2,371</code> vs. <code>3,332</code> (<strong>−28,9%</strong>), h=4T <code>3,289</code> vs. <code>5,273</code> (<strong>−37,6%</strong>) și h=8T <code>3,534</code> vs. <code>6,172</code> (<strong>−42,8%</strong>).</p>
<div class="fig"><img src="data:image/png;base64,{b12}"><div class="cap"><strong>Figura 8.</strong> Stânga: RMSE Direct vs. Fisher Indirect pe salariul real. Dreapta: câștigul semnificativ al <code>CEE_Pooled_Ridge</code> (5 țări + efecte fixe) față de <code>RO-Only Ridge</code> și <code>Naive RW</code>.</div></div>

<div class="tbl-cap">Tabelul 9. Audit real-time <em>ragged-edge</em> pe snapshot-uri istorice (RMSE pe lunile realizate post-vintage)</div>
<table>
  <thead><tr><th>Snapshot (luni real.)</th><th>Model</th><th class="num">u_bim</th><th class="num">u_anofm</th><th class="num">salariați</th><th class="num">w_privat</th><th class="num">w_bugetar</th><th class="num">w_real</th></tr></thead>
  <tbody>{_table_rows_vintage(d['vint'])}</tbody>
</table>
<div class="fig"><img src="data:image/png;base64,{b10}"><div class="cap"><strong>Figura 9.</strong> Traiectorii reale <em>out-of-sample</em> generate din snapshot-ul <code>as_of_2024-12-15</code> (24 luni) comparate cu realizările oficiale INS/Eurostat (2024-11..2026-10).</div></div>

<div class="page-break"></div>

<h3>6.5 Ensemble optim, calibrarea conformală și prognozele 2026–2028</h3>
<p><code>RO_LaborCast_Ensemble_Opt</code> (<em>Stacking SLSQP</em> pentru salariul real și <em>Trimmed InvMSE</em> pentru celelalte 5 serii, plus ancora regională CEE-5 cu pondere 15% la <em>h ≥ 12M</em> pe salariul privat) obține următoarele <em>mean rRMSE</em> (<em>h = 1..24M</em> vs. <code>Naive_RW</code>): <code>w_real_fisher</code> = <strong>{_fmt(opt_ev['w_real_yoy_fisher_pct'],3)}</strong>, <code>w_privat</code> = <strong>{_fmt(opt_ev['w_net_yoy_privat_total_pct'],3)}</strong>, <code>w_bugetar</code> = <strong>{_fmt(opt_ev['w_net_yoy_bugetar_pct'],3)}</strong>, <code>salariați</code> = <strong>{_fmt(opt_ev['salariati_yoy_pct'],3)}</strong>, <code>u_anofm</code> = <code>{_fmt(opt_ev['u_anofm_sa_full'],3)}</code> și <code>u_bim</code> = <code>{_fmt(opt_ev['u_bim_sa'],3)}</code>. Pentru cele două rate ale șomajului <em>I(1)</em>, apropiate de <em>random walk</em>, modelele individuale <code>AR(2)</code> și <code>SARIMAX</code> rămân referințe extrem de competitive. Auditul cauzal al benzilor <strong>Conformal Prediction</strong> confirmă o acoperire empirică bine calibrată: <strong>{_fmt(cov_m[50],1)}%</strong> (nominal 50%), <strong>{_fmt(cov_m[80],1)}%</strong> (nominal 80%) și <strong>{_fmt(cov_m[95],1)}%</strong> (nominal 95%).</p>

<div class="tbl-cap">Tabelul 10. Prognozele anuale agregate RO-LaborCast (2025–2028): Baseline, Upside și Downside</div>
<table>
  <thead><tr><th>An</th><th>Scenariu</th><th class="num">BIM (%)</th><th class="num">ANOFM (%)</th><th class="num">Salariați</th><th class="num">Net (RON)</th><th class="num">Brut (RON)</th><th class="num">Privat YoY</th><th class="num">Bugetar YoY</th><th class="num">Real Fisher</th><th class="num">IPC (%)</th></tr></thead>
  <tbody>{_table_rows_ann(d['ann'])}</tbody>
</table>

<div class="tbl-cap">Tabelul 11. Descompunerea salarială netă anuală pe cele 5 blocuri sectoriale (RON/lună, reconciliere &lt; 10<sup>−11</sup> RON)</div>
<table>
  <thead><tr><th>Sector (pondere 12M realizate)</th><th class="num">2025 Real.</th><th class="num">2026 Est.</th><th class="num">2027 Base</th><th class="num">2028 Base (10M)</th><th class="num">2028 Upside</th><th class="num">2028 Downside</th></tr></thead>
  <tbody>{_table_rows_sectors(d['ann'])}</tbody>
</table>

<div class="fig"><img src="data:image/png;base64,{b13}"><div class="cap"><strong>Figura 10.</strong> <em>Fan Charts</em> Baseline (2026-11..2028-10) cu benzi imbricate <em>Conformal Prediction</em> (50% / 80% / 95%) calibrate pe reziduurile OOS reale.</div></div>
<div class="fig"><img src="data:image/png;base64,{b14}"><div class="cap"><strong>Figura 11.</strong> Comparația scenariilor de politică economică (Baseline, Upside, Downside), cu divergență transparentă din iulie 2027 după fereastra deja legiferată.</div></div>
<div class="fig"><img src="data:image/png;base64,{b16}"><div class="cap"><strong>Figura 12.</strong> Evoluția salariului mediu net și brut total (medie mobilă 12 luni, RON) și comparația anuală pe cele 5 blocuri sectoriale (2025–2028).</div></div>

<h2>7. Concluzii, Limitări și Direcții Viitoare</h2>
<p>Lucrarea demonstrează că o arhitectură hibridă disciplinată contabil, curățată riguros de rupturi structurale și validată în regim strict <em>ragged-edge</em>, generează prognoze net superioare benchmark-urilor naive pe ocupare și salarii (în special pe orizontul 12–24 luni). Principalele descoperiri empirice sunt: (1) rolul esențial al raportului de tensiune Beveridge <em>V/U</em> în Curba Phillips salarială privată din România (<em>R² = 0,778</em>); (2) eficiența semnalului timpuriu al concedierilor colective ANOFM (<em>r = −0,786</em>); (3) necesitatea modelării separate privat vs. bugetar; (4) câștigul substanțial al <em>panel pooling</em>-ului regional CEE-5 pe costul muncii; și (5) superioritatea prognozei directe pentru salariul real față de reconstrucția indirectă pe orizonturi sub 18 luni.</p>
<p><strong>Limitări și direcții viitoare:</strong> (i) seriile moderne cu istoric scurt (<code>bcr_pmi_headline_sa</code>, <code>anofm_intrari_noi</code>) sunt folosite momentan doar ca overlay de <em>nowcast</em> și vor fi integrate formal odată cu depășirea pragului de 60 de observații; (ii) tranziția administrativă <strong>OUG nr. 32/2026</strong> (<code>WorkinRomania.gov.ro</code>) necesită monitorizare continuă asupra ofertei de muncă non-UE; (iii) odată instalată biblioteca OpenMP sau <code>catboost</code>, gama de modele arbori poate fi extinsă cu <code>LightGBM</code>, <code>CatBoost</code> și <em>Macroeconomic Random Forest</em>; și (iv) trecerea la inferență conformală adaptivă online (<em>ACI</em>) va accelera reacția benzilor de incertitudine în jurul șocurilor fiscale majore.</p>

<div class="page-break"></div>

<h2>8. Bibliografie</h2>
<div class="refs">
  <p>1. Bańbura, M., &amp; Modugno, M. (2014). Maximum likelihood estimation of factor models on datasets with arbitrary pattern of missing data. <em>Journal of Applied Econometrics</em>, 29(1), 133–160.</p>
  <p>2. Banca Națională a României (BNR). <em>Raportul asupra inflației</em> (edițiile periodice 2005–2026; casetele metodologice privind Indicatorul condițiilor de pe piața muncii — LMCI).</p>
  <p>3. Banca Națională a României (BNR). <em>Caiete de studii</em> — modele DSGE cu fricțiuni <em>search-and-matching</em> și <em>nowcasting</em> cu date alternative (Google Trends).</p>
  <p>4. Benjamini, Y., &amp; Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. <em>JRSS Series B</em>, 57(1), 289–300.</p>
  <p>5. Caraiani, P. (2010–2024). Studii aplicate privind modelarea BVAR și dinamica macroeconomică a României. <em>Institutul de Prognoză Economică, Academia Română</em>.</p>
  <p>6. Challu, C., Olivares, K. G., Oreshkin, B. N., Garza, F., Mergenthaler-Canseco, M., &amp; Dubrawski, A. (2023). N-HiTS: Neural hierarchical interpolation for time series forecasting. <em>Proceedings of AAAI</em>, 37(6), 6989–6997.</p>
  <p>7. Diebold, F. X., &amp; Mariano, R. S. (1995). Comparing predictive accuracy. <em>Journal of Business &amp; Economic Statistics</em>, 13(3), 253–263.</p>
  <p>8. Eurostat. Bazele de date armonizate: <code>une_rt_m</code>, <code>lc_lci_r2_q</code>, <code>jvs_q_nace2</code>, <code>lfsi_emp_q</code>, <code>ei_bsee_m_r2</code>, <code>ei_bssi_m_r2</code>, <code>namq_10_gdp</code>, <code>sts_inpr_m</code>, <code>prc_hicp_midx</code>.</p>
  <p>9. Foroni, C., Marcellino, M., &amp; Schumacher, C. (2015). Unrestricted mixed data sampling (MIDAS): MIDAS regressions with unrestricted lag polynomials. <em>JRSS Series A</em>, 178(1), 57–82.</p>
  <p>10. Ghysels, E., Santa-Clara, P., &amp; Valkanov, R. (2004/2007). MIDAS regressions: Further results and new directions. <em>Econometric Reviews</em>, 26(1), 53–90.</p>
  <p>11. Giacomini, R., &amp; White, H. (2006). Tests of conditional predictive ability. <em>Econometrica</em>, 74(6), 1545–1578.</p>
  <p>12. Giannone, D., Lenza, M., &amp; Primiceri, G. E. (2015). Prior selection for vector autoregressions. <em>Review of Economics and Statistics</em>, 97(2), 436–451.</p>
  <p>13. Gibbs, I., &amp; Candès, E. (2021). Adaptive conformal inference under distribution shift. <em>NeurIPS</em>, 34, 1660–1672.</p>
  <p>14. Goulet Coulombe, P. (2024). The macroeconomy as a random forest. <em>Journal of Business &amp; Economic Statistics</em>, 42(2), 455–471.</p>
  <p>15. Goulet Coulombe, P., Leroux, M., Stevanovic, D., &amp; Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? <em>Journal of Applied Econometrics</em>, 37(5), 920–964.</p>
  <p>16. Hamilton, J. D. (2018). Why you should never use the Hodrick–Prescott filter. <em>Review of Economics and Statistics</em>, 100(5), 831–843.</p>
  <p>17. Hansen, P. R., Lunde, A., &amp; Nason, J. M. (2011). The Model Confidence Set. <em>Econometrica</em>, 79(2), 453–497.</p>
  <p>18. Harvey, D., Leybourne, S., &amp; Newbold, P. (1997). Testing the equality of prediction mean squared errors. <em>International Journal of Forecasting</em>, 13(2), 281–291.</p>
  <p>19. Hyndman, R. J., &amp; Koehler, A. B. (2006). Another look at measures of forecast accuracy. <em>International Journal of Forecasting</em>, 22(4), 679–688.</p>
  <p>20. Institutul Național de Statistică (INS). <em>TEMPO-Online</em>: cercetările <code>FOM105G/106D/106G/107D/107G</code>, <code>AMIGO</code> (Reg. UE 2019/1700 IESS), <code>SOM</code> și <code>LMV</code>; Ordinul INS nr. 377/2024 (CAEN Rev.3).</p>
  <p>21. Kwiatkowski, D., Phillips, P. C. B., Schmidt, P., &amp; Shin, Y. (1992). Testing the null hypothesis of stationarity against the alternative of a unit root. <em>Journal of Econometrics</em>, 54(1–3), 159–178.</p>
  <p>22. Lenza, M., &amp; Primiceri, G. E. (2022). How to estimate a vector autoregression after March 2020. <em>Journal of Applied Econometrics</em>, 37(4), 688–699.</p>
  <p>23. Lim, B., Arık, S. Ö., Loeff, N., &amp; Pfister, T. (2021). Temporal Fusion Transformers for interpretable multi-horizon time series forecasting. <em>International Journal of Forecasting</em>, 37(4), 1748–1764.</p>
  <p>24. Litterman, R. B. (1986). Forecasting with Bayesian vector autoregressions — five years of experience. <em>Journal of Business &amp; Economic Statistics</em>, 4(1), 25–38.</p>
  <p>25. Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., &amp; Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. <em>JBES</em>, 39(1), 98–119.</p>
  <p>26. Newey, W. K., &amp; West, K. D. (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. <em>Econometrica</em>, 55(3), 703–708.</p>
  <p>27. Pesaran, M. H., Shin, Y., &amp; Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. <em>Journal of Applied Econometrics</em>, 16(3), 289–326.</p>
  <p>28. Primiceri, G. E. (2005). Time varying structural vector autoregressions and monetary policy. <em>Review of Economic Studies</em>, 72(3), 821–852.</p>
  <p>29. Schorfheide, F., &amp; Song, D. (2015). Real-time forecasting with a mixed-frequency VAR. <em>JBES</em>, 33(3), 366–380.</p>
  <p>30. Stock, J. H., &amp; Watson, M. W. (2002). Forecasting using principal components from a large number of predictors. <em>JASA</em>, 97(460), 1167–1179.</p>
  <p>31. Timmermann, A. (2006). Forecast combinations. In <em>Handbook of Economic Forecasting</em>, Vol. 1, 135–196. Elsevier.</p>
  <p>32. Waggoner, D. F., &amp; Zha, T. (1999). Conditional forecasts in dynamic multivariate models. <em>Review of Economics and Statistics</em>, 81(4), 639–651.</p>
  <p>33. Wickramasuriya, S. L., Athanasopoulos, G., &amp; Hyndman, R. J. (2019). Optimal forecast reconciliation for hierarchical and grouped time series through trace minimization (MinT). <em>JASA</em>, 114(526), 804–819.</p>
  <p>34. Cadrul legislativ fiscal-salarial România: OUG nr. 79/2017, OUG nr. 114/2018, Legea nr. 135/2022, OG nr. 16/2022, Legea nr. 296/2023, OUG nr. 93/2023, Legea nr. 283/2024, OUG nr. 156/2024, HG nr. 1506/2024, HG nr. 146/2026, OUG nr. 54/2026 și OUG nr. 32/2026.</p>
</div>

</body>
</html>"""
    return html


def build_markdown(d: dict) -> str:
    mc = d["mc"]
    cee = d["cee"]
    opt_ev = d["ens"][d["ens"]["model"] == "RO_LaborCast_Ensemble_Opt"].groupby("target")["rrmse_vs_rw"].mean()
    cov_m = d["cov"].groupby("nominal_pct")["empirical_coverage_pct"].mean()
    ann = d["ann"]
    lines = [
        "# RO-LaborCast 12–24M: O Arhitectură Hibridă Econometrică–ML și Conformală pentru Prognoza Pieței Muncii din România",
        "",
        "**Tip document:** Working Paper Aplicat · **Data:** 29 decembrie 2026 · **Origine:** `as_of_2026-12-28`  ",
        "**Coduri JEL:** `C53, E24, E27, J30, J64`",
        "",
        "## Rezumat",
        "Lucrarea prezintă **RO-LaborCast 12–24M**, un sistem complet de prognoză pe 1–24 luni pentru piața muncii din România (șomaj BIM — *Biroul Internațional al Muncii / ILO*, șomaj ANOFM, efectiv salariați, salarii nominale net/brut privat vs. bugetar reconciliate pe 5 blocuri sectoriale și salariu real Fisher). Pe un backtest *expanding-window* strict fără *look-ahead bias* (`35` origini, `12.804` predicții, `100%` convergență), modelele econometrice (`SARIMAX`, `AR(2)`, `BVAR_Minnesota`) domină pe `1–6M`, iar modelele ML (`HistGBDT`, `ExtraTrees`, `Ridge`) reduc RMSE cu până la **`-40%` vs. `Naive_RW`** pe `12–24M`. `CEE_Pooled_Ridge` câștigă pe `4/4` orizonturi trimestriale (`-14,2%` .. `-42,8%`). Benzile *Conformal Prediction* ating acoperire empirică **`57,9% / 88,5% / 95,8%`**.",
        "",
        "## 1. Introducere și Particularitățile Pieței Muncii din România",
        "1. Dualitatea șomajului BIM (ILO / `une_rt_m`) vs. ANOFM.",
        "2. Bifurcația privat vs. bugetar (`std` 5,42 pp vs. 12,01 pp).",
        "3. Rupturi fiscale și statistice (OUG 79/2017, COVID-19, AMIGO/IESS 2021, OUG 156/2024, CAEN Rev.3 2025).",
        "4. Rolul salariului minim și al indicelui Kaitz (Legea 283/2024, HG 146/2026).",
        "5. Structură *ragged-edge* asincronă și zero imputare pe coadă.",
        "",
        "## 2. Revizuirea Literaturii de Specialitate",
        "- **Macroeconometrie & Frecvențe Mixte:** Hamilton (2018), Giannone et al. (2015), Schorfheide & Song (2015), Lenza & Primiceri (2022), Pesaran et al. (2001), Bańbura & Modugno (2014), Foroni et al. (2015), Waggoner & Zha (1999), Primiceri (2005).",
        "- **Machine Learning & Deep Learning:** Goulet Coulombe et al. (2022), Goulet Coulombe (2024), Medeiros et al. (2021), Lim et al. (2021), Challu et al. (2023).",
        "- **Combinare, Reconciliere & Incertitudine:** Timmermann (2006), Wickramasuriya et al. (2019), Diebold & Mariano (1995), Harvey et al. (1997), Giacomini & White (2006), Hansen et al. (2011), Hyndman & Koehler (2006), Gibbs & Candès (2021).",
        "- **România:** BNR (*Raportul asupra inflației*, LMCI, *Caiete de studii*), Caraiani, INS TEMPO-Online, Eurostat.",
        "",
        "## 3. Soluția Propusă (`RO-LaborCast 12–24M`)",
        "Arhitectură în 4 straturi: (1) *Pre-Modeling Shield* (69 surse SHA-256, splice CAEN Rev.3, OUG 79/2017, Tax Wedge, vintages); (2) *Screening & VIF* (Hamilton one-sided, ADF/KPSS, Granger BH-FDR, Okun/Beveridge/Phillips V/U, ElasticNet + VIF < 10); (3) *Model Zoo* (10 modele + CEE-5 Pooled Ridge); (4) *Combinare & Incertitudine* (SLSQP / Trimmed InvMSE + Conformal 50/80/95% + scenarii 2027–2028 + reconciliere exactă 5 sectoare).",
        "",
        "## 4. Date și Ecuații de Armonizare",
        "$$W_t^{\\text{spl}} = W_t^{\\text{Rev.2}} \\cdot \\kappa_s, \\qquad \\kappa_s = \\frac{\\sum_{t\\in 2025} W_{t,s}^{\\text{Rev.3}}}{\\sum_{t\\in 2025} W_{t,s}^{\\text{Rev.2}}} \\tag{1}$$",
        "$$\\ln\\!\\left(\\frac{W_{t,s}^{\\text{brut}}}{W_{t,s}^{\\text{net}}}\\right) = \\alpha_s + \\beta_s \\mathbf{1}_{\\{t \\ge 2018\\text{-}01\\}} + \\sum_{m=2}^{12} \\delta_{s,m} D_{m,t} + \\varepsilon_t, \\qquad \\gamma_s = e^{\\beta_s} \\tag{2}$$",
        "$$y_t = \\beta_{0,t} + \\sum_{k=0}^{p-1} \\beta_{k+1,t} y_{t-h-k} + c_t \\quad (h=8, p=4) \\tag{3}$$",
        "$$K_t^{\\text{adj}} = \\frac{W_t^{\\text{min,adj2018}}}{W_{t-1}^{\\text{brut,adj2018}}}, \\qquad g_t^{W,\\text{real}} = \\frac{1+g_t^{W,\\text{net}}}{1+\\pi_t^{\\text{IPC}}} - 1 \\tag{4,7}$$",
        "",
        "## 5. Specificații Matematice ale Modelelor și Testelor",
        "$$\\text{SARIMAX}(1,d,0)(1,0,0)_{12}:\\; (1-\\phi_1 B)(1-\\Phi_1 B^{12})(1-B)^d(y_t - \\mathbf{x}_t^\\top\\boldsymbol{\\beta}) = \\varepsilon_t \\tag{15}$$",
        "$$\\mathbf{b}_{\\text{post},i} = (\\mathbf{V}_{0,i}^{-1}+\\sigma_i^{-2}\\mathbf{X}^\\top\\mathbf{X})^{-1}(\\mathbf{V}_{0,i}^{-1}\\mathbf{b}_{0,i}+\\sigma_i^{-2}\\mathbf{X}^\\top\\mathbf{y}_i) \\tag{16}$$",
        "$$\\min_{\\mathbf{w}\\in\\Delta_M} \\frac{1}{n}\\|\\mathbf{E}\\mathbf{w}\\|_2^2 + \\gamma\\|\\mathbf{w}-\\mathbf{w}_{\\text{top4}}\\|_2^2 \\tag{18}$$",
        "$$\\text{DM-HLN} = \\frac{\\bar{d}}{\\sqrt{\\hat{V}_{\\text{NW}}(L)/n}}\\sqrt{\\frac{n+1-2h+h(h-1)/n}{n}} \\tag{19}$$",
        "$$\\hat{C}_{1-\\alpha}(t+h) = [\\hat{y}_{t+h}-\\hat{q}_{1-\\alpha,h},\\;\\hat{y}_{t+h}+\\hat{q}_{1-\\alpha,h}] \\tag{20}$$",
        "",
        "## 6. Rezultate Cheie și Prognoze Anuale 2025–2028",
        f"- **Phillips salarială privată cu `beveridge_vu_bim`:** `R² = {mc['phillips_wage_private_vu']['r2']}` (față de `{mc['phillips_wage_private_u']['r2']}` cu șomajul simplu).",
        f"- **CEE Panel Pooling (`LCI YoY`):** `h1Q={cee['horizons']['h1Q']['pool_gain_vs_ro_only_pct']}%`, `h2Q={cee['horizons']['h2Q']['pool_gain_vs_ro_only_pct']}%`, `h4Q={cee['horizons']['h4Q']['pool_gain_vs_ro_only_pct']}%`, `h8Q={cee['horizons']['h8Q']['pool_gain_vs_ro_only_pct']}%` câștig RMSE vs. RO-only.",
        f"- **`RO_LaborCast_Ensemble_Opt` mean rRMSE (1–24M):** `w_real={opt_ev['w_real_yoy_fisher_pct']:.3f}`, `w_privat={opt_ev['w_net_yoy_privat_total_pct']:.3f}`, `w_bugetar={opt_ev['w_net_yoy_bugetar_pct']:.3f}`, `salariati={opt_ev['salariati_yoy_pct']:.3f}`, `u_anofm={opt_ev['u_anofm_sa_full']:.3f}`, `u_bim={opt_ev['u_bim_sa']:.3f}`.",
        f"- **Acoperire empirică Conformal Prediction:** 50% → **`{cov_m[50]:.1f}%`**, 80% → **`{cov_m[80]:.1f}%`**, 95% → **`{cov_m[95]:.1f}%`**.",
        "",
        "| An | Scenariu | BIM (%) | ANOFM (%) | Salariați YoY (%) | Net Total (RON) | Brut Total (RON) | Privat YoY (%) | Bugetar YoY (%) | Real Fisher (%) | IPC (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in ann.iterrows():
        lines.append(
            f"| {int(r['year'])} | {r['scenario']} | {r['u_bim_sa_pct']:.2f} | {r['u_anofm_sa_pct']:.2f} | {r['salariati_yoy_pct']:+.2f} | {int(r['w_net_total_ron'])} | {int(r['w_brut_total_ron'])} | {r['w_net_yoy_privat_pct']:+.2f} | {r['w_net_yoy_bugetar_pct']:+.2f} | {r['w_real_yoy_fisher_pct']:+.2f} | {r['ipc_yoy_pct']:.2f} |"
        )
    lines.extend([
        "",
        "## 7. Concluzii",
        "Versiunea completă tip jurnal academic (21 ecuații randate, diagramă SVG, 12 figuri 300-DPI, 11 tabele și 34 referințe bibliografice) se află în [RO_LaborCast_Research_Paper_2026.pdf](file:///Users/adicodirlasu/Library/CloudStorage/OneDrive-Personal/My%20Work/Professional/AI/Labor%20Market%20Model/ro_laborcast/reports/RO_LaborCast_Research_Paper_2026.pdf).",
        "",
        "## 8. Bibliografie Selectivă",
        "Vezi secțiunea 8 din versiunea HTML/PDF (34 referințe complete: Hamilton 2018; Giannone et al. 2015; Schorfheide & Song 2015; Lenza & Primiceri 2022; Goulet Coulombe et al. 2022/2024; Lim et al. 2021; Challu et al. 2023; Gibbs & Candès 2021; Diebold & Mariano 1995; Harvey et al. 1997; Timmermann 2006; Wickramasuriya et al. 2019; BNR; INS; Eurostat).",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    d = load_all_data()
    md = build_markdown(d)
    html = build_html(d)
    MD_OUT.write_text(md, encoding="utf-8")
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"SAVED {MD_OUT} ({MD_OUT.stat().st_size:,} bytes)")
    print(f"SAVED {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
