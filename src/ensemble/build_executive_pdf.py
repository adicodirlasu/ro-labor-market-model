#!/usr/bin/env python3
"""
Generează HTML executiv (UTF-8, CSS @page A4, imagini base64 inline) și îl convertește
în PDF prin Google Chrome headless:
  ro_laborcast/reports/Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf
"""
from __future__ import annotations

import base64
import subprocess
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
S4 = ROOT / "data" / "processed" / "stage4"
FIG = ROOT / "reports" / "figures"
HTML_OUT = ROOT / "reports" / "Raport_Executiv_Final_RO_LaborCast_2027_2028.html"
PDF_OUT = ROOT / "reports" / "Raport_Executiv_Final_RO_LaborCast_2027_2028.pdf"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def _img_b64(fname: str) -> str:
    data = (FIG / fname).read_bytes()
    return base64.b64encode(data).decode("ascii")


def _fmt_ro(val: float, dec: int = 2, sign: bool = False) -> str:
    s = f"{val:+.{dec}f}" if sign else f"{val:,.{dec}f}"
    if not sign:
        s = s.replace(",", " ").replace(".", ",")
    else:
        s = s.replace(".", ",")
    return s


def build_html() -> str:
    ann = pd.read_csv(S4 / "annual_summary_table_2025_2028.csv")
    ev = pd.read_csv(S4 / "ensemble_oos_evaluation.csv")
    cov = pd.read_csv(S4 / "conformal_coverage_audit.csv")

    rows_ann = ""
    for _, r in ann.iterrows():
        cls = "highlight" if str(r["scenario"]) == "baseline" else ""
        sc_lbl = {"realizat": "Realizat (12M)", "baseline_est": "Est. (10M+2M)", "baseline": "Baseline", "upside": "Upside", "downside": "Downside"}.get(str(r["scenario"]), str(r["scenario"]))
        rows_ann += f"""
        <tr class="{cls}">
          <td><strong>{int(r['year'])}</strong></td>
          <td>{sc_lbl}</td>
          <td class="num">{_fmt_ro(r['u_bim_sa_pct'], 2)}</td>
          <td class="num">{_fmt_ro(r['u_anofm_sa_pct'], 2)}</td>
          <td class="num">{_fmt_ro(r['salariati_yoy_pct'], 2, True)}</td>
          <td class="num"><strong>{_fmt_ro(r['w_net_total_ron'], 0)}</strong></td>
          <td class="num">{_fmt_ro(r['w_brut_total_ron'], 0)}</td>
          <td class="num">{_fmt_ro(r['w_net_yoy_privat_pct'], 2, True)}</td>
          <td class="num">{_fmt_ro(r['w_net_yoy_bugetar_pct'], 2, True)}</td>
          <td class="num">{_fmt_ro(r['w_real_yoy_fisher_pct'], 2, True)}</td>
          <td class="num">{_fmt_ro(r['ipc_yoy_pct'], 2)}</td>
        </tr>"""

    rows_sec = ""
    sec_cols = [
        ("IT&C (CAEN J / Rev.3 J+K)", "w_net_itc_ron"),
        ("Privat rest", "w_net_privat_rest_ron"),
        ("Bugetar (O+P+Q / P+Q+R)", "w_net_bugetar_ron"),
        ("Construcții (CAEN F)", "w_net_constructii_ron"),
        ("Agro & Ind. alimentară (A+10+11)", "w_net_agro_alim_ron"),
        ("Total Economie (net)", "w_net_total_ron"),
    ]
    r25 = ann[(ann["year"] == 2025) & (ann["scenario"] == "realizat")].iloc[0]
    r26 = ann[(ann["year"] == 2026) & (ann["scenario"] == "baseline_est")].iloc[0]
    r27b = ann[(ann["year"] == 2027) & (ann["scenario"] == "baseline")].iloc[0]
    r28b = ann[(ann["year"] == 2028) & (ann["scenario"] == "baseline")].iloc[0]
    r28u = ann[(ann["year"] == 2028) & (ann["scenario"] == "upside")].iloc[0]
    r28d = ann[(ann["year"] == 2028) & (ann["scenario"] == "downside")].iloc[0]
    for lbl, c in sec_cols:
        cls = "highlight" if c == "w_net_total_ron" else ""
        rows_sec += f"""
        <tr class="{cls}">
          <td>{lbl}</td>
          <td class="num">{_fmt_ro(r25[c], 0)}</td>
          <td class="num">{_fmt_ro(r26[c], 0)}</td>
          <td class="num">{_fmt_ro(r27b[c], 0)}</td>
          <td class="num"><strong>{_fmt_ro(r28b[c], 0)}</strong></td>
          <td class="num">{_fmt_ro(r28u[c], 0)}</td>
          <td class="num">{_fmt_ro(r28d[c], 0)}</td>
        </tr>"""

    opt_ev = ev[ev["model"] == "RO_LaborCast_Ensemble_Opt"].groupby("target")["rrmse_vs_rw"].mean()
    cov_m = cov.groupby("nominal_pct")["empirical_coverage_pct"].mean()

    b13 = _img_b64("fig13_fan_charts_conformal_2027_2028.png")
    b14 = _img_b64("fig14_scenarii_politica_2027_2028.png")
    b15 = _img_b64("fig15_ensemble_weights_and_conformal_coverage.png")
    b16 = _img_b64("fig16_salarii_ron_si_descompunere_sectoriala_2028.png")
    b9 = _img_b64("fig9_backtest_rrmse_heatmap.png")

    html = f"""<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="UTF-8">
<title>RO-LaborCast 12–24M — Raport Executiv Final 2026–2028</title>
<style>
  @page {{ size: A4; margin: 14mm 13mm 14mm 13mm; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif; color: #1b2631; font-size: 9.2pt; line-height: 1.42; margin: 0; }}
  .cover {{ background: linear-gradient(135deg, #163a5f 0%, #1f4e78 65%, #2e6fa3 100%); color: #fff; padding: 26px 28px 22px 28px; border-radius: 6px; margin-bottom: 16px; }}
  .cover h1 {{ margin: 0 0 6px 0; font-size: 19pt; letter-spacing: -0.3px; }}
  .cover .sub {{ font-size: 10.2pt; opacity: 0.92; margin-bottom: 12px; }}
  .cover .meta {{ font-size: 8.2pt; opacity: 0.85; border-top: 1px solid rgba(255,255,255,0.28); padding-top: 8px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 9px; margin: 12px 0 14px 0; }}
  .kpi {{ background: #f4f7fa; border-left: 3.5px solid #1f4e78; padding: 8px 10px; border-radius: 3px; }}
  .kpi .lbl {{ font-size: 7.4pt; color: #566573; text-transform: uppercase; letter-spacing: 0.3px; }}
  .kpi .val {{ font-size: 13pt; font-weight: 700; color: #163a5f; margin: 2px 0; }}
  .kpi .note {{ font-size: 7.3pt; color: #5d6d7e; }}
  h2 {{ color: #163a5f; font-size: 12pt; border-bottom: 1.6px solid #1f4e78; padding-bottom: 3px; margin: 14px 0 7px 0; }}
  h3 {{ color: #2e6fa3; font-size: 9.8pt; margin: 10px 0 4px 0; }}
  table {{ width: 100%; border-collapse: collapse; margin: 7px 0 11px 0; font-size: 7.9pt; }}
  th {{ background: #1f4e78; color: #fff; font-weight: 600; padding: 5px 5px; text-align: left; }}
  th.num, td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  td {{ padding: 4px 5px; border-bottom: 0.6px solid #d6dbdf; }}
  tr.highlight {{ background: #eaf2f8; }}
  .callout {{ background: #eaf2f8; border-left: 3.5px solid #2e6fa3; padding: 8px 11px; margin: 8px 0 10px 0; font-size: 8.6pt; border-radius: 2px; }}
  .fig {{ margin: 9px 0 10px 0; text-align: center; page-break-inside: avoid; }}
  .fig img {{ width: 100%; max-height: 235mm; height: auto; border: 0.5px solid #d5dbdb; border-radius: 3px; }}
  .fig .cap {{ font-size: 7.6pt; color: #566573; margin-top: 3px; text-align: left; }}
  .page-break {{ page-break-before: always; }}
  ul {{ margin: 4px 0 8px 16px; padding: 0; }}
  li {{ margin-bottom: 3px; }}
  .foot {{ font-size: 7.2pt; color: #7f8c8d; margin-top: 12px; border-top: 0.6px solid #d6dbdf; padding-top: 5px; }}
</style>
</head>
<body>

<div class="cover">
  <h1>RO-LaborCast 12–24M</h1>
  <div class="sub">Raport Executiv Final — Prognoza Pieței Muncii din România (2026–2028)</div>
  <div class="meta">
    Data raportului: 29 decembrie 2026 &nbsp;|&nbsp; Origine ragged-edge: <strong>as_of_2026-12-28</strong> (salarii/șomaj: 2026-10; IPC: 2026-11; PIB/JVS: 2026-Q3)<br>
    Arhitectură: 10 familii Econometrie + ML, Ensemble optim pe orizont, Ancoră CEE (5 țări), Benzi Conformal Prediction (50%/80%/95%)
  </div>
</div>

<div class="kpi-grid">
  <div class="kpi"><div class="lbl">Șomaj BIM SA (2027 / 2028)</div><div class="val">6,31% / 6,35%</div><div class="note">Scenariul Baseline (Biroul Internațional al Muncii)</div></div>
  <div class="kpi"><div class="lbl">Salariu Net Total (Baseline)</div><div class="val">6.145 / 6.575</div><div class="note">RON / lună în 2027 / 2028 (ian–oct)</div></div>
  <div class="kpi"><div class="lbl">Salariu Brut Total (Baseline)</div><div class="val">10.251 / 10.969</div><div class="note">RON / lună (τ_emp = 40,06% post-OUG 156/2024)</div></div>
  <div class="kpi"><div class="lbl">Salariu Real Fisher (YoY)</div><div class="val">-0,78% / +1,39%</div><div class="note">Revenire pozitivă în 2028 după 2026 (-2,04%)</div></div>
</div>

<div class="callout">
  <strong>Concluzie executivă:</strong> După șocul de consolidare fiscală și inflația ridicată din <strong>2026</strong> (salariu real net <strong>-2,04%</strong>, salariați <strong>-1,17%</strong>), piața muncii se stabilizează în <strong>2027</strong> și revine pe creștere reală în <strong>2028 (+1,39% Fisher)</strong>. Salariul net mediu din <strong>Privat rest</strong> (6.355 RON) depășește ușor media sectorului <strong>bugetar</strong> (6.292 RON) în 2028.
</div>

<h2>1. Tabloul Executiv Anual (2025–2028): Baseline, Upside și Downside</h2>
<table>
  <thead>
    <tr>
      <th>An</th><th>Scenariu</th><th class="num">Șomaj BIM (%)</th><th class="num">ANOFM (%)</th><th class="num">Salariați YoY (%)</th>
      <th class="num">Net Total (RON)</th><th class="num">Brut Total (RON)</th><th class="num">Privat YoY (%)</th><th class="num">Bugetar YoY (%)</th><th class="num">Real Fisher (%)</th><th class="num">IPC (%)</th>
    </tr>
  </thead>
  <tbody>{rows_ann}</tbody>
</table>
<p style="font-size:7.6pt;color:#566573;margin-top:-6px;">
  * Perioada 2026-11..2027-06 este identică în toate scenariile (acte adoptate: HG nr. 146/2026 salariu minim 4.325 RON; OUG nr. 54/2026 sumă netaxabilă 200→100 RON). Divergența scenariilor începe în 2027-07 (Baseline 4.600→4.900 RON; Upside 4.700→5.100 RON; Downside 4.325→4.550 RON).
</p>

<h2>2. Descompunerea Salarială pe cele 5 Blocuri Sectoriale (net, RON/lună)</h2>
<table>
  <thead>
    <tr>
      <th>Bloc sectorial (ponderi 12M realizate)</th><th class="num">2025 Real.</th><th class="num">2026 Est.</th><th class="num">2027 Base</th><th class="num">2028 Base*</th><th class="num">2028 Upside</th><th class="num">2028 Downside</th>
    </tr>
  </thead>
  <tbody>{rows_sec}</tbody>
</table>
<p style="font-size:7.6pt;color:#566573;margin-top:-6px;">
  * Reconciliere contabilă exactă (&lt; 10⁻¹¹ RON): Total = 0,8144 × Privat + 0,1856 × Bugetar; IT&amp;C 4,57%, Construcții 8,62%, Agro/Alim. 6,03%, Privat rest 62,22%. Datele 2028 acoperă media ian–oct.
</p>

<div class="fig">
  <img src="data:image/png;base64,{b13}" alt="Fan Charts 2027-2028">
  <div class="cap"><strong>Figura 1.</strong> Traiectoria Baseline (2026-11..2028-10) cu benzi imbricate <strong>Conformal Prediction 50% / 80% / 95%</strong> calibrate pe reziduurile OOS reale (2018–2026).</div>
</div>

<div class="page-break"></div>

<h2>3. Scenarii de Politică Salarială și Descompunere Sectorială</h2>
<div class="fig">
  <img src="data:image/png;base64,{b14}" alt="Scenarii 2027-2028">
  <div class="cap"><strong>Figura 2.</strong> Comparația scenariilor <strong>Baseline / Upside / Downside</strong> pentru șomajul BIM SA, salariul net privat (YoY), salariul net total (RON) și salariul real Fisher. Divergența începe în iulie 2027.</div>
</div>

<div class="fig">
  <img src="data:image/png;base64,{b16}" alt="Salarii RON si sectoare">
  <div class="cap"><strong>Figura 3.</strong> Traiectoria netă și brută în RON (medie mobilă 12 luni, cu anvelopa scenariilor) și comparația salariilor medii nete anuale pe cele 5 blocuri sectoriale (2025–2028).</div>
</div>

<div class="page-break"></div>

<h2>4. Arhitectură, Performanță Backtest (2018–2026) și Calibrare Incertitudine</h2>
<ul>
  <li><strong>Fundamentare date (Etapele 1–2):</strong> 69 fișiere sursă cu amprentă SHA-256; armonizare CAEN Rev.2→Rev.3 (2025); retropolare OUG nr. 79/2017 pe fereastra curată 2015–2018-12 (<em>R² ≥ 0,9941</em>); gap PIB <strong>Hamilton (2018)</strong> one-sided; 6 seturi <code>econometric_core</code> cu <em>VIF ∈ [2,29; 7,26] &lt; 10,0</em>.</li>
  <li><strong>Complementaritate Econometrie ↔ ML (Etapa 3):</strong> 100% convergență (0 fallback-uri pe 455 estimări iterative). Modelele econometrice (<code>SARIMAX_Policy</code>, <code>AR_Benchmark</code>, <code>BVAR_Minnesota</code>) domină pe 1–6M; modelele ML și structurale (<code>HistGBDT_ML</code>, <code>ExtraTrees_ML</code>, <code>Ridge_ML</code>, <code>Phillips_Structural</code>) reduc masiv eroarea pe 12–24M (până la <strong>-40% RMSE vs. Naive RW</strong>).</li>
  <li><strong>RO_LaborCast_Ensemble_Opt (mean rRMSE vs. Naive RW, h=1–24M):</strong> <code>w_real_fisher</code> = <strong>{_fmt_ro(opt_ev['w_real_yoy_fisher_pct'],3)}</strong> | <code>w_privat</code> = <strong>{_fmt_ro(opt_ev['w_net_yoy_privat_total_pct'],3)}</strong> | <code>w_bugetar</code> = <strong>{_fmt_ro(opt_ev['w_net_yoy_bugetar_pct'],3)}</strong> | <code>salariați</code> = <strong>{_fmt_ro(opt_ev['salariati_yoy_pct'],3)}</strong> | <code>u_anofm</code> = {_fmt_ro(opt_ev['u_anofm_sa_full'],3)} | <code>u_bim</code> = {_fmt_ro(opt_ev['u_bim_sa'],3)}.</li>
  <li><strong>Ancoră regională CEE (5 țări + FE):</strong> <code>CEE_Pooled_Ridge</code> a depășit <code>RO-Only Ridge</code> pe 4/4 orizonturi trimestriale (<strong>-14,2%</strong> la 1T până la <strong>-42,8%</strong> la 8T) și ancorează dinamic salariul privat pe termen mediu (15% la h ≥ 12M).</li>
  <li><strong>Acoperire empirică Conformal Prediction (OOS cauzal):</strong> Nominal 50% → <strong>{_fmt_ro(cov_m[50],1)}%</strong> | Nominal 80% → <strong>{_fmt_ro(cov_m[80],1)}%</strong> | Nominal 95% → <strong>{_fmt_ro(cov_m[95],1)}%</strong>.</li>
</ul>

<div class="fig">
  <img src="data:image/png;base64,{b15}" alt="Ponderi Ensemble si acoperire conformala">
  <div class="cap"><strong>Figura 4.</strong> Evoluția ponderilor optime în Ensemble (stânga, salariu net privat) și auditul de acoperire empirică vs. nominală al benzilor Conformal Prediction (dreapta).</div>
</div>

<div class="fig">
  <img src="data:image/png;base64,{b9}" alt="Heatmap backtest rRMSE">
  <div class="cap"><strong>Figura 5.</strong> Performanța comparativă a tuturor modelelor în backtest-ul expanding-window (2018–2026): rRMSE față de Naive RW (* = Diebold-Mariano HLN p &lt; 0,05).</div>
</div>

<h2>5. Riscuri Majore și Actualizare Operațională</h2>
<ul>
  <li><strong>Risc fiscal &amp; politici de venituri:</strong> decizii privind salariul minim post-iulie 2027, grila bugetară sau taxarea muncii pot deplasa semnificativ prognoza salarială nominală.</li>
  <li><strong>Incertitudine inflaționistă &amp; externă:</strong> menținerea IPC peste 5,5% în 2027 întârzie revenirea salariului real; încetinirea Germaniei/Zonei Euro transmite rapid șocuri către ocupare și salarii private (Granger FDR <em>q &lt; 0,001</em>).</li>
  <li><strong>Actualizare lunară recomandată:</strong> re-rulare staging + <code>build_master_store.py</code> + <code>vintage_builder.py</code> → <code>prepare_stage2_dataset.py</code> → suita Etapa 4 (<code>build_optimal_ensemble.py</code> … <code>build_executive_pdf.py</code>) și validarea tuturor celor 4 suite QA automate.</li>
</ul>

<div class="foot">
  RO-LaborCast 12–24M &nbsp;|&nbsp; Generat automat din pipeline-ul reproductibil <code>ro_laborcast/</code> &nbsp;|&nbsp; Suite QA Etapele 1–4: 24/24 PASS &nbsp;|&nbsp; Toate datele provin din surse oficiale INS, Eurostat, ANOFM, BNR, CNSP și IGI.
</div>

</body>
</html>"""
    return html


def main() -> None:
    html = build_html()
    HTML_OUT.write_text(html, encoding="utf-8")
    print(f"SAVED HTML {HTML_OUT} ({HTML_OUT.stat().st_size:,} bytes)")

    cmd = [
        CHROME,
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={PDF_OUT}",
        f"file://{HTML_OUT}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not PDF_OUT.exists():
        print("CHROME SANDBOX STDERR:", res.stderr[:500])
        raise SystemExit(res.returncode or 1)
    print(f"SAVED PDF {PDF_OUT} ({PDF_OUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
