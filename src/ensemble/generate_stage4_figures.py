#!/usr/bin/env python3
"""
Etapa 4, Pasul 4 — 4 Figuri Executive (300 DPI):
 13. fig13_fan_charts_conformal_2027_2028.png
 14. fig14_scenarii_politica_2027_2028.png
 15. fig15_ensemble_weights_and_conformal_coverage.png
 16. fig16_salarii_ron_si_descompunere_sectoriala_2028.png
"""
from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[2]
S2_PANEL = ROOT / "data" / "processed" / "stage2" / "stage2_monthly_panel.parquet"
S4 = ROOT / "data" / "processed" / "stage4"
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.24,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def to_dt(s) -> pd.DatetimeIndex:
    return pd.to_datetime([f"{m}-01" for m in s])


def make_fig13_fan_charts() -> None:
    hist = pd.read_parquet(S2_PANEL).loc["2023-01":"2026-10"]
    sc = pd.read_parquet(S4 / "forecasts_2026_2028_scenarios.parquet")
    base = sc[sc["scenario"] == "baseline"].sort_values("month")

    dt_h = to_dt(hist.index)
    dt_f = to_dt(base["month"])
    dt_link = np.concatenate([[dt_h[-1]], dt_f.to_numpy()])

    targets = [
        ("u_bim_sa", "Rata șomajului BIM SA (%)", "%"),
        ("u_anofm_sa_full", "Rata șomajului ANOFM SA (%)", "%"),
        ("salariati_yoy_pct", "Număr salariați (YoY %)", "% YoY"),
        ("w_net_yoy_privat_total_pct", "Salariu net privat (YoY %)", "% YoY"),
        ("w_net_yoy_bugetar_pct", "Salariu net bugetar (YoY %)", "% YoY"),
        ("w_real_yoy_fisher_pct", "Salariu real Fisher (YoY %)", "% YoY"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.8))
    for ax, (t, title, ylab) in zip(axes.flat, targets):
        y_h = hist[t].to_numpy(dtype=float)
        y_f = np.concatenate([[y_h[-1]], base[t].to_numpy(dtype=float)])
        ax.plot(dt_h, y_h, color="#1a1a1a", lw=1.9, label="Realizat (INS/Eurostat)")
        ax.plot(dt_link, y_f, color="#1f4e78", lw=2.2, label="Baseline (Ensemble Opt)")
        for lvl, alpha, lbl in [(95, 0.14, "IC 95%"), (80, 0.24, "IC 80%"), (50, 0.36, "IC 50%")]:
            lo = np.concatenate([[y_h[-1]], base[f"{t}_lo{lvl}"].to_numpy(dtype=float)])
            hi = np.concatenate([[y_h[-1]], base[f"{t}_hi{lvl}"].to_numpy(dtype=float)])
            ax.fill_between(dt_link, lo, hi, color="#2980b9", alpha=alpha, label=lbl)
        ax.axvline(dt_h[-1], color="#666", ls=":", lw=1.0)
        if t not in ("u_bim_sa", "u_anofm_sa_full"):
            ax.axhline(0, color="#666", lw=0.7)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_locator(mdates.YearLocator(1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=8.4, frameon=True)
    fig.suptitle("RO-LaborCast 2027–2028 — Fan Charts Baseline cu benzi Conformal Prediction (50% / 80% / 95%)", fontsize=12.2, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG / "fig13_fan_charts_conformal_2027_2028.png", dpi=300)
    plt.close(fig)


def make_fig14_scenarios() -> None:
    hist = pd.read_parquet(S2_PANEL).loc["2025-01":"2026-10"]
    sc = pd.read_parquet(S4 / "forecasts_2026_2028_scenarios.parquet")
    dt_h = to_dt(hist.index)

    panels = [
        ("u_bim_sa", "u_bim_sa", "Rata șomajului BIM SA (%)", "%"),
        ("w_net_yoy_privat_total_pct", "w_net_yoy_privat_total_pct", "Salariu net privat (YoY %)", "% YoY"),
        ("w_net_spliced_total", "w_net_total_ron", "Salariu mediu net total (RON/lună)", "RON"),
        ("w_real_yoy_fisher_pct", "w_real_yoy_fisher_pct", "Salariu real net Fisher (YoY %)", "% YoY"),
    ]
    styles = [
        ("baseline", "Baseline (4.600→4.900 RON)", "#1f4e78", "-", 2.2),
        ("upside", "Upside (4.700→5.100 RON)", "#27ae60", "--", 1.9),
        ("downside", "Downside (4.325→4.550 RON)", "#c0392b", "-.", 1.9),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.6))
    for ax, (hcol, scol, title, ylab) in zip(axes.flat, panels):
        yh = hist[hcol].to_numpy(dtype=float)
        ax.plot(dt_h, yh, color="#111111", lw=2.0, label="Realizat oficial")
        for sname, lbl, col, ls, lw in styles:
            sub = sc[sc["scenario"] == sname].sort_values("month")
            dt_f = np.concatenate([[dt_h[-1]], to_dt(sub["month"]).to_numpy()])
            yf = np.concatenate([[yh[-1]], sub[scol].to_numpy(dtype=float)])
            ax.plot(dt_f, yf, color=col, ls=ls, lw=lw, label=lbl)
        ax.axvline(pd.Timestamp("2027-07-01"), color="#8e44ad", ls=":", lw=1.2)
        ax.text(pd.Timestamp("2027-07-15"), ax.get_ylim()[0] + 0.08 * (ax.get_ylim()[1] - ax.get_ylim()[0]), "Start scenarii\n(iul. 2027)", fontsize=7.6, color="#6c3483")
        if "yoy" in scol:
            ax.axhline(0, color="#666", lw=0.7)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(fontsize=7.6, loc="best", frameon=True, framealpha=0.92)

    fig.suptitle("Scenarii macro-fiscale și de salariu minim (2025–2028) — Divergență din iulie 2027", fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "fig14_scenarii_politica_2027_2028.png", dpi=300)
    plt.close(fig)


def make_fig15_weights_cov() -> None:
    w_df = pd.read_csv(S4 / "ensemble_production_weights.csv")
    cov = pd.read_csv(S4 / "conformal_coverage_audit.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: Stacked bars of production weights for w_net_yoy_privat_total_pct across horizons
    sub_w = w_df[w_df["target"] == "w_net_yoy_privat_total_pct"]
    horizons = [1, 3, 6, 12, 18, 24]
    piv = sub_w.pivot(index="horizon", columns="model", values="weight").reindex(horizons).fillna(0.0)
    # Keep only models with max weight > 0.01
    piv = piv.loc[:, piv.max(axis=0) > 0.01]
    palette = ["#1f4e78", "#2980b9", "#16a085", "#8e44ad", "#e67e22", "#c0392b", "#27ae60", "#f39c12", "#7f8c8d"]
    bottom = np.zeros(len(horizons))
    x = np.arange(len(horizons))
    for i, col in enumerate(piv.columns):
        vals = piv[col].to_numpy(dtype=float) * 100.0
        ax1.bar(x, vals, bottom=bottom, width=0.62, color=palette[i % len(palette)], label=col.replace("_", " "))
        bottom += vals
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"h={h}M" for h in horizons])
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Pondere în Ensemble (%)")
    ax1.set_title("Ponderile optime pe orizont — Salariu net privat (YoY %)")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=7.6, frameon=True)

    # Right: Empirical vs nominal conformal coverage averaged across horizons per target
    t_ord = [
        ("u_bim_sa", "Șomaj\nBIM"),
        ("u_anofm_sa_full", "Șomaj\nANOFM"),
        ("salariati_yoy_pct", "Salariați\nYoY"),
        ("w_net_yoy_privat_total_pct", "Privat\nYoY"),
        ("w_net_yoy_bugetar_pct", "Bugetar\nYoY"),
        ("w_real_yoy_fisher_pct", "Real\nFisher"),
    ]
    xt = np.arange(len(t_ord))
    bw = 0.25
    for idx_l, (lvl, col) in enumerate([(50, "#5dade2"), (80, "#2980b9"), (95, "#1f4e78")]):
        vals = [float(cov[(cov["target"] == k) & (cov["nominal_pct"] == lvl)]["empirical_coverage_pct"].mean()) for k, _ in t_ord]
        ax2.bar(xt + (idx_l - 1) * bw, vals, width=bw, color=col, label=f"Empiric (nominal {lvl}%)")
        ax2.axhline(lvl, color=col, ls="--", lw=0.9, alpha=0.8)
    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl in t_ord], fontsize=8.0)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Acoperire empirică OOS (%)")
    ax2.set_title("Audit acoperire Conformal Prediction (OOS cauzal)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(FIG / "fig15_ensemble_weights_and_conformal_coverage.png", dpi=300)
    plt.close(fig)


def make_fig16_ron_and_sectors() -> None:
    hist = pd.read_parquet(S2_PANEL).loc["2021-01":"2026-10"]
    sc = pd.read_parquet(S4 / "forecasts_2026_2028_scenarios.parquet")
    ann = pd.read_csv(S4 / "annual_summary_table_2025_2028.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Left: 12M rolling average wages (RON) 2022–2028 (smooth trend)
    base = sc[sc["scenario"] == "baseline"].sort_values("month").set_index("month")
    up = sc[sc["scenario"] == "upside"].sort_values("month").set_index("month")
    dn = sc[sc["scenario"] == "downside"].sort_values("month").set_index("month")

    s_net_tot = pd.concat([hist["w_net_spliced_total"], base["w_net_total_ron"]])
    s_brut_tot = pd.concat([hist["w_brut_spliced_total"], base["w_brut_total_ron"]])
    s_net_up = pd.concat([hist["w_net_spliced_total"], up["w_net_total_ron"]])
    s_net_dn = pd.concat([hist["w_net_spliced_total"], dn["w_net_total_ron"]])

    r_net = s_net_tot.rolling(12).mean().loc["2022-01":]
    r_brut = s_brut_tot.rolling(12).mean().loc["2022-01":]
    r_up = s_net_up.rolling(12).mean().loc["2022-01":]
    r_dn = s_net_dn.rolling(12).mean().loc["2022-01":]

    dt_r = to_dt(r_net.index)
    ax1.plot(dt_r, r_brut, color="#8e44ad", lw=2.0, label="Brut mediu total (MM12, RON)")
    ax1.plot(dt_r, r_net, color="#1f4e78", lw=2.2, label="Net mediu total (MM12, Baseline)")
    ax1.fill_between(dt_r, r_dn, r_up, where=(r_net.index >= "2026-11"), color="#2980b9", alpha=0.22, label="Anvelopă scenarii Net (Downside–Upside)")
    ax1.axvline(pd.Timestamp("2026-10-01"), color="#555", ls=":", lw=1.1)
    ax1.text(pd.Timestamp("2026-10-20"), 4200, "Prognoză\n2026–2028", fontsize=7.6, color="#333")
    ax1.set_title("Traiectoria salariului mediu brut și net (MM12, RON/lună)")
    ax1.set_ylabel("RON / lună")
    ax1.xaxis.set_major_locator(mdates.YearLocator(1))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Right: Annual net wage by 5 sectors (2025, 2026 est, 2027 base, 2028 base)
    yrs = [
        (2025, "realizat", "2025 realizat", "#95a5a6"),
        (2026, "baseline_est", "2026 est.", "#5dade2"),
        (2027, "baseline", "2027 Base", "#2980b9"),
        (2028, "baseline", "2028 Base (10M)", "#1f4e78"),
    ]
    secs = [
        ("w_net_itc_ron", "IT&C"),
        ("w_net_bugetar_ron", "Bugetar"),
        ("w_net_privat_rest_ron", "Privat rest"),
        ("w_net_constructii_ron", "Construcții"),
        ("w_net_agro_alim_ron", "Agro/Alim."),
    ]
    x = np.arange(len(secs))
    bw = 0.20
    for j, (yr, sc_lbl, leg, col) in enumerate(yrs):
        row = ann[(ann["year"] == yr) & (ann["scenario"] == sc_lbl)].iloc[0]
        vals = [float(row[c]) for c, _ in secs]
        ax2.bar(x + (j - 1.5) * bw, vals, width=bw, color=col, label=leg)
        if yr == 2028:
            for i, v in enumerate(vals):
                ax2.text(x[i] + (j - 1.5) * bw, v + 180, f"{int(round(v)):,}".replace(",", " "), ha="center", va="bottom", fontsize=7.0, rotation=0)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in secs], fontsize=8.4)
    ax2.set_ylim(0, 14800)
    ax2.set_ylabel("Salariu mediu net anual (RON/lună)")
    ax2.set_title("Descompunerea salarială pe cele 5 blocuri sectoriale")
    ax2.legend(loc="upper right", fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG / "fig16_salarii_ron_si_descompunere_sectoriala_2028.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    make_fig13_fan_charts()
    make_fig14_scenarios()
    make_fig15_weights_cov()
    make_fig16_ron_and_sectors()
    print("GENERATED 4 EXECUTIVE FIGURES (fig13..fig16) in", FIG)


if __name__ == "__main__":
    main()
