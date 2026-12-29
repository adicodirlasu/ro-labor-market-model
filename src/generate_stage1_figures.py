#!/usr/bin/env python3
"""
Generează 4 grafice diagnostice de înaltă rezoluție (300 DPI) pentru Etapa 1:
  1. fig1_retropolare_salariu_brut_2018.png
  2. fig2_descompunere_5_sectoare_si_tax_wedge.png
  3. fig3_somaj_bim_vs_anofm_si_concedieri.png
  4. fig4_salariu_real_fisher_si_kaitz.png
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

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def to_dt(idx: pd.Index) -> pd.DatetimeIndex:
    return pd.to_datetime([f"{m}-01" for m in idx])


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(PROC / "master_ro_monthly.parquet")
    m = m.loc[(m.index >= "2007-01") & (m.index <= "2026-10")].copy()
    dt_idx = to_dt(m.index)

    # -------------------------------------------------------------
    # FIG 1: Retropolare OUG 79/2017 pe salariul brut total
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    s_raw = m["w_brut_spliced_total"]
    s_adj = m["w_brut_adj2018_total"]
    s_net = m["w_net_spliced_total"]

    ax1.plot(dt_idx, s_raw, color="#c0392b", lw=1.6, ls="--", label="Brut oficial (neajustat, ruptură ian. 2018)")
    ax1.plot(dt_idx, s_adj, color="#1f4e78", lw=2.0, label="Brut retropolat OUG 79/2017 (continuu)")
    ax1.plot(dt_idx, s_net, color="#2e8b57", lw=1.5, alpha=0.85, label="Salariu mediu net (continuu)")
    ax1.axvline(pd.Timestamp("2018-01-01"), color="#444", ls=":", lw=1.2)
    ax1.text(pd.Timestamp("2018-02-15"), ax1.get_ylim()[1] * 0.85, "OUG 79/2017\n(ian. 2018)", fontsize=8.5, color="#333")
    ax1.set_title("România — Retropolarea salariului mediu brut (OUG 79/2017, nivel RON)")
    ax1.set_ylabel("RON / lună")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    yoy_raw = (s_raw / s_raw.shift(12) - 1.0) * 100.0
    yoy_adj = (s_adj / s_adj.shift(12) - 1.0) * 100.0
    ax2.plot(dt_idx, yoy_raw, color="#c0392b", lw=1.4, ls="--", label="Brut oficial YoY (%)")
    ax2.plot(dt_idx, yoy_adj, color="#1f4e78", lw=1.9, label="Brut retropolat YoY (%)")
    ax2.axvline(pd.Timestamp("2018-01-01"), color="#444", ls=":", lw=1.2)
    ax2.axvspan(pd.Timestamp("2020-03-01"), pd.Timestamp("2020-06-30"), color="#f39c12", alpha=0.18, label="COVID-19 (w=0,15 în ML)")
    ax2.axhline(0, color="#666", lw=0.8)
    ax2.set_title("Dinamica anuală YoY (%) — eliminarea saltului mecanic din 2018")
    ax2.set_ylabel("% YoY")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_retropolare_salariu_brut_2018.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------
    # FIG 2: Tax wedge legal vs empiric pe cele 5 sectoare (2018-2026)
    # -------------------------------------------------------------
    sub = m.loc["2017-01":"2026-10"].copy()
    sdt = to_dt(sub.index)
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), sharex=True)
    panels = [
        ("total", "Total economie", "#1f4e78"),
        ("itc", "IT&C (CAEN J / Rev.3 J+K)", "#8e44ad"),
        ("constructii", "Construcții (CAEN F)", "#d35400"),
        ("agro_alim", "Agricultură & Ind. alimentară (A+10+11)", "#27ae60"),
    ]
    for ax, (sec, title, col) in zip(axes.flat, panels):
        ax.plot(sdt, sub[f"tau_emp_{sec}"] * 100.0, color=col, lw=1.8, label="Empiric: 1 - Net/Brut (%)")
        ax.plot(sdt, sub[f"tau_legal_{sec}"] * 100.0, color="#222", lw=1.4, ls="--", label="Legal (cota eligibilă, %)")
        ax.axvline(pd.Timestamp("2025-01-01"), color="#c0392b", ls=":", lw=1.1, label="OUG 156/2024")
        ax.axvline(pd.Timestamp("2018-01-01"), color="#777", ls=":", lw=0.9)
        ax.set_title(title)
        ax.set_ylabel("% din salariul brut")
        ax.set_ylim(10, 52)
        ax.xaxis.set_major_locator(mdates.YearLocator(2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.9)
    fig.suptitle("Rețineri fiscale angajat: Tax Wedge legal vs. empiric pe sectoare (2017–2026)", fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig2_descompunere_5_sectoare_si_tax_wedge.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------
    # FIG 3: Șomaj BIM vs ANOFM + concedieri colective lunare (2018-2025)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    ax1.plot(dt_idx, m["u_bim_sa"], color="#1f4e78", lw=2.0, label="Rata șomajului BIM (ILO, SA) — une_rt_m")
    ax1.plot(dt_idx, m["u_anofm_sa_full"], color="#c0392b", lw=1.6, label="Rata șomajului înregistrat ANOFM (STL SA)")
    ax1.plot(dt_idx, m["u_anofm_nsa"], color="#c0392b", lw=0.8, alpha=0.35, ls=":", label="ANOFM brut (NSA)")
    ax1.axvline(pd.Timestamp("2021-01-01"), color="#555", ls=":", lw=1.1)
    ax1.text(pd.Timestamp("2021-03-01"), 4.2, "Reforma AMIGO\nIESS (2021)", fontsize=8.3, color="#333",
             bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#ccc", alpha=0.85))
    ax1.set_title("Rata șomajului: BIM (Biroul Internațional al Muncii) vs. ANOFM înregistrat")
    ax1.set_ylabel("%")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    lay = m.loc["2018-01":"2026-10"].copy()
    ldt = to_dt(lay.index)
    ax2.bar(ldt, lay["anofm_layoffs_est"], width=22, color="#95a5a6", alpha=0.55, label="Concedieri colective notificate (estimate)")
    ax2.bar(ldt, lay["anofm_layoffs_actual"], width=22, color="#c0392b", alpha=0.85, label="Concedieri colective efective (realizate)")
    ax2.set_title("Concedieri colective lunare ANOFM (2018–2025, reconciliate exact cu rapoartele anuale)")
    ax2.set_ylabel("Persoane / lună")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_somaj_bim_vs_anofm_si_concedieri.png", dpi=300)
    plt.close(fig)

    # -------------------------------------------------------------
    # FIG 4: Salariu real Fisher vs Inflație IPC & Indicele Kaitz
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.8), sharex=True)
    ax1.plot(dt_idx, m["w_net_yoy_total_pct"], color="#1f4e78", lw=1.6, label="Salariu net nominal YoY (%)")
    ax1.plot(dt_idx, m["ipc_yoy_pct"], color="#c0392b", lw=1.6, label="Inflație IPC YoY (%)")
    ax1.plot(dt_idx, m["w_real_yoy_fisher_pct"], color="#27ae60", lw=2.0, label="Salariu real net YoY (formula Fisher exactă, %)")
    ax1.axhline(0, color="#444", lw=0.8)
    ax1.set_title("Dinamica salariului nominal, inflației IPC și salariului real (identitate Fisher)")
    ax1.set_ylabel("% YoY")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    ax2.plot(dt_idx, m["kaitz_general_lag1"] * 100.0, color="#1f4e78", lw=1.9, label="Indicele Kaitz general (Minim / Brut mediu t-1, %)")
    ax2.plot(dt_idx, m["kaitz_constructii_lag1"] * 100.0, color="#d35400", lw=1.6, label="Indicele Kaitz construcții (%, 2019–2026)")
    ax2.set_title("Presiunea salariului minim — Indicele Kaitz (lag 1 lună)")
    ax2.set_ylabel("% din brut mediu")
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_salariu_real_fisher_si_kaitz.png", dpi=300)
    plt.close(fig)

    print("GENERATED 4 FIGURES in", FIG)


if __name__ == "__main__":
    main()
