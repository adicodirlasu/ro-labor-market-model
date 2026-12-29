#!/usr/bin/env python3
"""
Etapa 3, Pasul 4 — Generează 4 figuri diagnostice (300 DPI):
  9. fig9_backtest_rrmse_heatmap.png
 10. fig10_forecast_paths_oos_2024_2026.png
 11. fig11_econometric_vs_ml_horizon_profile.png
 12. fig12_fisher_indirect_vs_direct_and_cee.png
"""
from __future__ import annotations

import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache")

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parents[2]
S2_PANEL = ROOT / "data" / "processed" / "stage2" / "stage2_monthly_panel.parquet"
S3 = ROOT / "data" / "processed" / "stage3"
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})

MODEL_LABELS = {
    "Naive_RW": "Naive RW",
    "AR_Benchmark": "AR(2)",
    "SARIMAX_Policy": "SARIMAX+Pol",
    "ARDL_Direct": "ARDL Direct",
    "BVAR_Minnesota": "BVAR Minn.",
    "Phillips_Structural": "Phillips/Okun",
    "Ridge_ML": "Ridge ML",
    "ElasticNet_ML": "ElasticNet ML",
    "HistGBDT_ML": "HistGBDT ML",
    "ExtraTrees_ML": "ExtraTrees ML",
    "Ensemble_Top3_Causal": "Ensemble Top3",
}


def make_fig9_rrmse_heatmap() -> None:
    met = pd.read_csv(S3 / "backtest_metrics_summary.csv")
    dm = pd.read_csv(S3 / "diebold_mariano_tests.csv")
    fo = met[met["sample"] == "full_oos"]
    dm_fo = dm[dm["sample"] == "full_oos"]

    targets = [
        ("u_bim_sa", "Șomaj BIM SA (pp)"),
        ("salariati_yoy_pct", "Salariați (YoY %)"),
        ("w_net_yoy_privat_total_pct", "Salariu net privat (YoY %)"),
        ("w_real_yoy_fisher_pct", "Salariu real Fisher (YoY %)"),
    ]
    models_ord = [
        "AR_Benchmark",
        "SARIMAX_Policy",
        "ARDL_Direct",
        "BVAR_Minnesota",
        "Phillips_Structural",
        "Ridge_ML",
        "ElasticNet_ML",
        "HistGBDT_ML",
        "ExtraTrees_ML",
        "Ensemble_Top3_Causal",
    ]
    horizons = [1, 3, 6, 12, 18, 24]

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    for ax, (t_col, title) in zip(axes.flat, targets):
        sub = fo[fo["target"] == t_col]
        dmt = dm_fo[dm_fo["target"] == t_col]
        mat = np.full((len(models_ord), len(horizons)), np.nan)
        ann = [["" for _ in horizons] for _ in models_ord]
        for i, m in enumerate(models_ord):
            for j, h in enumerate(horizons):
                row = sub[(sub["model"] == m) & (sub["horizon"] == h)]
                if len(row):
                    v = float(row["rrmse_vs_rw"].iloc[0])
                    mat[i, j] = v
                    drow = dmt[(dmt["model"] == m) & (dmt["horizon"] == h)]
                    star = ""
                    if len(drow) and bool(drow["beats_rw_05"].iloc[0]):
                        star = "*"
                    ann[i][j] = f"{v:.2f}{star}"

        im = ax.imshow(mat, cmap="RdYlGn_r", vmin=0.55, vmax=1.45, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(horizons)))
        ax.set_xticklabels([f"h={h}M" for h in horizons], fontsize=8.4)
        ax.set_yticks(range(len(models_ord)))
        ax.set_yticklabels([MODEL_LABELS[m] for m in models_ord], fontsize=8.0)
        for i in range(len(models_ord)):
            for j in range(len(horizons)):
                v = mat[i, j]
                if np.isnan(v):
                    continue
                tc = "white" if (v < 0.70 or v > 1.32) else "#1a1a1a"
                ax.text(j, i, ann[i][j], ha="center", va="center", color=tc, fontsize=7.6, fontweight="bold" if v < 1.0 else "normal")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)

    fig.suptitle("Backtest Expanding-Window (2018–2026): rRMSE față de Naive RW (<1 = mai bun; * DM p<0,05)", fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG / "fig9_backtest_rrmse_heatmap.png", dpi=300)
    plt.close(fig)


def make_fig10_vintage_paths() -> None:
    vp = pd.read_parquet(S3 / "vintage_backtest_paths.parquet")
    truth = pd.read_parquet(S2_PANEL).loc["2023-07":"2026-10"]
    sub_v = vp[vp["vintage"] == "as_of_2024-12-15"].copy()

    targets = [
        ("u_bim_sa", "Rata șomajului BIM SA (%)", "%"),
        ("u_anofm_sa_full", "Rata șomajului ANOFM SA (%)", "%"),
        ("w_net_yoy_privat_total_pct", "Salariu net privat (YoY %)", "% YoY"),
        ("w_real_yoy_fisher_pct", "Salariu real net Fisher (YoY %)", "% YoY"),
    ]
    plot_models = [
        ("Naive_RW", "Naive RW", "#7f8c8d", ":", 1.3),
        ("ARDL_Direct", "ARDL Direct", "#2980b9", "--", 1.5),
        ("BVAR_Minnesota", "BVAR Minn.", "#8e44ad", "-.", 1.5),
        ("Ridge_ML", "Ridge ML", "#27ae60", "--", 1.4),
        ("Ensemble_Core3", "Ensemble Core3", "#c0392b", "-", 2.3),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8))
    dt_hist = pd.to_datetime([f"{m}-01" for m in truth.index])

    for ax, (t_col, title, ylab) in zip(axes.flat, targets):
        ax.plot(dt_hist, truth[t_col], color="#111111", lw=2.1, label="Realizat oficial (INS/Eurostat)")
        ax.axvline(pd.Timestamp("2024-10-01"), color="#555", ls=":", lw=1.1)
        for m, lbl, col, ls, lw in plot_models:
            sm = sub_v[(sub_v["target"] == t_col) & (sub_v["model"] == m)].sort_values("target_month")
            if sm.empty:
                continue
            dt_f = pd.to_datetime([f"{m_s}-01" for m_s in sm["target_month"]])
            # Connect smoothly from origin point
            dt_c = np.concatenate([[pd.Timestamp("2024-10-01")], dt_f.to_numpy()])
            y_c = np.concatenate([[float(sm["y_origin"].iloc[0])], sm["y_pred"].to_numpy()])
            ax.plot(dt_c, y_c, color=col, ls=ls, lw=lw, label=lbl, alpha=0.92)
        ax.set_title(title)
        ax.set_ylabel(ylab)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.legend(fontsize=7.3, loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("Audit Real-Time Ragged-Edge: Prognoze as_of 2024-12-15 (24 luni OOS) vs. Realizat 2024-11 – 2026-10", fontsize=11.8, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIG / "fig10_forecast_paths_oos_2024_2026.png", dpi=300)
    plt.close(fig)


def make_fig11_horizon_profiles() -> None:
    met = pd.read_csv(S3 / "backtest_metrics_summary.csv")
    fo = met[met["sample"] == "full_oos"]
    targets = [
        ("u_bim_sa", "Șomaj BIM SA"),
        ("u_anofm_sa_full", "Șomaj ANOFM SA"),
        ("salariati_yoy_pct", "Salariați YoY (%)"),
        ("w_net_yoy_privat_total_pct", "Salariu privat YoY (%)"),
        ("w_net_yoy_bugetar_pct", "Salariu bugetar YoY (%)"),
        ("w_real_yoy_fisher_pct", "Salariu real Fisher (%)"),
    ]
    curves = [
        ("Naive_RW", "Naive RW", "#7f8c8d", ":", "o", 1.4),
        ("ARDL_Direct", "ARDL Direct", "#1f77b4", "-", "s", 1.6),
        ("BVAR_Minnesota", "BVAR Minn.", "#9467bd", "-", "^", 1.6),
        ("Ridge_ML", "Ridge ML", "#2ca02c", "--", "d", 1.5),
        ("HistGBDT_ML", "HistGBDT ML", "#ff7f0e", "--", "v", 1.5),
        ("Ensemble_Top3_Causal", "Ensemble Top3", "#d62728", "-", "o", 2.2),
    ]
    horizons = [1, 3, 6, 12, 18, 24]

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))
    for ax, (t_col, title) in zip(axes.flat, targets):
        sub = fo[fo["target"] == t_col]
        for m, lbl, col, ls, mk, lw in curves:
            sm = sub[sub["model"] == m].set_index("horizon").reindex(horizons)
            ax.plot(horizons, sm["rmse"], color=col, ls=ls, marker=mk, ms=4.2, lw=lw, label=lbl)
        ax.set_title(title)
        ax.set_xticks(horizons)
        ax.set_xlabel("Orizont (luni)")
        ax.set_ylabel("RMSE")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=6, fontsize=8.4, frameon=True)
    fig.suptitle("Profilul erorii RMSE pe orizonturile 1–24 luni: Econometrie vs. ML vs. Ensemble Cauzal (2018–2026)", fontsize=12.0, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(FIG / "fig11_econometric_vs_ml_horizon_profile.png", dpi=300)
    plt.close(fig)


def make_fig12_fisher_and_cee() -> None:
    fish = pd.read_csv(S3 / "fisher_vs_direct_audit.csv")
    cee = json.loads((S3 / "cee_panel_pooling_audit.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9))
    horizons = [1, 3, 6, 12, 18, 24]

    # Left panel: Fisher indirect vs direct
    m_styles = [
        ("Naive_RW", "Naive RW", "#7f8c8d", ":", "o", 1.4),
        ("direct", "Best Direct Model", "#1f4e78", "-", "s", 2.0),
        ("Fisher(ARDL_Direct+AR_IPC)", "Fisher(ARDL + AR IPC)", "#27ae60", "--", "^", 1.7),
        ("Fisher(ARDL_Direct+BNR_EXP)", "Fisher(ARDL + BNR 4T)", "#e67e22", "-.", "d", 1.7),
        ("Fisher(BVAR_Minnesota+BVAR_IPC)", "Fisher(BVAR)", "#8e44ad", "--", "v", 1.7),
        ("Fisher(Ensemble_Top3_Causal+AR_IPC)", "Fisher(Ensemble + AR IPC)", "#c0392b", "-", "o", 2.0),
    ]
    for key, lbl, col, ls, mk, lw in m_styles:
        if key == "direct":
            sub = fish[fish["kind"] == "direct"].set_index("horizon").reindex(horizons)
        else:
            sub = fish[fish["method"] == key].set_index("horizon").reindex(horizons)
        if sub["rmse"].notna().any():
            ax1.plot(horizons, sub["rmse"], color=col, ls=ls, marker=mk, ms=4.5, lw=lw, label=lbl)
    ax1.set_title("Salariu real YoY: Direct vs. Reconstrucție Fisher Indirectă")
    ax1.set_xticks(horizons)
    ax1.set_xlabel("Orizont (luni)")
    ax1.set_ylabel("RMSE (pp YoY)")
    ax1.legend(fontsize=7.6, loc="upper left", frameon=True)

    # Right panel: CEE panel pooling on LCI YoY
    hq = ["h1Q", "h2Q", "h4Q", "h8Q"]
    xlbl = ["h=1T", "h=2T", "h=4T", "h=8T"]
    x = np.arange(len(hq))
    bw = 0.25
    rw_v = [cee["horizons"][k]["rmse_naive_rw"] for k in hq]
    ro_v = [cee["horizons"][k]["rmse_ro_only_ridge"] for k in hq]
    pl_v = [cee["horizons"][k]["rmse_cee_pooled_ridge"] for k in hq]
    ax2.bar(x - bw, rw_v, width=bw, color="#95a5a6", label="Naive RW (RO)")
    ax2.bar(x, ro_v, width=bw, color="#1f4e78", label="RO-Only Ridge")
    ax2.bar(x + bw, pl_v, width=bw, color="#27ae60", label="CEE Pooled Ridge (5 țări + FE)")
    for i in range(len(hq)):
        ax2.text(x[i] + bw, pl_v[i] + 0.10, f"{pl_v[i]:.2f}", ha="center", va="bottom", fontsize=7.6)
        ax2.text(x[i], ro_v[i] + 0.10, f"{ro_v[i]:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlbl, fontsize=9.0)
    ax2.set_ylim(0, max(rw_v + ro_v + pl_v) + 1.2)
    ax2.set_ylabel("RMSE (pp YoY)")
    ax2.set_title("Experiment Panel Pooling CEE — Costul muncii LCI YoY (RO)")
    ax2.legend(fontsize=8.0, loc="upper left", frameon=True)

    fig.tight_layout()
    fig.savefig(FIG / "fig12_fisher_indirect_vs_direct_and_cee.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    make_fig9_rrmse_heatmap()
    make_fig10_vintage_paths()
    make_fig11_horizon_profiles()
    make_fig12_fisher_and_cee()
    print("GENERATED 4 STAGE 3 FIGURES (fig9..fig12) in", FIG)


if __name__ == "__main__":
    main()
