#!/usr/bin/env python3
"""
Etapa 2, Pasul 6 — Generează 4 figuri diagnostice (300 DPI):
  5. fig5_leadlag_heatmap_economie.png
  6. fig6_privat_vs_bugetar_spillover.png
  7. fig7_curbe_okun_beveridge_phillips.png
  8. fig8_feature_importance_si_vif.png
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
PROC = ROOT / "data" / "processed"
S2 = PROC / "stage2"
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def to_dt(idx: pd.Index) -> pd.DatetimeIndex:
    return pd.to_datetime([f"{m}-01" for m in idx])


def make_fig5_heatmap() -> None:
    ll = pd.read_csv(S2 / "leadlag_correlations.csv")
    gr = pd.read_csv(S2 / "granger_causality_results.csv")

    targets = [
        ("d1_u_bim_sa", "Δ Șomaj BIM\n(pp/lună)"),
        ("d1_u_anofm_sa", "Δ Șomaj ANOFM\n(pp/lună)"),
        ("salariati_yoy_pct", "Salariați\n(YoY %)"),
        ("w_net_yoy_privat_total_pct", "Salariu net\nprivat (YoY %)"),
        ("w_net_yoy_bugetar_pct", "Salariu net\nbugetar (YoY %)"),
        ("w_real_yoy_fisher_pct", "Salariu real\nFisher (YoY %)"),
    ]
    g_map = {
        "d1_u_bim_sa": "d1_u_bim_sa",
        "d1_u_anofm_sa": "d1_u_anofm_sa",
        "salariati_yoy_pct": "salariati_yoy_pct",
        "w_net_yoy_privat_total_pct": "w_net_yoy_privat_total_pct",
        "w_net_yoy_bugetar_pct": "w_net_yoy_bugetar_pct",
        "w_real_yoy_fisher_pct": "d1_w_real_yoy_fisher",
    }
    preds = [
        ("ecfin_esi", "ECFIN ESI (RO)"),
        ("ecfin_eei", "ECFIN EEI (RO)"),
        ("ecfin_ue_ny_sa", "ECFIN Așteptări șomaj"),
        ("ro_ipi_yoy", "IPI RO (YoY)"),
        ("ro_retail_yoy", "Comerț retail RO (YoY)"),
        ("ro_new_orders_yoy", "Comenzi noi ind. (YoY)"),
        ("ipc_yoy_pct", "IPC (YoY)"),
        ("bnr_exp_ipc_4q_ahead", "Așteptări BNR (4T)"),
        ("de_ecfin_esi", "ECFIN ESI Germania"),
        ("de_ipi_c_yoy", "IPI C Germania (YoY)"),
        ("d12_gtrends_ajutor_somaj", "GTrends 'ajutor somaj'"),
        ("kaitz_x_d12_min_wage_adj2018", "Kaitz × Δln(Minim)"),
        ("q_hamilton_gap_ro_pct", "Gap PIB Hamilton (T)"),
        ("q_jvr_total_pct", "Rata loc. vacante JVR"),
    ]

    mat = np.full((len(preds), len(targets)), np.nan)
    labels = [["" for _ in targets] for _ in preds]

    for j, (t_col, _) in enumerate(targets):
        ll_t = ll[(ll["target"] == t_col) & (ll["window_label"] == "core_2007_2026")].set_index("predictor")
        gr_t = gr[gr["target"] == g_map[t_col]].set_index("predictor")
        for i, (p_col, _) in enumerate(preds):
            if p_col not in ll_t.index:
                continue
            r_val = float(ll_t.at[p_col, "r_pearson_nocov"])
            k_val = int(ll_t.at[p_col, "best_lag_k_nocov"])
            if np.isnan(r_val):
                r_val = float(ll_t.at[p_col, "r_pearson_full"])
                k_val = int(ll_t.at[p_col, "best_lag_k"])
            mat[i, j] = r_val
            stars = ""
            # Check exact predictor or d1_ variant in Granger
            for gc in (p_col, f"d1_{p_col}"):
                if gc in gr_t.index:
                    qv = float(gr_t.at[gc, "q_fdr_min_p"])
                    if qv < 0.01:
                        stars = "**"
                    elif qv < 0.05:
                        stars = "*"
                    break
            labels[i][j] = f"{r_val:+.2f}\n(k={k_val}){stars}"

    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(targets)))
    ax.set_xticklabels([t[1] for t in targets], fontsize=8.8, fontweight="bold")
    ax.set_yticks(range(len(preds)))
    ax.set_yticklabels([p[1] for p in preds], fontsize=8.8)

    for i in range(len(preds)):
        for j in range(len(targets)):
            val = mat[i, j]
            if np.isnan(val):
                continue
            txt_col = "white" if abs(val) > 0.45 else "#1a1a1a"
            ax.text(j, i, labels[i][j], ha="center", va="center", color=txt_col, fontsize=7.6)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82, pad=0.02)
    cbar.set_label("Corelație Pearson optimă cauzală (ex-COVID, k = 1..12 luni)")
    ax.set_title("Harta Lead–Lag (k = 1..12 luni) și semnificație Granger FDR (* q<0,05, ** q<0,01)", pad=12)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_leadlag_heatmap_economie.png", dpi=300)
    plt.close(fig)


def make_fig6_priv_pub() -> None:
    p = pd.read_parquet(S2 / "stage2_monthly_panel.parquet").loc["2007-01":"2026-10"].copy()
    dt = to_dt(p.index)
    diag = json.loads((S2 / "private_vs_public_diagnostics.json").read_text(encoding="utf-8"))
    pt = pd.read_csv(S2 / "sectoral_passthrough_oug156.csv")

    fig = plt.figure(figsize=(11.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    # Top row spanning both cols: Private vs Public YoY
    ax1 = fig.add_subplot(gs[0, :])
    wp = p["w_net_yoy_privat_total_pct"]
    wb = p["w_net_yoy_bugetar_pct"]
    ax1.plot(dt, wp, color="#1f4e78", lw=2.0, label="Salariu net mediu — Privat (YoY %)")
    ax1.plot(dt, wb, color="#c0392b", lw=1.8, label="Salariu net mediu — Bugetar (YoY %)")
    ax1.fill_between(dt, wp, wb, where=(wb >= wp), color="#c0392b", alpha=0.12, label="Avans bugetar > privat")
    ax1.fill_between(dt, wp, wb, where=(wp > wb), color="#1f4e78", alpha=0.10, label="Avans privat > bugetar")
    ax1.axhline(0, color="#555", lw=0.8)
    ax1.set_title("Dinamica salariului mediu net: sectorul privat vs. sectorul bugetar (2007–2026)")
    ax1.set_ylabel("% YoY")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.legend(loc="upper right", ncol=2, fontsize=8.2, frameon=True, framealpha=0.92)

    # Bottom left: CCF spillover bugetar -> privat
    ax2 = fig.add_subplot(gs[1, 0])
    ks = list(range(-12, 13))
    ccf_y = [diag["ccf_bugetar_to_privat_yoy"][str(k)] for k in ks]
    ccf_d = [diag["ccf_bugetar_to_privat_dlog_sa"][str(k)] for k in ks]
    ax2.bar([k - 0.18 for k in ks], ccf_y, width=0.36, color="#1f4e78", alpha=0.85, label="YoY (%)")
    ax2.bar([k + 0.18 for k in ks], ccf_d, width=0.36, color="#e67e22", alpha=0.85, label="Δ ln(SA) lunar")
    ax2.axhline(0, color="#444", lw=0.8)
    ax2.axvline(0, color="#777", ls=":", lw=1.0)
    ax2.set_title("CCF Spillover: Bugetar(t−k) ↔ Privat(t)")
    ax2.set_xlabel("Lag k (luni; k > 0 ⇒ bugetar anticipează privat)")
    ax2.set_ylabel("Corelație Pearson")
    ax2.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Bottom right: OUG 156/2024 pass-through (2025 H1 vs 2024 H2)
    ax3 = fig.add_subplot(gs[1, 1])
    sec_labels = {"itc": "IT&C", "constructii": "Construcții", "agro_alim": "Agro/Alim.", "privat_rest": "Privat rest", "bugetar": "Bugetar"}
    x = np.arange(len(pt))
    w = 0.27
    ax3.bar(x - w, pt["d_tau_emp_pp"], width=w, color="#8e44ad", label="Δ Tax wedge emp. (pp)")
    ax3.bar(x, pt["d_brut_yoy_pp"], width=w, color="#27ae60", label="Δ Brut YoY (pp)")
    ax3.bar(x + w, pt["d_net_yoy_pp"], width=w, color="#c0392b", label="Δ Net YoY (pp)")
    ax3.axhline(0, color="#444", lw=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([sec_labels.get(s, s) for s in pt["sector"]], fontsize=8.4)
    ax3.set_title("Impactul OUG nr. 156/2024 (2025 H1 vs. 2024 H2)")
    ax3.set_ylabel("Puncte procentuale (pp)")
    ax3.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig.tight_layout()
    fig.savefig(FIG / "fig6_privat_vs_bugetar_spillover.png", dpi=300)
    plt.close(fig)


def make_fig7_macro_curves() -> None:
    q = pd.read_parquet(PROC / "master_ro_quarterly.parquet").loc["2007-Q1":"2026-Q3"].copy()
    p = pd.read_parquet(S2 / "stage2_monthly_panel.parquet").loc["2007-01":"2026-09"].copy()
    p["quarter"] = [f"{idx[:4]}-Q{(int(idx[5:7]) - 1) // 3 + 1}" for idx in p.index]
    qm = p.groupby("quarter").agg(q_w_priv=("w_net_yoy_privat_total_pct", "mean"), q_ipc=("ipc_yoy_pct", "mean"))
    q = q.join(qm, how="left")
    q["d_u_bim"] = q["qmean_u_bim_sa"].diff(1)
    q["u_bim_lag1"] = q["qmean_u_bim_sa"].shift(1)
    q["w_minus_ipc"] = q["q_w_priv"] - q["q_ipc"]

    def _period_col(qs: str) -> str:
        yr = int(qs[:4])
        if qs == "2020-Q2" or qs == "2020-Q3" or qs == "2020-Q1" or qs == "2020-Q4":
            return "2020 COVID"
        if yr <= 2014:
            return "2007–2014"
        if yr <= 2019:
            return "2015–2019"
        return "2021–2026"

    q["regime"] = [_period_col(str(idx)) for idx in q.index]
    palette = {
        "2007–2014": "#2980b9",
        "2015–2019": "#27ae60",
        "2020 COVID": "#f39c12",
        "2021–2026": "#c0392b",
    }

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.6))

    # 1. Okun: d_u_bim vs hamilton_gap_ro_pct
    ax = axes[0]
    for reg, col in palette.items():
        sub = q[q["regime"] == reg][["hamilton_gap_ro_pct", "d_u_bim"]].dropna()
        if len(sub):
            ax.scatter(sub["hamilton_gap_ro_pct"], sub["d_u_bim"], s=34, color=col, alpha=0.82, label=reg, edgecolors="white", linewidths=0.4)
    fit_df = q[q["regime"] != "2020 COVID"][["hamilton_gap_ro_pct", "d_u_bim"]].dropna()
    if len(fit_df) >= 10:
        b, a = np.polyfit(fit_df["hamilton_gap_ro_pct"], fit_df["d_u_bim"], 1)
        xs = np.linspace(fit_df["hamilton_gap_ro_pct"].min(), fit_df["hamilton_gap_ro_pct"].max(), 50)
        ax.plot(xs, a + b * xs, color="#222", lw=1.4, ls="--", label=f"OLS ex-2020 (panta={b:+.3f})")
    ax.axhline(0, color="#777", lw=0.7)
    ax.axvline(0, color="#777", lw=0.7)
    ax.set_title("Legea lui Okun (Hamilton one-sided)")
    ax.set_xlabel("Gap PIB Hamilton (%)")
    ax.set_ylabel("Δ Șomaj BIM (pp / trim.)")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    # 2. Beveridge: u_bim_sa vs jvr_total_pct
    ax = axes[1]
    for reg, col in palette.items():
        sub = q[q["regime"] == reg][["qmean_u_bim_sa", "jvr_total_pct"]].dropna()
        if len(sub):
            ax.scatter(sub["qmean_u_bim_sa"], sub["jvr_total_pct"], s=34, color=col, alpha=0.82, label=reg, edgecolors="white", linewidths=0.4)
    ax.set_title("Curba Beveridge (RO, trimestrial)")
    ax.set_xlabel("Rata șomajului BIM SA (%)")
    ax.set_ylabel("Rata locurilor vacante JVR (%)")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    # 3. Wage Phillips (private): (w_priv - ipc) vs u_bim_lag1
    ax = axes[2]
    for reg, col in palette.items():
        sub = q[q["regime"] == reg][["u_bim_lag1", "w_minus_ipc"]].dropna()
        if len(sub):
            ax.scatter(sub["u_bim_lag1"], sub["w_minus_ipc"], s=34, color=col, alpha=0.82, label=reg, edgecolors="white", linewidths=0.4)
    fit_p = q[q["regime"] != "2020 COVID"][["u_bim_lag1", "w_minus_ipc"]].dropna()
    if len(fit_p) >= 10:
        b, a = np.polyfit(fit_p["u_bim_lag1"], fit_p["w_minus_ipc"], 1)
        xs = np.linspace(fit_p["u_bim_lag1"].min(), fit_p["u_bim_lag1"].max(), 50)
        ax.plot(xs, a + b * xs, color="#222", lw=1.4, ls="--", label=f"OLS ex-2020 (panta={b:+.2f})")
    ax.axhline(0, color="#777", lw=0.7)
    ax.set_title("Curba Phillips salarială (privat real)")
    ax.set_xlabel("Rata șomajului BIM SA (t−1T, %)")
    ax.set_ylabel("Salariu net privat − IPC (pp YoY)")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    fig.suptitle("Relații structurale macroeconomice — România (2007-Q1 – 2026-Q3)", fontsize=12.0, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG / "fig7_curbe_okun_beveridge_phillips.png", dpi=300)
    plt.close(fig)


def make_fig8_selection_vif() -> None:
    sc = pd.read_csv(S2 / "feature_selection_scores.csv")
    vif = pd.read_csv(S2 / "vif_audit.csv")

    fig = plt.figure(figsize=(13.2, 8.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 0.95], hspace=0.42, wspace=0.72)

    for idx_t, (t_col, title) in enumerate([
        ("u_bim_sa", "Stabilitate ElasticNet — Șomaj BIM SA"),
        ("w_net_yoy_privat_total_pct", "Stabilitate ElasticNet — Salariu net privat (YoY %)"),
    ]):
        ax = fig.add_subplot(gs[0, idx_t])
        sub = sc[sc["target"] == t_col]
        top_feats = (
            sub.groupby("feature")["stability_freq"].mean().sort_values(ascending=False).head(10).index.tolist()
        )
        piv = sub[sub["feature"].isin(top_feats)].pivot(index="feature", columns="horizon", values="stability_freq").reindex(top_feats)
        im = ax.imshow(piv.to_numpy(dtype=float), cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"h={h}" for h in piv.columns], fontsize=8.6)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels(piv.index, fontsize=7.6)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = float(piv.iloc[i, j])
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > 0.55 else "#222", fontsize=7.8)
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)

    # Bottom row spanning both cols: max VIF & distribution across all 6 target econometric_core sets
    ax_b = fig.add_subplot(gs[1, :])
    t_order = [
        ("u_bim_sa", "Șomaj BIM SA"),
        ("u_anofm_sa_full", "Șomaj ANOFM SA"),
        ("salariati_yoy_pct", "Salariați YoY"),
        ("w_net_yoy_privat_total_pct", "Salariu privat YoY"),
        ("w_net_yoy_bugetar_pct", "Salariu bugetar YoY"),
        ("w_real_yoy_fisher_pct", "Salariu real Fisher"),
    ]
    vif_max = [float(vif[vif["target"] == k]["vif"].max()) for k, _ in t_order]
    vif_mean = [float(vif[vif["target"] == k]["vif"].mean()) for k, _ in t_order]
    n_feats = [int((vif["target"] == k).sum()) for k, _ in t_order]

    x = np.arange(len(t_order))
    bw = 0.34
    bars_max = ax_b.bar(x - bw / 2, vif_max, width=bw, color="#1f4e78", label="VIF maxim în set")
    bars_mean = ax_b.bar(x + bw / 2, vif_mean, width=bw, color="#5dade2", label="VIF mediu în set")
    ax_b.axhline(10.0, color="#c0392b", ls="--", lw=1.4, label="Prag strict multicoliniaritate (VIF = 10)")
    ax_b.axhline(5.0, color="#e67e22", ls=":", lw=1.1, label="Prag recomandat (VIF = 5)")
    for b, nf in zip(bars_max, n_feats):
        ax_b.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.22, f"{b.get_height():.1f}\n(p={nf})", ha="center", va="bottom", fontsize=7.6)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels([lbl for _, lbl in t_order], fontsize=8.8)
    ax_b.set_ylim(0, max(11.6, max(vif_max) + 1.8))
    ax_b.set_ylabel("Variance Inflation Factor (VIF)")
    ax_b.set_title("Audit multicoliniaritate — seturile înghețate econometric_core (configs/selected_features_stage3.yaml)")
    ax_b.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)

    fig.subplots_adjust(left=0.20, right=0.96, top=0.93, bottom=0.08)
    fig.savefig(FIG / "fig8_feature_importance_si_vif.png", dpi=300)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    make_fig5_heatmap()
    make_fig6_priv_pub()
    make_fig7_macro_curves()
    make_fig8_selection_vif()
    print("GENERATED 4 STAGE 2 FIGURES (fig5..fig8) in", FIG)


if __name__ == "__main__":
    main()
