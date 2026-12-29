#!/usr/bin/env python3
"""
Etapa 2, Pasul 5 — Feature Selection multi-metodă & înghețarea configurației Stage 3:
  - ElasticNetCV (TimeSeriesSplit) + Stability Selection (5 ferestre expansive)
  - LassoCV (TimeSeriesSplit)
  - Corelație parțială controlând pentru lagurile proprii ale țintei
  - Curățare iterativă a multicoliniarității prin VIF (< 10.0) pentru econometric_core
  - Generează configs/selected_features_stage3.yaml
"""
from __future__ import annotations

import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import ElasticNet, ElasticNetCV, LassoCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "processed" / "stage2"
CFG_OUT = ROOT / "configs" / "selected_features_stage3.yaml"

TARGET_FAMILIES = [
    "u_bim_sa",
    "u_anofm_sa_full",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "w_real_yoy_fisher_pct",
]

HORIZONS = [1, 3, 6, 12]

CANDIDATE_POOL = [
    # Surveys (RO & DE/EA21)
    "ecfin_esi",
    "ecfin_eei",
    "ecfin_ici",
    "ecfin_sci",
    "ecfin_rci",
    "ecfin_csmci",
    "ecfin_ue_ny_sa",
    "ecfin_buil_labour_limit_sa",
    "de_ecfin_esi",
    "de_ecfin_ici",
    "de_ecfin_eei",
    "ea21_ecfin_esi",
    # Real activity (RO & DE)
    "ro_ipi_yoy",
    "ro_retail_yoy",
    "ro_construction_yoy",
    "ro_services_pop_yoy",
    "ro_new_orders_yoy",
    "ro_permits_yoy",
    "de_ipi_c_yoy",
    "de_ipi_b_d_yoy",
    # External labor & inflation & monetary & FX & energy
    "de_u_bim_sa",
    "ea21_u_bim_sa",
    "ipc_yoy_pct",
    "ro_core_yoy",
    "ro_ppi_yoy",
    "ea_hicp_yoy",
    "bnr_exp_ipc_4q_ahead",
    "ro_policy_rate",
    "robor_3m",
    "real_rate_robor3m",
    "rate_spread_robor_policy",
    "eurron_yoy",
    "ro_reer_yoy",
    "brent_yoy",
    "ttf_yoy",
    # Labor market cross-signals & Google Trends
    "u_bim_sa",
    "u_anofm_sa_full",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "d12_gtrends_ajutor_somaj",
    "d12_gtrends_locuri_munca",
    # Fiscal / wage policy
    "kaitz_general_adj2018_lag1",
    "kaitz_x_d12_min_wage_adj2018",
    "d12_log_min_wage_general",
    "tax_wedge_shock_12m_privat_rest",
    # Strictly causal quarterly broadcasts
    "q_hamilton_gap_ro_pct",
    "q_pib_real_yoy_pct",
    "q_de_gdp_real_yoy_pct",
    "q_beveridge_vu_bim",
    "q_jvr_total_pct",
    "q_ulc_nom_pers_yoy_pct",
    "q_ecfin_fl_industrie_sa",
    "q_ecfin_fl_servicii_sa",
]

# Economic block tags to favor diversity in econometric_core
def _econ_block(feat: str) -> str:
    if any(k in feat for k in ["ecfin_esi", "ecfin_eei", "ecfin_ici", "ecfin_sci", "ecfin_rci", "ecfin_csmci", "ecfin_ue", "ecfin_buil", "ecfin_fl_"]):
        return "external_survey" if feat.startswith(("de_", "ea21_")) else "ro_survey"
    if feat.startswith(("de_", "ea21_")):
        return "external_macro"
    if any(k in feat for k in ["ipc", "core", "ppi", "bnr_exp", "hicp"]):
        return "prices_expectations"
    if any(k in feat for k in ["robor", "policy_rate", "real_rate", "rate_spread", "eurron", "reer", "brent", "ttf"]):
        return "monetary_fx_energy"
    if any(k in feat for k in ["kaitz", "min_wage", "tax_wedge"]):
        return "fiscal_wage_policy"
    if "gtrends" in feat:
        return "gtrends"
    if any(k in feat for k in ["u_bim", "u_anofm", "salariati", "w_net", "beveridge", "jvr", "ulc"]):
        return "labor_market"
    return "real_activity"


def _partial_corr(y: np.ndarray, x: np.ndarray, Z: np.ndarray) -> float:
    """Corelație parțială între y și x controlând pentru matricea de laguri proprii Z."""
    Zc = np.column_stack([np.ones(len(y)), Z])
    by, _, _, _ = np.linalg.lstsq(Zc, y, rcond=None)
    bx, _, _, _ = np.linalg.lstsq(Zc, x, rcond=None)
    ry = y - Zc @ by
    rx = x - Zc @ bx
    sy, sx = np.std(ry), np.std(rx)
    if sy < 1e-12 or sx < 1e-12:
        return 0.0
    return float(np.corrcoef(ry, rx)[0, 1])


def _compute_vif(df_X: pd.DataFrame) -> pd.Series:
    vals = df_X.to_numpy(dtype=float)
    Xc = np.column_stack([np.ones(len(vals)), vals])
    # variance_inflation_factor expects index of column in Xc; skip intercept (index 0)
    vifs = {}
    for i, col in enumerate(df_X.columns):
        v = float(variance_inflation_factor(Xc, i + 1))
        vifs[col] = v
    return pd.Series(vifs)


def _prune_vif(panel: pd.DataFrame, ranked_feats: list[str], target_core_min: int = 5, target_core_max: int = 8, vif_thresh: float = 10.0) -> tuple[list[str], pd.DataFrame]:
    """
    Construiește econometric_core diversificat pe blocuri economice și elimină iterativ
    variabila cu cel mai mare VIF (favorizând păstrarea scorului mai mare / diversității).
    """
    win = panel.loc["2008-01":"2026-10"]
    # Seed with best variable per distinct economic block first, then remaining top ranked
    selected: list[str] = []
    seen_blocks: set[str] = set()
    for f in ranked_feats:
        blk = _econ_block(f)
        if blk not in seen_blocks:
            selected.append(f)
            seen_blocks.add(blk)
        if len(selected) >= 12:
            break
    for f in ranked_feats:
        if f not in selected:
            selected.append(f)
        if len(selected) >= 14:
            break

    # Iteratively drop highest VIF (> thresh) using only columns with solid overlap
    rank_pos = {f: i for i, f in enumerate(ranked_feats)}
    selected = [f for f in selected if win[f].notna().sum() >= 150]

    while len(selected) > target_core_min:
        sub = win[selected].dropna()
        if len(sub) < 60:
            # Drop the column causing the fewest complete rows
            cnts = {f: win[f].notna().sum() for f in selected}
            worst = min(cnts, key=cnts.get)
            selected.remove(worst)
            continue
        vifs = _compute_vif(sub)
        if vifs.max() < vif_thresh:
            break
        # Drop highest VIF variable (if tie, worse rank)
        drop_cand = vifs.sort_values(ascending=False).index[0]
        selected.remove(drop_cand)

    # Cap at target_core_max keeping top ranked while verifying VIF < thresh
    if len(selected) > target_core_max:
        selected = sorted(selected, key=lambda c: rank_pos.get(c, 999))[:target_core_max]

    # Final safety pass if somehow still >= vif_thresh
    while len(selected) > 3:
        sub = win[selected].dropna()
        vifs = _compute_vif(sub)
        if vifs.max() < vif_thresh:
            break
        selected.remove(vifs.idxmax())

    sub_final = win[selected].dropna()
    vifs_final = _compute_vif(sub_final)
    audit_df = pd.DataFrame({
        "feature": selected,
        "econ_block": [_econ_block(f) for f in selected],
        "vif": [round(float(vifs_final[f]), 3) for f in selected],
        "n_complete_rows": int(len(sub_final)),
        "rank_in_target": [int(rank_pos.get(f, 999)) + 1 for f in selected],
    }).sort_values("rank_in_target")
    return selected, audit_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(OUT_DIR / "stage2_monthly_panel.parquet").loc["2008-01":"2026-10"].copy()
    granger_df = pd.read_csv(OUT_DIR / "granger_causality_results.csv")

    # Map target family -> Granger target column
    g_map = {
        "u_bim_sa": "d1_u_bim_sa",
        "u_anofm_sa_full": "d1_u_anofm_sa",
        "salariati_yoy_pct": "salariati_yoy_pct",
        "w_net_yoy_privat_total_pct": "w_net_yoy_privat_total_pct",
        "w_net_yoy_bugetar_pct": "w_net_yoy_bugetar_pct",
        "w_real_yoy_fisher_pct": "d1_w_real_yoy_fisher",
    }

    score_rows = []
    vif_rows = []
    yaml_cfg: dict = {
        "metadata": {
            "stage": "Stage 2 frozen feature specification for Stage 3",
            "estimation_window": "2008-01..2026-10",
            "horizons": HORIZONS,
            "covid_weights": "sample_weight_covid (0.15 in 2020-03..2020-06)",
            "vif_threshold_econometric_core": 10.0,
        },
        "modern_nowcast_overlay": [
            "anofm_layoffs_est_ma3",
            "anofm_layoffs_actual_ma3",
            "cfa_indicator_pct",
            "bcr_pmi_headline_sa",
        ],
        "known_future_policy": [
            "scen_baseline_min_wage_general_ron",
            "d12_log_min_wage_general",
            "tax_wedge_shock_12m_total",
            "tax_wedge_shock_12m_privat_rest",
            "tax_wedge_shock_12m_itc",
            "tax_wedge_shock_12m_constructii",
            "tax_wedge_shock_12m_agro_alim",
            "facilitate_activa_itc",
            "facilitate_activa_constructii",
            "facilitate_activa_agro_alim",
            "igi_contingent_total",
        ],
        "targets": {},
    }

    exp_ends = ["2018-12", "2020-12", "2022-12", "2024-12", "2026-10"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for target in TARGET_FAMILIES:
            cand = [c for c in CANDIDATE_POOL if c != target and c in panel.columns]
            # Require reasonable coverage in 2008-01..2026-10
            cand = [c for c in cand if panel[c].notna().sum() >= 140]

            g_sub = granger_df[granger_df["target"] == g_map[target]].set_index("predictor")

            for h in HORIZONS:
                X_lag = pd.DataFrame({c: panel[c].shift(h) for c in cand}, index=panel.index)
                Z_own = pd.DataFrame({
                    "own_lag_h": panel[target].shift(h),
                    "own_lag_h1": panel[target].shift(h + 1),
                    "own_lag_h12": panel[target].shift(h + 12),
                }, index=panel.index)

                comb = pd.concat([panel[[target, "sample_weight_covid"]], X_lag, Z_own], axis=1).dropna()
                if len(comb) < 80:
                    continue

                y_vec = comb[target].to_numpy(dtype=float)
                w_vec = comb["sample_weight_covid"].to_numpy(dtype=float)
                X_mat = comb[cand].to_numpy(dtype=float)
                Z_mat = comb[["own_lag_h", "own_lag_h1", "own_lag_h12"]].to_numpy(dtype=float)

                scaler = StandardScaler()
                Xs = scaler.fit_transform(X_mat)
                tscv = TimeSeriesSplit(n_splits=5)

                enet = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8, 0.95], cv=tscv, max_iter=10000, random_state=42)
                enet.fit(Xs, y_vec, sample_weight=w_vec)
                lasso = LassoCV(cv=tscv, max_iter=10000, random_state=42)
                lasso.fit(Xs, y_vec, sample_weight=w_vec)

                # Stability selection across 5 expanding windows
                sel_counts = np.zeros(len(cand), dtype=float)
                n_win_used = 0
                for end_m in exp_ends:
                    sub_w = comb.loc[:end_m]
                    if len(sub_w) < 70:
                        continue
                    n_win_used += 1
                    Xw = StandardScaler().fit_transform(sub_w[cand].to_numpy(dtype=float))
                    yw = sub_w[target].to_numpy(dtype=float)
                    ww = sub_w["sample_weight_covid"].to_numpy(dtype=float)
                    m_st = ElasticNet(alpha=max(float(enet.alpha_), 1e-4), l1_ratio=float(enet.l1_ratio_), max_iter=10000, random_state=42)
                    m_st.fit(Xw, yw, sample_weight=ww)
                    sel_counts += (np.abs(m_st.coef_) > 1e-5).astype(float)
                stab = sel_counts / max(n_win_used, 1)

                for i, c in enumerate(cand):
                    pc = _partial_corr(y_vec, X_mat[:, i], Z_mat)
                    gp = np.nan
                    gq = np.nan
                    if c in g_sub.index:
                        gp = float(g_sub.at[c, "min_p_lag1_12"])
                        gq = float(g_sub.at[c, "q_fdr_min_p"])
                    score_rows.append({
                        "target": target,
                        "horizon": h,
                        "feature": c,
                        "econ_block": _econ_block(c),
                        "enet_coef_std": round(float(enet.coef_[i]), 5),
                        "enet_abs": round(abs(float(enet.coef_[i])), 5),
                        "enet_l1_ratio": float(enet.l1_ratio_),
                        "lasso_coef_std": round(float(lasso.coef_[i]), 5),
                        "stability_freq": round(float(stab[i]), 3),
                        "partial_corr_own_lags": round(pc, 4),
                        "abs_partial_corr": round(abs(pc), 4),
                        "granger_min_p": round(gp, 6) if pd.notna(gp) else np.nan,
                        "granger_q_fdr": round(gq, 6) if pd.notna(gq) else np.nan,
                    })

    df_sc = pd.DataFrame(score_rows)
    df_sc.to_csv(OUT_DIR / "feature_selection_scores.csv", index=False)

    # Aggregate across horizons per target to build econometric_core (VIF < 10) & ml_extended (12-18)
    for target in TARGET_FAMILIES:
        sub_t = df_sc[df_sc["target"] == target]
        agg = sub_t.groupby("feature", as_index=False).agg(
            mean_enet_abs=("enet_abs", "mean"),
            mean_stability=("stability_freq", "mean"),
            mean_abs_pcorr=("abs_partial_corr", "mean"),
            min_granger_q=("granger_q_fdr", "min"),
        )
        # Normalized composite score
        e_norm = agg["mean_enet_abs"] / (agg["mean_enet_abs"].max() + 1e-12)
        s_norm = agg["mean_stability"]
        p_norm = agg["mean_abs_pcorr"] / (agg["mean_abs_pcorr"].max() + 1e-12)
        g_bonus = np.where(agg["min_granger_q"].fillna(1.0) < 0.05, 0.25, np.where(agg["min_granger_q"].fillna(1.0) < 0.10, 0.10, 0.0))
        agg["composite_score"] = 0.35 * e_norm + 0.30 * s_norm + 0.25 * p_norm + g_bonus
        agg = agg.sort_values("composite_score", ascending=False)
        ranked = agg["feature"].tolist()

        econ_core, audit_df = _prune_vif(panel, ranked, target_core_min=5, target_core_max=8, vif_thresh=10.0)
        audit_df.insert(0, "target", target)
        vif_rows.append(audit_df)

        # ML extended: top 16 (ensuring econ_core is always included)
        ml_ext = list(econ_core)
        for f in ranked:
            if f not in ml_ext:
                ml_ext.append(f)
            if len(ml_ext) >= 16:
                break

        # Also record top 6 per horizon for direct multi-horizon models
        by_h = {}
        for h in HORIZONS:
            sh = sub_t[sub_t["horizon"] == h].copy()
            sh["h_score"] = (
                0.4 * (sh["enet_abs"] / (sh["enet_abs"].max() + 1e-12))
                + 0.3 * sh["stability_freq"]
                + 0.3 * (sh["abs_partial_corr"] / (sh["abs_partial_corr"].max() + 1e-12))
            )
            by_h[f"h{h}"] = sh.sort_values("h_score", ascending=False)["feature"].head(8).tolist()

        yaml_cfg["targets"][target] = {
            "econometric_core": econ_core,
            "max_vif": round(float(audit_df["vif"].max()), 3),
            "ml_extended": ml_ext,
            "top_by_horizon": by_h,
        }
        print(f"[{target}] econ_core ({len(econ_core)}, max_VIF={audit_df['vif'].max():.2f}): {econ_core}")

    df_vif = pd.concat(vif_rows, ignore_index=True)
    df_vif.to_csv(OUT_DIR / "vif_audit.csv", index=False)

    with open(CFG_OUT, "w", encoding="utf-8") as f:
        yaml.safe_dump(yaml_cfg, f, sort_keys=False, allow_unicode=True)

    print(f"\nSAVED feature_selection_scores.csv ({len(df_sc)} rows), vif_audit.csv ({len(df_vif)} rows)")
    print(f"SAVED {CFG_OUT}")


if __name__ == "__main__":
    main()
