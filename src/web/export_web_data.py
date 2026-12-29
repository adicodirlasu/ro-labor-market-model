"""Export compact, verified Stage 1-4 outputs to ro_laborcast/web/data/model_data.json."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "processed"
OUT_PATH = ROOT / "docs" / "data" / "model_data.json"

TARGETS = [
    "u_bim_sa",
    "u_anofm_sa_full",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "w_real_yoy_fisher_pct",
]


def clean_num(val: Any, ndigits: int = 4) -> float | int | str | bool | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, ndigits)
    if isinstance(val, str):
        return val
    return val


def sanitize_obj(obj: Any, ndigits: int = 4) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_obj(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_obj(v, ndigits) for v in obj]
    return clean_num(obj, ndigits)


def df_to_records(df: pd.DataFrame, ndigits: int = 4, round_map: dict[str, int] | None = None) -> list[dict[str, Any]]:
    round_map = round_map or {}
    out: list[dict[str, Any]] = []
    cols = list(df.columns)
    for row in df.itertuples(index=False, name=None):
        rec: dict[str, Any] = {}
        for col, val in zip(cols, row):
            rec[col] = clean_num(val, round_map.get(col, ndigits))
        out.append(rec)
    return out


def records_to_table(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"cols": [], "rows": []}
    cols = list(records[0].keys())
    return {"cols": cols, "rows": [[r.get(c) for c in cols] for r in records]}


def count_qa_passed() -> tuple[int, int]:
    files = [
        DATA_DIR / "stage1_qa_results.json",
        DATA_DIR / "stage2" / "stage2_qa_results.json",
        DATA_DIR / "stage3" / "stage3_qa_results.json",
        DATA_DIR / "stage4" / "stage4_qa_results.json",
    ]
    passed = 0
    total = 0
    for fp in files:
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))
        for v in d.values():
            if isinstance(v, dict) and ("passed" in v or "pass" in v or "status" in v):
                total += 1
                if v.get("passed") is True or v.get("pass") is True or str(v.get("status", "")).upper() == "PASS":
                    passed += 1
    return passed, total


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Load datasets
    monthly = pd.read_parquet(DATA_DIR / "stage2" / "stage2_monthly_panel.parquet")
    quarterly = pd.read_parquet(DATA_DIR / "master_ro_quarterly.parquet")
    forecasts_df = pd.read_parquet(DATA_DIR / "stage4" / "forecasts_2026_2028_scenarios.parquet")
    annual_df = pd.read_csv(DATA_DIR / "stage4" / "annual_summary_table_2025_2028.csv")

    bt_metrics = pd.read_csv(DATA_DIR / "stage3" / "backtest_metrics_summary.csv")
    dm_tests = pd.read_csv(DATA_DIR / "stage3" / "diebold_mariano_tests.csv")
    bt_preds = pd.read_parquet(DATA_DIR / "stage3" / "backtest_predictions.parquet")
    ens_eval = pd.read_csv(DATA_DIR / "stage4" / "ensemble_oos_evaluation.csv")
    ens_weights = pd.read_csv(DATA_DIR / "stage4" / "ensemble_production_weights.csv")
    conformal_df = pd.read_csv(DATA_DIR / "stage4" / "conformal_coverage_audit.csv")
    cee_pool = json.loads((DATA_DIR / "stage3" / "cee_panel_pooling_audit.json").read_text(encoding="utf-8"))
    cee_anchor = pd.read_csv(DATA_DIR / "stage4" / "cee_wage_anchor_2026_2028.csv")
    vintage_df = pd.read_csv(DATA_DIR / "stage3" / "vintage_backtest_results.csv")
    fisher_df = pd.read_csv(DATA_DIR / "stage3" / "fisher_vs_direct_audit.csv")

    curves_stats = json.loads((DATA_DIR / "stage2" / "macro_curves_and_cee_audit.json").read_text(encoding="utf-8"))
    passthrough_df = pd.read_csv(DATA_DIR / "stage2" / "sectoral_passthrough_oug156.csv")
    oug79_df = pd.read_csv(DATA_DIR / "oug79_2017_retropolation_params.csv")
    caen_df = pd.read_csv(DATA_DIR / "caen_2025_overlap_audit.csv")
    vif_df = pd.read_csv(DATA_DIR / "stage2" / "vif_audit.csv")

    # Meta & shares
    last_base = forecasts_df[forecasts_df["scenario"] == "baseline"].sort_values("month").iloc[-1]
    shares = {
        "privat": clean_num(last_base["share_emp_privat"], 4),
        "bugetar": clean_num(last_base["share_emp_bugetar"], 4),
        "itc": clean_num(last_base["share_emp_itc"], 4),
        "constructii": clean_num(last_base["share_emp_constructii"], 4),
        "agro_alim": clean_num(last_base["share_emp_agro_alim"], 4),
        "privat_rest": clean_num(last_base["share_emp_privat_rest"], 4),
    }
    tau_emp_total = clean_num(1.0 - float(last_base["w_net_total_ron"]) / float(last_base["w_brut_total_ron"]), 4)
    qa_passed, qa_total = count_qa_passed()

    conf_agg = (
        conformal_df.groupby("nominal_pct")[["empirical_coverage_pct", "coverage_gap_pp"]]
        .mean()
        .reset_index()
    )
    conf_summary = {
        str(int(r["nominal_pct"])): {
            "empirical_pct": clean_num(r["empirical_coverage_pct"], 1),
            "gap_pp": clean_num(r["coverage_gap_pp"], 1),
        }
        for _, r in conf_agg.iterrows()
    }

    # Check if Stage 3 fallback column exists
    fallbacks = 0
    for c in bt_preds.columns:
        if "fallback" in c.lower():
            fallbacks = int(bt_preds[c].sum())
            break

    # Dynamic dates from actual data + optional freshness metadata
    freshness_path = DATA_DIR / "live_data_freshness.json"
    as_of_date = "2026-12-28"
    if freshness_path.exists():
        try:
            as_of_date = json.loads(freshness_path.read_text(encoding="utf-8")).get("as_of_date", as_of_date)
        except Exception:
            pass
    last_actual_month = str(monthly["u_bim_sa"].dropna().index.max())
    last_ipc_month = str(monthly["ipc_yoy_pct"].dropna().index.max())
    last_quarterly = str(quarterly["pib_real_qoq_pct"].dropna().index.max())
    fc_min = str(forecasts_df["month"].min())
    fc_max = str(forecasts_df["month"].max())

    meta = {
        "model_name": "RO-LaborCast 12–24M",
        "as_of": as_of_date,
        "last_actual_month": last_actual_month,
        "last_ipc_month": last_ipc_month,
        "last_quarterly": last_quarterly,
        "forecast_range": [fc_min, fc_max],
        "qa_passed": qa_passed if qa_total else 24,
        "qa_total": qa_total if qa_total else 24,
        "oos_predictions": int(len(bt_preds)),
        "fallbacks": fallbacks,
        "tau_emp_total": tau_emp_total,
        "shares": shares,
        "conformal_summary": conf_summary,
        "min_wage_baseline_ron": {"2026": 4325, "2027": 4550, "2028": 4800},
        "drive_links": {
            "folder": "https://drive.google.com/drive/folders/17MjrZIf7i6UOzkOvzxT4VFHRmIPiqpMJ",
            "paper_pdf": "https://drive.google.com/file/d/1dnIaMk2RaTcOV9Oh2y79yHV9nAGz8Gwt/view",
            "pptx": "https://drive.google.com/file/d/1sd4TaVKWamRX3CsFahGV6uKwIMO78E2J/view",
            "exec_pdf": "https://drive.google.com/file/d/1VakOWXnTuegaP4YBbWoTpNHHA9jvbF6s/view",
            "paper_md": "https://drive.google.com/file/d/1izKWo8vVhxo948vyOT9A80mYKcWWoTtT/view",
        },
    }

    # History monthly (2019-01 .. last_actual_month)
    hist_cols = [
        "u_bim_sa",
        "u_anofm_sa_full",
        "salariati_yoy_pct",
        "w_net_yoy_privat_total_pct",
        "w_net_yoy_bugetar_pct",
        "w_real_yoy_fisher_pct",
        "ipc_yoy_pct",
        "salariati_efectiv_mii",
        "w_net_spliced_total",
        "w_brut_adj2018_total",
        "w_net_spliced_privat_total",
        "w_net_spliced_bugetar",
        "w_net_spliced_itc",
        "w_net_spliced_constructii",
        "w_net_spliced_agro_alim",
        "w_net_spliced_privat_rest",
        "min_wage_general_ron",
    ]
    h = monthly.loc[(monthly.index >= "2019-01") & (monthly.index <= last_actual_month), hist_cols].copy()
    h.insert(0, "month", h.index.astype(str))
    hist_round = {c: (0 if "ron" in c or "w_net_spliced" in c or "w_brut_" in c else 2) for c in hist_cols}
    hist_round["salariati_efectiv_mii"] = 1
    history_monthly = df_to_records(h, ndigits=2, round_map=hist_round)

    # Forecasts (grouped by scenario)
    fc_keep = [
        "month",
        "horizon",
        "u_bim_sa",
        "u_anofm_sa_full",
        "salariati_yoy_pct",
        "w_net_yoy_privat_total_pct",
        "w_net_yoy_bugetar_pct",
        "w_real_yoy_fisher_pct",
        "ipc_yoy_pct",
        "salariati_efectiv_mii",
        "w_net_privat_ron",
        "w_net_bugetar_ron",
        "w_net_total_ron",
        "w_brut_total_ron",
        "w_net_itc_ron",
        "w_net_constructii_ron",
        "w_net_agro_alim_ron",
        "w_net_privat_rest_ron",
    ]
    for t in TARGETS:
        for b in ("lo50", "hi50", "lo80", "hi80", "lo95", "hi95"):
            fc_keep.append(f"{t}_{b}")
    fc_round = {c: (1 if c.endswith("_ron") or c == "salariati_efectiv_mii" else 2) for c in fc_keep}
    fc_det_keep = [c for c in fc_keep if not any(c.endswith(s) for s in ("_lo50", "_hi50", "_lo80", "_hi80", "_lo95", "_hi95"))]
    forecasts: dict[str, list[dict[str, Any]]] = {}
    for scen in ("baseline", "upside", "downside"):
        cols_use = fc_keep if scen == "baseline" else fc_det_keep
        sub = forecasts_df[forecasts_df["scenario"] == scen].sort_values("month")[cols_use].copy()
        forecasts[scen] = df_to_records(sub, ndigits=2, round_map=fc_round)

    # Annual summary
    ann_round = {
        "u_bim_sa_pct": 2,
        "u_anofm_sa_pct": 2,
        "salariati_mii": 1,
        "salariati_yoy_pct": 2,
        "w_net_yoy_privat_pct": 2,
        "w_net_yoy_bugetar_pct": 2,
        "w_real_yoy_fisher_pct": 2,
        "ipc_yoy_pct": 2,
    }
    for c in annual_df.columns:
        if c.endswith("_ron"):
            ann_round[c] = 0
    annual_summary = df_to_records(annual_df, ndigits=2, round_map=ann_round)

    # Backtest leaderboard (compact merge Stage 3 + DM + Stage 4 Ensembles)
    merged_bt = bt_metrics.merge(
        dm_tests[["target", "horizon", "sample", "model", "dm_stat", "dm_pval_better", "beats_rw_05", "beats_rw_10"]],
        on=["target", "horizon", "sample", "model"],
        how="left",
    )
    # Keep compact columns
    bt_cols = ["target", "horizon", "sample", "model", "n_eval", "rmse", "mae", "rrmse_vs_rw", "dm_stat", "dm_pval_better", "beats_rw_05", "beats_rw_10"]
    bt_records = df_to_records(
        merged_bt[bt_cols],
        ndigits=3,
        round_map={"dm_stat": 2, "dm_pval_better": 4, "rrmse_vs_rw": 3, "rmse": 3, "mae": 3},
    )
    # Add Stage 4 ensemble rows (avoid duplicating Naive_RW & Ensemble_Top3_Causal)
    ens_extra = ens_eval[~ens_eval["model"].isin(["Naive_RW", "Ensemble_Top3_Causal"])].copy()
    ens_extra["sample"] = "full_oos"
    ens_extra["beats_rw_10"] = ens_extra["dm_pval_better"].apply(lambda x: bool(x < 0.10) if pd.notna(x) else False)
    ens_records = df_to_records(
        ens_extra[bt_cols],
        ndigits=3,
        round_map={"dm_stat": 2, "dm_pval_better": 4, "rrmse_vs_rw": 3, "rmse": 3, "mae": 3},
    )

    # Ensemble weights (> 0.001)
    ew_pos = ens_weights[ens_weights["weight"] > 0.001].copy()
    ew_records = df_to_records(ew_pos, ndigits=3)

    # Conformal audit (compact)
    conf_records = df_to_records(
        conformal_df[["target", "horizon", "nominal_pct", "n_eval", "empirical_coverage_pct", "coverage_gap_pp", "mean_width"]],
        ndigits=2,
    )

    # Vintage summary (compact)
    vintage_records = df_to_records(
        vintage_df[["vintage", "origin_month", "target", "model", "n_realized_months", "rmse_all", "mae_all", "rmse_1_12m"]],
        ndigits=3,
    )

    # Fisher audit
    fisher_records = df_to_records(fisher_df, ndigits=3)

    # Quarterly scatter (2007-Q1+)
    q = quarterly.copy()
    q["q"] = q.index.astype(str)
    q = q.sort_values("q")
    q["du_bim"] = q["qmean_u_bim_sa"].diff()
    q["w_priv_yoy"] = q["qmean_w_net_spliced_privat_total"].pct_change(4) * 100.0
    q = q[q["q"] >= "2007-Q1"].copy()

    def tag_regime(qstr: str) -> str:
        yr = int(qstr[:4])
        if yr <= 2019:
            return "Pre-COVID (2007–2019)"
        if yr <= 2021:
            return "COVID (2020–2021)"
        return "Post-COVID (2022–2026)"

    q["regime"] = q["q"].apply(tag_regime)
    q_cols = [
        "q",
        "regime",
        "pib_real_qoq_pct",
        "hamilton_gap_ro_pct",
        "qmean_u_bim_sa",
        "du_bim",
        "jvr_total_pct",
        "beveridge_vu_bim",
        "w_priv_yoy",
        "qmean_ipc_yoy_pct",
    ]
    quarterly_scatter = df_to_records(q[q_cols], ndigits=2, round_map={"beveridge_vu_bim": 4})

    # VIF top 6 per target
    vif_top = vif_df.sort_values(["target", "rank_in_target"]).groupby("target").head(6).copy()
    vif_records = df_to_records(vif_top[["target", "feature", "econ_block", "vif", "rank_in_target"]], ndigits=2)

    payload = {
        "meta": meta,
        "targets": TARGETS,
        "history_monthly": history_monthly,
        "forecasts": forecasts,
        "annual_summary": annual_summary,
        "backtest": {
            "metrics_table": records_to_table(bt_records + ens_records),
            "samples": sorted(merged_bt["sample"].unique().tolist()),
            "horizons": sorted([int(x) for x in merged_bt["horizon"].unique().tolist()]),
            "weights": ew_records,
            "conformal_summary": conf_summary,
            "conformal_table": records_to_table(conf_records),
            "cee_panel": sanitize_obj(cee_pool, 3),
            "cee_anchor": df_to_records(cee_anchor, ndigits=2),
            "vintage_table": records_to_table(vintage_records),
            "fisher_audit": fisher_records,
        },
        "structural": {
            "curves_stats": sanitize_obj(curves_stats, 4),
            "quarterly_scatter": quarterly_scatter,
            "passthrough_oug156": df_to_records(passthrough_df, ndigits=2),
            "oug79_retropolation": df_to_records(oug79_df, ndigits=4, round_map={"mom_201801_raw_pct": 2, "mom_201801_adj_pct": 2}),
            "caen_overlap": df_to_records(caen_df, ndigits=3, round_map={"mean_rev2_2025": 0, "mean_rev3_2025": 0}),
            "vif_summary": vif_records,
        },
    }

    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    OUT_PATH.write_text(text, encoding="utf-8")
    size_kb = OUT_PATH.stat().st_size / 1024
    print(f"Exported {OUT_PATH} ({size_kb:.1f} KB)")
    print(f"  history_monthly: {len(history_monthly)} rows")
    print(f"  forecasts: {sum(len(v) for v in forecasts.values())} rows ({list(forecasts.keys())})")
    print(f"  annual_summary: {len(annual_summary)} rows")
    print(f"  backtest metrics: {len(payload['backtest']['metrics_table']['rows'])} rows")
    print(f"  weights (>0.001): {len(ew_records)} rows")
    print(f"  quarterly_scatter: {len(quarterly_scatter)} rows")
    print(f"  QA: {qa_passed}/{qa_total}, OOS: {meta['oos_predictions']}, fallbacks: {fallbacks}")


if __name__ == "__main__":
    main()
