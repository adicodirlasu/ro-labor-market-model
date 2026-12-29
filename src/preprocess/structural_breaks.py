#!/usr/bin/env python3
"""
Tratarea rupturilor structurale (OUG 79/2017 retropolare brut pre-2018),
ajustare sezonieră robustă (STL full + one-sided pentru backtest fără leakage)
și filtrul one-sided Hamilton (2018) pentru componenta ciclică a PIB.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL


def retropolate_oug79_2017(
    w_brut: pd.Series,
    w_net: pd.Series,
    break_month: str = "2018-01",
    est_start: str = "2015-01",
    est_end: str = "2018-12",
) -> tuple[pd.Series, dict]:
    """
    Estimează saltul structural din 2018-01 pe diferențialul logaritmic
    ln(W_brut / W_net) folosind OLS cu dummy de treaptă I(t >= 2018-01) și
    efecte fixe lunare (sezonalitate).
    Pentru t < 2018-01, multiplică seria brută cu gamma = exp(beta_step).
    """
    df = pd.DataFrame({"wb": w_brut, "wn": w_net}).dropna().copy()
    df = df.loc[(df.index >= est_start) & (df.index <= est_end)].copy()
    df["y"] = np.log(df["wb"] / df["wn"])
    df["step"] = (df.index >= break_month).astype(float)
    df["cal_month"] = [int(m[5:7]) for m in df.index]

    # Design matrix: intercept + step + 11 monthly dummies (Feb..Dec)
    X_cols = [np.ones(len(df)), df["step"].to_numpy()]
    for cm in range(2, 13):
        X_cols.append((df["cal_month"] == cm).astype(float).to_numpy())
    X = np.column_stack(X_cols)
    y = df["y"].to_numpy()
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    beta_step = float(beta[1])
    gamma = float(np.exp(beta_step))

    resid = y - X @ beta
    r2 = float(1.0 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2))

    adj = w_brut.copy()
    mask_pre = adj.index < break_month
    adj.loc[mask_pre] = adj.loc[mask_pre] * gamma

    # Audit MoM jump in break_month
    mom_raw = np.nan
    mom_adj = np.nan
    months = list(w_brut.index)
    if break_month in months:
        i = months.index(break_month)
        if i > 0:
            prev_m = months[i - 1]
            if pd.notna(w_brut.at[break_month]) and pd.notna(w_brut.at[prev_m]):
                mom_raw = float((w_brut.at[break_month] / w_brut.at[prev_m] - 1.0) * 100.0)
            if pd.notna(adj.at[break_month]) and pd.notna(adj.at[prev_m]):
                mom_adj = float((adj.at[break_month] / adj.at[prev_m] - 1.0) * 100.0)

    info = {
        "beta_step": round(beta_step, 6),
        "gamma_factor": round(gamma, 6),
        "r2": round(r2, 4),
        "n_obs": len(df),
        "mom_201801_raw_pct": round(mom_raw, 2) if pd.notna(mom_raw) else np.nan,
        "mom_201801_adj_pct": round(mom_adj, 2) if pd.notna(mom_adj) else np.nan,
    }
    return adj, info


def stl_adjust_full(series: pd.Series, period: int = 12, log_transform: bool = False) -> pd.Series:
    """Ajustare sezonieră robustă STL pe segmentul contiguu observat."""
    out = pd.Series(np.nan, index=series.index, dtype=float)
    valid = series.dropna()
    if len(valid) < 2 * period + 1:
        return out
    vals = np.log(valid.clip(lower=1e-9)) if log_transform else valid
    res = STL(vals.to_numpy(dtype=float), period=period, robust=True).fit()
    sa_vals = vals.to_numpy(dtype=float) - res.seasonal
    if log_transform:
        sa_vals = np.exp(sa_vals)
    out.loc[valid.index] = sa_vals
    return out


def stl_one_sided(series: pd.Series, up_to_period: str, period: int = 12, log_transform: bool = False) -> pd.Series:
    """
    Ajustare sezonieră strict cauzală (fără look-ahead): estimează STL doar
    pe observațiile <= up_to_period. Utilizată în vintage_builder și backtest.
    """
    sub = series.loc[series.index <= up_to_period]
    sa_sub = stl_adjust_full(sub, period=period, log_transform=log_transform)
    return sa_sub


def hamilton_filter_one_sided(series: pd.Series, h: int = 8, p: int = 4) -> tuple[pd.Series, pd.Series]:
    """
    Filtrul de regresie one-sided Hamilton (2018):
      y_t = beta_0 + sum_{k=0}^{p-1} beta_{k+1} y_{t-h-k} + c_t
    Pentru fiecare dată t (cu istoric suficient), regresia se estimează EXCLUSIV
    cu observațiile disponibile până la t (expanding OLS — 100% causal, zero look-ahead!).
    Returnează: (cycle_pct_or_unit, trend)
    """
    idx = series.index
    y = series.astype(float)
    cycle = pd.Series(np.nan, index=idx, dtype=float)
    trend = pd.Series(np.nan, index=idx, dtype=float)

    n = len(y)
    # Prepare lag matrix
    rows = []
    for t in range(n):
        if t - h - (p - 1) < 0:
            rows.append(None)
            continue
        lags = [y.iloc[t - h - k] for k in range(p)]
        if pd.isna(y.iloc[t]) or any(pd.isna(v) for v in lags):
            rows.append(None)
            continue
        rows.append((t, y.iloc[t], [1.0] + lags))

    min_fit = max(24, p + 12)
    X_hist = []
    y_hist = []
    for item in rows:
        if item is None:
            continue
        t, yt, xt = item
        X_hist.append(xt)
        y_hist.append(yt)
        if len(y_hist) >= min_fit:
            X_mat = np.asarray(X_hist, dtype=float)
            y_vec = np.asarray(y_hist, dtype=float)
            beta, _, _, _ = np.linalg.lstsq(X_mat, y_vec, rcond=None)
            y_hat = float(np.asarray(xt) @ beta)
            trend.iloc[t] = y_hat
            cycle.iloc[t] = yt - y_hat

    return cycle, trend
