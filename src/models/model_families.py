#!/usr/bin/env python3
"""
Etapa 3, Pasul 1 — Implementarea celor 10 familii de modele econometrice și ML
pentru prognoza pieței muncii din România (orizonturi 1–24 luni, zero data leakage):
  1. Naive_RW
  2. AR_Benchmark (ARIMA(2,d,0))
  3. SARIMAX_Policy (SARIMAX(1,d,0)(1,0,0,12) cu exogene fiscale cunoscute în viitor)
  4. ARDL_Direct (WLS direct pe laguri proprii + econometric_core + exogene viitoare)
  5. BVAR_Minnesota (Litterman-Minnesota prior în formă închisă, p=6, sistem 8 variabile)
  6. Phillips_Structural (ecuații structurale Okun-Beveridge / Phillips V/U / fiscal-ancorate)
  7. Ridge_ML (RidgeCV direct pe ml_extended)
  8. ElasticNet_ML (ElasticNetCV direct pe ml_extended)
  9. HistGBDT_ML (HistGradientBoostingRegressor nativ, echivalent LightGBM)
 10. ExtraTrees_ML (ExtraTreesRegressor regularizat, n_jobs=1)
"""
from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

TARGET_CONFIG = {
    "u_bim_sa": {"is_i1": True, "clip": (1.0, 20.0)},
    "u_anofm_sa_full": {"is_i1": True, "clip": (0.5, 18.0)},
    "salariati_yoy_pct": {"is_i1": False, "clip": (-20.0, 25.0)},
    "w_net_yoy_privat_total_pct": {"is_i1": False, "clip": (-25.0, 50.0)},
    "w_net_yoy_bugetar_pct": {"is_i1": False, "clip": (-35.0, 65.0)},
    "w_real_yoy_fisher_pct": {"is_i1": True, "clip": (-25.0, 35.0)},
}

ALL_TARGETS = list(TARGET_CONFIG.keys())

BASE_MODELS = [
    "Naive_RW",
    "AR_Benchmark",
    "SARIMAX_Policy",
    "ARDL_Direct",
    "BVAR_Minnesota",
    "Phillips_Structural",
    "Ridge_ML",
    "ElasticNet_ML",
    "HistGBDT_ML",
    "ExtraTrees_ML",
]

WAGE_TARGETS = {"w_net_yoy_privat_total_pct", "w_net_yoy_bugetar_pct", "w_real_yoy_fisher_pct"}

POLICY_EXOG_MAP = {
    "u_bim_sa": ["d12_log_min_wage_general"],
    "u_anofm_sa_full": ["d12_log_min_wage_general"],
    "salariati_yoy_pct": ["d12_log_min_wage_general"],
    "w_net_yoy_privat_total_pct": ["d12_log_min_wage_general", "tax_wedge_shock_12m_privat_rest"],
    "w_net_yoy_bugetar_pct": ["d12_log_min_wage_general", "tax_wedge_shock_12m_privat_rest"],
    "w_real_yoy_fisher_pct": ["d12_log_min_wage_general", "tax_wedge_shock_12m_privat_rest"],
}

PHILLIPS_FEATURES_MAP = {
    "w_net_yoy_privat_total_pct": [
        "q_beveridge_vu_bim",
        "bnr_exp_ipc_4q_ahead",
        "ipc_yoy_pct",
        "q_ulc_nom_pers_yoy_pct",
        "kaitz_x_d12_min_wage_adj2018",
        "tax_wedge_shock_12m_privat_rest",
    ],
    "w_real_yoy_fisher_pct": [
        "q_beveridge_vu_bim",
        "bnr_exp_ipc_4q_ahead",
        "ipc_yoy_pct",
        "q_ulc_nom_pers_yoy_pct",
        "kaitz_x_d12_min_wage_adj2018",
        "tax_wedge_shock_12m_privat_rest",
    ],
    "u_bim_sa": [
        "q_hamilton_gap_ro_pct",
        "q_pib_real_yoy_pct",
        "q_jvr_total_pct",
        "ecfin_eei",
        "de_u_bim_sa",
    ],
    "u_anofm_sa_full": [
        "q_hamilton_gap_ro_pct",
        "q_pib_real_yoy_pct",
        "q_jvr_total_pct",
        "ecfin_eei",
        "de_u_bim_sa",
    ],
    "salariati_yoy_pct": [
        "q_hamilton_gap_ro_pct",
        "q_pib_real_yoy_pct",
        "q_jvr_total_pct",
        "ecfin_eei",
        "de_u_bim_sa",
    ],
    "w_net_yoy_bugetar_pct": [
        "q_hamilton_gap_ro_pct",
        "ipc_yoy_pct",
        "salariati_yoy_pct",
    ],
}

BVAR_VARS = [
    "d1_u_bim_sa",
    "d1_u_anofm_sa",
    "salariati_yoy_pct",
    "w_net_yoy_privat_total_pct",
    "w_net_yoy_bugetar_pct",
    "ipc_yoy_pct",
    "ecfin_eei",
    "q_hamilton_gap_ro_pct",
]


def _clip(val: float, target: str) -> float:
    lo, hi = TARGET_CONFIG[target]["clip"]
    return float(np.clip(val, lo, hi))


def _ols_ar2_forecast(y_arr: np.ndarray, is_i1: bool, max_h: int = 24) -> np.ndarray:
    """Fallback robust AR(2) estimat prin OLS."""
    y = np.asarray(y_arr, dtype=float)
    z = np.diff(y) if is_i1 else y.copy()
    z = z[np.isfinite(z)]
    if len(z) < 12:
        return np.full(max_h, float(y[-1]))
    Y = z[2:]
    X = np.column_stack([np.ones(len(Y)), z[1:-1], z[:-2]])
    reg = np.diag([0.0, 1e-4, 1e-4])
    beta = np.linalg.solve(X.T @ X + reg, X.T @ Y)
    hist = list(z[-2:])
    fc_z = []
    for _ in range(max_h):
        nxt = float(beta[0] + beta[1] * hist[-1] + beta[2] * hist[-2])
        # Gentle damping to prevent rare non-stationary drift in fallback
        nxt = float(np.clip(nxt, np.nanmin(z) - 2 * np.nanstd(z), np.nanmax(z) + 2 * np.nanstd(z)))
        fc_z.append(nxt)
        hist.append(nxt)
    if is_i1:
        return float(y[-1]) + np.cumsum(fc_z)
    return np.asarray(fc_z, dtype=float)


def fit_ar_benchmark(y_train: pd.Series, target: str, max_h: int = 24) -> tuple[np.ndarray, bool]:
    is_i1 = TARGET_CONFIG[target]["is_i1"]
    d = 1 if is_i1 else 0
    y_vals = y_train.dropna().to_numpy(dtype=float)
    used_fallback = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(y_vals, order=(2, d, 0)).fit()
            fc = np.asarray(fit.forecast(steps=max_h), dtype=float)
        if not np.all(np.isfinite(fc)):
            raise ValueError("Non-finite ARIMA forecast")
    except Exception:
        fc = _ols_ar2_forecast(y_vals, is_i1=is_i1, max_h=max_h)
        used_fallback = True
    lo, hi = TARGET_CONFIG[target]["clip"]
    return np.clip(fc, lo, hi), used_fallback


def fit_sarimax_policy(
    panel: pd.DataFrame,
    origin_month: str,
    target: str,
    max_h: int = 24,
) -> tuple[np.ndarray, bool]:
    """SARIMAX(1,d,0)(1,0,0,12) cu exogene fiscale strict cunoscute în viitor."""
    is_i1 = TARGET_CONFIG[target]["is_i1"]
    d = 1 if is_i1 else 0
    exog_cols = [c for c in POLICY_EXOG_MAP[target] if c in panel.columns]

    y_tr = panel.loc[:origin_month, target].copy()
    valid_idx = y_tr.dropna().index
    if len(valid_idx) < 48:
        fc, _ = fit_ar_benchmark(y_tr, target, max_h=max_h)
        return fc, True

    y_tr = y_tr.loc[valid_idx]
    all_idx = list(panel.index)
    o_pos = all_idx.index(valid_idx[-1])
    fut_months = all_idx[o_pos + 1 : o_pos + 1 + max_h]
    if len(fut_months) < max_h or not exog_cols:
        fc, _ = fit_ar_benchmark(y_tr, target, max_h=max_h)
        return fc, True

    X_tr_raw = panel.loc[valid_idx, exog_cols].copy()
    X_fut_raw = panel.loc[fut_months, exog_cols].copy()

    # Fill missing exog values strictly with train medians / last known value
    med = X_tr_raw.median()
    X_tr_raw = X_tr_raw.fillna(med).fillna(0.0)
    X_fut_raw = X_fut_raw.ffill().fillna(X_tr_raw.iloc[-1]).fillna(med).fillna(0.0)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr_raw.to_numpy(dtype=float))
    X_fut = scaler.transform(X_fut_raw.to_numpy(dtype=float))

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = SARIMAX(
                y_tr.to_numpy(dtype=float),
                exog=X_tr,
                order=(1, d, 0),
                seasonal_order=(1, 0, 0, 12),
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fit = mod.fit(method="lbfgs", maxiter=80, disp=False)
            fc = np.asarray(fit.forecast(steps=max_h, exog=X_fut), dtype=float)
        if not np.all(np.isfinite(fc)):
            raise ValueError("Non-finite SARIMAX forecast")
        lo, hi = TARGET_CONFIG[target]["clip"]
        return np.clip(fc, lo, hi), False
    except Exception:
        fc, _ = fit_ar_benchmark(y_tr, target, max_h=max_h)
        return fc, True


def fit_bvar_minnesota(
    panel: pd.DataFrame,
    origin_month: str,
    max_h: int = 24,
    p: int = 6,
    lambda1: float = 0.20,
    lambda2: float = 0.50,
    lambda3: float = 1.0,
) -> tuple[dict[str, np.ndarray], bool]:
    """
    Bayesian VAR cu prior Litterman–Minnesota în formă închisă pe sistemul de 8
    variabile staționare. Returnează traiectorii 1..max_h pentru toate cele 6 ținte.
    """
    sub = panel.loc[:origin_month, BVAR_VARS].copy()
    # Use last available complete/imputed row up to origin_month (median-fill rare head/edge NaNs)
    sub = sub.dropna(how="all")
    # Require the core wage & unemployment columns to exist
    last_core = sub[["d1_u_bim_sa", "w_net_yoy_privat_total_pct"]].dropna().index.max()
    sub = sub.loc[:last_core].copy()
    # Simple train-only median imputation for short leading/ragged gaps (e.g. quarterly broadcast at very start)
    sub = sub.ffill().fillna(sub.median()).fillna(0.0)

    if len(sub) < 40:
        return {}, True

    # Standardize system for clean numerical stability under Minnesota prior
    means = sub.mean(axis=0).to_numpy(dtype=float)
    stds = sub.std(axis=0).to_numpy(dtype=float)
    stds = np.where(stds < 1e-8, 1.0, stds)
    Z = (sub.to_numpy(dtype=float) - means) / stds

    T, K = Z.shape
    # Estimate AR(1) residual std per variable for prior scaling sigma_i^2
    sigmas = np.ones(K, dtype=float)
    for i in range(K):
        yi = Z[1:, i]
        xi = Z[:-1, i]
        b = float(np.dot(xi, yi) / (np.dot(xi, xi) + 1e-8))
        res = yi - b * xi
        sigmas[i] = max(float(np.std(res)), 0.1)

    # Build VAR(p) design matrix
    Y = Z[p:, :]
    n_obs = Y.shape[0]
    X_list = [np.ones((n_obs, 1))]
    for lag in range(1, p + 1):
        X_list.append(Z[p - lag : T - lag, :])
    X = np.hstack(X_list)
    M = X.shape[1]  # 1 + K*p

    # Solve independent equation-by-equation conjugate Normal-Minnesota posterior mean
    # All variables in Z are stationary (I(0) or d1_I(1)), so prior mean = 0 (or 0.5 on own lag 1 for persistent rates)
    B_post = np.zeros((M, K), dtype=float)
    for eq in range(K):
        # Prior mean vector
        b0 = np.zeros(M, dtype=float)
        if BVAR_VARS[eq] in ("salariati_yoy_pct", "w_net_yoy_privat_total_pct", "w_net_yoy_bugetar_pct", "ipc_yoy_pct", "ecfin_eei", "q_hamilton_gap_ro_pct"):
            b0[1 + eq] = 0.50  # stationary persistent mean prior

        # Prior variance diagonal
        v0 = np.zeros(M, dtype=float)
        v0[0] = 100.0  # loose intercept prior
        for lag in range(1, p + 1):
            for j in range(K):
                col_idx = 1 + (lag - 1) * K + j
                if j == eq:
                    v0[col_idx] = (lambda1 / (lag ** lambda3)) ** 2
                else:
                    v0[col_idx] = (lambda1 * lambda2 * (sigmas[eq] / sigmas[j]) / (lag ** lambda3)) ** 2

        inv_V0 = np.diag(1.0 / np.maximum(v0, 1e-8))
        inv_s2 = 1.0 / (sigmas[eq] ** 2)
        A = inv_V0 + inv_s2 * (X.T @ X) + 1e-6 * np.eye(M)
        rhs = inv_V0 @ b0 + inv_s2 * (X.T @ Y[:, eq])
        B_post[:, eq] = np.linalg.solve(A, rhs)

    # Check companion matrix spectral radius; gently damp if ever >= 0.995
    comp = np.zeros((K * p, K * p), dtype=float)
    comp[:K, :] = B_post[1:, :].T
    if p > 1:
        comp[K:, :-K] = np.eye(K * (p - 1))
    max_eig = float(np.max(np.abs(np.linalg.eigvals(comp))))
    if max_eig >= 0.995:
        damp = 0.96 / max_eig
        for lag in range(1, p + 1):
            B_post[1 + (lag - 1) * K : 1 + lag * K, :] *= (damp ** lag)

    # Iterate max_h steps ahead
    hist = [Z[t, :].copy() for t in range(T - p, T)]
    fc_Z = np.zeros((max_h, K), dtype=float)
    for h in range(max_h):
        x_row = [1.0]
        for lag in range(1, p + 1):
            x_row.extend(hist[-lag])
        nxt = np.asarray(x_row, dtype=float) @ B_post
        nxt = np.clip(nxt, -5.0, 5.0)
        fc_Z[h, :] = nxt
        hist.append(nxt)

    fc_raw = fc_Z * stds + means
    fc_df = pd.DataFrame(fc_raw, columns=BVAR_VARS)

    # Reconstruct levels for I(1) unemployment & exact Fisher for real wage
    u_bim_0 = float(panel.at[last_core, "u_bim_sa"])
    u_anofm_0 = float(panel.at[last_core, "u_anofm_sa_full"])
    sh_priv_0 = float(panel.at[last_core, "share_emp_privat"]) if pd.notna(panel.at[last_core, "share_emp_privat"]) else 0.77
    sh_pub_0 = float(panel.at[last_core, "share_emp_bugetar"]) if pd.notna(panel.at[last_core, "share_emp_bugetar"]) else 0.23

    out = {
        "u_bim_sa": np.clip(u_bim_0 + np.cumsum(fc_df["d1_u_bim_sa"].to_numpy()), *TARGET_CONFIG["u_bim_sa"]["clip"]),
        "u_anofm_sa_full": np.clip(u_anofm_0 + np.cumsum(fc_df["d1_u_anofm_sa"].to_numpy()), *TARGET_CONFIG["u_anofm_sa_full"]["clip"]),
        "salariati_yoy_pct": np.clip(fc_df["salariati_yoy_pct"].to_numpy(), *TARGET_CONFIG["salariati_yoy_pct"]["clip"]),
        "w_net_yoy_privat_total_pct": np.clip(fc_df["w_net_yoy_privat_total_pct"].to_numpy(), *TARGET_CONFIG["w_net_yoy_privat_total_pct"]["clip"]),
        "w_net_yoy_bugetar_pct": np.clip(fc_df["w_net_yoy_bugetar_pct"].to_numpy(), *TARGET_CONFIG["w_net_yoy_bugetar_pct"]["clip"]),
        "ipc_yoy_pct": fc_df["ipc_yoy_pct"].to_numpy(),
    }
    w_tot_hat = sh_priv_0 * out["w_net_yoy_privat_total_pct"] + sh_pub_0 * out["w_net_yoy_bugetar_pct"]
    pi_hat = out["ipc_yoy_pct"]
    w_real_hat = ((1.0 + w_tot_hat / 100.0) / np.maximum(1.0 + pi_hat / 100.0, 0.5) - 1.0) * 100.0
    out["w_real_yoy_fisher_pct"] = np.clip(w_real_hat, *TARGET_CONFIG["w_real_yoy_fisher_pct"]["clip"])
    return out, False


def _build_direct_xy(
    panel: pd.DataFrame,
    target: str,
    features: list[str],
    own_lags: list[int],
    future_exog: list[str],
    horizon: int,
    origin_month: str,
    include_future_target_row: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.Series, pd.DataFrame | None]:
    """
    Construiește matricea strict cauzală pentru predicția directă la orizontul h.
    Pentru antrenament: rândurile t pentru care target(t + h) <= origin_month.
    Pentru predicție: rândul t = origin_month (folosește y(t), X(t) și exogene viitoare la t+h).
    """
    is_i1 = TARGET_CONFIG[target]["is_i1"]
    feat_dict: dict[str, pd.Series] = {}
    for l in own_lags:
        feat_dict[f"own_lag{l}"] = panel[target].shift(l)
    for c in features:
        if c in panel.columns:
            feat_dict[c] = panel[c]
    for c in future_exog:
        if c in panel.columns:
            feat_dict[f"fut_{c}"] = panel[c].shift(-horizon)

    X_all = pd.DataFrame(feat_dict, index=panel.index)
    y_now = panel[target]
    y_fut = panel[target].shift(-horizon)
    y_target = (y_fut - y_now) if is_i1 else y_fut
    w_all = panel["sample_weight_covid"] if "sample_weight_covid" in panel.columns else pd.Series(1.0, index=panel.index)

    all_idx = list(panel.index)
    if origin_month not in all_idx:
        raise KeyError(f"origin_month {origin_month} not in panel index")
    o_pos = all_idx.index(origin_month)

    # Strictly causal train cutoff: t + h <= origin_month
    train_end_pos = o_pos - horizon
    if train_end_pos < 24:
        return X_all.iloc[:0], np.array([]), np.array([]), y_now.iloc[:0], None

    tr_idx = all_idx[: train_end_pos + 1]
    X_tr = X_all.loc[tr_idx]
    y_tr = y_target.loc[tr_idx]
    w_tr = w_all.loc[tr_idx]
    yn_tr = y_now.loc[tr_idx]

    mask = y_tr.notna() & yn_tr.notna() & X_tr["own_lag0"].notna()
    X_tr = X_tr.loc[mask]
    y_tr_v = y_tr.loc[mask].to_numpy(dtype=float)
    w_tr_v = w_tr.loc[mask].fillna(1.0).to_numpy(dtype=float)
    yn_tr_s = yn_tr.loc[mask]

    X_pred = X_all.loc[[origin_month]] if include_future_target_row else None
    return X_tr, y_tr_v, w_tr_v, yn_tr_s, X_pred


def _fit_predict_direct_model(
    model_name: str,
    panel: pd.DataFrame,
    target: str,
    features: list[str],
    own_lags: list[int],
    future_exog: list[str],
    horizon: int,
    origin_month: str,
) -> float:
    is_i1 = TARGET_CONFIG[target]["is_i1"]
    X_tr_df, y_tr, w_tr, _, X_pred_df = _build_direct_xy(
        panel, target, features, own_lags, future_exog, horizon, origin_month
    )
    y0 = float(panel.at[origin_month, target])
    if X_pred_df is None or len(y_tr) < 35:
        return _clip(y0, target)

    if model_name == "HistGBDT_ML":
        # Native NaN support
        X_tr = X_tr_df.to_numpy(dtype=float)
        X_pr = X_pred_df.to_numpy(dtype=float)
        reg = HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=3,
            learning_rate=0.05,
            min_samples_leaf=12,
            l2_regularization=2.0,
            random_state=42,
        )
        reg.fit(X_tr, y_tr, sample_weight=w_tr)
        pred_raw = float(reg.predict(X_pr)[0])
        pred = y0 + pred_raw if is_i1 else pred_raw
        return _clip(pred, target)

    # Median imputation strictly on train
    med = X_tr_df.median()
    X_tr_imp = X_tr_df.fillna(med).fillna(0.0).to_numpy(dtype=float)
    X_pr_imp = X_pred_df.fillna(med).fillna(0.0).to_numpy(dtype=float)

    if model_name in ("ARDL_Direct", "Phillips_Structural"):
        # Mildly regularized WLS (ridge epsilon 1e-2 on standardized cols for numerical safety)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_tr_imp)
        Xp = scaler.transform(X_pr_imp)
        Xc = np.column_stack([np.ones(len(Xs)), Xs])
        Xpc = np.concatenate([[1.0], Xp[0]])
        W = w_tr
        Xw = Xc * W[:, None]
        reg_mat = np.eye(Xc.shape[1]) * 0.5
        reg_mat[0, 0] = 0.0
        beta = np.linalg.solve(Xw.T @ Xc + reg_mat, Xw.T @ y_tr)
        pred_raw = float(Xpc @ beta)
    elif model_name == "Ridge_ML":
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_tr_imp)
        Xp = scaler.transform(X_pr_imp)
        reg = RidgeCV(alphas=np.logspace(-1, 4, 25))
        reg.fit(Xs, y_tr, sample_weight=w_tr)
        pred_raw = float(reg.predict(Xp)[0])
    elif model_name == "ElasticNet_ML":
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X_tr_imp)
        Xp = scaler.transform(X_pr_imp)
        n_sp = 4 if len(y_tr) >= 60 else 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reg = ElasticNetCV(
                l1_ratio=[0.2, 0.5, 0.8],
                cv=TimeSeriesSplit(n_splits=n_sp),
                max_iter=6000,
                random_state=42,
            )
            reg.fit(Xs, y_tr, sample_weight=w_tr)
        pred_raw = float(reg.predict(Xp)[0])
    elif model_name == "ExtraTrees_ML":
        reg = ExtraTreesRegressor(
            n_estimators=150,
            max_depth=6,
            min_samples_leaf=5,
            max_features=0.7,
            random_state=42,
            n_jobs=1,
        )
        reg.fit(X_tr_imp, y_tr, sample_weight=w_tr)
        pred_raw = float(reg.predict(X_pr_imp)[0])
    else:
        raise ValueError(f"Unknown direct model: {model_name}")

    pred = y0 + pred_raw if is_i1 else pred_raw
    return _clip(pred, target)


def predict_direct_all(
    model_name: str,
    panel: pd.DataFrame,
    target: str,
    cfg: dict,
    horizon: int,
    origin_month: str,
) -> float:
    t_cfg = cfg["targets"][target]
    if model_name == "ARDL_Direct":
        feats = t_cfg["econometric_core"]
        lags = [0, 1, 2, 12]
        fut = POLICY_EXOG_MAP[target] if target in WAGE_TARGETS else []
    elif model_name == "Phillips_Structural":
        feats = PHILLIPS_FEATURES_MAP[target]
        lags = [0, 1, 12]
        fut = ["d12_log_min_wage_general"] if target == "w_net_yoy_bugetar_pct" else []
    elif model_name in ("Ridge_ML", "ElasticNet_ML", "HistGBDT_ML", "ExtraTrees_ML"):
        feats = t_cfg["ml_extended"]
        lags = [0, 1, 3, 12]
        fut = POLICY_EXOG_MAP[target]
    else:
        raise ValueError(f"Model {model_name} is not a direct model")
    return _fit_predict_direct_model(model_name, panel, target, feats, lags, fut, horizon, origin_month)
