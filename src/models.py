"""Forecasting models (Baseline, Statistical, and Machine Learning) + uncertainty & scenarios."""

from __future__ import annotations

import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

MODEL_NAMES: List[str] = [
    "Naive Persistence",
    "Moving Average (7D)",
    "ETS (Holt-Winters)",
    "SARIMA",
    "Random Forest",
    "Gradient Boosting",
]

MODEL_CATEGORIES: Dict[str, str] = {
    "Naive Persistence": "Baseline",
    "Moving Average (7D)": "Baseline",
    "ETS (Holt-Winters)": "Statistical",
    "SARIMA": "Statistical",
    "Random Forest": "Machine Learning",
    "Gradient Boosting": "Machine Learning",
}

KEY_HORIZONS = np.array([1, 3, 7, 14, 21, 30])


def _fit_predict_naive(y_hist: pd.Series, horizon: int) -> np.ndarray:
    return np.repeat(float(y_hist.iloc[-1]), horizon)


def _fit_predict_ma7(y_hist: pd.Series, horizon: int) -> np.ndarray:
    window = min(7, len(y_hist))
    return np.repeat(float(y_hist.iloc[-window:].mean()), horizon)


def _fit_predict_ets(y_hist: pd.Series, target: str, horizon: int) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if target == "hhs_care":
                model = ExponentialSmoothing(
                    y_hist.astype(float),
                    trend="add",
                    damped_trend=True,
                    seasonal=None,
                ).fit(optimized=True)
                fc = model.forecast(horizon).values
            else:
                shifted = y_hist.astype(float) + 1.0
                model = ExponentialSmoothing(
                    shifted,
                    trend="add",
                    damped_trend=True,
                    seasonal="mul",
                    seasonal_periods=7,
                ).fit(optimized=True)
                fc = model.forecast(horizon).values - 1.0
            return np.clip(fc, 0.0, None)
        except Exception:
            return _fit_predict_ma7(y_hist, horizon)


def _fit_predict_sarima(
    y_hist: pd.Series, target: str, horizon: int
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Fit SARIMA and return point forecast plus optional standard errors."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if target == "hhs_care":
                fit_res = SARIMAX(
                    y_hist.astype(float),
                    order=(1, 1, 1),
                    seasonal_order=(1, 0, 0, 7),
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=40)
            else:
                fit_res = SARIMAX(
                    y_hist.astype(float),
                    order=(1, 0, 1),
                    seasonal_order=(1, 0, 1, 7),
                    trend="c",
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=40)
            pred_obj = fit_res.get_forecast(steps=horizon)
            mean_fc = np.clip(pred_obj.predicted_mean.values, 0.0, None)
            se_fc = pred_obj.se_mean.values
            return mean_fc, se_fc
        except Exception:
            return _fit_predict_naive(y_hist, horizon), None


def build_ml_target_matrix(df: pd.DataFrame, target: str, max_horizon: int) -> np.ndarray:
    """Build scale-invariant multi-horizon target matrix for ML models.

    - For `hhs_care` (high-inertia stock), targets are relative change `(y_{t+h} - y_t) / y_t`.
    - For `discharges` (mean-reverting flow), targets are relative deviation from 14D MA:
      `(y_{t+h} - ma14_t) / max(ma14_t, 10.0)` to eliminate scale drift & log Jensen bias.
    """
    if target == "hhs_care":
        base = np.maximum(df[target].values, 1.0)
        return np.column_stack(
            [(df[target].shift(-h).values - df[target].values) / base for h in range(1, max_horizon + 1)]
        )
    ma14 = df[target].rolling(14).mean()
    denom = np.maximum(ma14.values, 10.0)
    return np.column_stack(
        [(df[target].shift(-h).values - ma14.values) / denom for h in range(1, max_horizon + 1)]
    )


def _reconstruct_ml_forecast(raw_key_preds: np.ndarray, y_hist: pd.Series, target: str, horizon: int) -> np.ndarray:
    key_h = KEY_HORIZONS[KEY_HORIZONS <= horizon]
    key_idx = key_h - 1
    interp_vals = np.interp(np.arange(horizon), key_idx, raw_key_preds[: len(key_h)])
    if target == "hhs_care":
        base_o = float(y_hist.iloc[-1])
        return np.clip(base_o * (1.0 + interp_vals), 0.0, None)
    ma14_o = float(y_hist.iloc[-min(14, len(y_hist)) :].mean())
    denom_o = max(ma14_o, 10.0)
    return np.clip(ma14_o + denom_o * interp_vals, 0.0, None)


def fit_ml_models(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    sample_weight: np.ndarray,
    horizon: int,
    random_state: int = 42,
) -> Tuple[RandomForestRegressor, List[GradientBoostingRegressor], np.ndarray]:
    """Fit multi-horizon Random Forest and Gradient Boosting regressors on key horizon nodes."""
    key_h = KEY_HORIZONS[KEY_HORIZONS <= horizon]
    key_idx = key_h - 1
    Y_key = Y_train[:, key_idx]

    rf = RandomForestRegressor(
        n_estimators=100,
        max_depth=7,
        min_samples_leaf=5,
        max_features=0.6,
        random_state=random_state,
        n_jobs=1,
    )
    rf.fit(X_train, Y_key, sample_weight=sample_weight)

    gbr_models: List[GradientBoostingRegressor] = []
    for j in range(len(key_idx)):
        gbr = GradientBoostingRegressor(
            n_estimators=75,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            max_features=0.7,
            random_state=random_state + j,
        )
        gbr.fit(X_train, Y_key[:, j], sample_weight=sample_weight)
        gbr_models.append(gbr)

    return rf, gbr_models, key_idx


def predict_ml_models(
    rf: RandomForestRegressor,
    gbr_models: List[GradientBoostingRegressor],
    X_test: np.ndarray,
    y_hist: pd.Series,
    target: str,
    horizon: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return RF point forecast, GBR point forecast, and RF tree-level dispersion."""
    rf_key_pred = rf.predict(X_test)[0]
    p_rf = _reconstruct_ml_forecast(rf_key_pred, y_hist, target, horizon)

    tree_preds = np.array([est.predict(X_test)[0] for est in rf.estimators_])
    tree_std_key = np.std(tree_preds, axis=0)
    key_h = KEY_HORIZONS[KEY_HORIZONS <= horizon]
    key_idx = key_h - 1
    scale_factor = float(y_hist.iloc[-1]) if target == "hhs_care" else max(float(y_hist.iloc[-14:].mean()), 10.0)
    rf_std = np.interp(np.arange(horizon), key_idx, tree_std_key[: len(key_h)]) * scale_factor

    gbr_key_pred = np.array([m.predict(X_test)[0] for m in gbr_models])
    p_gbr = _reconstruct_ml_forecast(gbr_key_pred, y_hist, target, horizon)
    return p_rf, p_gbr, rf_std


def forecast_all_models_at_origin(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    target: str,
    Y_mat: np.ndarray,
    valid_mask: np.ndarray,
    origin_idx: int,
    horizon: int = 30,
    cached_ml: Tuple[RandomForestRegressor, List[GradientBoostingRegressor], np.ndarray] | None = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Tuple[RandomForestRegressor, List[GradientBoostingRegressor], np.ndarray]]:
    """Generate causal multi-horizon forecasts from `origin_idx` for all 6 models."""
    y_hist = df[target].iloc[: origin_idx + 1]

    preds: Dict[str, np.ndarray] = {}
    native_se: Dict[str, np.ndarray] = {}

    preds["Naive Persistence"] = _fit_predict_naive(y_hist, horizon)
    preds["Moving Average (7D)"] = _fit_predict_ma7(y_hist, horizon)
    preds["ETS (Holt-Winters)"] = _fit_predict_ets(y_hist, target, horizon)

    sar_fc, sar_se = _fit_predict_sarima(y_hist, target, horizon)
    preds["SARIMA"] = sar_fc
    if sar_se is not None:
        native_se["SARIMA"] = sar_se

    if cached_ml is None:
        train_mask = valid_mask & ((np.arange(len(df)) + horizon) <= origin_idx)
        X_tr = feat.values[train_mask]
        Y_tr = Y_mat[train_mask]
        ages = origin_idx - np.where(train_mask)[0]
        half_life = 240.0 if target == "hhs_care" else 150.0
        sw = np.exp(-ages / half_life)
        cached_ml = fit_ml_models(X_tr, Y_tr, sw, horizon)

    rf, gbr_models, _ = cached_ml
    X_te = feat.values[origin_idx : origin_idx + 1]
    p_rf, p_gbr, rf_std = predict_ml_models(rf, gbr_models, X_te, y_hist, target, horizon)
    preds["Random Forest"] = p_rf
    preds["Gradient Boosting"] = p_gbr
    native_se["Random Forest"] = rf_std

    return preds, native_se, cached_ml


def build_conformal_intervals(
    point_forecast: np.ndarray,
    horizon_residuals: pd.DataFrame,
    model_name: str,
    native_se: np.ndarray | None = None,
) -> pd.DataFrame:
    """Construct calibrated 80% and 95% empirical conformal prediction intervals from walk-forward residuals."""
    H = len(point_forecast)
    sub = horizon_residuals[horizon_residuals["model"] == model_name]

    sigma_steps = np.zeros(H)
    q80_low = np.zeros(H)
    q80_high = np.zeros(H)
    q95_low = np.zeros(H)
    q95_high = np.zeros(H)

    overall_abs = np.abs(sub["error"].values) if len(sub) > 0 else np.array([10.0])
    base_rmse = float(np.sqrt(np.mean(sub["error"].values ** 2))) if len(sub) > 0 else 10.0

    for idx in range(H):
        h = idx + 1
        nearby = sub[(sub["horizon"] >= max(1, h - 2)) & (sub["horizon"] <= min(30, h + 2))]["error"].values
        if len(nearby) < 10:
            nearby = sub["error"].values if len(sub) > 0 else overall_abs

        emp_rmse = float(np.sqrt(np.mean(nearby ** 2))) if len(nearby) > 0 else base_rmse
        sigma = max(emp_rmse, 1.0)
        sigma_steps[idx] = sigma

    # Enforce smooth monotonic uncertainty expansion with forecast horizon
    sigma_steps = np.maximum.accumulate(sigma_steps)

    for idx in range(H):
        h = idx + 1
        nearby = sub[(sub["horizon"] >= max(1, h - 2)) & (sub["horizon"] <= min(30, h + 2))]["error"].values
        abs_err = np.abs(nearby) if len(nearby) > 0 else np.array([sigma_steps[idx]])
        sigma = sigma_steps[idx]
        w80 = max(float(np.quantile(abs_err, 0.80)), 1.2816 * sigma * 0.90)
        w95 = max(float(np.quantile(abs_err, 0.95)), 1.9600 * sigma * 0.90)

        pt = float(point_forecast[idx])
        q80_low[idx] = max(0.0, pt - w80)
        q80_high[idx] = pt + w80
        q95_low[idx] = max(0.0, pt - w95)
        q95_high[idx] = pt + w95

    return pd.DataFrame(
        {
            "horizon": np.arange(1, H + 1),
            "forecast": point_forecast,
            "sigma": sigma_steps,
            "lower_80": q80_low,
            "upper_80": q80_high,
            "lower_95": q95_low,
            "upper_95": q95_high,
        }
    )


def simulate_policy_scenario(
    hhs_forecast_df: pd.DataFrame,
    discharges_forecast_df: pd.DataFrame,
    baseline_transfer_rate: float,
    transfer_shock_pct: float = 0.0,
    discharge_shock_pct: float = 0.0,
    capacity_threshold: float = 2600.0,
) -> pd.DataFrame:
    """Apply stock-flow scenario shocks (intake transfer % and discharge placement %) over baseline forecasts."""
    from scipy.stats import norm

    hhs_base = hhs_forecast_df["forecast"].values.astype(float)
    dis_base = discharges_forecast_df["forecast"].values.astype(float)
    sigma_hhs = hhs_forecast_df["sigma"].values.astype(float)
    horizons = hhs_forecast_df["horizon"].values

    delta_transfers = (transfer_shock_pct / 100.0) * baseline_transfer_rate
    dis_scen = np.clip(dis_base * (1.0 + discharge_shock_pct / 100.0), 0.0, None)
    delta_discharges = dis_scen - dis_base

    cum_pressure_shift = np.cumsum(delta_transfers - delta_discharges)
    hhs_scen = np.clip(hhs_base + cum_pressure_shift, 0.0, None)

    z_score = (capacity_threshold - hhs_scen) / np.maximum(sigma_hhs, 1.0)
    breach_prob = (1.0 - norm.cdf(z_score)) * 100.0

    ratio = hhs_scen / np.maximum(hhs_base, 1.0)
    return pd.DataFrame(
        {
            "horizon": horizons,
            "date": hhs_forecast_df["date"].values,
            "hhs_care": hhs_scen,
            "discharges": dis_scen,
            "projected_transfers": np.clip(baseline_transfer_rate * (1.0 + transfer_shock_pct / 100.0), 0.0, None),
            "net_pressure": np.clip(baseline_transfer_rate * (1.0 + transfer_shock_pct / 100.0), 0.0, None) - dis_scen,
            "lower_80": np.clip(hhs_forecast_df["lower_80"].values * ratio, 0.0, None),
            "upper_80": np.clip(hhs_forecast_df["upper_80"].values * ratio, 0.0, None),
            "lower_95": np.clip(hhs_forecast_df["lower_95"].values * ratio, 0.0, None),
            "upper_95": np.clip(hhs_forecast_df["upper_95"].values * ratio, 0.0, None),
            "breach_prob_pct": np.clip(breach_prob, 0.0, 100.0),
        }
    )
