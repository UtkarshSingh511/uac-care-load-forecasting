"""Strict walk-forward validation, multi-horizon evaluation metrics, and operational KPIs."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.models import (
    MODEL_CATEGORIES,
    MODEL_NAMES,
    build_ml_target_matrix,
    forecast_all_models_at_origin,
)


def compute_error_metrics(actual: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, masked MAPE, sMAPE, and WAPE."""
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = actual - pred
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))

    nonzero = actual > 0
    mape = float(np.mean(np.abs(err[nonzero] / actual[nonzero])) * 100.0) if np.any(nonzero) else 0.0

    denom_smape = np.abs(actual) + np.abs(pred)
    smape_mask = denom_smape > 0
    smape = (
        float(np.mean(200.0 * np.abs(err[smape_mask]) / denom_smape[smape_mask]))
        if np.any(smape_mask)
        else 0.0
    )

    total_act = float(np.sum(actual))
    wape = float(np.sum(np.abs(err)) / total_act * 100.0) if total_act > 0 else 0.0
    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2),
        "smape": round(smape, 2),
        "wape": round(wape, 2),
    }


def run_walk_forward_backtest(
    df: pd.DataFrame,
    feat: pd.DataFrame,
    target: str,
    train_frac: float = 0.80,
    max_horizon: int = 30,
    origin_step: int = 7,
    ml_refit_every: int = 2,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    """Run strictly causal expanding-window walk-forward validation across rolling origins.

    Evaluates metrics strictly on `is_observed == 1` dates so interpolated weekend points
    never inflate accuracy scores.
    """
    split_idx = int(len(df) * train_frac)
    origins = list(range(split_idx, len(df) - max_horizon, origin_step))

    Y_mat = build_ml_target_matrix(df, target, max_horizon)
    valid_mask = feat.notna().all(axis=1).values & ~np.isnan(Y_mat).any(axis=1)

    records: List[dict] = []
    cached_ml = None

    for idx_o, o in enumerate(origins):
        origin_date = df.index[o]
        if idx_o % ml_refit_every == 0 or cached_ml is None:
            cached_ml = None

        preds, _, cached_ml = forecast_all_models_at_origin(
            df=df,
            feat=feat,
            target=target,
            Y_mat=Y_mat,
            valid_mask=valid_mask,
            origin_idx=o,
            horizon=max_horizon,
            cached_ml=cached_ml,
        )

        y_fut = df[target].iloc[o + 1 : o + 1 + max_horizon].values
        obs_fut = df["is_observed"].iloc[o + 1 : o + 1 + max_horizon].values
        fut_dates = df.index[o + 1 : o + 1 + max_horizon]

        for i in range(max_horizon):
            if obs_fut[i] != 1:
                continue
            h = i + 1
            actual_val = float(y_fut[i])
            target_date = fut_dates[i]
            for m_name in MODEL_NAMES:
                pred_val = float(preds[m_name][i])
                records.append(
                    {
                        "target": target,
                        "origin_date": origin_date,
                        "target_date": target_date,
                        "horizon": h,
                        "model": m_name,
                        "category": MODEL_CATEGORIES[m_name],
                        "actual": actual_val,
                        "predicted": pred_val,
                        "error": actual_val - pred_val,
                        "abs_error": abs(actual_val - pred_val),
                    }
                )

    bt_df = pd.DataFrame(records)
    split_info = {
        "train_start": str(df.index[0].date()),
        "train_end": str(df.index[split_idx - 1].date()),
        "test_start": str(df.index[split_idx].date()),
        "test_end": str(df.index[-1].date()),
        "train_days": int(split_idx),
        "test_days": int(len(df) - split_idx),
        "num_origins": len(origins),
        "evaluated_observed_points": int(len(bt_df) // len(MODEL_NAMES)) if len(bt_df) > 0 else 0,
    }
    return bt_df, split_info


def _compute_surge_lead_time(
    bt_target_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    model_name: str,
    target: str,
) -> float:
    """Measure average days of advance warning before observed upward surges in the test window."""
    m_df = bt_target_df[bt_target_df["model"] == model_name].copy()
    if m_df.empty:
        return 0.0

    test_start = m_df["origin_date"].min()
    sub_daily = daily_df.loc[test_start:].copy()
    s = sub_daily[target]

    if target == "hhs_care":
        growth_14 = (s - s.shift(14)) / np.maximum(s.shift(14), 1.0)
        surge_dates = sub_daily.index[(growth_14 >= 0.03) & (sub_daily["is_observed"] == 1)]
        episodes: List[pd.Timestamp] = []
        for dt in surge_dates:
            if not episodes or (dt - episodes[-1]).days >= 14:
                episodes.append(dt)
        if not episodes:
            return 0.0

        leads: List[float] = []
        for ep_dt in episodes:
            cand = m_df[
                (m_df["target_date"] >= ep_dt - pd.Timedelta(days=3))
                & (m_df["target_date"] <= ep_dt + pd.Timedelta(days=3))
                & (m_df["origin_date"] < ep_dt)
            ].copy()
            if cand.empty:
                continue
            cand["origin_level"] = cand["origin_date"].map(daily_df[target])
            alerts = cand[(cand["predicted"] - cand["origin_level"]) / np.maximum(cand["origin_level"], 1.0) >= 0.015]
            if not alerts.empty:
                max_lead = float((ep_dt - alerts["origin_date"].min()).days)
                leads.append(min(max_lead, 30.0))
            else:
                leads.append(0.0)
        return round(float(np.mean(leads)), 1) if leads else 0.0

    med21 = daily_df[target].rolling(21).median().loc[sub_daily.index]
    surge_dates = sub_daily.index[(s >= 1.25 * med21) & (s >= 12) & (sub_daily["is_observed"] == 1)]
    episodes = []
    for dt in surge_dates:
        if not episodes or (dt - episodes[-1]).days >= 10:
            episodes.append(dt)
    if not episodes:
        return 0.0

    leads = []
    for ep_dt in episodes:
        cand = m_df[
            (m_df["target_date"] >= ep_dt - pd.Timedelta(days=2))
            & (m_df["target_date"] <= ep_dt + pd.Timedelta(days=2))
            & (m_df["origin_date"] < ep_dt)
        ].copy()
        if cand.empty:
            continue
        cand["origin_med"] = cand["origin_date"].map(daily_df[target].rolling(21).median())
        alerts = cand[cand["predicted"] >= 1.10 * cand["origin_med"]]
        if not alerts.empty:
            leads.append(min(float((ep_dt - alerts["origin_date"].min()).days), 30.0))
        else:
            leads.append(0.0)
    return round(float(np.mean(leads)), 1) if leads else 0.0


def summarize_model_performance(
    bt_df: pd.DataFrame,
    daily_df: pd.DataFrame,
    target: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Produce overall model leaderboard + KPIs and horizon-grouped error tables."""
    sub = bt_df[bt_df["target"] == target].copy()
    leaderboard_rows: List[dict] = []
    horizon_curve_rows: List[dict] = []

    for m_name in MODEL_NAMES:
        m_df = sub[sub["model"] == m_name]
        overall = compute_error_metrics(m_df["actual"].values, m_df["predicted"].values)

        b_short = m_df[m_df["horizon"] <= 7]
        b_med = m_df[(m_df["horizon"] > 7) & (m_df["horizon"] <= 14)]
        b_long = m_df[m_df["horizon"] > 14]

        m_short = compute_error_metrics(b_short["actual"].values, b_short["predicted"].values)
        m_med = compute_error_metrics(b_med["actual"].values, b_med["predicted"].values)
        m_long = compute_error_metrics(b_long["actual"].values, b_long["predicted"].values)

        forecast_accuracy = round(max(0.0, 100.0 - overall["mape"]), 2)
        wape_accuracy = round(max(0.0, 100.0 - overall["wape"]), 2)

        origin_maes = m_df.groupby("origin_date")["abs_error"].mean().values
        mean_mae = float(np.mean(origin_maes)) if len(origin_maes) > 0 else 1.0
        cv_mae = float(np.std(origin_maes) / max(mean_mae, 1e-6)) if len(origin_maes) > 1 else 0.0
        fsi = round(100.0 / (1.0 + cv_mae), 1)

        acc_short = max(1.0, 100.0 - m_short["wape"])
        acc_long = max(0.0, 100.0 - m_long["wape"])
        long_term_reliability = round(min(100.0, (acc_long / acc_short) * 100.0), 1)

        lead_time = _compute_surge_lead_time(sub, daily_df, m_name, target)

        leaderboard_rows.append(
            {
                "model": m_name,
                "category": MODEL_CATEGORIES[m_name],
                "mae": overall["mae"],
                "rmse": overall["rmse"],
                "mape": overall["mape"],
                "smape": overall["smape"],
                "wape": overall["wape"],
                "mae_1_7d": m_short["mae"],
                "mae_8_14d": m_med["mae"],
                "mae_15_30d": m_long["mae"],
                "rmse_1_7d": m_short["rmse"],
                "rmse_8_14d": m_med["rmse"],
                "rmse_15_30d": m_long["rmse"],
                "forecast_accuracy_pct": forecast_accuracy,
                "wape_accuracy_pct": wape_accuracy,
                "surge_lead_time_days": lead_time,
                "stability_index": fsi,
                "long_term_reliability_pct": long_term_reliability,
            }
        )

        for h, grp in m_df.groupby("horizon"):
            hm = compute_error_metrics(grp["actual"].values, grp["predicted"].values)
            horizon_curve_rows.append(
                {
                    "target": target,
                    "model": m_name,
                    "category": MODEL_CATEGORIES[m_name],
                    "horizon": int(h),
                    "mae": hm["mae"],
                    "rmse": hm["rmse"],
                    "mape": hm["mape"],
                    "wape": hm["wape"],
                }
            )

    lb_df = pd.DataFrame(leaderboard_rows).sort_values("mae").reset_index(drop=True)
    hc_df = pd.DataFrame(horizon_curve_rows).sort_values(["model", "horizon"]).reset_index(drop=True)
    return lb_df, hc_df


def compute_breach_probability_summary(
    forecast_df: pd.DataFrame,
    capacity_threshold: float,
) -> Dict[str, float]:
    """Calculate peak and mean capacity breach probability across a future forecast horizon."""
    fc = forecast_df["forecast"].values.astype(float)
    sigma = np.maximum(forecast_df["sigma"].values.astype(float), 1.0)
    z = (capacity_threshold - fc) / sigma
    daily_prob = (1.0 - norm.cdf(z)) * 100.0
    return {
        "peak_breach_prob_pct": round(float(np.max(daily_prob)), 1),
        "mean_breach_prob_pct": round(float(np.mean(daily_prob)), 1),
        "expected_breach_days": int(np.sum(fc > capacity_threshold)),
        "peak_forecast": round(float(np.max(fc)), 1),
    }
