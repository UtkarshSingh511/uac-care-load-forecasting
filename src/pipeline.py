"""Analytical pipeline orchestrator: runs EDA, STL decomposition, walk-forward CV, KPIs, and forecasts."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from src.data_prep import decompose_series, prepare_daily_series
from src.features import build_feature_matrix
from src.models import (
    MODEL_CATEGORIES,
    MODEL_NAMES,
    build_conformal_intervals,
    build_ml_target_matrix,
    forecast_all_models_at_origin,
)
from src.evaluation import (
    compute_breach_probability_summary,
    run_walk_forward_backtest,
    summarize_model_performance,
)


def get_artifacts_dir() -> Path:
    path = Path(__file__).resolve().parent.parent / "artifacts"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_full_pipeline(
    max_horizon: int = 30,
    capacity_threshold: float = 2600.0,
) -> Dict[str, object]:
    """Execute end-to-end UAC forecasting pipeline and persist artifacts to disk."""
    t0 = time.time()
    artifacts = get_artifacts_dir()

    # 1. Time-series preparation & continuity
    prep = prepare_daily_series(missing_strategy="interpolate")
    df = prep.daily
    observed = prep.observed
    feat = build_feature_matrix(df)

    # Save cleaned datasets
    observed.to_parquet(artifacts / "observed.parquet", index=False)
    df.to_parquet(artifacts / "daily_series.parquet")
    feat.to_parquet(artifacts / "features.parquet")

    # 2. Time-series decomposition (STL)
    decomp_stats: Dict[str, dict] = {}
    decomp_frames: list[pd.DataFrame] = []
    for col in ["hhs_care", "discharges", "transfers", "apprehended"]:
        comp_df, stats = decompose_series(df[col], period=7, method="stl")
        comp_df["series"] = col
        decomp_stats[col] = stats
        decomp_frames.append(comp_df.reset_index())
    pd.concat(decomp_frames, ignore_index=True).to_parquet(artifacts / "decomposition.parquet", index=False)

    # 3. Walk-forward validation & multi-horizon evaluation
    all_bt = []
    all_lb = []
    all_hc = []
    split_metadata: Dict[str, dict] = {}

    for target in ["hhs_care", "discharges"]:
        bt_df, split_info = run_walk_forward_backtest(
            df=df,
            feat=feat,
            target=target,
            train_frac=0.80,
            max_horizon=max_horizon,
            origin_step=7,
            ml_refit_every=2,
        )
        lb_df, hc_df = summarize_model_performance(bt_df, df, target)
        lb_df["target"] = target
        all_bt.append(bt_df)
        all_lb.append(lb_df)
        all_hc.append(hc_df)
        split_metadata[target] = split_info

    bt_combined = pd.concat(all_bt, ignore_index=True)
    lb_combined = pd.concat(all_lb, ignore_index=True)
    hc_combined = pd.concat(all_hc, ignore_index=True)

    bt_combined.to_parquet(artifacts / "backtest_predictions.parquet", index=False)
    lb_combined.to_parquet(artifacts / "leaderboard.parquet", index=False)
    hc_combined.to_parquet(artifacts / "horizon_errors.parquet", index=False)

    # 4. Feature Importance (from full causal training set up to final date - max_horizon)
    fi_frames = []
    for target in ["hhs_care", "discharges"]:
        Y_mat = build_ml_target_matrix(df, target, max_horizon)
        valid_mask = feat.notna().all(axis=1).values & ~np.isnan(Y_mat).any(axis=1)
        final_idx = len(df) - 1
        train_mask = valid_mask & ((np.arange(len(df)) + max_horizon) <= final_idx)
        X_tr = feat.values[train_mask]
        Y_tr = Y_mat[train_mask]
        ages = final_idx - np.where(train_mask)[0]
        sw = np.exp(-ages / (240.0 if target == "hhs_care" else 150.0))

        from src.models import fit_ml_models

        rf, gbr_models, _ = fit_ml_models(X_tr, Y_tr, sw, max_horizon)
        gbr_imp = np.mean([m.feature_importances_ for m in gbr_models], axis=0)
        fi_df = pd.DataFrame(
            {
                "target": target,
                "feature": feat.columns,
                "rf_importance": rf.feature_importances_,
                "gbr_importance": gbr_imp,
                "avg_importance": 0.5 * (rf.feature_importances_ + gbr_imp),
            }
        ).sort_values("avg_importance", ascending=False)
        fi_frames.append(fi_df)
    pd.concat(fi_frames, ignore_index=True).to_parquet(artifacts / "feature_importance.parquet", index=False)

    # 5. Live 30-day forward forecasts from final observed date (2025-12-21) with conformal intervals
    future_dates = pd.date_range(
        df.index[-1] + pd.Timedelta(days=1),
        periods=max_horizon,
        freq="D",
    )
    forecast_frames = []
    breach_summaries: Dict[str, dict] = {}

    for target in ["hhs_care", "discharges"]:
        Y_mat = build_ml_target_matrix(df, target, max_horizon)
        valid_mask = feat.notna().all(axis=1).values & ~np.isnan(Y_mat).any(axis=1)
        preds, native_se, _ = forecast_all_models_at_origin(
            df=df,
            feat=feat,
            target=target,
            Y_mat=Y_mat,
            valid_mask=valid_mask,
            origin_idx=len(df) - 1,
            horizon=max_horizon,
            cached_ml=None,
        )
        bt_sub = bt_combined[bt_combined["target"] == target]

        for m_name in MODEL_NAMES:
            ci_df = build_conformal_intervals(
                point_forecast=preds[m_name],
                horizon_residuals=bt_sub,
                model_name=m_name,
                native_se=native_se.get(m_name),
            )
            ci_df["date"] = future_dates
            ci_df["target"] = target
            ci_df["model"] = m_name
            ci_df["category"] = MODEL_CATEGORIES[m_name]
            forecast_frames.append(ci_df)

            if target == "hhs_care":
                breach_summaries[m_name] = compute_breach_probability_summary(ci_df, capacity_threshold)

    forecasts_all = pd.concat(forecast_frames, ignore_index=True)
    forecasts_all.to_parquet(artifacts / "forecasts.parquet", index=False)

    # 6. EDA summary JSON
    obs_copy = observed.copy()
    obs_copy["year"] = obs_copy["date"].dt.year
    yearly = (
        obs_copy.groupby("year")[["apprehended", "cbp_custody", "transfers", "hhs_care", "discharges", "net_pressure"]]
        .agg(["count", "mean", "std", "min", "max"])
        .round(2)
    )
    yearly_dict = {
        str(yr): {f"{col}_{stat}": float(yearly.loc[yr, (col, stat)]) for col, stat in yearly.columns}
        for yr in yearly.index
    }

    corr = obs_copy[["apprehended", "cbp_custody", "transfers", "hhs_care", "discharges", "net_pressure"]].corr().round(3)

    summary = {
        "dataset_metadata": prep.metadata,
        "split_metadata": split_metadata["hhs_care"],
        "decomposition_stats": decomp_stats,
        "yearly_stats": yearly_dict,
        "correlation_matrix": corr.to_dict(),
        "default_capacity_threshold": capacity_threshold,
        "latest_observed": {
            "date": str(observed["date"].iloc[-1].date()),
            "hhs_care": float(observed["hhs_care"].iloc[-1]),
            "discharges": float(observed["discharges"].iloc[-1]),
            "transfers": float(observed["transfers"].iloc[-1]),
            "cbp_custody": float(observed["cbp_custody"].iloc[-1]),
            "apprehended": float(observed["apprehended"].iloc[-1]),
            "net_pressure": float(observed["net_pressure"].iloc[-1]),
            "transfers_ma7": round(float(df["transfers"].iloc[-7:].mean()), 2),
            "discharges_ma7": round(float(df["discharges"].iloc[-7:].mean()), 2),
        },
        "breach_summaries_at_default": breach_summaries,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    with open(artifacts / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_full_pipeline()
    print(f"Pipeline finished in {res['elapsed_seconds']}s")
