"""Unit and integration tests for the UAC Care Load & Placement Demand forecasting system."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_prep import decompose_series, load_raw_uac_data, prepare_daily_series
from src.evaluation import compute_breach_probability_summary, compute_error_metrics
from src.features import build_feature_matrix
from src.models import MODEL_NAMES, build_conformal_intervals, simulate_policy_scenario
from src.pipeline import get_artifacts_dir


def test_raw_data_loading_and_cleaning():
    df = load_raw_uac_data()
    assert len(df) == 720
    assert df["date"].is_monotonic_increasing
    assert df["date"].duplicated().sum() == 0
    assert not df[["apprehended", "cbp_custody", "transfers", "hhs_care", "discharges"]].isna().any().any()


def test_daily_continuity_and_missing_strategies():
    prep_interp = prepare_daily_series(missing_strategy="interpolate")
    assert len(prep_interp.daily) == 1075
    assert prep_interp.daily["is_observed"].sum() == 720
    assert not prep_interp.daily["hhs_care"].isna().any()

    prep_mask = prepare_daily_series(missing_strategy="mask")
    assert prep_mask.daily["hhs_care"].isna().sum() == 355


def test_stl_decomposition_variance():
    prep = prepare_daily_series()
    comp_df, stats = decompose_series(prep.daily["hhs_care"], period=7, method="stl")
    assert set(["observed", "trend", "seasonal", "resid"]).issubset(comp_df.columns)
    assert stats["trend_var_share_pct"] > 90.0


def test_causal_feature_engineering():
    prep = prepare_daily_series()
    feat = build_feature_matrix(prep.daily)
    expected_cols = [
        "hhs_care_lag1",
        "hhs_care_lag7",
        "hhs_care_lag14",
        "hhs_care_ma7",
        "hhs_care_var7",
        "hhs_care_ma14",
        "hhs_care_var14",
        "net_pressure_t0",
        "dow",
        "month",
        "is_holiday_window",
    ]
    for col in expected_cols:
        assert col in feat.columns

    # Verify zero leakage: perturb last day and confirm prior day features do not change
    perturbed = prep.daily.copy()
    perturbed.iloc[-1, perturbed.columns.get_loc("hhs_care")] += 500.0
    feat_perturbed = build_feature_matrix(perturbed)
    np.testing.assert_allclose(
        feat.iloc[-2].fillna(0).values,
        feat_perturbed.iloc[-2].fillna(0).values,
    )


def test_error_metrics_and_intervals():
    m = compute_error_metrics(np.array([10.0, 0.0, 20.0]), np.array([12.0, 2.0, 18.0]))
    assert m["mae"] == 2.0
    assert m["mape"] == 15.0  # Ignores actual==0 safely

    art = get_artifacts_dir()
    bt = pd.read_parquet(art / "backtest_predictions.parquet")
    sub_bt = bt[bt["target"] == "hhs_care"]
    ci = build_conformal_intervals(np.full(14, 2480.0), sub_bt, "SARIMA")
    assert len(ci) == 14
    assert (ci["lower_95"] <= ci["lower_80"]).all()
    assert (ci["lower_80"] <= ci["forecast"]).all()
    assert (ci["forecast"] <= ci["upper_80"]).all()
    assert (ci["upper_80"] <= ci["upper_95"]).all()


def test_scenario_simulator_and_persisted_artifacts():
    art = get_artifacts_dir()
    assert (art / "summary.json").exists()
    assert (art / "forecasts.parquet").exists()
    assert (art / "leaderboard.parquet").exists()

    with open(art / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["split_metadata"]["train_end"] < summary["split_metadata"]["test_start"]

    lb = pd.read_parquet(art / "leaderboard.parquet")
    assert set(lb["model"].unique()) == set(MODEL_NAMES)

    fc = pd.read_parquet(art / "forecasts.parquet")
    fc_hhs = fc[(fc["target"] == "hhs_care") & (fc["model"] == "SARIMA")].sort_values("horizon")
    fc_dis = fc[(fc["target"] == "discharges") & (fc["model"] == "SARIMA")].sort_values("horizon")

    base_sc = simulate_policy_scenario(fc_hhs, fc_dis, 10.0, 0.0, 0.0, 2600.0)
    surge_sc = simulate_policy_scenario(fc_hhs, fc_dis, 10.0, 50.0, 0.0, 2600.0)
    accel_sc = simulate_policy_scenario(fc_hhs, fc_dis, 10.0, 0.0, 30.0, 2600.0)

    assert surge_sc["hhs_care"].iloc[-1] > base_sc["hhs_care"].iloc[-1]
    assert accel_sc["hhs_care"].iloc[-1] < base_sc["hhs_care"].iloc[-1]
    bp = compute_breach_probability_summary(fc_hhs, 2600.0)
    assert 0.0 <= bp["peak_breach_prob_pct"] <= 100.0


def test_deliverables_exist():
    root = Path(__file__).resolve().parent.parent
    for rel in [
        "deliverables/Research_Paper.md",
        "deliverables/Research_Paper.pdf",
        "deliverables/Executive_Summary.md",
        "deliverables/Executive_Summary.pdf",
        "app.py",
    ]:
        p = root / rel
        assert p.exists() and p.stat().st_size > 1000, f"Missing or empty deliverable: {rel}"
