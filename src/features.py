"""Strictly causal feature engineering for UAC care load and discharge demand forecasting."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

FEATURE_BASE_COLS = [
    "hhs_care",
    "discharges",
    "transfers",
    "cbp_custody",
    "apprehended",
    "net_pressure",
]


def _us_federal_holiday_dates(years: List[int]) -> set[pd.Timestamp]:
    """Generate major US federal holiday dates (plus adjacent observed days) deterministically."""
    holidays: set[pd.Timestamp] = set()
    for y in years:
        # Fixed-date federal holidays
        for m, d in [(1, 1), (6, 19), (7, 4), (11, 11), (12, 25)]:
            dt = pd.Timestamp(year=y, month=m, day=d)
            holidays.add(dt)
            if dt.day_of_week == 5:  # Saturday -> Friday observed
                holidays.add(dt - pd.Timedelta(days=1))
            elif dt.day_of_week == 6:  # Sunday -> Monday observed
                holidays.add(dt + pd.Timedelta(days=1))

        # Nth weekday holidays
        # MLK Day: 3rd Monday in Jan
        jan1 = pd.Timestamp(y, 1, 1)
        holidays.add(jan1 + pd.Timedelta(days=(7 - jan1.day_of_week) % 7 + 14))
        # Presidents Day: 3rd Monday in Feb
        feb1 = pd.Timestamp(y, 2, 1)
        holidays.add(feb1 + pd.Timedelta(days=(7 - feb1.day_of_week) % 7 + 14))
        # Memorial Day: last Monday in May
        may31 = pd.Timestamp(y, 5, 31)
        holidays.add(may31 - pd.Timedelta(days=(may31.day_of_week - 0) % 7))
        # Labor Day: 1st Monday in Sep
        sep1 = pd.Timestamp(y, 9, 1)
        holidays.add(sep1 + pd.Timedelta(days=(7 - sep1.day_of_week) % 7))
        # Columbus Day: 2nd Monday in Oct
        oct1 = pd.Timestamp(y, 10, 1)
        holidays.add(oct1 + pd.Timedelta(days=(7 - oct1.day_of_week) % 7 + 7))
        # Thanksgiving: 4th Thursday in Nov
        nov1 = pd.Timestamp(y, 11, 1)
        holidays.add(nov1 + pd.Timedelta(days=(3 - nov1.day_of_week) % 7 + 21))

    return holidays


def build_feature_matrix(daily: pd.DataFrame) -> pd.DataFrame:
    """Construct lag, rolling, flow-based, and calendar features using strictly historical values at time t.

    Every feature at row index `t` depends ONLY on observations at times <= `t`, guaranteeing
    zero future leakage during multi-horizon walk-forward training and inference.
    """
    feat = pd.DataFrame(index=daily.index)

    # 1. Lag features (t, t-1, t-7, t-14) and rolling moments (7d and 14d mean & variance)
    for col in FEATURE_BASE_COLS:
        s = daily[col]
        feat[f"{col}_t0"] = s
        feat[f"{col}_lag1"] = s.shift(1)
        feat[f"{col}_lag7"] = s.shift(7)
        feat[f"{col}_lag14"] = s.shift(14)
        feat[f"{col}_ma7"] = s.rolling(7).mean()
        feat[f"{col}_ma14"] = s.rolling(14).mean()
        feat[f"{col}_var7"] = s.rolling(7).var().fillna(0.0)
        feat[f"{col}_var14"] = s.rolling(14).var().fillna(0.0)

    # 2. Momentum & Flow-Based Signals (Transfers - Discharges pressure dynamics)
    feat["hhs_momentum_1d"] = daily["hhs_care"] - daily["hhs_care"].shift(1)
    feat["hhs_momentum_7d"] = daily["hhs_care"] - daily["hhs_care"].shift(7)
    feat["hhs_momentum_14d"] = daily["hhs_care"] - daily["hhs_care"].shift(14)
    feat["discharges_momentum_7d"] = daily["discharges"] - daily["discharges"].shift(7)
    feat["net_pressure_sum7"] = daily["net_pressure"].rolling(7).sum()
    feat["net_pressure_sum14"] = daily["net_pressure"].rolling(14).sum()
    feat["intake_exit_ratio_ma7"] = (
        daily["transfers"].rolling(7).mean() / np.maximum(daily["discharges"].rolling(7).mean(), 1.0)
    )
    feat["cbp_pipeline_ratio"] = (
        daily["cbp_custody"].rolling(7).mean() / np.maximum(daily["transfers"].rolling(7).mean(), 1.0)
    )
    feat["apprehension_transfer_gap_ma7"] = (daily["apprehended"] - daily["transfers"]).rolling(7).mean()
    feat["hhs_turnover_rate_ma7"] = (
        daily["discharges"].rolling(7).mean() / np.maximum(daily["hhs_care"].rolling(7).mean(), 1.0)
    )

    # 3. Calendar & Reporting Cadence Effects
    dow = daily.index.day_of_week
    month = daily.index.month
    feat["dow"] = dow
    feat["month"] = month
    feat["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    feat["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    feat["month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
    feat["month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    feat["is_reporting_hiatus_day"] = dow.isin([4, 5]).astype(int)  # Fri/Sat non-reporting days
    feat["is_observed"] = daily["is_observed"].astype(int)

    years = sorted(daily.index.year.unique().tolist())
    holiday_set = _us_federal_holiday_dates(years + [max(years) + 1])
    # Holiday proxy: 1 if origin date is a federal holiday or within +/-1 day
    holiday_window = set(holiday_set)
    for dt in holiday_set:
        holiday_window.add(dt - pd.Timedelta(days=1))
        holiday_window.add(dt + pd.Timedelta(days=1))
    feat["is_holiday_window"] = daily.index.normalize().isin(holiday_window).astype(int)

    return feat


def get_feature_group_map() -> dict[str, list[str]]:
    """Return logical groupings of engineered features for interpretability charts."""
    return {
        "Lag Features (t-1, t-7, t-14)": ["_t0", "_lag1", "_lag7", "_lag14"],
        "Rolling Mean & Variance (7d/14d)": ["_ma7", "_ma14", "_var7", "_var14"],
        "Flow & Pipeline Signals": [
            "net_pressure",
            "intake_exit_ratio",
            "cbp_pipeline_ratio",
            "apprehension_transfer_gap",
            "hhs_turnover_rate",
            "momentum",
        ],
        "Calendar & Holiday Effects": ["dow", "month", "is_reporting_hiatus_day", "is_holiday_window", "is_observed"],
    }
