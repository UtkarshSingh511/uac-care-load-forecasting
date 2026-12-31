"""Time-series ingestion, cleaning, continuity restoration, and STL decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL, seasonal_decompose

RAW_TO_CLEAN_COLUMNS: Dict[str, str] = {
    "Date": "date",
    "Children apprehended and placed in CBP custody*": "apprehended",
    "Children in CBP custody": "cbp_custody",
    "Children transferred out of CBP custody": "transfers",
    "Children in HHS Care": "hhs_care",
    "Children discharged from HHS Care": "discharges",
}

CLEAN_TO_DISPLAY: Dict[str, str] = {
    "apprehended": "Children Apprehended (CBP Intake)",
    "cbp_custody": "Children in CBP Custody",
    "transfers": "Children Transferred to HHS",
    "hhs_care": "Children in HHS Care",
    "discharges": "Children Discharged from HHS Care",
    "net_pressure": "Net Pressure (Transfers - Discharges)",
}

NUMERIC_COLS = ["apprehended", "cbp_custody", "transfers", "hhs_care", "discharges"]


@dataclass
class PreparedDataset:
    """Container holding raw observed records, continuous daily series, and metadata."""

    observed: pd.DataFrame
    daily: pd.DataFrame
    metadata: Dict[str, object]


def _default_data_path() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "HHS_Unaccompanied_Alien_Children_Program.csv"


def load_raw_uac_data(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load the HHS UAC CSV, drop blank trailing rows, clean numeric fields, and sort by date."""
    path = Path(csv_path) if csv_path is not None else _default_data_path()
    if not path.exists():
        raise FileNotFoundError(f"UAC dataset not found at {path}")

    raw = pd.read_csv(path)
    blank_rows = int(raw.isna().all(axis=1).sum())
    df = raw.dropna(how="all").copy()
    df = df.rename(columns=RAW_TO_CLEAN_COLUMNS)

    df["date"] = pd.to_datetime(df["date"], format="mixed")
    for col in NUMERIC_COLS:
        cleaned = df[col].astype(str).str.replace(",", "", regex=False).str.strip()
        df[col] = pd.to_numeric(cleaned, errors="coerce")

    df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
    df.attrs["raw_total_rows"] = int(len(raw))
    df.attrs["blank_rows_dropped"] = blank_rows
    return df


def prepare_daily_series(
    csv_path: str | Path | None = None,
    missing_strategy: str = "interpolate",
) -> PreparedDataset:
    """Convert observed UAC records to a continuous daily DatetimeIndex with continuity mask.

    Args:
        csv_path: Optional path to the CSV dataset.
        missing_strategy: Either 'interpolate' (time-aware linear interpolation across
            unreported days while retaining `is_observed` mask) or 'mask' (retain NaNs on
            unreported days alongside `is_observed` flag for explicit masked analysis).
    """
    if missing_strategy not in {"interpolate", "mask"}:
        raise ValueError("missing_strategy must be 'interpolate' or 'mask'")

    observed = load_raw_uac_data(csv_path)
    obs_indexed = observed.set_index("date").sort_index()
    obs_indexed["gap_days_from_prev"] = obs_indexed.index.to_series().diff().dt.days.fillna(1).astype(int)

    full_idx = pd.date_range(obs_indexed.index.min(), obs_indexed.index.max(), freq="D", name="date")
    daily = obs_indexed[NUMERIC_COLS].reindex(full_idx)
    daily["is_observed"] = (~daily["hhs_care"].isna()).astype(int)

    if missing_strategy == "interpolate":
        daily[NUMERIC_COLS] = daily[NUMERIC_COLS].interpolate(method="time")
        daily[NUMERIC_COLS] = daily[NUMERIC_COLS].bfill().ffill()

    # Core flow-based derived signals
    daily["net_pressure"] = daily["transfers"] - daily["discharges"]
    daily["apprehension_transfer_gap"] = daily["apprehended"] - daily["transfers"]
    daily["intake_exit_ratio"] = daily["transfers"] / np.maximum(daily["discharges"], 1.0)
    daily["hhs_daily_change"] = daily["hhs_care"].diff().fillna(0.0)

    observed["net_pressure"] = observed["transfers"] - observed["discharges"]
    observed["intake_exit_ratio"] = observed["transfers"] / np.maximum(observed["discharges"], 1.0)

    missing_days_mask = daily["is_observed"] == 0
    missing_dow_counts = (
        daily.index[missing_days_mask].day_name().value_counts().to_dict()
    )
    observed_dow_counts = (
        daily.index[~missing_days_mask].day_name().value_counts().to_dict()
    )

    metadata: Dict[str, object] = {
        "raw_total_rows": observed.attrs.get("raw_total_rows", len(observed)),
        "blank_rows_dropped": observed.attrs.get("blank_rows_dropped", 0),
        "observed_days": int(daily["is_observed"].sum()),
        "total_calendar_days": int(len(daily)),
        "missing_days": int((1 - daily["is_observed"]).sum()),
        "missing_pct": round(float((1 - daily["is_observed"]).mean() * 100), 2),
        "start_date": str(daily.index.min().date()),
        "end_date": str(daily.index.max().date()),
        "missing_dow_counts": missing_dow_counts,
        "observed_dow_counts": observed_dow_counts,
        "missing_strategy": missing_strategy,
    }

    return PreparedDataset(observed=observed, daily=daily, metadata=metadata)


def decompose_series(
    series: pd.Series,
    period: int = 7,
    method: str = "stl",
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Decompose a continuous daily time series into observed, trend, seasonal, and residual components."""
    clean = series.interpolate(method="time").bfill().ffill()
    if method == "classical":
        res = seasonal_decompose(clean, model="additive", period=period, extrapolate_trend="freq")
        trend = res.trend
        seasonal = res.seasonal
        resid = res.resid
    else:
        res = STL(clean, period=period, robust=True).fit()
        trend = res.trend
        seasonal = res.seasonal
        resid = res.resid

    comp_df = pd.DataFrame(
        {
            "observed": clean,
            "trend": trend,
            "seasonal": seasonal,
            "resid": resid,
        },
        index=clean.index,
    )

    total_var = float(np.var(clean)) or 1.0
    stats = {
        "trend_var_share_pct": round(float(np.var(trend) / total_var * 100), 2),
        "seasonal_var_share_pct": round(float(np.var(seasonal) / total_var * 100), 2),
        "resid_var_share_pct": round(float(np.var(resid) / total_var * 100), 2),
        "seasonal_amplitude": round(float(seasonal.max() - seasonal.min()), 2),
        "residual_std": round(float(np.std(resid)), 2),
    }
    return comp_df, stats
