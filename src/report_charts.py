"""Generate publication-quality matplotlib figures from saved artifacts for deliverables."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.models import simulate_policy_scenario
from src.pipeline import get_artifacts_dir


def generate_all_charts() -> Path:
    art = get_artifacts_dir()
    fig_dir = art / "charts"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": 9.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    observed = pd.read_parquet(art / "observed.parquet")
    daily = pd.read_parquet(art / "daily_series.parquet")
    decomp = pd.read_parquet(art / "decomposition.parquet")
    lb = pd.read_parquet(art / "leaderboard.parquet")
    hc = pd.read_parquet(art / "horizon_errors.parquet")
    fi = pd.read_parquet(art / "feature_importance.parquet")
    fc = pd.read_parquet(art / "forecasts.parquet")
    with open(art / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    # 1. Macro Trajectory (2023-2025)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    ax1.plot(observed["date"], observed["hhs_care"], color="#1d4ed8", linewidth=1.8, label="Children in HHS Care")
    ax1.axvline(pd.Timestamp("2025-05-21"), color="#dc2626", linestyle="--", linewidth=1.2, label="Walk-Forward Holdout Start (2025-05-21)")
    ax1.set_ylabel("Children in HHS Care")
    ax1.set_title("UAC Program Three-Year Trajectory & Structural Regimes (2023–2025)", fontweight="bold")
    ax1.legend(loc="upper right", frameon=True)

    ax2.plot(observed["date"], observed["transfers"], color="#d97706", linewidth=1.1, alpha=0.85, label="Transfers from CBP")
    ax2.plot(observed["date"], observed["discharges"], color="#059669", linewidth=1.1, alpha=0.85, label="Discharges from HHS Care")
    ax2.set_ylabel("Daily Flow Volume")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_macro_trajectory.png", dpi=240)
    plt.close(fig)

    # 2. STL Decomposition (HHS Care & Discharges)
    fig, axes = plt.subplots(3, 2, figsize=(10.5, 6.4))
    for col_idx, (s_name, title) in enumerate([("hhs_care", "Children in HHS Care"), ("discharges", "Children Discharged")]):
        sub = decomp[decomp["series"] == s_name].sort_values("date")
        axes[0, col_idx].plot(sub["date"], sub["trend"], color="#1d4ed8", linewidth=1.6)
        axes[0, col_idx].set_title(f"{title} — Trend", fontweight="bold")
        axes[0, col_idx].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        axes[0, col_idx].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))

        axes[1, col_idx].plot(sub["date"].iloc[-56:], sub["seasonal"].iloc[-56:], color="#059669", linewidth=1.6)
        axes[1, col_idx].set_title(f"{title} — Weekly Seasonality (Last 8 Wks)", fontweight="bold")
        axes[1, col_idx].xaxis.set_major_locator(mdates.DayLocator(interval=14))
        axes[1, col_idx].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

        axes[2, col_idx].plot(sub["date"], sub["resid"], color="#d97706", linewidth=0.9)
        axes[2, col_idx].set_title(f"{title} — Residuals", fontweight="bold")
        axes[2, col_idx].xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        axes[2, col_idx].xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_stl_decomposition.png", dpi=240)
    plt.close(fig)

    # 3. Horizon Error Comparison (MAE across h=1..30)
    colors = {
        "Gradient Boosting": "#2563eb",
        "SARIMA": "#059669",
        "Random Forest": "#7c3aed",
        "ETS (Holt-Winters)": "#d97706",
        "Moving Average (7D)": "#0891b2",
        "Naive Persistence": "#64748b",
    }
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for tgt, ax, title in [("hhs_care", ax1, "Care Load MAE by Horizon (1–30D)"), ("discharges", ax2, "Discharges MAE by Horizon (1–30D)")]:
        sub = hc[hc["target"] == tgt]
        for m, grp in sub.groupby("model"):
            ax.plot(grp["horizon"], grp["mae"], label=m, color=colors.get(m, "#334155"), linewidth=1.8)
        ax.set_xlabel("Forecast Horizon (Days)")
        ax.set_ylabel("MAE (Children)")
        ax.set_title(title, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_horizon_errors.png", dpi=240)
    plt.close(fig)

    # 4. 30-Day Forward Forecast + 80% / 95% Conformal Intervals + Scenarios
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    hist_tail = daily.iloc[-60:]
    fc_sar = fc[(fc["target"] == "hhs_care") & (fc["model"] == "SARIMA")].sort_values("horizon")
    fc_gbr = fc[(fc["target"] == "hhs_care") & (fc["model"] == "Gradient Boosting")].sort_values("horizon")
    fc_dis = fc[(fc["target"] == "discharges") & (fc["model"] == "SARIMA")].sort_values("horizon")

    ax1.plot(hist_tail.index, hist_tail["hhs_care"], color="#475569", linewidth=1.7, label="Observed/Daily History")
    ax1.fill_between(fc_sar["date"], fc_sar["lower_95"], fc_sar["upper_95"], color="#2563eb", alpha=0.14, label="SARIMA 95% CI")
    ax1.fill_between(fc_sar["date"], fc_sar["lower_80"], fc_sar["upper_80"], color="#2563eb", alpha=0.25, label="SARIMA 80% CI")
    ax1.plot(fc_sar["date"], fc_sar["forecast"], color="#059669", linewidth=2.2, label="SARIMA (30D Leader)")
    ax1.plot(fc_gbr["date"], fc_gbr["forecast"], color="#2563eb", linewidth=2.0, linestyle="--", label="Gradient Boosting (1–14D Leader)")
    ax1.axhline(2600, color="#dc2626", linestyle=":", linewidth=1.3, label="Capacity Threshold (2,600)")
    ax1.set_title("30-Day Care Load Forecast & Conformal Intervals", fontweight="bold")
    ax1.set_ylabel("Children in HHS Care")
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=14))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True)

    base_t = float(summary["latest_observed"]["transfers_ma7"])
    for label, t_sh, d_sh, col in [
        ("Baseline", 0, 0, "#059669"),
        ("Border Surge (+30% Transfers)", 30, 0, "#d97706"),
        ("Severe Surge (+60% Transfers)", 60, 0, "#dc2626"),
        ("Placement Bottleneck (-25% Discharges)", 0, -25, "#9333ea"),
        ("Accelerated Placement (+25% Discharges)", 0, 25, "#2563eb"),
    ]:
        sc_df = simulate_policy_scenario(fc_sar, fc_dis, base_t, t_sh, d_sh, 2600.0)
        ax2.plot(sc_df["date"], sc_df["hhs_care"], label=label, color=col, linewidth=2.0)
    ax2.axhline(2600, color="#dc2626", linestyle=":", linewidth=1.3)
    ax2.set_title("Policy Stress-Test Scenarios (30-Day Horizon)", fontweight="bold")
    ax2.set_ylabel("Projected Care Load")
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax2.legend(loc="upper left", fontsize=7.5, frameon=True)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_forecast_and_scenarios.png", dpi=240)
    plt.close(fig)

    # 5. Feature Importance (Care Load & Discharges)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for tgt, ax, title in [("hhs_care", ax1, "Top Features — Care Load"), ("discharges", ax2, "Top Features — Discharges")]:
        top = fi[fi["target"] == tgt].head(10).iloc[::-1]
        ax.barh(top["feature"], top["avg_importance"], color="#2563eb", alpha=0.85)
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Mean Importance (RF + GBR)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_feature_importance.png", dpi=240)
    plt.close(fig)

    return fig_dir


if __name__ == "__main__":
    out = generate_all_charts()
    print("Generated charts in:", out)
