"""Streamlit Web Application: Predictive Forecasting of UAC Care Load & Placement Demand."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

from src.models import MODEL_CATEGORIES, MODEL_NAMES, simulate_policy_scenario
from src.pipeline import get_artifacts_dir, run_full_pipeline

st.set_page_config(
    page_title="UAC Care Load & Placement Demand Forecaster",
    page_icon="◆",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "theme" not in st.session_state:
    st.session_state.theme = "light"


def toggle_theme() -> None:
    st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"


IS_DARK = st.session_state.theme == "dark"

MODEL_COLORS: Dict[str, str] = {
    "Gradient Boosting": "#2563eb",
    "SARIMA": "#10b981",
    "Random Forest": "#8b5cf6",
    "ETS (Holt-Winters)": "#f59e0b",
    "Moving Average (7D)": "#06b6d4",
    "Naive Persistence": "#71717a",
}

SCENARIO_PRESETS: Dict[str, tuple[float, float, str]] = {
    "Baseline (Current Trajectory)": (0.0, 0.0, "#2563eb"),
    "Border Intake Surge (+30% Transfers)": (30.0, 0.0, "#f59e0b"),
    "Severe Humanitarian Surge (+60% Transfers)": (60.0, 0.0, "#ef4444"),
    "Placement Bottleneck (-25% Discharges)": (0.0, -25.0, "#ec4899"),
    "Accelerated Placement (+25% Discharges)": (0.0, 25.0, "#10b981"),
}


def inject_css() -> None:
    bg = "#09090b" if IS_DARK else "#ffffff"
    bg_subtle = "#0c0c0f" if IS_DARK else "#f9fafb"
    card = "#0c0c0f" if IS_DARK else "#ffffff"
    card_hover = "#131316" if IS_DARK else "#f4f4f5"
    border = "#1e1e24" if IS_DARK else "#e4e4e7"
    border_subtle = "#16161a" if IS_DARK else "#f0f0f2"
    text = "#fafafa" if IS_DARK else "#09090b"
    text_dim = "#71717a" if IS_DARK else "#71717a"
    green = "#22c55e" if IS_DARK else "#16a34a"
    green_muted = "rgba(34,197,94,0.12)" if IS_DARK else "rgba(22,163,74,0.08)"
    red = "#ef4444" if IS_DARK else "#dc2626"
    red_muted = "rgba(239,68,68,0.12)" if IS_DARK else "rgba(220,38,38,0.08)"
    amber = "#f59e0b" if IS_DARK else "#d97706"
    amber_muted = "rgba(245,158,11,0.12)" if IS_DARK else "rgba(217,119,6,0.08)"
    shadow = "none" if IS_DARK else "0 1px 3px rgba(0,0,0,0.04), 0 1px 2px rgba(0,0,0,0.03)"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
        :root {{
            --bg: {bg};
            --bg-subtle: {bg_subtle};
            --card: {card};
            --card-hover: {card_hover};
            --border: {border};
            --border-subtle: {border_subtle};
            --text: {text};
            --text-muted: #71717a;
            --text-dim: {text_dim};
            --accent: #2563eb;
            --green: {green};
            --green-muted: {green_muted};
            --red: {red};
            --red-muted: {red_muted};
            --amber: {amber};
            --amber-muted: {amber_muted};
            --shadow: {shadow};
            --radius: 10px;
        }}
        header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"],
        [data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
        div[data-testid="stSidebarCollapsedControl"] {{
            display: none !important;
        }}
        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"], .main, .block-container, section[data-testid="stMain"] {{
            background-color: var(--bg) !important;
            color: var(--text) !important;
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }}
        .block-container {{
            padding: 1.5rem 2.2rem 3rem !important;
            max-width: 1400px !important;
        }}
        [data-testid="stHorizontalBlock"] {{
            gap: 1.15rem !important;
        }}
        button[data-baseweb="tab"] {{
            background: transparent !important;
            color: var(--text-muted) !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            padding: 0.52rem 1rem !important;
            border: 1px solid transparent !important;
            border-radius: 7px !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: var(--text) !important;
            background: var(--card) !important;
            border-color: var(--border) !important;
        }}
        [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{
            display: none !important;
        }}
        [data-baseweb="tab-list"] {{
            gap: 4px !important;
            background: var(--bg-subtle) !important;
            border: 1px solid var(--border) !important;
            border-radius: 10px !important;
            padding: 3px;
            margin-bottom: 1rem;
        }}
        .brand-wrap {{
            display: flex;
            flex-direction: column;
            gap: 0.15rem;
        }}
        .brand-eyebrow {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--accent);
        }}
        .brand-name {{
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: var(--text);
        }}
        .brand-sub {{
            font-size: 0.8rem;
            color: var(--text-muted);
        }}
        .control-panel {{
            background: var(--bg-subtle);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 0.85rem 1.1rem 0.45rem;
            margin: 0.75rem 0 1rem;
        }}
        .metric-card {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 1.05rem 1.2rem;
            box-shadow: var(--shadow);
            height: 100%;
        }}
        .metric-label {{
            font-size: 0.74rem;
            color: var(--text-muted);
            font-weight: 500;
            margin-bottom: 0.2rem;
        }}
        .metric-value {{
            font-size: 1.55rem;
            font-weight: 700;
            color: var(--text);
            letter-spacing: -0.03em;
            line-height: 1.15;
        }}
        .metric-delta {{
            font-size: 0.72rem;
            font-weight: 500;
            margin-top: 0.4rem;
            padding: 2px 8px;
            border-radius: 6px;
            display: inline-flex;
            align-items: center;
            gap: 4px;
        }}
        .delta-up {{ color: var(--green); background: var(--green-muted); }}
        .delta-down {{ color: var(--red); background: var(--red-muted); }}
        .delta-warn {{ color: var(--amber); background: var(--amber-muted); }}
        .delta-neutral {{ color: var(--text-muted); background: var(--bg-subtle); border: 1px solid var(--border); }}
        .alert-banner {{
            border-radius: var(--radius);
            padding: 0.85rem 1.1rem;
            margin: 0.75rem 0 1rem;
            border: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.83rem;
        }}
        .alert-green {{ background: var(--green-muted); border-color: var(--green); color: var(--text); }}
        .alert-amber {{ background: var(--amber-muted); border-color: var(--amber); color: var(--text); }}
        .alert-red {{ background: var(--red-muted); border-color: var(--red); color: var(--text); }}
        .chart-wrap {{
            background: var(--card);
            border: 1px solid var(--border);
            border-radius: var(--radius);
            padding: 1.05rem 1.1rem 0.5rem;
            box-shadow: var(--shadow);
            margin-bottom: 0.9rem;
        }}
        .chart-title {{
            font-size: 0.86rem;
            font-weight: 600;
            color: var(--text);
        }}
        .chart-subtitle {{
            font-size: 0.73rem;
            color: var(--text-dim);
            margin-bottom: 0.55rem;
        }}
        .data-table {{
            width: 100%;
            border-collapse: separate;
            border-spacing: 0;
            font-size: 0.79rem;
        }}
        .data-table th {{
            text-align: left;
            padding: 0.55rem 0.7rem;
            color: var(--text-muted);
            font-weight: 600;
            font-size: 0.7rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid var(--border);
        }}
        .data-table td {{
            padding: 0.58rem 0.7rem;
            color: var(--text);
            border-bottom: 1px solid var(--border-subtle);
        }}
        .data-table tr:last-child td {{ border-bottom: none; }}
        .badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 6px;
            font-size: 0.7rem;
            font-weight: 500;
        }}
        .badge-green {{ color: var(--green); background: var(--green-muted); }}
        .badge-red {{ color: var(--red); background: var(--red-muted); }}
        .badge-amber {{ color: var(--amber); background: var(--amber-muted); }}
        .badge-blue {{ color: var(--accent); background: rgba(37,99,235,0.12); }}
        .badge-gray {{ color: var(--text-muted); background: var(--bg-subtle); border: 1px solid var(--border); }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, delta: str | None = None, delta_type: str = "neutral") -> None:
    cls = f"delta-{delta_type}"
    arrow = "▲" if delta_type == "up" else ("▼" if delta_type == "down" else ("!" if delta_type == "warn" else "•"))
    delta_html = f'<div class="metric-delta {cls}">{arrow} {delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def plotly_layout(height: int = 360, yaxis_title: str = "", xaxis_title: str = "") -> dict:
    grid = "rgba(255,255,255,0.06)" if IS_DARK else "rgba(0,0,0,0.05)"
    font_col = "#a1a1aa" if IS_DARK else "#52525b"
    return dict(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=font_col, size=11),
        margin=dict(l=8, r=8, t=12, b=8),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10.5)),
        xaxis=dict(title=xaxis_title, gridcolor=grid, zerolinecolor=grid, tickfont=dict(size=10)),
        yaxis=dict(title=yaxis_title, gridcolor=grid, zerolinecolor=grid, tickfont=dict(size=10)),
    )


def styled_chart(fig: go.Figure, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="chart-wrap">
            <div class="chart-title">{title}</div>
            <div class="chart-subtitle">{subtitle}</div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
    st.markdown("</div>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Loading UAC forecasting artifacts...")
def load_artifacts() -> dict:
    art = get_artifacts_dir()
    if not (art / "summary.json").exists():
        run_full_pipeline()

    with open(art / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)

    return {
        "summary": summary,
        "observed": pd.read_parquet(art / "observed.parquet"),
        "daily": pd.read_parquet(art / "daily_series.parquet"),
        "decomp": pd.read_parquet(art / "decomposition.parquet"),
        "backtest": pd.read_parquet(art / "backtest_predictions.parquet"),
        "leaderboard": pd.read_parquet(art / "leaderboard.parquet"),
        "horizon_errors": pd.read_parquet(art / "horizon_errors.parquet"),
        "feature_importance": pd.read_parquet(art / "feature_importance.parquet"),
        "forecasts": pd.read_parquet(art / "forecasts.parquet"),
    }


def category_badge(cat: str) -> str:
    if cat == "Machine Learning":
        return '<span class="badge badge-blue">ML</span>'
    if cat == "Statistical":
        return '<span class="badge badge-green">Statistical</span>'
    return '<span class="badge badge-gray">Baseline</span>'


def main() -> None:
    inject_css()
    data = load_artifacts()
    summary = data["summary"]
    daily = data["daily"]
    observed = data["observed"]
    forecasts = data["forecasts"]
    leaderboard = data["leaderboard"]
    horizon_errors = data["horizon_errors"]
    backtest = data["backtest"]
    decomp = data["decomp"]
    fi_df = data["feature_importance"]

    # Header
    h_left, h_right = st.columns([8, 1.3])
    with h_left:
        latest = summary["latest_observed"]
        meta = summary["dataset_metadata"]
        st.markdown(
            f"""
            <div class="brand-wrap">
                <span class="brand-eyebrow">HHS / ORR Unaccompanied Alien Children Program · Predictive Intelligence</span>
                <span class="brand-name">Care Load &amp; Placement Demand Forecasting Suite</span>
                <span class="brand-sub">Data coverage: {meta['start_date']} to {meta['end_date']} ({meta['observed_days']} observed reports / {meta['total_calendar_days']} calendar days) · Latest report: {latest['date']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_right:
        theme_label = "☀️ Light Mode" if IS_DARK else "🌙 Dark Mode"
        st.button(theme_label, on_click=toggle_theme, width="stretch")

    # Interactive Control Strip
    c1, c2, c3, c4 = st.columns([1.2, 1.6, 2.5, 1.3])
    with c1:
        horizon_days = st.select_slider(
            "Forecast Horizon (Days)",
            options=[7, 14, 21, 30],
            value=14,
        )
    with c2:
        primary_model = st.selectbox(
            "Primary Focus Model (CI & KPIs)",
            options=MODEL_NAMES,
            index=MODEL_NAMES.index("SARIMA"),
        )
    with c3:
        selected_models = st.multiselect(
            "Models to Compare",
            options=MODEL_NAMES,
            default=["Gradient Boosting", "SARIMA", "Random Forest", "ETS (Holt-Winters)"],
        )
        if not selected_models:
            selected_models = [primary_model]
        elif primary_model not in selected_models:
            selected_models = [primary_model] + selected_models
    with c4:
        capacity_threshold = st.number_input(
            "Shelter Capacity Threshold",
            min_value=1500,
            max_value=12000,
            value=int(summary.get("default_capacity_threshold", 2600)),
            step=50,
        )

    c_opt1, c_opt2, c_opt3 = st.columns([1.6, 1.6, 2.2])
    with c_opt1:
        ci_mode = st.radio(
            "Confidence Interval Display",
            options=["80% & 95% Bands", "95% Band Only", "80% Band Only", "None"],
            horizontal=True,
            index=0,
        )
    with c_opt2:
        hist_window = st.radio(
            "Historical Context Window",
            options=[60, 120, 180, 365],
            format_func=lambda x: f"Last {x} Days",
            horizontal=True,
            index=1,
        )
    with c_opt3:
        st.caption(
            "Walk-forward evaluation uses strict 80/20 temporal split (Train: 2023-01-12 to 2025-05-20; "
            "Holdout: 2025-05-21 to 2025-12-21, evaluated strictly on observed reporting dates)."
        )

    # Extract horizon-filtered forecasts and leaderboard rows for primary model
    fc_hhs_all = forecasts[(forecasts["target"] == "hhs_care") & (forecasts["horizon"] <= horizon_days)].copy()
    fc_dis_all = forecasts[(forecasts["target"] == "discharges") & (forecasts["horizon"] <= horizon_days)].copy()

    fc_hhs_prim = fc_hhs_all[fc_hhs_all["model"] == primary_model].sort_values("horizon")
    fc_dis_prim = fc_dis_all[fc_dis_all["model"] == primary_model].sort_values("horizon")

    lb_hhs = leaderboard[leaderboard["target"] == "hhs_care"].copy()
    lb_dis = leaderboard[leaderboard["target"] == "discharges"].copy()
    prim_hhs_row = lb_hhs[lb_hhs["model"] == primary_model].iloc[0]

    # Breach probability for primary model over selected horizon
    sigma_prim = np.maximum(fc_hhs_prim["sigma"].values, 1.0)
    z_prim = (capacity_threshold - fc_hhs_prim["forecast"].values) / sigma_prim
    daily_breach_prob = (1.0 - norm.cdf(z_prim)) * 100.0
    peak_breach_prob = float(np.max(daily_breach_prob))
    peak_forecast = float(fc_hhs_prim["forecast"].max())
    end_forecast = float(fc_hhs_prim["forecast"].iloc[-1])
    current_load = float(summary["latest_observed"]["hhs_care"])
    delta_14d = current_load - float(daily["hhs_care"].iloc[-15])
    delta_fc = end_forecast - current_load

    tabs = st.tabs(
        [
            "Forecast & Early Warning",
            "Scenario Comparison",
            "Model Selection & Evaluation",
            "EDA, Decomposition & Flow Signals",
            "Executive Brief & Exports",
        ]
    )

    # =========================================================================
    # TAB 1: FORECAST & EARLY WARNING
    # =========================================================================
    with tabs[0]:
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        with k1:
            metric_card(
                "Current HHS Care Load",
                f"{current_load:,.0f}",
                delta=f"{delta_14d:+.0f} vs 14d ago",
                delta_type="warn" if delta_14d > 40 else "neutral",
            )
        with k2:
            metric_card(
                f"{horizon_days}D Projected Peak",
                f"{peak_forecast:,.0f}",
                delta=f"{delta_fc:+.0f} end-of-horizon",
                delta_type="warn" if peak_forecast > capacity_threshold * 0.95 else "up",
            )
        with k3:
            metric_card(
                "Forecast Accuracy (Care)",
                f"{prim_hhs_row['forecast_accuracy_pct']:.2f}%",
                delta=f"MAE {prim_hhs_row['mae']:.1f} · MAPE {prim_hhs_row['mape']:.2f}%",
                delta_type="up",
            )
        with k4:
            metric_card(
                "Surge Lead Time",
                f"{prim_hhs_row['surge_lead_time_days']:.1f} days",
                delta="Advance surge warning",
                delta_type="up" if prim_hhs_row["surge_lead_time_days"] >= 7 else "neutral",
            )
        with k5:
            breach_type = "down" if peak_breach_prob >= 50 else ("warn" if peak_breach_prob >= 20 else "up")
            metric_card(
                "Capacity Breach Risk",
                f"{peak_breach_prob:.1f}%",
                delta=f"Threshold {capacity_threshold:,.0f} beds",
                delta_type=breach_type,
            )
        with k6:
            metric_card(
                "Stability & Long-Term",
                f"{prim_hhs_row['stability_index']:.1f} / 100",
                delta=f"Retention {prim_hhs_row['long_term_reliability_pct']:.1f}%",
                delta_type="up",
            )

        # Early Warning Status Banner
        if peak_breach_prob >= 50:
            alert_cls, alert_title = "alert-red", "HIGH CAPACITY STRESS ALERT"
            alert_msg = (
                f"{primary_model} projects a {peak_breach_prob:.1f}% peak probability of exceeding "
                f"{capacity_threshold:,.0f} beds within {horizon_days} days. Activate surge shelter beds and expedite sponsor vetting."
            )
        elif peak_breach_prob >= 20:
            alert_cls, alert_title = "alert-amber", "ELEVATED CAPACITY WATCH"
            alert_msg = (
                f"{primary_model} flags moderate tail risk ({peak_breach_prob:.1f}% peak breach probability vs "
                f"{capacity_threshold:,.0f} capacity). Monitor CBP transfer pipeline and weekend discharge cadence."
            )
        else:
            alert_cls, alert_title = "alert-green", "CAPACITY WITHIN SAFE OPERATING BAND"
            alert_msg = (
                f"Projected peak load ({peak_forecast:,.0f}) stays safely below the {capacity_threshold:,.0f}-bed "
                f"threshold ({peak_breach_prob:.1f}% peak tail risk over {horizon_days} days)."
            )
        st.markdown(
            f'<div class="alert-banner {alert_cls}"><div><strong>{alert_title}:</strong> {alert_msg}</div>'
            f'<span class="badge badge-blue">Model: {primary_model}</span></div>',
            unsafe_allow_html=True,
        )

        # Core Module 1 & 4: Future Care Load Forecast Chart + Confidence Interval Visualization
        hist_tail = daily.iloc[-hist_window:].copy()
        obs_tail = hist_tail[hist_tail["is_observed"] == 1]

        fig_hhs = go.Figure()
        fig_hhs.add_trace(
            go.Scatter(
                x=hist_tail.index,
                y=hist_tail["hhs_care"],
                mode="lines",
                name="Daily Continuous Series",
                line=dict(color="#94a3b8", width=1.8),
            )
        )
        fig_hhs.add_trace(
            go.Scatter(
                x=obs_tail.index,
                y=obs_tail["hhs_care"],
                mode="markers",
                name="Observed HHS Reports",
                marker=dict(color="#475569" if not IS_DARK else "#cbd5e1", size=4.5),
            )
        )

        # Conformal Confidence Intervals for primary model
        anchor_date = daily.index[-1]
        anchor_val = float(daily["hhs_care"].iloc[-1])

        if ci_mode in {"80% & 95% Bands", "95% Band Only"}:
            fig_hhs.add_trace(
                go.Scatter(
                    x=pd.concat([fc_hhs_prim["date"], fc_hhs_prim["date"][::-1]]),
                    y=np.concatenate([fc_hhs_prim["upper_95"].values, fc_hhs_prim["lower_95"].values[::-1]]),
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.11)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=f"{primary_model} 95% CI",
                    hoverinfo="skip",
                )
            )
        if ci_mode in {"80% & 95% Bands", "80% Band Only"}:
            fig_hhs.add_trace(
                go.Scatter(
                    x=pd.concat([fc_hhs_prim["date"], fc_hhs_prim["date"][::-1]]),
                    y=np.concatenate([fc_hhs_prim["upper_80"].values, fc_hhs_prim["lower_80"].values[::-1]]),
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.22)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=f"{primary_model} 80% CI",
                    hoverinfo="skip",
                )
            )

        for m_name in selected_models:
            m_sub = fc_hhs_all[fc_hhs_all["model"] == m_name].sort_values("horizon")
            is_prim = m_name == primary_model
            xs = [anchor_date] + m_sub["date"].tolist()
            ys = [anchor_val] + m_sub["forecast"].tolist()
            fig_hhs.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines",
                    name=f"{m_name}" + (" (Primary)" if is_prim else ""),
                    line=dict(
                        color=MODEL_COLORS.get(m_name, "#2563eb"),
                        width=3.0 if is_prim else 1.8,
                        dash="solid" if is_prim else "dot",
                    ),
                )
            )

        fig_hhs.add_hline(
            y=capacity_threshold,
            line_dash="dash",
            line_color="#dc2626",
            annotation_text=f"Capacity Threshold ({capacity_threshold:,.0f})",
            annotation_position="top left",
        )
        fig_hhs.update_layout(**plotly_layout(height=400, yaxis_title="Children in HHS Care"))
        styled_chart(
            fig_hhs,
            f"Future Care Load Forecast ({horizon_days}-Day Horizon)",
            f"Historical trajectory + multi-model projections with calibrated conformal uncertainty intervals for {primary_model}.",
        )

        # Core Module 2: Discharge Demand Forecast Panel + Net Pressure Indicator
        col_dis, col_net = st.columns(2)
        with col_dis:
            fig_dis = go.Figure()
            fig_dis.add_trace(
                go.Scatter(
                    x=obs_tail.index,
                    y=obs_tail["discharges"],
                    mode="lines+markers",
                    name="Observed Discharges",
                    line=dict(color="#64748b", width=1.4),
                    marker=dict(size=4),
                )
            )
            if ci_mode in {"80% & 95% Bands", "95% Band Only"}:
                fig_dis.add_trace(
                    go.Scatter(
                        x=pd.concat([fc_dis_prim["date"], fc_dis_prim["date"][::-1]]),
                        y=np.concatenate([fc_dis_prim["upper_95"].values, fc_dis_prim["lower_95"].values[::-1]]),
                        fill="toself",
                        fillcolor="rgba(16, 185, 129, 0.13)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name=f"{primary_model} 95% CI",
                        hoverinfo="skip",
                    )
                )
            if ci_mode in {"80% & 95% Bands", "80% Band Only"}:
                fig_dis.add_trace(
                    go.Scatter(
                        x=pd.concat([fc_dis_prim["date"], fc_dis_prim["date"][::-1]]),
                        y=np.concatenate([fc_dis_prim["upper_80"].values, fc_dis_prim["lower_80"].values[::-1]]),
                        fill="toself",
                        fillcolor="rgba(16, 185, 129, 0.24)",
                        line=dict(color="rgba(255,255,255,0)"),
                        name=f"{primary_model} 80% CI",
                        hoverinfo="skip",
                    )
                )
            dis_anchor = float(daily["discharges"].iloc[-1])
            for m_name in selected_models:
                m_sub = fc_dis_all[fc_dis_all["model"] == m_name].sort_values("horizon")
                is_prim = m_name == primary_model
                fig_dis.add_trace(
                    go.Scatter(
                        x=[anchor_date] + m_sub["date"].tolist(),
                        y=[dis_anchor] + m_sub["forecast"].tolist(),
                        mode="lines",
                        name=m_name,
                        line=dict(
                            color=MODEL_COLORS.get(m_name, "#10b981"),
                            width=2.8 if is_prim else 1.5,
                            dash="solid" if is_prim else "dot",
                        ),
                    )
                )
            fig_dis.update_layout(**plotly_layout(height=340, yaxis_title="Daily Discharges"))
            styled_chart(
                fig_dis,
                "Discharge (Placement) Demand Forecast Panel",
                "Expected daily sponsor discharges capturing weekly Sunday/Thursday release cycles.",
            )

        with col_net:
            transfers_ma7 = float(summary["latest_observed"]["transfers_ma7"])
            net_proj = transfers_ma7 - fc_dis_prim["forecast"].values
            fig_net = go.Figure()
            fig_net.add_trace(
                go.Bar(
                    x=obs_tail.index,
                    y=obs_tail["net_pressure"],
                    name="Observed Net Pressure (Transfers - Discharges)",
                    marker_color=["#ef4444" if v > 0 else "#10b981" for v in obs_tail["net_pressure"]],
                    opacity=0.65,
                )
            )
            fig_net.add_trace(
                go.Scatter(
                    x=fc_dis_prim["date"],
                    y=net_proj,
                    mode="lines+markers",
                    name=f"Projected Net Pressure ({primary_model})",
                    line=dict(color="#2563eb", width=2.4),
                    marker=dict(size=5),
                )
            )
            fig_net.add_hline(y=0, line_dash="dash", line_color="#71717a")
            fig_net.update_layout(**plotly_layout(height=340, yaxis_title="Net Pressure (Children/Day)"))
            styled_chart(
                fig_net,
                "Intake–Exit Imbalance (Net Pressure Signal)",
                f"Positive values (red) indicate intake > exits; baseline transfer pace = {transfers_ma7:.1f}/day.",
            )

        # Schedule table
        rows_html = ""
        for idx, row in fc_hhs_prim.iterrows():
            h_i = int(row["horizon"])
            dis_row = fc_dis_prim[fc_dis_prim["horizon"] == h_i].iloc[0]
            z_i = (capacity_threshold - row["forecast"]) / max(row["sigma"], 1.0)
            b_prob = float((1.0 - norm.cdf(z_i)) * 100.0)
            badge = (
                '<span class="badge badge-red">High Risk</span>'
                if b_prob >= 50
                else ('<span class="badge badge-amber">Watch</span>' if b_prob >= 20 else '<span class="badge badge-green">Normal</span>')
            )
            rows_html += (
                f"<tr><td>{pd.Timestamp(row['date']).strftime('%Y-%m-%d')}</td>"
                f"<td>Day +{h_i}</td>"
                f"<td><strong>{row['forecast']:,.0f}</strong></td>"
                f"<td>{row['lower_95']:,.0f} – {row['upper_95']:,.0f}</td>"
                f"<td>{dis_row['forecast']:.1f} ({dis_row['lower_80']:.0f}–{dis_row['upper_80']:.0f})</td>"
                f"<td>{b_prob:.1f}%</td>"
                f"<td>{badge}</td></tr>"
            )
        st.markdown(
            f"""
            <div class="chart-wrap">
                <div class="chart-title">Day-by-Day Operational Forecast Schedule ({primary_model})</div>
                <div class="chart-subtitle">Point forecasts, 95% Care Load intervals, 80% Discharge intervals, and daily Capacity Breach Probability.</div>
                <table class="data-table">
                    <thead><tr><th>Date</th><th>Horizon</th><th>Care Load</th><th>95% Care Load CI</th><th>Discharge Demand (80% CI)</th><th>Breach Prob</th><th>Status</th></tr></thead>
                    <tbody>{rows_html}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =========================================================================
    # TAB 2: SCENARIO COMPARISON
    # =========================================================================
    with tabs[1]:
        sc1, sc2, sc3 = st.columns([1.4, 1.4, 2.2])
        with sc1:
            custom_transfer_shock = st.slider("Custom Intake Transfer Shock (%)", -50, 100, 20, step=5)
        with sc2:
            custom_discharge_shock = st.slider("Custom Discharge Capacity Shock (%)", -50, 100, -10, step=5)
        with sc3:
            chosen_presets = st.multiselect(
                "Preset Policy Scenarios to Compare",
                options=list(SCENARIO_PRESETS.keys()),
                default=[
                    "Baseline (Current Trajectory)",
                    "Border Intake Surge (+30% Transfers)",
                    "Placement Bottleneck (-25% Discharges)",
                    "Accelerated Placement (+25% Discharges)",
                ],
            )

        base_t_rate = float(summary["latest_observed"]["transfers_ma7"])
        scen_results: Dict[str, pd.DataFrame] = {}
        scen_colors: Dict[str, str] = {}

        for p_name in chosen_presets:
            t_sh, d_sh, col = SCENARIO_PRESETS[p_name]
            scen_results[p_name] = simulate_policy_scenario(
                fc_hhs_prim, fc_dis_prim, base_t_rate, t_sh, d_sh, capacity_threshold
            )
            scen_colors[p_name] = col

        custom_label = f"Custom Scenario ({custom_transfer_shock:+d}% Transfers, {custom_discharge_shock:+d}% Discharges)"
        scen_results[custom_label] = simulate_policy_scenario(
            fc_hhs_prim, fc_dis_prim, base_t_rate, custom_transfer_shock, custom_discharge_shock, capacity_threshold
        )
        scen_colors[custom_label] = "#8b5cf6"

        col_s1, col_s2 = st.columns(2)
        with col_s1:
            fig_sc = go.Figure()
            for s_name, sdf in scen_results.items():
                fig_sc.add_trace(
                    go.Scatter(
                        x=sdf["date"],
                        y=sdf["hhs_care"],
                        mode="lines+markers",
                        name=s_name,
                        line=dict(color=scen_colors[s_name], width=2.6),
                        marker=dict(size=4),
                    )
                )
            fig_sc.add_hline(
                y=capacity_threshold,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Capacity ({capacity_threshold:,.0f})",
            )
            fig_sc.update_layout(**plotly_layout(height=360, yaxis_title="Projected Children in HHS Care"))
            styled_chart(
                fig_sc,
                f"Scenario Comparison: Projected Care Load ({primary_model})",
                "Stock-flow accumulation under intake surges vs sponsor placement acceleration/bottlenecks.",
            )

        with col_s2:
            fig_bp = go.Figure()
            for s_name, sdf in scen_results.items():
                fig_bp.add_trace(
                    go.Scatter(
                        x=sdf["date"],
                        y=sdf["breach_prob_pct"],
                        mode="lines+markers",
                        name=s_name,
                        line=dict(color=scen_colors[s_name], width=2.4),
                        marker=dict(size=4),
                    )
                )
            fig_bp.add_hline(y=50, line_dash="dot", line_color="#dc2626", annotation_text="50% Action Trigger")
            fig_bp.update_layout(**plotly_layout(height=360, yaxis_title="Breach Probability (%)"))
            styled_chart(
                fig_bp,
                "Daily Capacity Breach Probability Trajectory",
                f"Probability P(Care Load > {capacity_threshold:,.0f}) across each policy scenario.",
            )

        scen_rows = ""
        for s_name, sdf in scen_results.items():
            end_val = float(sdf["hhs_care"].iloc[-1])
            pk_val = float(sdf["hhs_care"].max())
            pk_prob = float(sdf["breach_prob_pct"].max())
            cum_net = float(sdf["net_pressure"].sum())
            days_over = int((sdf["hhs_care"] > capacity_threshold).sum())
            extra_beds = max(0.0, pk_val - capacity_threshold)
            badge = (
                '<span class="badge badge-red">Critical Surge</span>'
                if pk_prob >= 60
                else ('<span class="badge badge-amber">Elevated Risk</span>' if pk_prob >= 25 else '<span class="badge badge-green">Managed</span>')
            )
            scen_rows += (
                f"<tr><td><strong>{s_name}</strong></td>"
                f"<td>{end_val:,.0f}</td>"
                f"<td>{pk_val:,.0f}</td>"
                f"<td>{cum_net:+.0f}</td>"
                f"<td>{pk_prob:.1f}%</td>"
                f"<td>{days_over} / {horizon_days}</td>"
                f"<td>+{extra_beds:,.0f} beds</td>"
                f"<td>{badge}</td></tr>"
            )
        st.markdown(
            f"""
            <div class="chart-wrap">
                <div class="chart-title">Scenario Stress-Test Comparison Matrix</div>
                <div class="chart-subtitle">Operational staffing and bed readiness indicators across {horizon_days}-day policy stress scenarios.</div>
                <table class="data-table">
                    <thead><tr><th>Scenario</th><th>End Load</th><th>Peak Load</th><th>Net Flow ({horizon_days}D)</th><th>Peak Breach Prob</th><th>Days Over Threshold</th><th>Buffer Needed</th><th>Risk Tier</th></tr></thead>
                    <tbody>{scen_rows}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # =========================================================================
    # TAB 3: MODEL SELECTION & EVALUATION
    # =========================================================================
    with tabs[2]:
        eval_target = st.radio(
            "Select Evaluation Target",
            options=["hhs_care", "discharges"],
            format_func=lambda x: "Children in HHS Care (Care Load)" if x == "hhs_care" else "Children Discharged from HHS Care (Placement Demand)",
            horizontal=True,
        )
        lb_sub = leaderboard[leaderboard["target"] == eval_target].sort_values("mae")
        hc_sub = horizon_errors[horizon_errors["target"] == eval_target]

        lb_rows = ""
        for idx, r in lb_sub.iterrows():
            lb_rows += (
                f"<tr><td><strong>{r['model']}</strong></td>"
                f"<td>{category_badge(r['category'])}</td>"
                f"<td><strong>{r['mae']:.2f}</strong></td>"
                f"<td>{r['rmse']:.2f}</td>"
                f"<td>{r['mape']:.2f}%</td>"
                f"<td>{r['smape']:.2f}%</td>"
                f"<td>{r['mae_1_7d']:.2f}</td>"
                f"<td>{r['mae_8_14d']:.2f}</td>"
                f"<td>{r['mae_15_30d']:.2f}</td>"
                f"<td>{r['forecast_accuracy_pct']:.2f}%</td>"
                f"<td>{r['surge_lead_time_days']:.1f}d</td>"
                f"<td>{r['stability_index']:.1f}</td>"
                f"<td>{r['long_term_reliability_pct']:.1f}%</td></tr>"
            )
        st.markdown(
            f"""
            <div class="chart-wrap">
                <div class="chart-title">Walk-Forward Model Leaderboard &amp; KPI Scorecard ({'Care Load' if eval_target=='hhs_care' else 'Discharges'})</div>
                <div class="chart-subtitle">Evaluated over 27 rolling origins (521 observed holdout points from {summary['split_metadata']['test_start']} to {summary['split_metadata']['test_end']}).</div>
                <table class="data-table">
                    <thead><tr>
                        <th>Model</th><th>Family</th><th>MAE</th><th>RMSE</th><th>MAPE</th><th>sMAPE</th>
                        <th>1–7D MAE</th><th>8–14D MAE</th><th>15–30D MAE</th>
                        <th>Accuracy %</th><th>Lead Time</th><th>Stability</th><th>Long-Term</th>
                    </tr></thead>
                    <tbody>{lb_rows}</tbody>
                </table>
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_he1, col_he2 = st.columns(2)
        with col_he1:
            fig_he = go.Figure()
            for m_name in selected_models:
                m_hc = hc_sub[hc_sub["model"] == m_name].sort_values("horizon")
                fig_he.add_trace(
                    go.Scatter(
                        x=m_hc["horizon"],
                        y=m_hc["mae"],
                        mode="lines+markers",
                        name=m_name,
                        line=dict(color=MODEL_COLORS.get(m_name, "#2563eb"), width=2.4),
                        marker=dict(size=4),
                    )
                )
            fig_he.update_layout(**plotly_layout(height=340, yaxis_title="MAE (Children)", xaxis_title="Forecast Horizon (Days)"))
            styled_chart(
                fig_he,
                "Multi-Horizon Error Curve (MAE by Horizon Step h=1..30)",
                "Reveals short-term (1–14d) vs extended-horizon (15–30d) reliability across model families.",
            )

        with col_he2:
            bt_t = backtest[backtest["target"] == eval_target].copy()
            origins_avail = sorted(bt_t["origin_date"].unique())
            chosen_origin = st.selectbox(
                "Inspect Walk-Forward Origin Date",
                options=origins_avail,
                index=len(origins_avail) // 2,
                format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
            )
            orig_sub = bt_t[bt_t["origin_date"] == chosen_origin].sort_values("target_date")
            fig_bt = go.Figure()
            act_pts = orig_sub[orig_sub["model"] == primary_model]
            fig_bt.add_trace(
                go.Scatter(
                    x=act_pts["target_date"],
                    y=act_pts["actual"],
                    mode="lines+markers",
                    name="Actual Observed",
                    line=dict(color="#111827" if not IS_DARK else "#f8fafc", width=2.8),
                    marker=dict(size=5),
                )
            )
            for m_name in selected_models:
                m_pts = orig_sub[orig_sub["model"] == m_name]
                fig_bt.add_trace(
                    go.Scatter(
                        x=m_pts["target_date"],
                        y=m_pts["predicted"],
                        mode="lines+markers",
                        name=m_name,
                        line=dict(color=MODEL_COLORS.get(m_name, "#2563eb"), width=2.0, dash="dot"),
                        marker=dict(size=4),
                    )
                )
            fig_bt.update_layout(**plotly_layout(height=300, yaxis_title="Observed vs Forecast"))
            styled_chart(
                fig_bt,
                f"Walk-Forward Origin Replay ({pd.Timestamp(chosen_origin).strftime('%Y-%m-%d')})",
                "Out-of-sample 30-day predictions evaluated strictly on actual HHS reporting dates.",
            )

    # =========================================================================
    # TAB 4: EDA, DECOMPOSITION & FLOW SIGNALS
    # =========================================================================
    with tabs[3]:
        fig_hist = go.Figure()
        fig_hist.add_trace(
            go.Scatter(
                x=observed["date"],
                y=observed["hhs_care"],
                mode="lines",
                name="Children in HHS Care",
                line=dict(color="#2563eb", width=2.2),
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=observed["date"],
                y=observed["discharges"],
                mode="lines",
                name="Children Discharged (Right Axis)",
                line=dict(color="#10b981", width=1.6),
                yaxis="y2",
            )
        )
        fig_hist.add_trace(
            go.Scatter(
                x=observed["date"],
                y=observed["transfers"],
                mode="lines",
                name="Transfers from CBP (Right Axis)",
                line=dict(color="#f59e0b", width=1.4, dash="dot"),
                yaxis="y2",
            )
        )
        layout_hist = plotly_layout(height=360, yaxis_title="Children in HHS Care")
        layout_hist["yaxis2"] = dict(
            title="Daily Flows (Transfers / Discharges)",
            overlaying="y",
            side="right",
            showgrid=False,
            tickfont=dict(size=10),
        )
        fig_hist.update_layout(**layout_hist)
        styled_chart(
            fig_hist,
            "Three-Year Macro Trajectory & Structural Regimes (2023–2025)",
            "Highlights peak 2023 loads (11,516), 2024 equilibrium, early-2025 structural decline, and Q4-2025 gradual rebound.",
        )

        # STL Decomposition Viewer
        dec_series = st.selectbox(
            "Select Series for STL Time-Series Decomposition (Period = 7 Days)",
            options=["hhs_care", "discharges", "transfers", "apprehended"],
            format_func=lambda c: {"hhs_care": "Children in HHS Care", "discharges": "Children Discharged from HHS Care", "transfers": "Children Transferred out of CBP Custody", "apprehended": "Children Apprehended (CBP Intake)"}[c],
        )
        dec_sub = decomp[decomp["series"] == dec_series].sort_values("date")
        dec_st = summary["decomposition_stats"][dec_series]
        d1, d2, d3 = st.columns(3)
        with d1:
            fig_tr = go.Figure(go.Scatter(x=dec_sub["date"], y=dec_sub["trend"], line=dict(color="#2563eb", width=2.2)))
            fig_tr.update_layout(**plotly_layout(height=250, yaxis_title="Trend"))
            styled_chart(fig_tr, f"Trend Component ({dec_st['trend_var_share_pct']}% of variance)", "Long-term structural level movement.")
        with d2:
            tail_s = dec_sub.iloc[-56:]
            fig_se = go.Figure(go.Scatter(x=tail_s["date"], y=tail_s["seasonal"], line=dict(color="#10b981", width=2.0)))
            fig_se.update_layout(**plotly_layout(height=250, yaxis_title="Seasonal (Last 8 Wks)"))
            styled_chart(fig_se, f"Weekly Seasonality ({dec_st['seasonal_var_share_pct']}% of variance)", f"Peak-to-trough amplitude: {dec_st['seasonal_amplitude']:.1f}")
        with d3:
            fig_re = go.Figure(go.Scatter(x=dec_sub["date"], y=dec_sub["resid"], mode="lines", line=dict(color="#f59e0b", width=1.2)))
            fig_re.update_layout(**plotly_layout(height=250, yaxis_title="Residual"))
            styled_chart(fig_re, f"Residuals ({dec_st['resid_var_share_pct']}% of variance)", f"Residual std dev: {dec_st['residual_std']:.2f}")

        col_eda1, col_eda2 = st.columns([1.05, 1.35])
        with col_eda1:
            dow_order = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
            obs_dow = summary["dataset_metadata"]["observed_dow_counts"]
            miss_dow = summary["dataset_metadata"]["missing_dow_counts"]
            fig_cad = go.Figure()
            fig_cad.add_trace(
                go.Bar(
                    x=dow_order,
                    y=[obs_dow.get(d, 0) for d in dow_order],
                    name="Observed Reports",
                    marker_color="#2563eb",
                )
            )
            fig_cad.add_trace(
                go.Bar(
                    x=dow_order,
                    y=[miss_dow.get(d, 0) for d in dow_order],
                    name="Unreported (Missing)",
                    marker_color="#ef4444",
                    opacity=0.8,
                )
            )
            fig_cad.update_layout(**plotly_layout(height=300, yaxis_title="Calendar Days"), barmode="stack")
            styled_chart(
                fig_cad,
                "Reporting Cadence & Missing-Day Audit (Sun–Thu)",
                f"{summary['dataset_metadata']['observed_days']} observed vs {summary['dataset_metadata']['missing_days']} unreported days ({summary['dataset_metadata']['missing_pct']}% Fri/Sat/holiday gaps).",
            )

        with col_eda2:
            yr_rows = ""
            for yr in sorted(summary["yearly_stats"].keys()):
                ys = summary["yearly_stats"][yr]
                yr_rows += (
                    f"<tr><td><strong>{yr}</strong></td>"
                    f"<td>{int(ys['hhs_care_count'])}</td>"
                    f"<td>{ys['apprehended_mean']:.1f} / {ys['apprehended_max']:.0f}</td>"
                    f"<td>{ys['cbp_custody_mean']:.1f} / {ys['cbp_custody_max']:.0f}</td>"
                    f"<td>{ys['transfers_mean']:.1f} / {ys['transfers_max']:.0f}</td>"
                    f"<td><strong>{ys['hhs_care_mean']:,.1f}</strong> ({ys['hhs_care_min']:,.0f}–{ys['hhs_care_max']:,.0f})</td>"
                    f"<td>{ys['discharges_mean']:.1f} / {ys['discharges_max']:.0f}</td>"
                    f"<td>{ys['net_pressure_mean']:+.1f}</td></tr>"
                )
            st.markdown(
                f"""
                <div class="chart-wrap">
                    <div class="chart-title">Annual Structural Regime Summary (2023–2025)</div>
                    <div class="chart-subtitle">Mean and range/peak daily statistics computed over observed reporting dates per year.</div>
                    <table class="data-table">
                        <thead><tr>
                            <th>Year</th><th>Obs</th><th>Apprehended (Mean/Max)</th><th>CBP Custody (Mean/Max)</th>
                            <th>Transfers (Mean/Max)</th><th>HHS Care (Mean / Range)</th><th>Discharges (Mean/Max)</th><th>Net Flow</th>
                        </tr></thead>
                        <tbody>{yr_rows}</tbody>
                    </table>
                </div>
                """,
                unsafe_allow_html=True,
            )

        col_f1, col_f2 = st.columns(2)
        with col_f1:
            fi_target = st.radio("Feature Importance Target", options=["hhs_care", "discharges"], horizontal=True, key="fi_tgt")
            fi_top = fi_df[fi_df["target"] == fi_target].head(12).iloc[::-1]
            fig_fi = go.Figure()
            fig_fi.add_trace(go.Bar(y=fi_top["feature"], x=fi_top["gbr_importance"], orientation="h", name="Gradient Boosting", marker_color="#2563eb"))
            fig_fi.add_trace(go.Bar(y=fi_top["feature"], x=fi_top["rf_importance"], orientation="h", name="Random Forest", marker_color="#8b5cf6", opacity=0.75))
            fig_fi.update_layout(**plotly_layout(height=360, xaxis_title="Relative Importance"), barmode="group")
            styled_chart(fig_fi, "Top Engineered Predictive Features", "Lag features, 7D/14D rolling moments, net-pressure flow signals, and calendar cycles.")

        with col_f2:
            corr_dict = summary["correlation_matrix"]
            cols_c = list(corr_dict.keys())
            z_mat = [[corr_dict[r][c] for c in cols_c] for r in cols_c]
            labels_c = ["Apprehended", "CBP Custody", "Transfers", "HHS Care", "Discharges", "Net Pressure"]
            fig_corr = go.Figure(
                data=go.Heatmap(
                    z=z_mat,
                    x=labels_c,
                    y=labels_c,
                    colorscale="RdBu",
                    zmid=0,
                    text=[[f"{v:.2f}" for v in row] for row in z_mat],
                    texttemplate="%{text}",
                )
            )
            fig_corr.update_layout(**plotly_layout(height=405))
            styled_chart(fig_corr, "Cross-Series Flow & Care Load Correlation Matrix", "Strong CBP-to-Transfers pipeline (r=0.925) and Care Load-to-Discharges coupling (r=0.921).")

    # =========================================================================
    # TAB 5: EXECUTIVE BRIEF & EXPORTS
    # =========================================================================
    with tabs[4]:
        st.markdown(
            """
            <div class="chart-wrap">
                <div class="chart-title">Operational Decision Intelligence &amp; Deliverables Hub</div>
                <div class="chart-subtitle">Key takeaways for U.S. Department of Health and Human Services (HHS / ORR) planners and Unified Mentor submission artifacts.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        col_b1, col_b2 = st.columns([1.6, 1.0])
        with col_b1:
            st.markdown(
                """
                ### Key Operational Insights
                1. **Sun–Thu Reporting Cadence & Missing-Day Integrity**: HHS UAC data spans **1,075 calendar days** (`2023-01-12` to `2025-12-21`) with **720 observed reports** and **355 unreported days** (predominantly Fridays/Saturdays and federal holidays). Continuous daily modeling uses time-aware interpolation for lag/seasonal alignment while strictly scoring backtests on `is_observed == 1` reporting dates.
                2. **Three Distinct Structural Regimes**: Daily care load averaged **8,646** in 2023 (peak **11,516**), **7,043** in 2024, and fell to **2,543** in 2025 (bottoming near **2,001** in August 2025 before edging up to **2,484** in December 2025). Scale-invariant relative ML targets preserve model accuracy across regime shifts.
                3. **Horizon-Optimal Model Strategy**:
                   - **Short/Medium-Term Care Load (1–14 Days)**: **Gradient Boosting** achieves the lowest error (`MAE = 13.76` on days 1–7, `34.27` on days 8–14), driven by 7-day/14-day care-load momentum and CBP custody pipeline features.
                   - **Extended Care Load (15–30 Days) & Discharge Demand**: **SARIMA** achieves the best overall 30-day Care Load accuracy (`MAE = 58.04`, `97.37%` accuracy) and leads Discharge Demand (`MAE = 4.50`, capturing the `6.21%` weekly release seasonality).
                4. **Actionable Early Warning**: Calibrated conformal prediction intervals translate point forecasts directly into **Capacity Breach Probability (%)** and **Surge Lead Time (19–27 days advance warning)** for shelter staffing and sponsor-placement surge planning.
                """
            )
        with col_b2:
            st.markdown("### Download Artifacts & Reports")
            st.download_button(
                "Download 30-Day Forecasts (CSV)",
                data=forecasts.to_csv(index=False).encode("utf-8"),
                file_name="uac_30day_forecasts.csv",
                mime="text/csv",
                width="stretch",
            )
            st.download_button(
                "Download Model Leaderboard (CSV)",
                data=leaderboard.to_csv(index=False).encode("utf-8"),
                file_name="uac_model_leaderboard.csv",
                mime="text/csv",
                width="stretch",
            )
            deliv_dir = Path(__file__).resolve().parent / "deliverables"
            for fname, label, mime in [
                ("Research_Paper.md", "Download Research Paper (Markdown)", "text/markdown"),
                ("Research_Paper.pdf", "Download Research Paper (PDF)", "application/pdf"),
                ("Executive_Summary.md", "Download Executive Summary (Markdown)", "text/markdown"),
                ("Executive_Summary.pdf", "Download Executive Summary (PDF)", "application/pdf"),
            ]:
                fpath = deliv_dir / fname
                if fpath.exists():
                    st.download_button(
                        label,
                        data=fpath.read_bytes(),
                        file_name=fname,
                        mime=mime,
                        width="stretch",
                    )


if __name__ == "__main__":
    main()
