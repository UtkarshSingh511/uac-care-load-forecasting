"""Render publication-grade PDF deliverables (Research_Paper.pdf & Executive_Summary.pdf) using ReportLab."""

from __future__ import annotations

from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.pipeline import get_artifacts_dir


def _styles():
    styles = getSampleStyleSheet()
    custom = {
        "Eyebrow": ParagraphStyle(
            "Eyebrow",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            textColor=colors.HexColor("#2563eb"),
            spaceAfter=4,
        ),
        "TitleMain": ParagraphStyle(
            "TitleMain",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=19,
            leading=23,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6,
            alignment=0,
        ),
        "Subtitle": ParagraphStyle(
            "Subtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=14,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=17,
            textColor=colors.HexColor("#1e3a8a"),
            spaceBefore=12,
            spaceAfter=5,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=14,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=6,
        ),
        "BulletItem": ParagraphStyle(
            "BulletItem",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            leftIndent=14,
            firstLineIndent=-8,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=4,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor("#0f172a"),
            backColor=colors.HexColor("#eff6ff"),
            borderColor=colors.HexColor("#2563eb"),
            borderWidth=0.75,
            borderPadding=8,
            spaceBefore=6,
            spaceAfter=10,
        ),
        "Caption": ParagraphStyle(
            "Caption",
            parent=styles["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11,
            textColor=colors.HexColor("#64748b"),
            alignment=1,
            spaceBefore=3,
            spaceAfter=10,
        ),
    }
    return custom


def _styled_table(data: List[List[str]], col_widths: List[float] | None = None) -> Table:
    hdr_style = ParagraphStyle(
        "TblHdr",
        fontName="Helvetica-Bold",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.white,
    )
    cell_style = ParagraphStyle(
        "TblCell",
        fontName="Helvetica",
        fontSize=7.5,
        leading=9.5,
        textColor=colors.HexColor("#1e293b"),
    )
    wrapped = []
    for r_idx, row in enumerate(data):
        st_use = hdr_style if r_idx == 0 else cell_style
        wrapped.append([Paragraph(str(val), st_use) for val in row])

    t = Table(wrapped, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
            ]
        )
    )
    return t


def _add_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7.8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.65 * inch, 0.42 * inch, "HHS UAC Program · Predictive Forecasting of Care Load & Placement Demand")
    canvas.drawRightString(LETTER[0] - 0.65 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_research_paper_pdf(out_path: Path, chart_dir: Path) -> None:
    st = _styles()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    story = []

    story.append(Paragraph("TECHNICAL RESEARCH PAPER · UNIFIED MENTOR / HHS ANALYTICS", st["Eyebrow"]))
    story.append(Paragraph("Predictive Forecasting of Care Load & Placement Demand in the HHS UAC Program", st["TitleMain"]))
    story.append(
        Paragraph(
            "Dataset Coverage: January 12, 2023 – December 21, 2025 (1,075 Calendar Days; 720 Observed Reports) | "
            "Walk-Forward Holdout: May 21, 2025 – December 21, 2025 (27 Rolling Origins, 521 Observed Evaluations)",
            st["Subtitle"],
        )
    )

    story.append(
        Paragraph(
            "<b>Abstract:</b> The HHS Unaccompanied Alien Children (UAC) Program operates amid volatile border inflows and "
            "capacity constraints. Using 720 daily reporting records across 2023–2025, this study develops a continuous, strictly "
            "causal multi-horizon forecasting system targeting active <b>Children in HHS Care</b> and daily <b>Children discharged "
            "from HHS Care</b>. Across 27 rolling walk-forward origins (1–30 day horizons), <b>Gradient Boosting</b> leads short- and "
            "medium-term Care Load forecasting (1–7D MAE = 13.76; 8–14D MAE = 34.27), while <b>SARIMA</b> achieves the best overall "
            "30-day Care Load accuracy (MAE = 58.04, 97.37% accuracy) and dominates Discharge Demand (MAE = 4.50, WAPE = 34.60%). "
            "Empirical conformal prediction intervals quantify Capacity Breach Probability and 19.0–27.6 day Surge Lead Times.",
            st["Callout"],
        )
    )

    story.append(Paragraph("1. Background, Problem Statement & Objectives", st["H1"]))
    story.append(
        Paragraph(
            "Children entering U.S. Customs and Border Protection (CBP) custody are transferred to the HHS Office of Refugee Resettlement "
            "(ORR) shelter network until safe discharge to vetted sponsors. Historical reporting has remained reactive, lacking short-term "
            "care-load forecasts, discharge demand predictions, and quantitative early-warning risk triggers. This delay elevates "
            "overcrowding risk, staff burnout, and length of stay. Our objectives are to (i) forecast daily HHS Care Load across 7–30 day "
            "horizons, (ii) track intake–exit imbalance (Transfers − Discharges), (iii) predict daily sponsor discharge demand, (iv) quantify "
            "uncertainty via conformal intervals, and (v) compare Baseline, Statistical, and Machine Learning paradigms rigorously.",
            st["Body"],
        )
    )

    story.append(Paragraph("2. Dataset Audit, Reporting Cadence & Structural Regimes", st["H1"]))
    story.append(
        Paragraph(
            "Cleaning 1,170 raw rows removed 450 blank trailing rows, yielding 720 valid reports across 1,075 calendar days. Crucially, "
            "355 days (33.02%) are structurally missing—154 Saturdays (100%) and 152 Fridays—confirming a Sun–Thu publication cadence. "
            "Time-aware interpolation ensures daily lag continuity while walk-forward evaluation scores strictly on observed reporting dates.",
            st["Body"],
        )
    )

    regime_table = [
        ["Year", "Obs", "Apprehended (Mean/Max)", "CBP Custody (Mean/Max)", "Transfers (Mean/Max)", "HHS Care (Mean / Min–Max)", "Discharges (Mean)", "Net Pressure"],
        ["2023", "230", "117.6 / 269", "200.5 / 412", "157.1 / 286", "8,646.1 (5,679–11,516)", "288.0", "-131.0"],
        ["2024", "251", "148.1 / 333", "276.9 / 531", "209.4 / 440", "7,043.0 (5,664–10,870)", "205.9", "+3.4"],
        ["2025", "239", "13.0 / 113", "32.9 / 196", "16.6 / 168", "2,542.8 (1,972–6,405)", "29.0", "-12.4"],
    ]
    story.append(_styled_table(regime_table, col_widths=[0.55*inch, 0.4*inch, 1.05*inch, 1.05*inch, 1.0*inch, 1.45*inch, 0.85*inch, 0.75*inch]))
    story.append(Spacer(1, 8))
    story.append(Image(str(chart_dir / "fig1_macro_trajectory.png"), width=7.0 * inch, height=3.85 * inch))
    story.append(Paragraph("Figure 1: Three-year UAC trajectory highlighting 2023 peak (11,516), 2024 equilibrium, 2025 contraction, and Q4 rebound.", st["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("3. STL Decomposition & Causal Feature Engineering", st["H1"]))
    story.append(
        Paragraph(
            "Robust STL decomposition (period = 7 days) demonstrates that <b>Children in HHS Care</b> is 99.40% trend-driven (0.06% seasonal, "
            "0.08% residual), whereas <b>Discharges</b> exhibit 89.49% trend, <b>6.21% weekly seasonality</b> (Sunday/Thursday highs ~206 vs "
            "Tuesday ~136), and 3.26% residual variance. Cross-correlations confirm tight pipeline coupling: Apprehended–CBP Custody (r = 0.951), "
            "CBP Custody–Transfers (r = 0.925), and HHS Care–Discharges (r = 0.921).",
            st["Body"],
        )
    )
    story.append(Image(str(chart_dir / "fig2_stl_decomposition.png"), width=7.0 * inch, height=4.1 * inch))
    story.append(Paragraph("Figure 2: STL decomposition separating macro structural trends from 7-day administrative cycles and residuals.", st["Caption"]))

    story.append(
        Paragraph(
            "• <b>Lags & Rolling Moments:</b> Strictly causal t-1, t-7, t-14 lags plus 7D/14D rolling means and variances across all 6 series.<br/>"
            "• <b>Flow-Based Signals:</b> Daily and 7D/14D Net Pressure (Transfers − Discharges), Intake/Exit Ratio, CBP Pipeline Ratio, and Turnover.<br/>"
            "• <b>Scale-Invariant ML Targets:</b> Relative change (y[t+h] − y[t])/y[t] for Care Load and relative deviation from MA14 for Discharges, "
            "preventing 2023-to-2025 regime extrapolation failures.",
            st["BulletItem"],
        )
    )
    story.append(Image(str(chart_dir / "fig5_feature_importance.png"), width=7.0 * inch, height=2.8 * inch))
    story.append(Paragraph("Figure 3: Mean RF & GBR feature importances showing 7D/14D care-load momentum, calendar month, and net pressure.", st["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("4. Walk-Forward Model Evaluation & Horizon Error Analysis", st["H1"]))
    story.append(
        Paragraph(
            "Using an 80/20 strict temporal split (Train: 2023-01-12 to 2025-05-20; Holdout: 2025-05-21 to 2025-12-21), we executed 27 rolling "
            "weekly origins across horizons 1–30 (521 observed target evaluations per model).",
            st["Body"],
        )
    )

    hhs_lb = [
        ["Model (Care Load)", "Family", "MAE", "RMSE", "MAPE", "1–7D", "8–14D", "15–30D", "Accuracy", "Lead Time", "FSI", "Retent."],
        ["SARIMA", "Statistical", "58.04", "82.75", "2.63%", "15.44", "38.21", "85.87", "97.37%", "19.0d", "59.6", "96.8%"],
        ["Random Forest", "ML", "69.53", "114.93", "3.17%", "17.85", "43.91", "104.01", "96.83%", "27.6d", "51.5", "96.1%"],
        ["Gradient Boosting", "ML", "70.13", "119.90", "3.23%", "13.76", "34.27", "111.31", "96.77%", "26.2d", "51.9", "95.6%"],
        ["ETS (Holt-Winters)", "Statistical", "71.40", "94.18", "3.24%", "18.71", "50.93", "104.02", "96.76%", "5.2d", "65.5", "96.1%"],
        ["Naive Persistence", "Baseline", "84.67", "111.97", "3.87%", "27.58", "63.37", "119.60", "96.13%", "0.0d", "61.9", "95.8%"],
        ["Moving Average (7D)", "Baseline", "98.53", "126.23", "4.50%", "42.20", "77.97", "132.80", "95.50%", "0.0d", "62.2", "95.8%"],
    ]
    story.append(_styled_table(hhs_lb, col_widths=[1.25*inch, 0.7*inch, 0.45*inch, 0.5*inch, 0.5*inch, 0.45*inch, 0.48*inch, 0.52*inch, 0.6*inch, 0.55*inch, 0.42*inch, 0.58*inch]))
    story.append(Spacer(1, 8))

    dis_lb = [
        ["Model (Discharges)", "Family", "MAE", "RMSE", "MAPE", "WAPE", "1–7D", "8–14D", "15–30D", "WAPE Acc", "Lead Time", "FSI"],
        ["SARIMA", "Statistical", "4.50", "6.04", "40.95%", "34.60%", "4.27", "3.97", "4.85", "65.40%", "15.9d", "69.9"],
        ["Moving Average (7D)", "Baseline", "5.15", "6.86", "55.36%", "39.55%", "4.83", "4.71", "5.49", "60.45%", "15.1d", "70.2"],
        ["Gradient Boosting", "ML", "5.73", "7.64", "62.75%", "44.04%", "4.98", "5.43", "6.20", "55.96%", "20.8d", "71.6"],
        ["Random Forest", "ML", "6.13", "8.25", "64.02%", "47.11%", "5.09", "6.01", "6.65", "52.89%", "18.9d", "66.3"],
        ["ETS (Holt-Winters)", "Statistical", "6.30", "8.72", "77.86%", "48.38%", "5.75", "5.78", "6.77", "51.62%", "26.0d", "64.1"],
        ["Naive Persistence", "Baseline", "6.31", "8.56", "70.94%", "48.44%", "5.93", "5.68", "6.76", "51.56%", "22.7d", "61.6"],
    ]
    story.append(_styled_table(dis_lb, col_widths=[1.25*inch, 0.7*inch, 0.45*inch, 0.5*inch, 0.55*inch, 0.52*inch, 0.45*inch, 0.48*inch, 0.52*inch, 0.62*inch, 0.55*inch, 0.42*inch]))
    story.append(Spacer(1, 8))
    story.append(Image(str(chart_dir / "fig3_horizon_errors.png"), width=7.0 * inch, height=2.9 * inch))
    story.append(Paragraph("Figure 4: Multi-horizon MAE curves proving GBR leads days 1–14 while SARIMA leads days 15–30 and daily Discharges.", st["Caption"]))

    story.append(PageBreak())
    story.append(Paragraph("5. Forward 30-Day Outlook, Stress Scenarios & Recommendations", st["H1"]))
    story.append(Image(str(chart_dir / "fig4_forecast_and_scenarios.png"), width=7.0 * inch, height=2.95 * inch))
    story.append(Paragraph("Figure 5: Live 30-day Care Load forecast with conformal 80%/95% intervals (left) and stress-test scenarios vs 2,600 capacity (right).", st["Caption"]))

    scen_tbl = [
        ["Scenario (30-Day Horizon, Capacity = 2,600 Beds)", "End Load", "Peak Load", "Peak Breach Prob", "Days > Threshold", "Operational Response"],
        ["Baseline (SARIMA Trajectory)", "2,506.7", "2,506.9", "24.7%", "0 / 30", "Routine monitoring"],
        ["Border Intake Surge (+30% Transfers)", "2,595.5", "2,595.5", "48.7%", "0 / 30", "Pre-stage overflow shelter capacity"],
        ["Severe Humanitarian Surge (+60% Transfers)", "2,684.2", "2,684.2", "73.2%", "14 / 30", "Activate emergency surge beds & staff"],
        ["Placement Bottleneck (-25% Discharges)", "2,576.6", "2,576.6", "43.2%", "0 / 30", "Expedite sponsor background clearances"],
        ["Accelerated Placement (+25% Discharges)", "2,436.9", "2,484.5", "11.6%", "0 / 30", "Cuts breach probability by >50%"],
    ]
    story.append(_styled_table(scen_tbl, col_widths=[2.45*inch, 0.72*inch, 0.72*inch, 0.95*inch, 0.85*inch, 1.41*inch]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("6. Strategic Recommendations & Conclusion", st["H1"]))
    for b in [
        "<b>1. Deploy Horizon-Stratified Forecasting:</b> Use Gradient Boosting for 1–14 day tactical shift planning (MAE 13.76–34.27) and SARIMA for 15–30 day bed procurement (MAE 85.87) and discharge demand (MAE 4.50).",
        "<b>2. Adopt Probabilistic Early-Warning Triggers:</b> Initiate Watch posture at >=20% Breach Probability and Surge Activation at >=50%, leveraging 19–27 day empirical surge lead times.",
        "<b>3. Track CBP Backlog as a Leading Signal:</b> Sustained increases in Children in CBP Custody (r = 0.925 with transfers) provide immediate multi-day advance notice ahead of HHS intake waves.",
        "<b>4. Accelerate Sponsor Placement Velocity:</b> Raising daily discharges by +25% halves breach risk (24.7% down to 11.6%) without capital-intensive bed expansion.",
        "<b>5. Close Weekend Reporting Gaps:</b> Publishing Friday/Saturday operational data removes the 33.02% reporting hiatus and clarifies weekend stock-flow dynamics.",
    ]:
        story.append(Paragraph(b, st["BulletItem"]))

    doc.build(story, onFirstPage=_add_footer, onLaterPages=_add_footer)


def build_executive_summary_pdf(out_path: Path, chart_dir: Path) -> None:
    st = _styles()
    doc = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.58 * inch,
        rightMargin=0.58 * inch,
        topMargin=0.48 * inch,
        bottomMargin=0.52 * inch,
    )
    story = []

    story.append(Paragraph("EXECUTIVE BRIEFING · U.S. DEPARTMENT OF HEALTH & HUMAN SERVICES (UAC PROGRAM)", st["Eyebrow"]))
    story.append(Paragraph("Predictive Forecasting of Care Load & Placement Demand", st["TitleMain"]))
    story.append(
        Paragraph(
            "Prepared for Government Stakeholders & ORR Leadership | Coverage: Jan 2023 – Dec 2025 | Baseline Load: 2,484 Children",
            st["Subtitle"],
        )
    )

    story.append(
        Paragraph(
            "<b>Executive Takeaway:</b> By transitioning the UAC daily dataset from historical reporting to a multi-horizon predictive "
            "intelligence system, HHS planners gain <b>97.37% 30-day care-load accuracy</b>, <b>19–27 days of advance surge lead time</b>, "
            "and real-time <b>Capacity Breach Probability</b> alerts. Tactical 1–14 day forecasts are led by <b>Gradient Boosting</b> "
            "(MAE 13.76 on days 1–7), while 30-day capacity and daily placement demand are led by <b>SARIMA</b> (Discharges MAE 4.50).",
            st["Callout"],
        )
    )

    story.append(Paragraph("Operational Context & Historical Insights", st["H1"]))
    for b in [
        "• <b>Three Structural Regimes:</b> Mean HHS care load moved from 8,646 (2023, peak 11,516) to 7,043 (2024) and 2,543 (2025), reaching 2,001 in Aug 2025 before climbing +24% to 2,484 by Dec 21, 2025.",
        "• <b>Upstream CBP Pipeline Indicator:</b> CBP Custody correlates at r = 0.925 with transfers into HHS care, giving planners multi-day early warning before border surges arrive at ORR shelters.",
        "• <b>Weekend Reporting Gap (33.02%):</b> Because HHS publishes Sun–Thu (no Saturdays, 2 Fridays in 3 years), continuous daily pipelines require time-aware interpolation with strict observed-day evaluation.",
    ]:
        story.append(Paragraph(b, st["BulletItem"]))

    story.append(Spacer(1, 3))
    kpi_tbl = [
        ["Target Series", "Recommended Model", "Key Verified Performance", "Strategic Value for HHS"],
        ["Care Load (1–14 Days)", "Gradient Boosting", "1–7D MAE: 13.76 · 8–14D MAE: 34.27 · Lead: 26.2d", "50% lower error vs Naïve for staff & medical rosters"],
        ["Care Load (15–30 Days)", "SARIMA", "30D MAE: 58.04 · Accuracy: 97.37% · Retention: 96.8%", "Tightest 30-day error envelope for shelter beds"],
        ["Discharge Demand (1–30D)", "SARIMA", "MAE: 4.50 · WAPE: 34.60% · Stability: 69.9/100", "Models 6.21% weekly release cadence accurately"],
    ]
    story.append(_styled_table(kpi_tbl, col_widths=[1.45*inch, 1.25*inch, 2.4*inch, 2.15*inch]))
    story.append(Spacer(1, 5))
    story.append(Image(str(chart_dir / "fig4_forecast_and_scenarios.png"), width=7.1 * inch, height=2.25 * inch))
    story.append(Paragraph("30-Day Baseline Projection (SARIMA + GBR) with Conformal Intervals & Scenario Stress Tests (Threshold = 2,600 beds).", st["Caption"]))

    story.append(Paragraph("Priority Stakeholder Action Matrix", st["H1"]))
    act_tbl = [
        ["Breach Risk Trigger", "Scenario Example (Dec 2025 – Jan 2026)", "Recommended Operational Action"],
        ["< 20% (Normal)", "Accelerated Placement (+25% Discharges -> 11.6% risk)", "Maintain baseline staffing; sustain sponsor vetting pace"],
        ["20% – 49% (Watch)", "Baseline (24.7%) / Bottleneck -25% (43.2%) / Surge +30% (48.7%)", "Pre-stage overflow shelter capacity; monitor CBP holding counts"],
        [">= 50% (Critical Alert)", "Severe Surge (+60% Transfers -> 73.2% risk, 14 days > 2,600)", "Activate surge shelters, deploy medical teams, expedite discharges"],
    ]
    story.append(_styled_table(act_tbl, col_widths=[1.45*inch, 2.9*inch, 2.9*inch]))

    doc.build(story, onFirstPage=_add_footer, onLaterPages=_add_footer)


if __name__ == "__main__":
    from src.report_charts import generate_all_charts

    c_dir = generate_all_charts()
    deliv = Path(__file__).resolve().parent.parent / "deliverables"
    deliv.mkdir(parents=True, exist_ok=True)
    build_research_paper_pdf(deliv / "Research_Paper.pdf", c_dir)
    build_executive_summary_pdf(deliv / "Executive_Summary.pdf", c_dir)
    print("Built PDFs in:", deliv)
