# Project Explanation Video Walkthrough Script (2.5–3.5 Minutes)

Use this script if recording your own screen walkthrough (or pair with the pre-rendered narrated explainer `deliverables/Project_Explanation_Video.mp4`).

---

## Segment 1 — Introduction & Problem Statement (0:00 – 0:35)
- **Visual:** Open `http://localhost:8501` (or your deployed Streamlit link) on **Tab 1 — Forecast & Early Warning**.
- **Script:**
  > "Hi, I'm [Your Name], and this is my Unified Mentor capstone project: **Predictive Forecasting of Care Load & Placement Demand** for the U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) Program.
  >
  > Historically, HHS reported daily snapshots of children in CBP custody, transfers, HHS care load, and sponsor discharges. However, planners lacked forward-looking forecasts, early-warning surge indicators, and placement demand estimates—often causing reactive staffing and shelter crowding. My goal was to transform this historical time series into a proactive predictive intelligence system."

## Segment 2 — Dataset Discovery & Analytical Methodology (0:35 – 1:25)
- **Visual:** Click **Tab 4 — EDA, Decomposition & Flow Signals**. Point to the **Three-Year Trajectory**, **Reporting Cadence Audit**, and **STL Decomposition**.
- **Script:**
  > "Starting from 1,170 raw rows in the official HHS CSV, data hygiene uncovered 450 blank trailing rows, leaving 720 valid reports from January 2023 to December 2025. Reindexing onto all 1,075 calendar days revealed a key domain pattern: HHS reports predominantly Sunday through Thursday, leaving 33% of days—mostly Fridays and Saturdays—unreported.
  >
  > To avoid inflating accuracy on synthetic points, we use time-aware interpolation for continuous lags and STL decomposition while scoring backtests strictly on observed reporting dates. STL decomposition shows active Care Load is 99.4% trend-driven, whereas Discharges carry 6.21% weekly seasonality with Sunday and Thursday placement spikes."

## Segment 3 — Feature Engineering & Walk-Forward Modeling (1:25 – 2:15)
- **Visual:** Click **Tab 3 — Model Selection & Evaluation**. Show the **Leaderboard Table**, **Multi-Horizon Error Curve**, and **Walk-Forward Origin Replay**.
- **Script:**
  > "I engineered strictly causal lags (`t-1`, `t-7`, `t-14`), 7- and 14-day rolling means and variances, flow pressure signals (`Transfers minus Discharges`), and U.S. federal holiday proxies. Because care load dropped from 11,516 in 2023 to around 2,484 in late 2025, machine learning models predict scale-invariant relative changes rather than raw levels.
  >
  > Across 27 rolling walk-forward origins on a strict 80/20 temporal split, **Gradient Boosting** wins short- and medium-term care load (`MAE 13.76` on days 1–7 and `34.27` on days 8–14), while **SARIMA** achieves the best overall 30-day care load accuracy (`97.37%`, `MAE 58.04`) and leads daily discharge forecasting (`MAE 4.50`)."

## Segment 4 — Early Warning, Confidence Intervals & Stress Testing (2:15 – 3:10)
- **Visual:** Switch to **Tab 1** (toggle Horizon `14 -> 30` days, show 80%/95% CI ribbons & Breach Probability KPI), then **Tab 2 — Scenario Comparison** (adjust shock sliders).
- **Script:**
  > "In the live Streamlit application, decision-makers can toggle horizons from 7 to 30 days, compare all six models—Naive, Moving Average, ETS, SARIMA, Random Forest, and Gradient Boosting—and inspect calibrated 80% and 95% conformal confidence intervals.
  >
  > Those intervals directly power our **Capacity Breach Probability** KPI and **19-to-27 day Surge Lead Time** warning banner. Finally, in the Scenario Comparison view, planners can simulate border intake surges like +60% transfers—which pushes breach risk to 73.2%—versus accelerated sponsor placements of +25% discharges, which cuts breach risk more than in half to 11.6%."

## Segment 5 — Deliverables & Closing (3:10 – 3:25)
- **Visual:** Click **Tab 5 — Executive Brief & Exports**.
- **Script:**
  > "All forecasts, leaderboards, our full 5-page technical research paper PDF, and a 1-page government executive summary are downloadable directly from the dashboard and committed cleanly in GitHub. Thank you!"
