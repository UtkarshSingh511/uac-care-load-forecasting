# Predictive Forecasting of Care Load & Placement Demand in the HHS Unaccompanied Alien Children (UAC) Program

**Technical Research Paper · Unified Mentor & U.S. Department of Health and Human Services (HHS) Analytical Study**  
**Coverage Period:** January 12, 2023 – December 21, 2025 (1,075 Calendar Days; 720 Observed Reports)

---

## Abstract

The U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) Program operates within a high-uncertainty operational environment shaped by border apprehension volatility, interagency transfer pipelines from U.S. Customs and Border Protection (CBP), and sponsor placement capacity. Historically, administrative reporting has emphasized retrospective snapshots rather than forward-looking operational intelligence, leaving shelter planners vulnerable to delayed staffing escalations, capacity strain, and prolonged lengths of stay.

This paper designs, validates, and deploys a multi-horizon predictive forecasting framework targeting both **active HHS care load (`Children in HHS Care`)** and **short-term sponsor placement demand (`Children discharged from HHS Care`)**. Using 720 official reporting records spanning nearly three years (`2023-01-12` to `2025-12-21`), we establish continuous daily time-series preparation with explicit observation masking across the program's Sunday–Thursday reporting cadence, apply Seasonal-Trend decomposition using Loess (STL), engineer strictly causal lag, rolling variance, net-pressure flow (`Transfers - Discharges`), and federal-holiday features, and benchmark six model families—two baselines (`Naive Persistence`, `Moving Average 7D`), two statistical models (`ETS Holt-Winters`, `SARIMA`), and two scale-invariant machine-learning models (`Random Forest`, `Gradient Boosting`)—across 27 rolling walk-forward validation origins (`521` strictly observed holdout points over a `1–30` day horizon).

Our empirical findings demonstrate a clear **horizon-dependent specialization**: **Gradient Boosting** achieves the lowest short- and medium-term care-load errors (**1–7D MAE = 13.76**, **8–14D MAE = 34.27**, cutting Naïve error by **50.1%** at 1–7 days), while **SARIMA** achieves the best full 30-day care-load reliability (**MAE = 58.04**, **MAPE = 2.63%**, **97.37% accuracy**, **96.8% long-term retention**) and dominates discharge demand forecasting (**MAE = 4.50**, **RMSE = 6.04**, **WAPE = 34.60%**) by directly modeling the `6.21%` weekly release seasonality. Calibrated empirical conformal intervals convert point predictions into real-time **Capacity Breach Probability** and **19.0–27.6 day Surge Lead Times**, operationalized through an interactive Streamlit early-warning and policy stress-testing dashboard.

---

## 1. Background and Context

Under the Homeland Security Act of 2002 and the Trafficking Victims Protection Reauthorization Act (TVPRA), children apprehended at U.S. borders without a parent or legal guardian are initially placed in U.S. Customs and Border Protection (CBP) custody before transfer to the HHS Office of Refugee Resettlement (ORR) shelter network. While in HHS care, children receive medical screening, housing, education, and case management until safely discharged to vetted sponsors.

Operational planners at HHS face three recurring forward-looking questions:
1. **How many children will be under HHS care in the coming days or weeks?**
2. **Will daily sponsor discharge throughput be sufficient to offset incoming CBP transfers?**
3. **When should shelters, medical clinicians, and caseworkers be scaled up in advance of an intake surge?**

Descriptive dashboards explain past utilization but cannot quantify future capacity breach probabilities or provide early warnings prior to shelter crowding. Moving from descriptive reporting to predictive intelligence enables proactive bed allocation, caseworker load balancing, and reduced child length of stay.

---

## 2. Problem Statement & Project Objectives

### 2.1 Operational Gaps
Despite publishing high-quality daily time-series figures across the CBP-to-HHS custody pipeline, the UAC Program historically lacked:
- Short- and medium-term probabilistic forecasts of active children in HHS care (`1–30` days ahead)
- Predictive estimates of daily sponsor discharge (placement) demand
- Quantitative early-warning indicators of capacity stress (`Capacity Breach Probability` and `Surge Lead Time`)

Without forward-looking triggers, staffing and shelter activations lag behind border arrival spikes, elevating overcrowding risk, caseworker burnout, and length of stay.

### 2.2 Primary & Secondary Objectives
- **Primary Objectives:**
  1. Forecast future daily counts of `Children in HHS Care` across `7`, `14`, `21`, and `30`-day horizons.
  2. Estimate future intake–exit imbalance via the net flow pressure indicator (`Transfers - Discharges`).
  3. Predict short-term discharge demand (`Children discharged from HHS Care`) to guide casework scheduling.
- **Secondary Objectives:**
  1. Provide quantitative early-warning KPIs (`Surge Lead Time`, `Capacity Breach Probability`) for healthcare planners.
  2. Quantify forecast uncertainty via calibrated empirical conformal `80%` and `95%` prediction intervals.
  3. Rigorously compare baseline, classical statistical (`SARIMA`, `ETS`), and machine learning (`Random Forest`, `Gradient Boosting`) forecasting approaches under strict causal backtesting.

---

## 3. Dataset Description & Exploratory Audit

### 3.1 Schema & Data Hygiene
The official dataset (`HHS_Unaccompanied_Alien_Children_Program.csv`) contains **1,170 raw rows** and **6 columns**. Auditing the file revealed **450 completely empty trailing rows**, leaving **720 valid daily reporting records** spanning **January 12, 2023 through December 21, 2025** (`1,075` total calendar days, zero duplicate dates, zero partial field nulls). Numeric fields stored as comma-delimited strings (e.g., `"2,484"`) were parsed to continuous floats.

| Column | Operational Role | Min | Median | Mean | Max | Zero Days |
|---|---|---:|---:|---:|---:|---:|
| `Date` | Reporting date (`2023-01-12` to `2025-12-21`) | — | — | — | — | — |
| `Children apprehended and placed in CBP custody*` | Daily border intake into CBP | 0 | 99.0 | 93.52 | 333 | 2 |
| `Children in CBP custody` | Active CBP holding backlog | 7 | 193.0 | 171.49 | 531 | 0 |
| `Children transferred out of CBP custody` | Daily inflow entering HHS system | 0 | 157.0 | 128.67 | 440 | 3 |
| `Children in HHS Care` | Active HHS shelter care load (stock) | 1,972 | 6,406.5 | 6,061.27 | 11,516 | 0 |
| `Children discharged from HHS Care` | Daily sponsor placements (exits) | 0 | 181.0 | 173.41 | 505 | 1 |

### 3.2 Reporting Cadence Discovery (Sun–Thu Pattern)
Reindexing onto a continuous daily calendar (`1,075` days) exposed a critical institutional reporting pattern: **355 days (33.02%) are unreported**. Breakdown by day of week proves this missingness is **structural, not random**:
- **Missing days:** Saturday (`154` missing, 100%), Friday (`152` missing; only `2` Fridays reported across 3 years), Sunday (`24`), Monday (`8`), Thursday (`7`), Wednesday (`6`), and Tuesday (`4`), reflecting a **Sunday–Thursday reporting schedule** plus federal holidays and an initial 9-day gap (`Jan 13–21, 2023`).
- **Stock-Flow Implication:** Over consecutive reporting days (`gap = 1 day`, `n = 558`), `HHS_Care` changes by an average of `+30.31` children/day, whereas after 3-day weekend gaps (`gap = 3 days`, `n = 122`), Sunday `HHS_Care` jumps by an average of `-150.18` (`SD = 181.95`) because Friday and Saturday discharges occur during unreported intervals.

### 3.3 Three Structural Macro Regimes (2023–2025)

| Year | Observed Reports | Apprehended (Mean / Max) | CBP Custody (Mean / Max) | Transfers (Mean / Max) | HHS Care Load (Mean / Min–Max) | Discharges (Mean / Max) | Net Pressure (Mean) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **2023** | 230 | 117.63 / 269 | 200.47 / 412 | 157.06 / 286 | 8,646.07 (5,679–11,516) | 288.02 / 505 | -130.96 |
| **2024** | 251 | 148.07 / 333 | 276.90 / 531 | 209.37 / 440 | 7,042.96 (5,664–10,870) | 205.93 / 476 | +3.44 |
| **2025** | 239 | 13.03 / 113 | 32.91 / 196 | 16.59 / 168 | 2,542.84 (1,972–6,405) | 28.95 / 235 | -12.36 |

1. **2023 Peak & Drawdown Cycle:** Care load surged twice—reaching `10,701` mean in Sep 2023 and an all-time dataset peak of **`11,516`** in Dec 2023—while elevated placements (`288.02/day`) drove an average `-130.96/day` net outflow.
2. **2024 Near-Equilibrium & CBP Surge:** Border apprehensions peaked (`148.07/day` mean, Feb 2024 spike to `441.6` CBP custody and `316.6` transfers/day), keeping net pressure slightly positive (`+3.44/day`).
3. **2025 Structural Contraction & Q4 Rebound:** Early 2025 experienced an unprecedented intake contraction (`Apprehended` fell 91% from `148.07` to `13.03/day`), bringing `HHS_Care` from `6,405` in Jan 2025 down to a trough of `1,972` (`2,001.3` Aug 2025 mean) before gradually climbing 24% through Q4 2025 to **`2,484`** on `2025-12-21`.

### 3.4 Cross-Series Correlations & Pipeline Coupling
Pearson correlation across the 720 observed reports reveals tight operational coupling:
- `Apprehended ↔ CBP Custody`: **`r = 0.951`** (immediate border holding impact)
- `CBP Custody ↔ Transfers`: **`r = 0.925`** (CBP backlog serves as a direct leading pipeline for HHS inflows)
- `HHS Care ↔ Discharges`: **`r = 0.921`** (total active care volume scales overall discharge throughput)
- `Net Pressure ↔ Discharges`: **`r = -0.644`** (discharge slowdowns dominate net positive pressure episodes)

---

## 4. Analytical Methodology (Step-by-Step)

### 4.1 Time-Series Preparation & Decomposition
1. **Datetime Indexing & Continuity:** Observed dates were converted to a sorted `DatetimeIndex` and reindexed via `asfreq('D')` onto `1,075` continuous calendar days.
2. **Dual Interpolation + Masking Strategy:** An explicit `is_observed` binary mask (`1` for the 720 reported days, `0` for the 355 unreported days) preserves reporting integrity. Time-aware linear interpolation bridges Fri/Sat and holiday gaps solely to stabilize continuous lag windows and state-space seasonal models, while **all walk-forward backtest metrics are evaluated strictly on `is_observed == 1` dates** so synthetic interpolated points never inflate accuracy.
3. **STL Decomposition (`period = 7`):** Robust Seasonal-Trend decomposition (`statsmodels.tsa.seasonal.STL`) reveals distinct structural dynamics across targets:
   - **`Children in HHS Care`:** **99.40%** trend variance, **0.06%** weekly seasonal variance, **0.08%** residual variance (`residual_std = 81.12`)—confirming a high-inertia stock series.
   - **`Children discharged from HHS Care`:** **89.49%** trend variance, **6.21%** weekly seasonal variance, **3.26%** residual variance (`seasonal_amplitude = 185.61`)—confirming strong weekly administrative release cycles (Sunday/Thursday highs averaging `206` vs Tuesday troughs of `136`).

### 4.2 Strictly Causal Feature Engineering
For every origin day $t$, all predictors are constructed solely from observations at times $\le t$:
- **Lag Features:** Values at $t$, $t-1$, $t-7$, and $t-14$ across `hhs_care`, `discharges`, `transfers`, `cbp_custody`, `apprehended`, and `net_pressure`.
- **Rolling Moments:** 7-day and 14-day rolling means and rolling variances capturing local trend and regime volatility.
- **Flow-Based Signals:** Daily and cumulative 7D/14D `net_pressure` (`Transfers - Discharges`), `intake_exit_ratio` (`Transfers / max(Discharges, 1)`), `cbp_pipeline_ratio` (`CBP_Custody / max(Transfers, 1)`), `apprehension_transfer_gap`, `hhs_turnover_rate`, and 1D/7D/14D care-load momentum.
- **Calendar & Holiday Effects:** Cyclical encodings ($\sin/\cos$) of day-of-week and month, `is_reporting_hiatus_day` (Fri/Sat indicator), `is_observed`, and a deterministic U.S. federal holiday $\pm 1$-day window proxy.

### 4.3 Train–Test Split & Walk-Forward Strategy
- **Strict Chronological 80/20 Split:** Zero random sampling. Training spans `2023-01-12` to `2025-05-20` (`860` daily steps); strict out-of-sample testing spans `2025-05-21` to `2025-12-21` (`215` daily steps).
- **Expanding-Window Walk-Forward Validation:** `27` rolling weekly origins (`origin_step = 7` days, `2025-05-21` through `2025-11-19`), each projecting `H = 30` days ahead and scoring strictly against observed reporting dates (`521` evaluated target-date pairs per model).
- **Multi-Horizon Evaluation:** Metrics (`MAE`, `RMSE`, masked `MAPE`, `sMAPE`, `WAPE`) are stratified into Short-Term (`1–7` days), Medium-Term (`8–14` days), and Extended (`15–30` days) bands.

### 4.4 Scale-Invariant Target Formulation & Model Specifications
Because `HHS_Care` shifted from `11,516` (2023) to `2,000–2,500` (2025), raw tree models trained on 2023–2024 levels cannot extrapolate below training minimums or avoid oversized child-count deltas. We solved this via **dimensionless relative targets** with exponential recency weighting ($w_i = \exp(-\Delta t_i / \tau)$, $\tau=240\text{d}$ for Care Load, $150\text{d}$ for Discharges):
- **Care Load ML Target:** Relative change $\tilde{y}_{t,h} = (y_{t+h} - y_t) / y_t$, reconstructed as $\hat{y}_{t+h} = y_t (1 + \hat{\tilde{y}}_{t,h})$.
- **Discharges ML Target:** Relative deviation from 14-day rolling mean $\tilde{d}_{t,h} = (d_{t+h} - \text{MA}_{14,t}) / \max(\text{MA}_{14,t}, 10)$, eliminating zero-floor log Jensen bias.

Six models span three paradigms:
1. **Naive Persistence** (Baseline): $\hat{y}_{t+h} = y_t$.
2. **Moving Average (7D)** (Baseline): $\hat{y}_{t+h} = \frac{1}{7}\sum_{k=0}^{6} y_{t-k}$.
3. **Exponential Smoothing (ETS / Holt-Winters)** (Statistical): Damped additive trend for `hhs_care`; damped additive trend + multiplicative weekly seasonality (`period=7`) for `discharges`.
4. **SARIMA** (Statistical): `SARIMAX(1,1,1)(1,0,0)[7]` for `hhs_care`; `SARIMAX(1,0,1)(1,0,1)[7]` with constant trend for `discharges`.
5. **Random Forest Regressor** (ML): `100` trees, `max_depth=7`, `min_samples_leaf=5`, `max_features=0.6`, multi-output across key horizon nodes `[1, 3, 7, 14, 21, 30]`.
6. **Gradient Boosting Regressor** (ML): `75` boosted trees per horizon node, `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`.

### 4.5 Conformal Uncertainty & KPI Definitions
- **Conformal Prediction Intervals (80% & 95%):** Computed per horizon step $h$ using empirical out-of-sample residual quantiles $|e_h|$ pooled across $[h-2, h+2]$ with monotonic $\sigma_h$ envelope enforcement.
- **Forecast Accuracy (%):** $\max(0, 100 - \text{MAPE})$ (supplemented by `100 - WAPE` for low-count discharge flows).
- **Surge Lead Time (days):** Mean advance warning days before observed surge episodes ($\ge +3.0\%$ 14D Care Load growth or $\ge 1.25\times$ 21D median Discharges).
- **Capacity Breach Probability (%):** $P(Y_{t+h} > C) = 1 - \Phi\big((C - \hat{y}_{t+h}) / \sigma_h\big)$ against shelter capacity $C$.
- **Forecast Stability Index (FSI, 0–100):** $100 / (1 + \text{CV}(\text{MAE}_{\text{origin}}))$ measuring error consistency across rolling origins.
- **Long-Term Reliability (%):** Accuracy retention ratio from `1–7D` to `15–30D`, bounded in $[0, 100]\%$.

---

## 5. Empirical Results & Model Comparison

### 5.1 Care Load Forecasting (`Children in HHS Care`)

| Model | Family | Overall MAE | Overall RMSE | MAPE | 1–7D MAE | 8–14D MAE | 15–30D MAE | Accuracy | Lead Time | Stability (FSI) | Long-Term |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SARIMA** | Statistical | **58.04** | **82.75** | **2.63%** | 15.44 | 38.21 | **85.87** | **97.37%** | 19.0d | 59.6 | **96.8%** |
| **Random Forest** | ML | 69.53 | 114.93 | 3.17% | 17.85 | 43.91 | 104.01 | 96.83% | **27.6d** | 51.5 | 96.1% |
| **Gradient Boosting** | ML | 70.13 | 119.90 | 3.23% | **13.76** | **34.27** | 111.31 | 96.77% | 26.2d | 51.9 | 95.6% |
| **ETS (Holt-Winters)** | Statistical | 71.40 | 94.18 | 3.24% | 18.71 | 50.93 | 104.02 | 96.76% | 5.2d | **65.5** | 96.1% |
| **Naive Persistence** | Baseline | 84.67 | 111.97 | 3.87% | 27.58 | 63.37 | 119.60 | 96.13% | 0.0d | 61.9 | 95.8% |
| **Moving Average (7D)** | Baseline | 98.53 | 126.23 | 4.50% | 42.20 | 77.97 | 132.80 | 95.50% | 0.0d | 62.2 | 95.8% |

**Key Finding:** Statistical and ML models consistently beat baselines across every horizon. Crucially, **Gradient Boosting dominates short-to-medium tactical horizons (`1–7D MAE = 13.76`, `8–14D MAE = 34.27`)** by leveraging 7D/14D care-load momentum (`30.8%` combined importance) and CBP custody signals, cutting 1–7D error in half relative to Naive (`27.58`) and by 67% vs 7D Moving Average (`42.20`). At extended horizons (`15–30D`), **SARIMA** achieves unmatched error discipline (`MAE = 85.87`, `RMSE = 108.04`) whereas tree models reflect multi-year December-to-January seasonal drawdown priors (`month` importance `16.8%`).

### 5.2 Discharge Demand Forecasting (`Children Discharged from HHS Care`)

| Model | Family | Overall MAE | Overall RMSE | MAPE | sMAPE | WAPE | 1–7D MAE | 8–14D MAE | 15–30D MAE | Lead Time | Stability | Long-Term |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **SARIMA** | Statistical | **4.50** | **6.04** | **40.95%** | 40.56% | **34.60%** | **4.27** | **3.97** | **4.85** | 15.9d | 69.9 | **92.4%** |
| **Moving Average (7D)** | Baseline | 5.15 | 6.86 | 55.36% | **39.78%** | 39.55% | 4.83 | 4.71 | 5.49 | 15.1d | 70.2 | 90.8% |
| **Gradient Boosting** | ML | 5.73 | 7.64 | 62.75% | 44.45% | 44.04% | 4.98 | 5.43 | 6.20 | 20.8d | **71.6** | 83.7% |
| **Random Forest** | ML | 6.13 | 8.25 | 64.02% | 49.62% | 47.11% | 5.09 | 6.01 | 6.65 | 18.9d | 66.3 | 79.2% |
| **ETS (Holt-Winters)** | Statistical | 6.30 | 8.72 | 77.86% | 43.92% | 48.38% | 5.75 | 5.78 | 6.77 | **26.0d** | 64.1 | 84.5% |
| **Naive Persistence** | Baseline | 6.31 | 8.56 | 70.94% | 44.58% | 48.44% | 5.93 | 5.68 | 6.76 | 22.7d | 61.6 | 86.9% |

**Key Finding:** **SARIMA(1,0,1)(1,0,1)[7]** outperforms all competitors across every horizon bucket (`MAE = 4.50`, `WAPE = 34.60%`, `WAPE Accuracy = 65.40%`). Note that percentage MAPE appears numerically elevated (`40.95%`) due to the late-2025 low-volume regime (`mean 13` discharges/day in holdout, where single-child discrepancies on 2–4 child days inflate relative percentages); WAPE and MAE provide faithful operational error scale. Conversely, multiplicative ETS suffers periodic Sunday spikes (`h = 4, 11, 18, 25`) when multiplying historical release amplitudes across lower 2025 baselines.

### 5.3 Live 30-Day Forward Projection & Stress-Test Scenarios (`2025-12-22` to `2026-01-20`)
Starting from the December 21, 2025 observed baseline (`HHS Care = 2,484`, `7D Transfer Rate = 9.86/day`, `7D Discharge Rate = 12.29/day`), evaluated against a working capacity threshold of **`2,600` beds**:

| Policy Scenario | End-of-Horizon Care Load | 30D Peak Care Load | Peak Breach Prob (vs 2,600) | Days Over Threshold | Operational Action |
|---|---:|---:|---:|---:|---|
| **Baseline (SARIMA Trajectory)** | 2,506.7 | 2,506.9 | 24.7% | 0 / 30 | Standard monitoring |
| **Border Intake Surge (+30% Transfers)** | 2,595.5 | 2,595.5 | 48.7% | 0 / 30 | Pre-stage overflow beds & vetting |
| **Severe Humanitarian Surge (+60% Transfers)** | 2,684.2 | 2,684.2 | **73.2%** | **14 / 30** | Activate surge shelters & staff |
| **Placement Bottleneck (-25% Discharges)** | 2,576.6 | 2,576.6 | 43.2% | 0 / 30 | Expedite background checks |
| **Accelerated Placement (+25% Discharges)** | **2,436.9** | 2,484.5 | **11.6%** | 0 / 30 | Cuts breach risk by >50% |

---

## 6. Strategic Recommendations for HHS & ORR Planners

1. **Adopt a Horizon-Stratified Dual-Model Architecture:** Deploy **Gradient Boosting** for `1–14` day tactical medical staffing and intake scheduling (`MAE 13.76–34.27`), paired with **SARIMA** for `15–30` day shelter capacity procurement (`MAE 85.87`) and daily discharge projections (`MAE 4.50`).
2. **Trigger Surge Protocols on Breach Probability, Not Raw Headcount:** Replace reactive point-headcount thresholds with conformal **Capacity Breach Probability tiers** (`Watch` at `>= 20%`, `Critical Action` at `>= 50%`), leveraging `19–27` days of empirical surge lead time to contract temporary beds before crowding occurs.
3. **Monitor CBP Custody Backlog as a Leading Indicator:** Because `CBP Custody` correlates at `r = 0.925` with incoming HHS transfers, sustained rises in CBP holding counts provide immediate multi-day advance notice prior to HHS intake surges.
4. **Target Weekend/Tuesday Placement Bottlenecks:** Increasing sponsor placement throughput by `+25%` (`~3 additional placements/day` in late-2025 scale) lowers 30-day breach probability from `24.7%` to `11.6%`, proving placement acceleration is as effective as emergency bed expansion.
5. **Transition Reporting to 7-Day Continuity:** Publishing Friday/Saturday operational counts—or annotating Monday/Sunday adjustments separately—would eliminate the `33.02%` weekend gap and reduce multi-day stock-flow ambiguity.

---

## 7. Conclusion

This study elevates the HHS UAC daily dataset from retrospective descriptive logs into an operational, uncertainty-aware predictive intelligence suite. By combining rigorous daily continuity restoration, causal flow-pressure feature engineering, strict walk-forward validation across 521 observed holdout points, calibrated conformal intervals, and an interactive Streamlit decision platform, HHS planners gain quantifiable foresight—anticipating care load surges weeks in advance and safeguarding child-welfare capacity through proactive, data-driven planning.
