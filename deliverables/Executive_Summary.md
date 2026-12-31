# Executive Summary: Predictive Forecasting of UAC Care Load & Placement Demand

**Prepared for:** U.S. Department of Health and Human Services (HHS) / Office of Refugee Resettlement (ORR) Stakeholders & Unified Mentor  
**Analysis Window:** January 12, 2023 – December 21, 2025 (`720` official reporting days across `1,075` calendar days)  
**Current Baseline (`2025-12-21`):** `2,484` Children in HHS Care · `14` Daily Discharges · `11` Daily Transfers from CBP

---

## 1. Executive Mandate & Why Predictive Intelligence Matters

The Unaccompanied Alien Children (UAC) Program manages fluctuating intake inflows from U.S. Customs and Border Protection (CBP) alongside daily sponsor discharges. Historically, descriptive reporting tracked shelter populations *after* surges occurred—contributing to delayed shelter activations, caseworker burnout, and extended lengths of stay.

We built and validated a **30-day predictive forecasting & early-warning system** delivering:
- **Future Care Load Projections (`1–30` days)** with calibrated `80%` and `95%` confidence intervals.
- **Daily Sponsor Discharge Demand Forecasts** capturing weekly administrative release rhythms.
- **Proactive Risk Triggers (`Capacity Breach Probability` & `Surge Lead Time`)** plus interactive policy stress-testing in a live Streamlit web application.

---

## 2. Key Historical & Operational Findings

1. **Structural Regime Shifts Require Adaptive Models:** Across 2023–2025, HHS care load shifted across three distinct regimes—averaging **8,646** children in 2023 (peak **11,516**), **7,043** in 2024, and **2,543** in 2025 (trough **1,972** in August 2025, followed by a Q4 climb to **2,484** by December 21, 2025).
2. **Upstream CBP Custody Predicts HHS Intake (`r = 0.925`):** Children held in CBP custody strongly lead incoming transfers into HHS care, giving planners an actionable early-warning pipeline signal.
3. **Reporting Cadence Creates Weekend Blind Spots (`33.02%` Missing Days):** Official HHS reports cover Sunday–Thursday (`99%+` of Fridays and `100%` of Saturdays are unreported), causing average Sunday reported stock shifts of `-150.2` children during 2023–2024 due to unrecorded weekend exits. Strict observed-day validation ensures zero artificial metric inflation.

---

## 3. Verified Model Performance (Walk-Forward Validation: May–Dec 2025)

Evaluated strictly on **521 observed holdout points** across **27 rolling forecast origins** (`1–30` days ahead):

| Operational Task | Recommended Model | Key Accuracy Metrics | Operational Advantage |
|---|---|---|---|
| **Short-Term Care Load (`1–14D`)** | **Gradient Boosting** | **1–7D MAE: 13.76** · **8–14D MAE: 34.27** · Lead Time: **26.2 days** | Cuts 1-week forecast error by **50%** vs Naïve baseline (`27.58`). |
| **Extended Care Load (`15–30D`)** | **SARIMA** | **30D Overall MAE: 58.04** · **Accuracy: 97.37%** · Retention: **96.8%** | Tightest 30-day error discipline (`RMSE 82.75`) for bed procurement. |
| **Discharge Demand (`1–30D`)** | **SARIMA** | **MAE: 4.50** · **WAPE: 34.60%** · Stability: **69.9 / 100** | Captures `6.21%` weekly Sunday/Thursday placement cycle cleanly. |

---

## 4. Forward Risk Outlook & Stress-Test Scenarios (`Dec 22, 2025 – Jan 20, 2026`)

Evaluated against an operational planning threshold of **`2,600` beds** (`+4.7%` above the `2,484` Dec 21 load):

- **Baseline Trajectory (`SARIMA`):** Reaches **`2,507`** (`95% CI: 2,219–2,794`) with **`24.7%`** peak breach probability (`0` expected days over threshold).
- **Border Intake Surge (`+30%` Transfers):** Care load climbs to **`2,596`** (`48.7%` peak breach risk—requiring pre-staged overflow capacity).
- **Severe Humanitarian Surge (`+60%` Transfers):** Care load breaches threshold to **`2,684`** (`73.2%` peak breach probability; **`14` days over capacity**).
- **Placement Bottleneck (`-25%` Discharges):** Care load rises to **`2,577`** (`43.2%` breach risk) even without border arrival growth.
- **Accelerated Sponsor Placement (`+25%` Discharges):** Care load declines to **`2,437`**, slashing breach risk in half to **`11.6%`**.

---

## 5. Priority Action Plan for Government Stakeholders

1. **Adopt Tiered Early-Warning Triggers:** Transition from fixed headcount alarms to probabilistic triggers—initiating caseworker overtime and overflow shelter contracting at **`20%` Breach Probability (Watch)** and full surge activation at **`50%` (Critical)**.
2. **Pair Tactical ML with Strategic SARIMA:** Use **Gradient Boosting** for 1–2 week staffing rosters and **SARIMA** for 30-day shelter contracting and sponsor discharge scheduling.
3. **Invest in Placement Throughput:** Modest increases in discharge velocity (`+25%`, or ~3 additional placements/day at late-2025 scale) offset moderate border intake spikes and cut capacity breach probability by over 50%.
4. **Institutionalize Daily 7-Day Reporting:** Closing Friday/Saturday reporting gaps removes weekend visibility blind spots and strengthens short-term intake–exit balance tracking.
