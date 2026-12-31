# Predictive Forecasting of Care Load & Placement Demand (HHS UAC Program)

End-to-end time-series & machine learning forecasting suite transforming U.S. Department of Health and Human Services (HHS) Unaccompanied Alien Children (UAC) operational records into proactive early-warning intelligence.

## Project Structure

- `data/HHS_Unaccompanied_Alien_Children_Program.csv` — Official HHS UAC dataset (`2023-01-12` to `2025-12-21`, 720 observed reports across 1,075 calendar days).
- `src/data_prep.py` — Data ingestion, cleaning, Sun–Thu reporting-cadence continuity handling (`is_observed` mask + time-aware interpolation), and STL seasonal decomposition.
- `src/features.py` — Strictly causal lag (`t-1`, `t-7`, `t-14`), 7D/14D rolling mean/variance, flow-based net pressure (`Transfers - Discharges`), and calendar/holiday features.
- `src/models.py` — Six forecasting models across Baseline (`Naive Persistence`, `Moving Average 7D`), Statistical (`ETS Holt-Winters`, `SARIMA`), and Machine Learning (`Random Forest`, `Gradient Boosting`), plus empirical conformal intervals and policy stress-testing.
- `src/evaluation.py` — Strict chronological 80/20 split, 27-origin walk-forward backtesting on observed dates, horizon-stratified error metrics (`MAE`, `RMSE`, `MAPE`, `sMAPE`, `WAPE`), and operational KPIs (`Forecast Accuracy %`, `Surge Lead Time`, `Capacity Breach Probability`, `Forecast Stability Index`, `Long-Term Reliability`).
- `src/pipeline.py` — End-to-end pipeline orchestrator persisting artifacts under `artifacts/`.
- `src/report_charts.py` & `src/build_pdfs.py` — Publication chart and PDF report generators.
- `app.py` — Interactive Streamlit web application featuring Care Load & Discharge forecasts, conformal uncertainty intervals, scenario stress-testing, walk-forward backtest explorer, STL decomposition, and report downloads.
- `deliverables/` — Technical `Research_Paper.md`/`.pdf` and government stakeholder `Executive_Summary.md`/`.pdf`.
- `tests/test_pipeline.py` — Automated verification suite.

## Quick Start

```powershell
# 1. Run full modeling & walk-forward evaluation pipeline
python -m src.pipeline

# 2. Generate publication charts and PDF deliverables
python -m src.build_pdfs

# 3. Launch the interactive Streamlit web application
streamlit run app.py

# 4. Run automated tests
pytest -v
```
