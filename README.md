# DemandIQ – Demand Forecasting & Planning Control Tower

Celeris Automobili Industrial · MKS AI/ML Hackathon Phase 2

Cleans a messy ERP sales extract, separates data errors from real business events, forecasts **unconstrained monthly demand** for every row of `test.csv` (2026-11 → 2028-05), and serves an interactive Streamlit control tower.

## Setup and run

```bash
pip install -r requirements.txt
# put the 7 hackathon CSVs in data/raw/
python run_pipeline.py            # ~5 min: clean → backtest → train → forecast → validate → insights
streamlit run dashboard/app.py    # opens the dashboard in the browser
```

Submission file: `outputs/submissions/submission.csv` (58,219 rows, columns `Date, SKU_ID, Region, Units_Sold_Forecast`). The pipeline stops with an error if the file has missing, duplicate, negative or mismatched rows.

## Project structure

```
src/config.py      paths and constants
src/clean.py       cleaning, stockout correction, anomaly detection, data-quality report
src/forecast.py    features, 2 baselines, LightGBM, rolling backtest, business rules, PMI what-if, submission
src/insights.py    reliability labels, forecast reason codes, planner exceptions, macro lead/lag
run_pipeline.py    one command for everything
dashboard/app.py   Streamlit app (reads only pipeline outputs)
outputs/reports/   data_quality_report.csv, data_quality_summary.json, anomaly_register.csv,
                   backtest_overall.csv, backtest_by_dimension.csv, feature_importance.csv
outputs/forecasts/ forecast_detailed.csv (P10/P50/P90, baselines, raw vs adjusted, reason)
```

## 1. Cleaning: errors we fixed (with evidence)

| Problem | Rows | Evidence → action |
|---|---|---|
| Duplicate Record_ID | 3,682 | Keep latest Load_Timestamp (rule 2) |
| Non-standard dates | 9,821 | 7 formats parsed to YYYY-MM |
| Year 2062 | 30 | Year column and load time both say 2026 → 2026 |
| Region / channel / SKU spellings | 30 / 17 / 2,659 → 6 / 4 / 601 | Explicit mapping; `"NA"` = North America (pandas would read it as blank) |
| Missing Region | 737 | 665 recovered where SKU+Customer+Channel point to one region; 72 removed |
| Units `"-"` | 217 | Revenue is 0 on all of them → 0 |
| Negative units | 490 | Same size as normal orders → sign error, flipped |
| Blank units | 3,326 | 2,942 recovered as Revenue ÷ Price |
| Units ×10 / ×100 | 368 | Units × Price is exactly 10× or 100× Revenue → Revenue ÷ Price |
| Price ×100 | 614 | Cents typed as dollars |
| Price ×0.86–0.89, Europe only | 498 | EUR entered as USD (currency error) |
| Price ×10, India only | 385 | Scale error |
| Price 0 on a sale | 745 | Filled from SKU-year price |
| Macro: PMI 4.79, YoY as fraction, duplicate 2022-06 | 14 | ×10, ×100, averaged |

Prices follow rule 4 (one USD price per SKU per year). The 6% Jul–Dec 2022 surcharge from the events calendar is treated as **real**, not an error.

## 2. Real events we kept and modelled

- **Stockouts (5,799 months):** shipped units understate demand, so `Demand = Requested_Units` there (+95k units of hidden demand). Shipped matched Units_Sold in 99% of rows, which confirms the join.
- **December pre-buying** before the 1 January price rises → feature `prebuy_pct` (4.5% before 2027, 4.0% before 2028).
- **Middle East & Africa** opened 2022-01: no history before it is invented.
- **One-off orders:** kept in history, capped only in the training target so one bulk order doesn't teach the model to expect it every year.
- **Missing months** are left missing, not zero (rule 3).

Anomalies use a **per-series robust z-score** (median and MAD of non-zero months), not one global threshold, then each flag is matched to stockouts, price rises and the events calendar. The result is `anomaly_register.csv` with type, evidence, reason, action and review status.

## 3. Forecasting

**Direct multi-horizon global model.** Stand at an origin month, describe each series using only data up to that month (lags, 3/6/12-month means, same month last year, zero share, intermittency class, lifecycle age, months to EOL, price-rise features, macro indicators lagged 2 months because orders are booked 2–3 months ahead), and predict 1–19 months ahead. Training stacks many past origins. Because features never look past the origin, there is no leakage.

**Backtest:** rolling origin at 2023-10 and 2024-10, full 19-month horizon, scored on unconstrained demand.

| Model | WAPE | Bias |
|---|---|---|
| Seasonal naive (baseline 1) | 36.9% | −4.6% |
| 12-month moving average (baseline 2) | 49.8% | −3.8% |
| **LightGBM, Tweedie (selected)** | **29.6%** | **−3.4%** |
| LightGBM, median | 29.6% | −8.4% |

Tweedie was chosen over median: same WAPE, much lower bias. P10/P90 come from LightGBM quantile models.

## 4. Business rules after the model

- **EOL:** PTC-005, PMP-003, THM-001 are set to 0 after their EOL month (156 rows).
- **New SKUs** (PTC-029, PMP-020, THM-012): predecessor's forecast (demand migrates old → new) × a ramp-up curve measured from 132 past launches (month 1 ≈ 16% of mature demand, month 6 ≈ 79%).
- **Orion Driveline NA shutdown, Jul–Aug 2027:** ×0.24, from the closest past analogue (Nexon Europe plant stoppage 2023).
- P10 ≤ P50 ≤ P90 enforced. Forecasts are bottom-up, so totals add up across family, region and channel.

## 5. The decision layer (what makes DemandIQ different)

- **Demand reliability:** every historical month is labelled Reliable (237,591), Supply-constrained (5,799), Corrected error (361), Unusual but explained (49) or Needs review (314), with the reason.
- **Why this forecast?** every series gets plain-language reasons computed from data (growth vs last year, recurring peak month, EOL and successor, pre-buying, Orion shutdown, stockout history, wide range) and suggested planner actions. 996 of 3,068 series are flagged for attention and ranked by units at stake.
- **PMI what-if:** the trained model is re-run with PMI shifted −5 to +3 points. −3 points ≈ −4.4% demand over 19 months. Labelled as a scenario estimate.
- **Macro lead/lag heatmap:** Hydraulic Systems tracks PMI (r = 0.78), Brake & Safety tracks auto production (r = 0.71). Correlation, not causation.

## 6. Dashboard

Shared filters: family, SKU, region, channel, customer. Required views: Executive overview, Data health (with reliability), Demand explorer, Anomaly monitor, Forecast & accuracy. Optional views: Why this forecast? (exceptions + download), What-if & macro drivers, Lifecycle, Stockouts & lost sales.

See `DECISIONS.md` for every major choice with alternatives and evidence.

## Limitations

The stockout file is incomplete, so some hidden demand remains (e.g. the 2021–22 chip shortage in Electrical Assemblies). The Orion factor comes from one analogue event. MEA has the shortest history and the highest error (39.8% WAPE).

## Likely jury questions

- **Why a global model?** 3,000+ short, noisy series. One model learns shared patterns (seasonality, price-rise behaviour) across all of them; separate models per series would overfit.
- **Why LightGBM over Random Forest?** Gradient boosting usually wins on tabular data, handles missing values and categories natively, trains fast, and supports Tweedie and quantile losses.
- **Why Tweedie?** Demand is non-negative, has many zeros and a long right tail. Tweedie is designed for exactly that shape.
- **Leakage?** Every feature uses data up to the origin month only; the backtest repeats the real situation (forecast 19 months from a past month).
- **Stockouts?** In stockout months we used Requested_Units because the brief asks for unconstrained demand.
- **Errors vs events?** Errors have mechanical evidence (exact ×10/×100 ratios, currency ratio in one region, revenue = 0 on dashes). Events match the calendar, stockout file or a price rise. Anything else is flagged for review, not deleted.
- **New SKUs?** Predecessor's demand × ramp-up measured from 132 historical launches.
- **What is different about your solution?** It explains itself: every historical month says whether it can be trusted, and every forecast says why it looks the way it does and what a planner should do.
- **Is the what-if a prediction?** No. It re-runs the trained model with PMI changed, to show sensitivity. Other indicators are held fixed.
- **WAPE?** Total absolute error ÷ total actual demand. 30% means the forecast is off by 30 units per 100 units sold, weighted by volume.
