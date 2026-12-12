# Week 3: Predictive Modeling for Demand Forecasting in Logistics

YUVA Intern, Logistics Data Science Analyst Internship. Author: Daem Anas.

## Overview
Forecast monthly delivered order value (USD million) of a real logistics programme, 1, 3 and 6 months ahead, and compare twelve methods with time-ordered validation.

## Dataset
USAID Supply Chain Shipment Pricing Data (https://data.usaid.gov/d/a3rc-nmf6), cleaned in Week 1 (`Week-1-Logistics-Data-Cleaning`). Aggregated to 104 months, January 2007 to August 2015. The cleaned CSV is not committed because the source page lists a NoDerivatives licence; the scripts recreate the series.

## Setup
```bash
pip install -r requirements.txt
```
Keep the Week 1 project in the folder next to this one (or copy its `output/cleaned_logistics_data.csv` into `dataset/`).

## Run (in order)
```bash
python src/data_preparation.py   # monthly series and audit
python src/train_models.py       # tuning, validation, test (about 2 minutes)
python src/experiments.py        # significance, ablation, robustness (about 2 minutes)
python src/final_forecast.py     # six-month forecast and intervals
python src/plots.py              # 20 figures
python src/generate_report.py    # Word report
```

## Method
- Features use only data available h months before the forecast month (no leakage).
- Models: naive, seasonal naive, moving averages, Holt-Winters, SARIMA, Ridge, decision tree, random forest, gradient boosting, ensemble.
- Rolling-origin evaluation; selection on 2011-2013, final test on 2014 to August 2015.
- Metrics: MAE, RMSE, MAPE, sMAPE, MASE, R-squared, bias; bootstrap intervals.

## Main results (one month ahead, test months)
| Model | MAE (USD M) |
|---|---|
| Moving average (12) | 6.99 |
| Top-3 validation ensemble | 7.41 |
| Ridge | 7.55 |
| Random Forest | 7.67 |
| Decision Tree (selected on validation) | 7.76 |
| SARIMA | 9.64 |

- No learned model is statistically better than the 12-month moving average.
- Trend strength 0.55; no significant seasonality (p = 0.26).
- 80% intervals covered 65% of test months.
- Quarterly totals have about a third lower percentage error than monthly figures.

## Structure
`dataset/`, `src/`, `figures/`, `output/`, `reports/`
