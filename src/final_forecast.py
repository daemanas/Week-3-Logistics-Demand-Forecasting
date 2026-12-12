"""Step 5: refit on all data and forecast the next six months with honest intervals."""
import json

import numpy as np
import pandas as pd

from data_preparation import OUTPUT, TARGET
from experiments import PARAMS
from forecasting import baseline_forecast, build_features, make_model, rolling_ml
from train_models import load_frame

HORIZONS = range(1, 7)
BACKTEST = pd.date_range("2011-01-01", "2015-08-01", freq="MS")
LEARNERS = ["Decision Tree", "Random Forest"]          # top-3 on validation, with Moving average (12)


def ensemble_backtest(frame, horizon):
    """Rolling-origin forecasts of the three-model ensemble for one horizon."""
    y = frame[TARGET]
    parts = [rolling_ml(frame, TARGET, horizon, BACKTEST, name, PARAMS[name], log_target=False)
             for name in LEARNERS]
    parts.append(baseline_forecast("Moving average (12)", y, horizon)[BACKTEST])
    return pd.concat(parts, axis=1).mean(axis=1)


def future_forecast(frame, horizon):
    """Train on every known month and forecast the month `horizon` steps after the data ends."""
    last = frame.index[-1]
    target_month = last + pd.DateOffset(months=horizon)
    extended = frame.reindex(pd.date_range(frame.index[0], target_month, freq="MS"))
    X, y = build_features(extended, TARGET, horizon)
    known = y.notna()
    out = {}
    for name in LEARNERS:
        model = make_model(name, PARAMS[name], False).fit(X[known], y[known])
        out[name] = float(model.predict(X.loc[[target_month]])[0])
    out["Moving average (12)"] = float(
        baseline_forecast("Moving average (12)", extended[TARGET], horizon)[target_month])
    out["Ensemble"] = float(np.mean(list(out.values())))
    return target_month, out


def main():
    frame = load_frame()
    y = frame[TARGET]
    rows, calib = [], []
    for h in HORIZONS:
        pred = ensemble_backtest(frame, h)
        ratio = np.log(y[BACKTEST] / pred)
        early, late = ratio[ratio.index <= "2013-12-01"], ratio[ratio.index > "2013-12-01"]
        q10, q90 = np.percentile(early, [10, 90])
        lower, upper = pred[late.index] * np.exp(q10), pred[late.index] * np.exp(q90)
        inside = ((y[late.index] >= lower) & (y[late.index] <= upper)).mean()
        a10, a90 = np.percentile(ratio, [10, 90])        # all 56 months, used for the forecast
        month, forecast = future_forecast(frame, h)
        point = forecast["Ensemble"]
        rows.append({"horizon": h, "month": month.date().isoformat(), **forecast,
                     "lower_80": point * np.exp(a10), "upper_80": point * np.exp(a90)})
        calib.append({"horizon": h, "coverage_test_%": inside * 100,
                      "mae_backtest": float((y[BACKTEST] - pred).abs().mean()),
                      "q10": float(a10), "q90": float(a90)})
        print("horizon", h, "done")
    forecast = pd.DataFrame(rows)
    forecast.round(3).to_csv(OUTPUT / "future_forecast.csv", index=False)
    pd.DataFrame(calib).round(3).to_csv(OUTPUT / "interval_calibration.csv", index=False)
    print(forecast.round(2).to_string(index=False))
    print(pd.DataFrame(calib).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
