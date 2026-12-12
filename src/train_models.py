"""Step 3: choose settings on the training years, then forecast the test period."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from data_preparation import OUTPUT, TARGET
from forecasting import (PARAM_GRIDS, RANDOM_STATE, SEED_MODELS, baseline_forecast,
                         build_features, clean_params, make_model, mase_scale, metrics,
                         rolling_ml, stat_forecast)

TRAIN_END = "2013-12-01"
TEST_INDEX = pd.date_range("2014-01-01", "2015-08-01", freq="MS")
VALID_TRAIN_END = "2010-12-01"            # settings for model selection use data up to here only
VALID_INDEX = pd.date_range("2011-01-01", "2013-12-01", freq="MS")
HORIZONS = (1, 3, 6)
BASELINES = ["Naive", "Seasonal naive", "Moving average (3)", "Moving average (12)"]


def load_frame():
    return pd.read_csv(OUTPUT / "monthly_demand.csv", index_col=0, parse_dates=True)


def tune(frame, horizon=1, log_target=True, train_end=TRAIN_END, n_splits=5):
    """Grid search with expanding-window cross-validation on data up to train_end."""
    X, y = build_features(frame, TARGET, horizon)
    X, y = X[X.index <= train_end], y[y.index <= train_end]
    splitter = TimeSeriesSplit(n_splits=n_splits, test_size=6)
    best, tables = {}, []
    for name in SEED_MODELS:
        search = GridSearchCV(make_model(name, None, log_target), PARAM_GRIDS[name],
                              cv=splitter, scoring="neg_mean_absolute_error", n_jobs=1)
        search.fit(X, y)
        best[name] = {"params": clean_params(search.best_params_),
                      "cv_mae": float(-search.best_score_)}
        table = pd.DataFrame(search.cv_results_)
        table["model"] = name
        tables.append(table[["model", "params", "mean_test_score", "std_test_score"]])
    return best, pd.concat(tables)


def choose_transform(frame):
    """Compare training on the raw target with training on log1p(target)."""
    rows = []
    for log_target in (False, True):
        best, _ = tune(frame, 1, log_target)
        for name, info in best.items():
            rows.append({"target": "log1p" if log_target else "raw", "model": name,
                         "cv_mae": info["cv_mae"]})
    table = pd.DataFrame(rows)
    means = table.groupby("target")["cv_mae"].mean()
    return table, means.idxmin() == "log1p"


def evaluate(frame, best, log_target, horizon, index=TEST_INDEX):
    """Forecast every month in `index` with every model at the given horizon."""
    y = frame[TARGET]
    preds = {name: baseline_forecast(name, y, horizon)[index] for name in BASELINES}
    for name in ("Holt-Winters", "SARIMA"):
        preds[name] = stat_forecast(name, y, index, horizon)
    for name in SEED_MODELS:
        preds[name] = rolling_ml(frame, TARGET, horizon, index, name,
                                 best[name]["params"], log_target=log_target)
    table = pd.DataFrame(preds)
    table["Ensemble (Ridge+GB+HW)"] = table[["Ridge", "Gradient Boosting", "Holt-Winters"]].mean(axis=1)
    table.insert(0, "Actual", y[index])
    return table


def main():
    frame = load_frame()
    transform_table, use_log = choose_transform(frame)
    transform_table.to_csv(OUTPUT / "transform_experiment.csv", index=False)
    print(transform_table.round(3).to_string(), "-> log target:", use_log)
    best, tuning = tune(frame, 1, use_log)
    tuning.to_csv(OUTPUT / "tuning_results.csv", index=False)
    (OUTPUT / "best_params.json").write_text(json.dumps(
        {"log_target": use_log, "models": best}, indent=2, default=str))
    # Model selection: settings tuned on 2008-2010 only, models judged on 2011-2013
    early_best, _ = tune(frame, 1, use_log, VALID_TRAIN_END, n_splits=4)
    valid = evaluate(frame, early_best, use_log, 1, VALID_INDEX)
    valid.round(4).to_csv(OUTPUT / "validation_predictions_h1.csv")
    valid_scale = mase_scale(frame[TARGET][:VALID_TRAIN_END])
    valid_rows = [{"model": name, **metrics(valid["Actual"], valid[name], valid_scale)}
                  for name in valid.columns[1:]]
    pd.DataFrame(valid_rows).round(4).to_csv(OUTPUT / "validation_metrics.csv", index=False)
    (OUTPUT / "validation_params.json").write_text(json.dumps(early_best, indent=2, default=str))
    scale = mase_scale(frame[TARGET][:TRAIN_END])
    rows = []
    for horizon in HORIZONS:
        preds = evaluate(frame, best, use_log, horizon)
        preds.round(4).to_csv(OUTPUT / f"predictions_h{horizon}.csv")
        for name in preds.columns[1:]:
            rows.append({"horizon": horizon, "model": name,
                         **metrics(preds["Actual"], preds[name], scale)})
        print(f"horizon {horizon} done")
    result = pd.DataFrame(rows)
    result.round(4).to_csv(OUTPUT / "metrics_all.csv", index=False)
    print(result[result.horizon == 1].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
