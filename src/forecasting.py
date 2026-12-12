"""Core library: feature engineering, models, rolling-origin evaluation and metrics."""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
RANDOM_STATE = 42
ALL_GROUPS = ["lags", "rolling", "calendar", "trend", "activity", "pipeline"]
DEFAULT_GROUPS = ["lags", "rolling", "calendar", "trend", "activity"]
SEED_MODELS = ["Ridge", "Decision Tree", "Random Forest", "Gradient Boosting"]


# ---------------------------------------------------------------- features
def build_features(frame, target, horizon, groups=DEFAULT_GROUPS):
    """Feature table for forecasting `horizon` months ahead.

    Every feature uses only information from `horizon` months earlier or before, so
    a row can be computed at the time the forecast has to be made (no leakage).
    """
    y = frame[target]
    past = y.shift(horizon)                       # latest value known at forecast time
    X = pd.DataFrame(index=frame.index)
    if "lags" in groups:
        for lag in sorted({horizon, horizon + 1, horizon + 2, horizon + 5, 12}):
            if lag >= horizon:
                X[f"lag_{lag}"] = y.shift(lag)
    if "rolling" in groups:
        for window in (3, 6, 12):
            X[f"roll_mean_{window}"] = past.rolling(window).mean()
        X["roll_std_3"] = past.rolling(3).std()
        X["ratio_to_year_mean"] = past / past.rolling(12).mean()
    if "calendar" in groups:
        month = frame.index.month
        X["month_sin"] = np.sin(2 * np.pi * month / 12)
        X["month_cos"] = np.cos(2 * np.pi * month / 12)
        X["is_december"] = (month == 12).astype(int)
        X["quarter"] = frame.index.quarter
    if "trend" in groups:
        X["time_index"] = np.arange(len(frame))
    if "activity" in groups:
        X["lines_lag"] = frame["lines"].shift(horizon)
        X["avg_line_value_lag"] = frame["avg_line_value_k"].shift(horizon)
    if "pipeline" in groups:
        X["quoted_value_lag"] = frame["pq_value_musd"].shift(horizon)
        X["quoted_value_roll3"] = frame["pq_value_musd"].shift(horizon).rolling(3).mean()
        X["po_value_lag"] = frame["po_value_musd"].shift(horizon)
    valid = X.notna().all(axis=1)
    return X[valid], y[valid]


# ---------------------------------------------------------------- models
def make_model(name, params=None, log_target=True):
    """Return an unfitted scikit-learn model (optionally trained on log1p of the target)."""
    p = dict(params or {})
    if name == "Ridge":
        core = make_pipeline(StandardScaler(), Ridge(**{"alpha": 1.0, **p}))
    elif name == "Decision Tree":
        core = DecisionTreeRegressor(random_state=RANDOM_STATE, **{"max_depth": 3, **p})
    elif name == "Random Forest":
        core = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1,
                                     **{"n_estimators": 200, "min_samples_leaf": 2, **p})
    elif name == "Gradient Boosting":
        core = GradientBoostingRegressor(random_state=RANDOM_STATE,
                                         **{"n_estimators": 150, "learning_rate": 0.05,
                                            "max_depth": 2, "subsample": 0.8, **p})
    else:
        raise ValueError(name)
    # The wrapper is always used so that parameter names are identical for both options.
    if log_target:
        return TransformedTargetRegressor(regressor=core, func=np.log1p, inverse_func=np.expm1)
    return TransformedTargetRegressor(regressor=core)


PARAM_GRIDS = {
    "Ridge": {"regressor__ridge__alpha": [0.1, 1, 3, 10, 30, 100]},
    "Decision Tree": {"regressor__max_depth": [2, 3, 4, 6],
                      "regressor__min_samples_leaf": [2, 4, 8]},
    "Random Forest": {"regressor__max_depth": [3, 5, None],
                      "regressor__min_samples_leaf": [1, 3, 5],
                      "regressor__max_features": [0.5, 1.0]},
    "Gradient Boosting": {"regressor__n_estimators": [100, 200, 400],
                          "regressor__learning_rate": [0.03, 0.1],
                          "regressor__max_depth": [2, 3],
                          "regressor__subsample": [0.7, 1.0]},
}


def clean_params(params):
    """Drop the 'regressor__' / 'ridge__' prefixes added by the grid search."""
    return {k.replace("regressor__", "").replace("ridge__", ""): v for k, v in params.items()}


# ---------------------------------------------------------------- baselines and statistical models
def baseline_forecast(name, y, horizon):
    """Forecasts for every month using only data available `horizon` months earlier."""
    past = y.shift(horizon)
    if name == "Naive":
        return past
    if name == "Seasonal naive":
        return y.shift(12)
    if name == "Moving average (3)":
        return past.rolling(3).mean()
    if name == "Moving average (12)":
        return past.rolling(12).mean()
    raise ValueError(name)


def stat_forecast(name, y, test_index, horizon):
    """Refit a statistical model at every forecast origin and forecast `horizon` steps."""
    out = {}
    for t in test_index:
        history = np.log(y[y.index <= t - pd.DateOffset(months=horizon)])
        history.index = pd.DatetimeIndex(history.index, freq="MS")
        try:
            if name == "Holt-Winters":
                fit = ExponentialSmoothing(history, trend="add", damped_trend=True,
                                           seasonal="add", seasonal_periods=12).fit()
                out[t] = float(np.exp(fit.forecast(horizon).iloc[-1]))
            else:   # SARIMA
                fit = SARIMAX(history, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
                              enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
                out[t] = float(np.exp(fit.forecast(horizon).iloc[-1]))
        except Exception:
            out[t] = np.nan
    return pd.Series(out)


# ---------------------------------------------------------------- rolling-origin evaluation
def rolling_ml(frame, target, horizon, test_index, name, params, groups=DEFAULT_GROUPS,
               log_target=True, relative=False):
    """Expanding-window evaluation: refit the model before every forecast.

    A row dated s is usable for training at forecast origin T only if s <= T,
    because its target is already known then. T = forecast month - horizon.
    """
    X, y = build_features(frame, target, horizon, groups)
    # relative=True: learn demand / (mean of the last 12 known months), then scale back
    base = frame[target].shift(horizon).rolling(12).mean().reindex(X.index) if relative else None
    goal = y / base if relative else y
    preds = {}
    for t in test_index:
        usable = X.index <= t - pd.DateOffset(months=horizon)
        model = make_model(name, params, log_target and not relative)
        model.fit(X[usable], goal[usable])
        value = float(model.predict(X.loc[[t]])[0])
        preds[t] = value * base[t] if relative else value
    return pd.Series(preds)


# ---------------------------------------------------------------- metrics
def mase_scale(y_train):
    """In-sample mean absolute error of the seasonal naive forecast (the MASE denominator)."""
    return float((y_train - y_train.shift(12)).abs().dropna().mean())


def metrics(actual, predicted, scale):
    """MAE, RMSE, MAPE, sMAPE, MASE, R2 and bias for one set of forecasts."""
    ok = predicted.notna() & actual.notna()
    a, p = actual[ok].astype(float), predicted[ok].astype(float)
    e = a - p
    ss_res, ss_tot = float((e ** 2).sum()), float(((a - a.mean()) ** 2).sum())
    return {"n": int(ok.sum()), "MAE": float(e.abs().mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "MAPE_%": float((e.abs() / a).mean() * 100),
            "sMAPE_%": float((2 * e.abs() / (a.abs() + p.abs())).mean() * 100),
            "MASE": float(e.abs().mean() / scale), "R2": 1 - ss_res / ss_tot,
            "Bias": float((p - a).mean())}
