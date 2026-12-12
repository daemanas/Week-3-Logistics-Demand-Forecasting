"""Step 4: extra analysis - significance, ablation, stability, robustness, diagnostics."""
import json

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.tree import export_text
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf

from data_preparation import OUTPUT, TARGET, load_lines
from forecasting import (ALL_GROUPS, DEFAULT_GROUPS, SEED_MODELS, baseline_forecast,
                         build_features, make_model, mase_scale, metrics, rolling_ml,
                         stat_forecast)
from train_models import TEST_INDEX, TRAIN_END, VALID_INDEX, load_frame

RNG = np.random.default_rng(42)
BEST = json.loads((OUTPUT / "best_params.json").read_text())
PARAMS = {k: v["params"] for k, v in BEST["models"].items()}
LOG = BEST["log_target"]


def selected_model():
    """Pre-specified rule: the lowest mean absolute error on the 2011-2013 validation window."""
    valid = pd.read_csv(OUTPUT / "validation_metrics.csv").set_index("model")
    return valid["MAE"].idxmin()


def bootstrap_mae(errors, repeats=10000):
    """95% interval for a mean absolute error by resampling months."""
    draws = RNG.choice(errors, size=(repeats, len(errors)), replace=True).mean(axis=1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def significance(pred, valid):
    """Bootstrap intervals for MAE, and paired differences against two benchmarks."""
    rows = []
    actual = pred["Actual"]
    for name in pred.columns[1:]:
        err = (actual - pred[name]).abs().to_numpy()
        row = {"model": name, "MAE": err.mean(), "MAE_low": bootstrap_mae(err)[0],
               "MAE_high": bootstrap_mae(err)[1]}
        for bench in ("Moving average (12)", "Seasonal naive"):
            diff = err - (actual - pred[bench]).abs().to_numpy()      # negative = better
            lo, hi = np.percentile(RNG.choice(diff, size=(10000, len(diff))).mean(axis=1), [2.5, 97.5])
            row[f"diff_vs_{bench}"] = diff.mean()
            row[f"diff_low_{bench}"] = lo
            row[f"diff_high_{bench}"] = hi
            row[f"wins_vs_{bench}"] = int((diff < 0).sum())
        rows.append(row)
    return pd.DataFrame(rows)


def ablation(frame):
    """Remove one feature group at a time (and add the pipeline group) on the test months."""
    variants = {"All default groups": DEFAULT_GROUPS}
    for group in DEFAULT_GROUPS:
        variants[f"Without {group}"] = [g for g in DEFAULT_GROUPS if g != group]
    variants["Plus pipeline (quotes, POs)"] = ALL_GROUPS
    variants["Lags only"] = ["lags"]
    variants["Calendar + trend only"] = ["calendar", "trend"]
    y = frame[TARGET]
    rows = []
    for label, groups in variants.items():
        row = {"variant": label, "features": build_features(frame, TARGET, 1, groups)[0].shape[1]}
        for name in ("Ridge", "Decision Tree", "Random Forest"):
            p = rolling_ml(frame, TARGET, 1, TEST_INDEX, name, PARAMS[name], groups, LOG)
            row[name] = float((y[TEST_INDEX] - p).abs().mean())
        rows.append(row)
    return pd.DataFrame(rows)


def robustness(frame):
    """Same models on four other demand series (settings reused from the value series)."""
    rows = []
    for target in ("lines", "quantity_m", "arv_value_musd", "rdc_value_musd"):
        y = frame[target]
        scale = mase_scale(y[:TRAIN_END])
        preds = {n: baseline_forecast(n, y, 1)[TEST_INDEX]
                 for n in ("Seasonal naive", "Moving average (12)")}
        preds["Holt-Winters"] = stat_forecast("Holt-Winters", y, TEST_INDEX, 1)
        for name in ("Ridge", "Decision Tree", "Random Forest"):
            preds[name] = rolling_ml(frame, target, 1, TEST_INDEX, name, PARAMS[name], log_target=LOG)
        for name, p in preds.items():
            m = metrics(y[TEST_INDEX], p, scale)
            rows.append({"series": target, "model": name, "MAE": m["MAE"], "MAPE_%": m["MAPE_%"],
                         "MASE": m["MASE"], "mean_level": float(y[TEST_INDEX].mean())})
    return pd.DataFrame(rows)


def relative_target(frame):
    """Exploratory: forecast demand relative to the last 12 months' average."""
    rows = []
    for target in ("value_musd", "lines", "quantity_m"):
        y = frame[target]
        for name in ("Ridge", "Random Forest", "Gradient Boosting"):
            for relative in (False, True):
                p = rolling_ml(frame, target, 1, TEST_INDEX, name, PARAMS[name],
                               log_target=LOG, relative=relative)
                rows.append({"series": target, "model": name,
                             "target_form": "relative" if relative else "level",
                             "MAE": float((y[TEST_INDEX] - p).abs().mean())})
    return pd.DataFrame(rows)


def importance(frame, name):
    """Permutation importance on the test months, plus the model's own importance."""
    X, y = build_features(frame, TARGET, 1)
    train = X.index <= TRAIN_END
    model = make_model(name, PARAMS[name], LOG).fit(X[train], y[train])
    test = X.index.isin(TEST_INDEX)
    result = permutation_importance(model, X[test], y[test], n_repeats=50, random_state=42,
                                    scoring="neg_mean_absolute_error")
    table = pd.DataFrame({"feature": X.columns, "perm_mean": result.importances_mean,
                          "perm_std": result.importances_std})
    inner = model.regressor_
    if hasattr(inner, "feature_importances_"):
        table["model_importance"] = inner.feature_importances_
    return table.sort_values("perm_mean", ascending=False), model, X, y


def worked_example(frame, month="2015-03-01"):
    """Show one forecast step by step: Ridge contributions and the decision-tree path."""
    X, y = build_features(frame, TARGET, 1)
    month = pd.Timestamp(month)
    train = X.index < month
    ridge = make_model("Ridge", PARAMS["Ridge"], False).fit(X[train], y[train])   # raw scale
    core = ridge.regressor_
    scaler, linear = core.steps[0][1], core.steps[1][1]
    z = scaler.transform(X.loc[[month]])[0]
    parts = pd.DataFrame({"feature": X.columns, "value": X.loc[month].to_numpy(),
                          "contribution": linear.coef_ * z}).sort_values(
        "contribution", key=abs, ascending=False)
    tree = make_model("Decision Tree", PARAMS["Decision Tree"], LOG).fit(X[train], y[train])
    rules = export_text(tree.regressor_, feature_names=list(X.columns), max_depth=4)
    return {"month": str(month.date()), "actual": float(y[month]),
            "ridge_intercept": float(linear.intercept_), "ridge_prediction": float(
                linear.intercept_ + parts["contribution"].sum()),
            "ridge_parts": parts.head(8).to_dict("records"),
            "tree_prediction": float(tree.predict(X.loc[[month]])[0]), "tree_rules": rules,
            "features": X.loc[month].round(3).to_dict()}


def residuals(valid, test, name):
    """Diagnostics for the selected model over all out-of-sample months."""
    both = pd.concat([valid, test])
    e = both["Actual"] - both[name]
    ac = acf(e, nlags=12)
    lb = acorr_ljungbox(e, lags=[6, 12], return_df=True)
    by_month = (e.abs().groupby(e.index.month).mean())
    return {"mean_error": float(e.mean()), "std_error": float(e.std()),
            "acf": [float(x) for x in ac], "ljung_p_6": float(lb["lb_pvalue"].iloc[0]),
            "ljung_p_12": float(lb["lb_pvalue"].iloc[1]),
            "corr_error_level": float(np.corrcoef(both["Actual"], e.abs())[0, 1]),
            "abs_err_by_month": {int(k): float(v) for k, v in by_month.items()}}


def intervals(valid, test, name):
    """80% interval from validation log-errors, tested on the test months."""
    ratio = np.log(valid["Actual"] / valid[name])
    lo, hi = np.percentile(ratio, [10, 90])
    lower, upper = test[name] * np.exp(lo), test[name] * np.exp(hi)
    inside = (test["Actual"] >= lower) & (test["Actual"] <= upper)
    return {"log_q10": float(lo), "log_q90": float(hi), "coverage": float(inside.mean()),
            "avg_width": float((upper - lower).mean()), "lower": lower.round(3).tolist(),
            "upper": upper.round(3).tolist(), "p95_ratio": float(np.exp(np.percentile(ratio, 5)))}


def quarterly(test):
    """Sum monthly one-step forecasts into calendar quarters (Q1 2014 to Q2 2015)."""
    q = test[test.index <= "2015-06-01"].copy()
    q.index = q.index.to_period("Q")
    totals = q.groupby(level=0).sum()
    rows = []
    for name in test.columns[1:]:
        monthly_mape = float(((test["Actual"] - test[name]).abs() / test["Actual"]).mean() * 100)
        q_mape = float(((totals["Actual"] - totals[name]).abs() / totals["Actual"]).mean() * 100)
        rows.append({"model": name, "monthly_MAPE_%": monthly_mape, "quarterly_MAPE_%": q_mape})
    return pd.DataFrame(rows), len(totals)


def large_orders(frame, valid, test, name):
    """Does a single huge order explain the biggest forecast errors?"""
    df = load_lines()
    month = df["delivered_to_client_date"].dt.to_period("M").dt.to_timestamp()
    top1 = df.groupby(month)["line_item_value"].max() / df.groupby(month)["line_item_value"].sum()
    top3 = df.groupby(month)["line_item_value"].apply(lambda s: s.nlargest(3).sum() / s.sum())
    both = pd.concat([valid, test])
    err = (both["Actual"] - both[name]).abs()
    out = pd.DataFrame({"abs_error": err, "top1_share": top1.reindex(err.index),
                        "top3_share": top3.reindex(err.index)})
    return {"corr_top1": float(out["abs_error"].corr(out["top1_share"], method="spearman")),
            "corr_top3": float(out["abs_error"].corr(out["top3_share"], method="spearman")),
            "avg_top1_share": float(out["top1_share"].mean()),
            "worst": out.sort_values("abs_error", ascending=False).head(5).round(3)
                        .reset_index(names="month").astype({"month": str}).to_dict("records"),
            "n": len(out)}


def main():
    frame = load_frame()
    y = frame[TARGET]
    test = pd.read_csv(OUTPUT / "predictions_h1.csv", index_col=0, parse_dates=True)
    valid = pd.read_csv(OUTPUT / "validation_predictions_h1.csv", index_col=0, parse_dates=True)
    chosen = selected_model()
    print("Selected on validation:", chosen)

    # forecast combination chosen by validation rank (top three models)
    vm = pd.read_csv(OUTPUT / "validation_metrics.csv").sort_values("MAE")
    top3 = vm["model"].head(3).tolist()
    for frame_ in (valid, test):
        frame_["Top-3 validation ensemble"] = frame_[top3].mean(axis=1)
    test.round(4).to_csv(OUTPUT / "predictions_h1_with_ensemble.csv")
    valid.round(4).to_csv(OUTPUT / "validation_predictions_h1_with_ensemble.csv")
    scale = mase_scale(y[:TRAIN_END])
    ens = metrics(test["Actual"], test["Top-3 validation ensemble"], scale)

    sig = significance(test, valid)
    sig.round(4).to_csv(OUTPUT / "significance.csv", index=False)
    abl = ablation(frame)
    abl.round(4).to_csv(OUTPUT / "ablation.csv", index=False)
    rob = robustness(frame)
    rob.round(4).to_csv(OUTPUT / "robustness_targets.csv", index=False)
    rel = relative_target(frame)
    rel.round(4).to_csv(OUTPUT / "relative_target.csv", index=False)
    imp_dt, _, _, _ = importance(frame, "Decision Tree")
    imp_rf, _, _, _ = importance(frame, "Random Forest")
    imp_dt.round(4).to_csv(OUTPUT / "importance_decision_tree.csv", index=False)
    imp_rf.round(4).to_csv(OUTPUT / "importance_random_forest.csv", index=False)
    quarter, n_quarters = quarterly(test)
    quarter.round(2).to_csv(OUTPUT / "quarterly_aggregation.csv", index=False)

    by_year = {}
    allp = pd.concat([valid, test])
    for name in allp.columns[1:]:
        err = (allp["Actual"] - allp[name]).abs()
        by_year[name] = {int(k): float(v) for k, v in err.groupby(err.index.year).mean().items()}
    summary = {
        "selected": chosen, "top3": top3, "ensemble_test": ens,
        "by_year": by_year, "residuals": residuals(valid, test, chosen),
        "intervals": intervals(valid, test, chosen),
        "intervals_rf": intervals(valid, test, "Random Forest"),
        "large_orders": large_orders(frame, valid, test, chosen),
        "worked_example": worked_example(frame),
        "n_quarters": n_quarters,
        "test_mean": float(y[TEST_INDEX].mean()), "test_std": float(y[TEST_INDEX].std()),
        "train_mean": float(y[:TRAIN_END].mean()), "train_std": float(y[:TRAIN_END].std()),
    }
    (OUTPUT / "experiments.json").write_text(json.dumps(summary, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("selected", "top3", "ensemble_test", "intervals",
                                              "large_orders")}, indent=1, default=float)[:2500])
    print(sig[["model", "MAE", "MAE_low", "MAE_high", "diff_vs_Moving average (12)",
               "wins_vs_Moving average (12)"]].round(2).to_string())
    print(abl.round(2).to_string()); print(quarter.round(1).to_string())


if __name__ == "__main__":
    main()
