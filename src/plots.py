"""Step 6: every figure used in the report (saved at high resolution in figures/)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

from data_preparation import FIGURES, OUTPUT, TARGET, TARGET_LABELS
from train_models import TEST_INDEX, TRAIN_END, load_frame

sns.set_theme(style="whitegrid", palette="colorblind")
BLUE, ORANGE, GREEN, RED = "#1f4e79", "#e69f00", "#2e7d32", "#c0504d"
LABEL = TARGET_LABELS[TARGET]


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_series(frame):
    y = frame[TARGET]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(y, color=BLUE, lw=1.4, label="Monthly value")
    ax.plot(y.rolling(12, center=True).mean(), color=ORANGE, lw=2.2, label="12-month centred average")
    ax.axvspan(pd.Timestamp("2014-01-01"), y.index[-1], color="grey", alpha=0.15, label="Test period")
    ax.set(title="Monthly delivered order value, 2007 to August 2015", ylabel=LABEL)
    ax.legend()
    save(fig, "fig01_series.png")


def fig_seasonality(frame):
    y = frame[TARGET]
    detrended = y / y.rolling(12, center=True).mean()
    data = pd.DataFrame({"month": y.index.month.to_numpy(), "ratio": detrended.to_numpy()}).dropna()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    sns.boxplot(data=data, x="month", y="ratio", ax=axes[0], color="#9ecae1")
    axes[0].axhline(1, color="black", ls="--", lw=1)
    axes[0].set(title="Month relative to its yearly average", xlabel="Calendar month", ylabel="Ratio")
    table = y.groupby([y.index.year, y.index.month]).sum().unstack()
    sns.heatmap(table.loc[2008:2014], cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "USD million"})
    axes[1].set(title="Delivered value by year and month", xlabel="Month", ylabel="Year")
    save(fig, "fig02_seasonality.png")
    groups = [g["ratio"].to_numpy() for _, g in data.groupby("month")]
    return stats.f_oneway(*groups), stats.kruskal(*groups)


def fig_decomposition(frame):
    result = seasonal_decompose(np.log(frame[TARGET]), model="additive", period=12)
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    for ax, part, title in zip(axes, [result.observed, result.trend, result.seasonal, result.resid],
                               ["Observed (log value)", "Trend", "Seasonal", "Residual"]):
        ax.plot(part, color=BLUE)
        ax.set_ylabel(title)
    axes[0].set_title("Additive decomposition of the log series")
    save(fig, "fig03_decomposition.png")
    var = result.resid.dropna().var() / (result.resid.dropna() + result.seasonal.dropna()).var()
    seasonal_strength = max(0, 1 - float(var))
    trend_strength = max(0, 1 - float(result.resid.dropna().var() / (
        result.resid.dropna() + result.trend.dropna()).var()))
    return seasonal_strength, trend_strength


def fig_acf(frame):
    y = np.log(frame[TARGET])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    plot_acf(y, lags=24, ax=axes[0], title="ACF of log value")
    plot_acf(y.diff().dropna(), lags=24, ax=axes[1], title="ACF after first difference")
    plot_pacf(y.diff().dropna(), lags=24, ax=axes[2], method="ywm", title="PACF after first difference")
    save(fig, "fig04_acf.png")


def fig_features(frame):
    from forecasting import ALL_GROUPS, build_features
    X, y = build_features(frame, TARGET, 1, ALL_GROUPS)
    corr = X.corrwith(y, method="spearman").sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = [RED if v < 0 else BLUE for v in corr]
    ax.barh(corr.index, corr.values, color=colors)
    ax.set(title="Rank correlation of each feature with next-month value (2008-2015)",
           xlabel="Spearman correlation")
    save(fig, "fig05_feature_correlation.png")
    return corr


def fig_split(frame):
    y = frame[TARGET]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(y, color="grey", lw=0.8)
    ax.axvspan(y.index[0], pd.Timestamp("2007-12-01"), color="#dddddd", label="Used only to build lags")
    ax.axvspan(pd.Timestamp("2008-01-01"), pd.Timestamp("2010-12-01"), color="#c6dbef", label="Tuning (selection stage)")
    ax.axvspan(pd.Timestamp("2011-01-01"), pd.Timestamp("2013-12-01"), color="#fdd0a2", label="Validation 2011-2013")
    ax.axvspan(pd.Timestamp("2014-01-01"), y.index[-1], color="#c7e9c0", label="Final test 2014-2015")
    ax.set(title="How the 104 months are used", ylabel=LABEL)
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "fig06_split.png")


def fig_tuning():
    table = pd.read_csv(OUTPUT / "tuning_results.csv")
    table["MAE"] = -table["mean_test_score"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    for ax, (name, group) in zip(axes, table.groupby("model", sort=False)):
        group = group.sort_values("MAE").reset_index(drop=True)
        ax.plot(group.index + 1, group["MAE"], marker="o", ms=3, color=BLUE)
        ax.set(title=f"{name}\n{len(group)} settings", xlabel="Rank of setting")
    axes[0].set_ylabel("Cross-validated MAE (USD million)")
    save(fig, "fig07_tuning.png")


def fig_actual_vs_pred(test):
    models = ["Moving average (12)", "Ridge", "Decision Tree", "Random Forest", "Gradient Boosting"]
    fig, axes = plt.subplots(len(models), 1, figsize=(10, 11), sharex=True)
    for ax, name in zip(axes, models):
        ax.plot(test["Actual"], color="black", marker="o", ms=3, label="Actual")
        ax.plot(test[name], color=ORANGE, marker="s", ms=3, label=name)
        mae = (test["Actual"] - test[name]).abs().mean()
        ax.set_title(f"{name} (MAE {mae:.2f})", fontsize=10)
        ax.set_ylabel("USD million")
        ax.legend(loc="upper left", fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    save(fig, "fig08_actual_vs_predicted.png")


def fig_selected(test, interval, name):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.fill_between(test.index, interval["lower"], interval["upper"], color=ORANGE, alpha=0.25,
                    label="80% interval")
    ax.plot(test["Actual"], color="black", marker="o", label="Actual")
    ax.plot(test[name], color=ORANGE, marker="s", label=f"{name} forecast")
    ax.set(title=f"Selected model on the test months (coverage {interval['coverage']:.0%})",
           ylabel=LABEL)
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    save(fig, "fig09_selected_interval.png")


def fig_scatter(test):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, name in zip(axes, ["Moving average (12)", "Ridge", "Decision Tree"]):
        ax.scatter(test[name], test["Actual"], color=BLUE)
        top = max(test["Actual"].max(), test[name].max()) * 1.05
        ax.plot([0, top], [0, top], color="black", ls="--", lw=1)
        ax.set(title=name, xlabel="Predicted", ylabel="Actual", xlim=(0, top), ylim=(0, top))
    save(fig, "fig10_scatter_pred_actual.png")


def fig_metrics(metrics):
    m = metrics[metrics.horizon == 1].sort_values("MAE")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, col, title in zip(axes, ["MAE", "MASE"], ["Mean absolute error (USD million)", "MASE (below 1 beats seasonal naive on training data)"]):
        colors = [ORANGE if "Moving" in n or "Naive" in n or "naive" in n else BLUE for n in m["model"]]
        ax.barh(m["model"], m[col], color=colors)
        ax.bar_label(ax.containers[0], fmt="%.2f", padding=3, fontsize=8)
        ax.set(title=title)
        ax.invert_yaxis()
    save(fig, "fig11_model_comparison.png")


def fig_significance(sig):
    sig = sig.sort_values("MAE")
    fig, ax = plt.subplots(figsize=(8.5, 5))
    y = np.arange(len(sig))
    ax.errorbar(sig["MAE"], y, xerr=[sig["MAE"] - sig["MAE_low"], sig["MAE_high"] - sig["MAE"]],
                fmt="o", color=BLUE, capsize=3)
    ax.set_yticks(y, sig["model"])
    ax.invert_yaxis()
    ax.set(title="Test MAE with 95% bootstrap interval", xlabel="MAE (USD million)")
    save(fig, "fig12_significance.png")


def fig_horizon(metrics):
    pivot = metrics.pivot(index="horizon", columns="model", values="MAE")
    show = ["Naive", "Moving average (12)", "Holt-Winters", "Ridge", "Decision Tree", "Random Forest"]
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    for name in show:
        ax.plot(pivot.index, pivot[name], marker="o", label=name)
    ax.set_xticks([1, 3, 6])
    ax.set(title="Test error by forecast horizon", xlabel="Months ahead", ylabel="MAE (USD million)")
    ax.legend(fontsize=8)
    save(fig, "fig13_horizon.png")


def fig_ablation(abl):
    data = abl.melt(id_vars=["variant", "features"], var_name="model", value_name="MAE")
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=data, y="variant", x="MAE", hue="model", ax=ax)
    ax.set(title="Feature-group ablation on the test months", xlabel="MAE (USD million)", ylabel="")
    save(fig, "fig14_ablation.png")


def fig_importance():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    rf = pd.read_csv(OUTPUT / "importance_random_forest.csv").sort_values("perm_mean").tail(10)
    axes[0].barh(rf["feature"], rf["perm_mean"], xerr=rf["perm_std"], color=BLUE)
    axes[0].set(title="Random Forest: permutation importance (test)", xlabel="Increase in MAE when shuffled")
    dt = pd.read_csv(OUTPUT / "importance_decision_tree.csv").sort_values("model_importance").tail(10)
    axes[1].barh(dt["feature"], dt["model_importance"], color=GREEN)
    axes[1].set(title="Decision Tree: share of error reduction (training)", xlabel="Importance")
    save(fig, "fig15_importance.png")


def fig_residuals(valid, test, name):
    both = pd.concat([valid, test])
    e = both["Actual"] - both[name]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].bar(e.index, e, width=20, color=[BLUE if v >= 0 else RED for v in e])
    axes[0, 0].set(title="Forecast error over time (actual minus forecast)", ylabel="USD million")
    sns.histplot(e, bins=15, kde=True, ax=axes[0, 1], color=BLUE)
    axes[0, 1].set(title="Error distribution", xlabel="Error")
    plot_acf(e, lags=12, ax=axes[1, 0], title="Autocorrelation of errors")
    axes[1, 1].scatter(both["Actual"], e.abs(), color=BLUE)
    axes[1, 1].set(title="Absolute error against demand level", xlabel="Actual value", ylabel="|Error|")
    save(fig, "fig16_residuals.png")


def fig_by_month(experiments):
    by = pd.Series(experiments["residuals"]["abs_err_by_month"])
    by.index = by.index.astype(int)
    fig, ax = plt.subplots(figsize=(8.5, 3.8))
    ax.bar(by.index, by.values, color=BLUE)
    ax.set_xticks(range(1, 13))
    ax.set(title="Mean absolute error by calendar month (56 out-of-sample months)",
           xlabel="Month", ylabel="USD million")
    save(fig, "fig17_error_by_month.png")


def fig_robustness():
    data = pd.read_csv(OUTPUT / "robustness_targets.csv")
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=data, x="series", y="MASE", hue="model", ax=ax)
    ax.axhline(1, color="black", ls="--", lw=1)
    ax.set(title="MASE on four other demand series (test months)", xlabel="", ylabel="MASE")
    ax.legend(fontsize=7, ncol=3)
    save(fig, "fig18_robustness.png")


def fig_quarterly():
    q = pd.read_csv(OUTPUT / "quarterly_aggregation.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(9, 5))
    y = np.arange(len(q))
    ax.barh(y - 0.2, q["monthly_MAPE_%"], 0.4, label="Monthly", color=ORANGE)
    ax.barh(y + 0.2, q["quarterly_MAPE_%"], 0.4, label="Quarterly totals", color=BLUE)
    ax.set_yticks(y, q.index)
    ax.invert_yaxis()
    ax.set(title="Percentage error shrinks when forecasts are added up", xlabel="MAPE (%)")
    ax.legend()
    save(fig, "fig19_quarterly.png")


def fig_future(frame):
    future = pd.read_csv(OUTPUT / "future_forecast.csv", parse_dates=["month"])
    y = frame[TARGET]["2013-01-01":]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(y, color="black", marker="o", ms=3, label="Actual")
    ax.plot(future["month"], future["Ensemble"], color=ORANGE, marker="s", label="Ensemble forecast")
    ax.fill_between(future["month"], future["lower_80"], future["upper_80"], color=ORANGE, alpha=0.25,
                    label="80% interval")
    ax.set(title="Forecast for September 2015 to February 2016 (not verifiable with this data)",
           ylabel=LABEL)
    ax.legend()
    save(fig, "fig20_future.png")


def main():
    frame = load_frame()
    test = pd.read_csv(OUTPUT / "predictions_h1_with_ensemble.csv", index_col=0, parse_dates=True)
    valid = pd.read_csv(OUTPUT / "validation_predictions_h1_with_ensemble.csv", index_col=0, parse_dates=True)
    metrics = pd.read_csv(OUTPUT / "metrics_all.csv")
    experiments = json.loads((OUTPUT / "experiments.json").read_text())
    name = experiments["selected"]
    fig_series(frame)
    anova, kruskal = fig_seasonality(frame)
    seasonal_strength, trend_strength = fig_decomposition(frame)
    fig_acf(frame)
    corr = fig_features(frame)
    fig_split(frame)
    fig_tuning()
    fig_actual_vs_pred(test)
    fig_selected(test, experiments["intervals"], name)
    fig_scatter(test)
    fig_metrics(metrics)
    fig_significance(pd.read_csv(OUTPUT / "significance.csv"))
    fig_horizon(metrics)
    fig_ablation(pd.read_csv(OUTPUT / "ablation.csv"))
    fig_importance()
    fig_residuals(valid, test, name)
    fig_by_month(experiments)
    fig_robustness()
    fig_quarterly()
    fig_future(frame)
    extra = {"anova_F": float(anova.statistic), "anova_p": float(anova.pvalue),
             "kruskal_p": float(kruskal.pvalue), "seasonal_strength": seasonal_strength,
             "trend_strength": trend_strength, "feature_corr": corr.round(3).to_dict()}
    (OUTPUT / "eda_statistics.json").write_text(json.dumps(extra, indent=2))
    print(json.dumps(extra, indent=1)[:1500])


if __name__ == "__main__":
    main()
