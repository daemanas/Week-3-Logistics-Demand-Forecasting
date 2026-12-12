"""Build reports/Week_3_Final_Report.docx from the saved results, tables and figures."""
import inspect
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image
from statsmodels.tsa.stattools import adfuller

import data_preparation as dp
import experiments as ex
import final_forecast as ff
import forecasting as fc
import train_models as tm

ROOT, OUT, FIG = dp.ROOT, dp.OUTPUT, dp.FIGURES
REPORT = ROOT / "reports" / "Week_3_Final_Report.docx"
TMP = tempfile.mkdtemp()
BLUE = RGBColor(0x1F, 0x4E, 0x79)
frame = pd.read_csv(OUT / "monthly_demand.csv", index_col=0, parse_dates=True)
y = frame[dp.TARGET]
E = json.loads((OUT / "experiments.json").read_text())
S = json.loads((OUT / "eda_statistics.json").read_text())
BP = json.loads((OUT / "best_params.json").read_text())
VP = json.loads((OUT / "validation_params.json").read_text())
MET = pd.read_csv(OUT / "metrics_all.csv")
VAL = pd.read_csv(OUT / "validation_metrics.csv").set_index("model")
SIG = pd.read_csv(OUT / "significance.csv").set_index("model")
ABL = pd.read_csv(OUT / "ablation.csv")
ROB = pd.read_csv(OUT / "robustness_targets.csv")
REL = pd.read_csv(OUT / "relative_target.csv")
QTR = pd.read_csv(OUT / "quarterly_aggregation.csv").set_index("model")
FUT = pd.read_csv(OUT / "future_forecast.csv")
CAL = pd.read_csv(OUT / "interval_calibration.csv")
TEST = pd.read_csv(OUT / "predictions_h1_with_ensemble.csv", index_col=0, parse_dates=True)
H1 = MET[MET.horizon == 1].set_index("model")
TR = frame[:tm.TRAIN_END]
TE = frame[tm.TEST_INDEX[0]:]
adf_level = adfuller(y)[1]
adf_log = adfuller(np.log(y))[1]
adf_diff = adfuller(np.log(y).diff().dropna())[1]
SEL = E["selected"]
IV = E["intervals"]
RES = E["residuals"]
LO = E["large_orders"]
WE = E["worked_example"]
f1 = lambda v: f"{v:,.1f}"
f2 = lambda v: f"{v:,.2f}"


def shade(element, color):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), color)
    element.append(shd)


def page_field(paragraph):
    run = paragraph.add_run()
    for tag, value in [("w:fldChar", "begin"), ("w:instrText", "PAGE"), ("w:fldChar", "end")]:
        node = OxmlElement(tag)
        if tag == "w:fldChar":
            node.set(qn("w:fldCharType"), value)
        else:
            node.text = value
        run._r.append(node)


def small_copy(path):
    """Shrink a chart for embedding so the report stays small enough to upload."""
    image = Image.open(path).convert("RGB")
    image.thumbnail((1150, 1150))
    target = Path(TMP) / path.name
    image.quantize(colors=96, method=Image.Quantize.MEDIANCUT).save(target, optimize=True)
    return target


# number -> (file, title, variables, why, shows, patterns, interpretation, relevance, implication)
FIGS = {
 1: ("fig01_series.png", "Monthly delivered order value",
     "value_musd by delivery month",
     "A line chart is the first check of any forecasting problem: it shows level, trend and spikes.",
     "104 monthly totals with a 12-month centred average; the grey band is the test period.",
     f"Demand grew from $1.6M in January 2007 to yearly averages of about $19M to $20M in 2011 to 2013 and $22M to $25M in 2014 and 2015. The monthly mean is ${f2(y.mean())}M with a standard deviation of ${f2(y.std())}M; the maximum is ${f2(y.max())}M and the minimum ${f2(y.min())}M. Neighbouring months differed by more than $20M on three occasions.",
     f"There is a clear upward trend and very high month-to-month noise. The average level in the test period (${f2(E['test_mean'])}M) is {E['test_mean'] / E['train_mean'] - 1:.0%} above the training period (${f2(E['train_mean'])}M), so the forecasting models must handle a level that is still shifting.",
     "Deliveries are lumpy: batches of orders are shipped together, so a month can be far above or below its neighbours without any change in underlying need.",
     "Capacity and inventory plans based on last month's volume would often be wrong; planners need a smoothed level plus an explicit allowance for volatility."),
 2: ("fig02_seasonality.png", "Seasonality of demand",
     "value_musd divided by its centred 12-month average, by calendar month",
     "Box plots by month and a year-by-month heat map test whether a calendar pattern exists.",
     "Left: distribution of the monthly ratio for each month. Right: delivered value for each year and month, 2008 to 2014.",
     f"September has the highest median ratio (1.19) and January the lowest (0.54), with December (0.80) and June (0.82) also below average, but the boxes overlap heavily. A one-way ANOVA across the 12 months gives F = {S['anova_F']:.2f}, p = {S['anova_p']:.2f}; a rank-based Kruskal-Wallis test gives p = {S['kruskal_p']:.2f}.",
     "Neither test finds a statistically significant calendar effect. December and January look weaker, but with only 7 or 8 observations per month the pattern cannot be told apart from chance.",
     "Shipments in this programme follow funding and order cycles, not retail seasons, so no dependable seasonal peak can be planned for.",
     "Models that rely on a 12-month seasonal pattern (seasonal naive, Holt-Winters, SARIMA) should not be expected to help, and the results later confirm this."),
 3: ("fig03_decomposition.png", "Additive decomposition of the log series",
     "log(value_musd): observed, trend, seasonal, residual",
     "Decomposition separates the slow trend from repeating and irregular parts, and measures their strength.",
     "Four panels from a 12-month additive decomposition of the logged series.",
     f"The trend rises steeply until 2011, is flat from 2011 to 2013 and rises again in 2014. The seasonal panel is small compared with the residual panel. Trend strength is {S['trend_strength']:.2f} and seasonal strength {S['seasonal_strength']:.2f} on a 0 to 1 scale.",
     "More than half of the variation is explained by the trend, only about 15% by season, and the rest is irregular noise.",
     "The predictable part of demand is its level; the rest is mostly noise that a model cannot be expected to forecast.",
     "Forecast effort should go into tracking the level accurately and sizing buffers for noise, not into fine seasonal detail."),
 4: ("fig04_acf.png", "Autocorrelation of the log series",
     "ACF and PACF of log(value_musd) and its first difference",
     "These plots show how strongly demand depends on its own past and guide the choice of lags and differencing.",
     "Bars outside the shaded band are statistically significant.",
     f"The ACF of the log level decays slowly (a sign of trend). After first differencing, lag 1 (-0.53) is clearly significant, lags 9 and 10 only marginally, and the rest are inside the band. Augmented Dickey-Fuller p-values: level {adf_level:.2f}, log level {adf_log:.2f}, first difference of the log {adf_diff:.4f}.",
     "The level series is not stationary; differencing makes it so. The negative lag-1 value after differencing means a high month tends to be followed by a lower one, consistent with batch shipping.",
     "Last month is only a weak guide to next month, which fits the lumpy delivery pattern.",
     "Moving averages and trend terms, not single lags, are the natural building blocks, and the SARIMA specification must include differencing."),
 5: ("fig05_feature_correlation.png", "Features and next-month value",
     "20 candidate features against value_musd (rank correlation)",
     "A quick screen of which engineered features carry any relationship with the target.",
     "Spearman correlation between each feature and the value it is meant to predict.",
     "The strongest positive links are time_index (0.64), the 12-month rolling mean (0.59), the 3-month rolling standard deviation (0.57) and the 3-month rolling mean (0.55). Calendar features are between -0.14 and 0.07.",
     "Features describing the recent level and the trend dominate; calendar features are weakly related, matching the seasonality tests. Many features are correlated with each other, so they overlap.",
     "A volatile recent past goes with higher demand because higher-volume periods are also more variable.",
     "The model should be given level and trend information; regularisation is needed because many features overlap."),
 6: ("fig06_split.png", "Time-based data split",
     "Monthly series divided into tuning, validation and test periods",
     "A random split would let the model see the future; a split by time mimics real forecasting.",
     "Shaded bands show how the months are used.",
     "2007 builds the first lags. 2008 to 2010 tunes settings for the model-selection stage. 2011 to 2013 judges the models for selection. 2014 to August 2015 (20 months) is touched only for the final report.",
     "Model choice (validation) and final scoring (test) use different months, so the test score is an honest estimate.",
     "The same discipline is needed in a live system: forecasts are scored on months that were not available when the model was built.",
     "Re-train regularly, because the most recent period is the one that differs most from history."),
 7: ("fig07_tuning.png", "Hyperparameter search",
     "Cross-validated MAE of every tried setting for the four learners",
     "A grid search shows how sensitive each model is to its settings.",
     "Settings sorted from best to worst by expanding-window cross-validation on 2008-2013.",
     "Ridge ranges widely with its penalty; the Decision Tree has 12 settings and Random Forest 18; Gradient Boosting has 24 and many are clearly worse than the best.",
     f"The winners are very simple: Ridge with a strong penalty (alpha {BP['models']['Ridge']['params']['alpha']}), a tree of depth {BP['models']['Decision Tree']['params']['max_depth']} with at least {BP['models']['Decision Tree']['params']['min_samples_leaf']} samples per leaf. With only 72 training rows, flexible models overfit.",
     "Simple models are preferred when the history is short and the signal is weak.",
     "Do not invest in complex models until more history or stronger predictors are available."),
 8: ("fig08_actual_vs_predicted.png", "Predicted against actual value, test months",
     "one-step-ahead forecasts of five models for January 2014 to August 2015",
     "A time plot of forecasts against actuals shows what kind of mistakes each model makes.",
     "Black: actual value. Orange: forecast. Each panel states the model's MAE.",
     f"All models produce a smooth line between about $15M and $25M while actual demand swings from $9M to $38M. The 12-month average has the lowest MAE (${f2(H1.loc['Moving average (12)', 'MAE'])}M); Gradient Boosting follows the actuals more but has the highest error of the five (${f2(H1.loc['Gradient Boosting', 'MAE'])}M).",
     "The models forecast the level, not the swings. Models that try to follow recent months more closely react to noise and make larger errors.",
     "The forecast is useful as a planning level, but cannot say which month will have the spike.",
     "Plan on a rolling level and hold flexible capacity for the swings."),
 9: ("fig09_selected_interval.png", "Selected model with 80% interval",
     "Decision Tree forecast, actual value and interval",
     "A point forecast without uncertainty is unsafe for planning.",
     "The band is built from validation-period forecast errors (2011-2013).",
     f"The band is about ${f1(IV['avg_width'])}M wide on average, but only {IV['coverage']:.0%} of test months fall inside it, instead of the intended 80%.",
     "Errors in 2014-2015 were larger than in 2011-2013, so the interval was too narrow. Volatility has risen along with the level.",
     "Uncertainty estimates also need to be re-checked on new data.",
     "Widen buffers or recalibrate quantiles regularly using the latest errors."),
 10: ("fig10_scatter_pred_actual.png", "Scatter of predicted against actual",
     "forecast and actual value for three models",
     "A forecast-versus-actual scatter shows bias and spread; perfect forecasts lie on the diagonal.",
     "The dashed line is perfect agreement.",
     "Points are spread widely around the line, and the forecasts occupy a narrow range of values. The Decision Tree forecasts fall into two bands, roughly $16M to $18M and $22M to $24M.",
     f"The correlation between forecast and actual is weak and R-squared is negative for all models (Moving average (12) {f2(H1.loc['Moving average (12)', 'R2'])}, Ridge {f2(H1.loc['Ridge', 'R2'])}, Decision Tree {f2(H1.loc['Decision Tree', 'R2'])}). A negative value means the forecasts were worse than simply using the test-period mean, which a forecaster would not know in advance.",
     "Month-by-month demand is largely unpredictable from past demand alone.",
     "Evaluate forecasts against a benchmark such as the moving average, not against a perfect-forecast ideal."),
 11: ("fig11_model_comparison.png", "Model comparison",
     "MAE and MASE of 12 forecasting methods, one month ahead",
     "A single comparison of accuracy across all methods, including simple benchmarks.",
     "Orange bars are benchmarks without learning; blue bars are fitted models.",
     f"Moving average (12) is best (MAE {f2(H1.loc['Moving average (12)', 'MAE'])}), then the top-3 ensemble ({f2(E['ensemble_test']['MAE'])}), Moving average (3) and Ridge ({f2(H1.loc['Ridge', 'MAE'])}). SARIMA is worst ({f2(H1.loc['SARIMA', 'MAE'])}). All MASE values are above 1.",
     "No learned model beat the 12-month average on the test months. MASE above 1 means the errors are larger than those of the seasonal naive method in the training years; the test years are harder to forecast.",
     "A well-chosen smoothing rule is a strong default for lumpy demand.",
     "Use a simple moving average as the operational benchmark and require any new model to beat it on out-of-sample months."),
 12: ("fig12_significance.png", "Uncertainty of the comparison",
     "test MAE with a 95% bootstrap interval for each model",
     "With 20 test months, apparent differences may be chance; intervals show this.",
     "Dots are MAE; bars are 95% intervals from resampling the months 10,000 times.",
     f"The intervals overlap substantially. Compared with Moving average (12), the paired difference in MAE for Ridge is {SIG.loc['Ridge', 'diff_vs_Moving average (12)']:+.2f} with an interval of {SIG.loc['Ridge', 'diff_low_Moving average (12)']:+.2f} to {SIG.loc['Ridge', 'diff_high_Moving average (12)']:+.2f}.",
     "The models cannot be ranked with confidence. The statement that the moving average is best is true for these 20 months but not statistically established.",
     "Small test sets limit what can be claimed; reporting intervals avoids over-selling a result.",
     "Collect more history before replacing a simple rule with a complex model."),
 13: ("fig13_horizon.png", "Error by forecast horizon",
     "MAE at 1, 3 and 6 months ahead",
     "Planning often needs forecasts several months ahead, so accuracy must be checked at longer horizons.",
     "Each model is re-built for each horizon using only data available that far in advance.",
     f"The 12-month average is steady (MAE {f2(MET[(MET.horizon==1)&(MET.model=='Moving average (12)')]['MAE'].iloc[0])}, {f2(MET[(MET.horizon==3)&(MET.model=='Moving average (12)')]['MAE'].iloc[0])}, {f2(MET[(MET.horizon==6)&(MET.model=='Moving average (12)')]['MAE'].iloc[0])}). The naive forecast worsens from {f2(MET[(MET.horizon==1)&(MET.model=='Naive')]['MAE'].iloc[0])} to {f2(MET[(MET.horizon==6)&(MET.model=='Naive')]['MAE'].iloc[0])}. Tree models improve slightly at horizon 6.",
     "Longer horizons do not make a smoothed forecast much worse, because it only tracks the level; methods that depend on the latest value deteriorate.",
     "Six-month-ahead planning is almost as accurate as one-month-ahead planning when the forecast is a level.",
     "Medium-term capacity and procurement plans can use level forecasts; short-term accuracy cannot be improved by chasing the latest month."),
 14: ("fig14_ablation.png", "Feature-group ablation",
     "test MAE of Ridge, Decision Tree and Random Forest with different feature sets",
     "Ablation shows which groups of features help, by removing them one at a time.",
     "Bars show test MAE for each feature set.",
     f"The smallest feature set, calendar plus trend (5 features), gives Ridge {f2(ABL.set_index('variant').loc['Calendar + trend only', 'Ridge'])}, Decision Tree {f2(ABL.set_index('variant').loc['Calendar + trend only', 'Decision Tree'])}, Random Forest {f2(ABL.set_index('variant').loc['Calendar + trend only', 'Random Forest'])}, against {f2(ABL.set_index('variant').loc['All default groups', 'Ridge'])}, {f2(ABL.set_index('variant').loc['All default groups', 'Decision Tree'])}, {f2(ABL.set_index('variant').loc['All default groups', 'Random Forest'])} with all 17. Adding the quote and purchase-order series (pipeline) changes error by less than 0.15 for Ridge and Random Forest.",
     "More features did not help. Lag and rolling features add noise at this sample size. Removing a group changes results by up to about 0.8, which is small compared with the 95% intervals in Figure 12.",
     "The slow level of demand carries most usable information; the early-warning indicators did not add reliable value. These also suffer from missing recent records because lines not yet delivered are absent from the data.",
     "Prefer a small feature set; test new data sources (such as real order books) on out-of-sample months before adopting them."),
 15: ("fig15_importance.png", "Feature importance",
     "permutation importance (Random Forest) and training importance (Decision Tree)",
     "Importance measures show which inputs the models actually use.",
     "Left: increase in test MAE when a feature is shuffled. Right: the share of error reduction in the tree.",
     "For the Random Forest, the 3-month rolling standard deviation is by far the most important feature (0.20), followed by the 12-month rolling mean and the lagged line count (about 0.01). For the Decision Tree, the 6-month rolling mean (65%) and average line value (26%) drive the splits.",
     "The models use recent volatility and level. For the tree, shuffling the average-line-value feature improves test error by about $1.0M, which means that split does not generalise.",
     "Variability measures, not the latest value, carry information about the next month.",
     "Monitor rolling volatility as a planning indicator alongside the average level."),
 16: ("fig16_residuals.png", "Residual diagnostics",
     "forecast errors of the selected model over 56 out-of-sample months",
     "Diagnostics reveal whether errors are random or whether the model is leaving a pattern unused.",
     "Panels: errors over time, distribution, autocorrelation, and absolute error against demand level.",
     f"Mean error is {RES['mean_error']:+.2f} (actual minus forecast), so forecasts are slightly low on average. The Ljung-Box test finds no autocorrelation (p = {RES['ljung_p_6']:.2f} at 6 lags and {RES['ljung_p_12']:.2f} at 12). Absolute error rises with demand level (correlation {RES['corr_error_level']:.2f}).",
     "Errors are unpredictable from past errors, so no simple correction would improve them. Larger months have larger errors, meaning the percentage error is more stable than the absolute error.",
     "Buffers should be proportional to expected volume, not fixed.",
     "Express safety stocks as a percentage of forecast volume."),
 17: ("fig17_error_by_month.png", "Error by calendar month",
     "mean absolute error by month of the year, 56 out-of-sample months",
     "To see whether certain months are systematically harder to forecast.",
     "Each bar is the mean absolute error of the selected model for that month.",
     "September has the highest error (9.7), followed by November (8.7), March (7.7) and June (7.7). October has the lowest (2.3).",
     "Each month has only 4 to 5 observations, so this pattern is suggestive only.",
     "Quarter-end and year-end months may involve large batch shipments, but the data does not record why.",
     "Check the order calendar of the high-error months before drawing conclusions."),
 18: ("fig18_robustness.png", "Robustness across demand series",
     "MASE of six methods on shipment lines, quantity, ARV value and distribution-centre value",
     "The conclusions should hold for other ways to measure demand, not only for delivered value.",
     "Bars below the dashed line beat the in-sample seasonal naive benchmark.",
     f"For shipment line counts four methods are below 1 (12-month average 0.87, Ridge 0.89, Random Forest 0.95, Decision Tree 0.98). For quantity, the 12-month average (0.87) and Random Forest (0.99) are below 1. ARV value and RDC-supplied value are harder (MASE 1.14 to 2.01).",
     "Demand counted as orders (lines) is more predictable than demand counted as money, because order value is dominated by a few very large lines. The moving average remains a strong benchmark on every series.",
     "The distribution-centre channel is the most volatile, which fits its role of absorbing demand peaks.",
     "Forecast order counts for workload planning and money value for budgeting, separately."),
 19: ("fig19_quarterly.png", "Effect of aggregating forecasts",
     "monthly and quarterly MAPE (percentage error) of each model",
     "Aggregating forecasts over time tends to cancel opposite errors.",
     f"Monthly one-step forecasts for six full quarters (January 2014 to June 2015) are summed and compared with actual quarterly totals.",
     f"Percentage errors fall for every model. For example, the Decision Tree goes from {QTR.loc['Decision Tree', 'monthly_MAPE_%']:.1f}% to {QTR.loc['Decision Tree', 'quarterly_MAPE_%']:.1f}% and the naive forecast from {QTR.loc['Naive', 'monthly_MAPE_%']:.1f}% to {QTR.loc['Naive', 'quarterly_MAPE_%']:.1f}%.",
     "Quarterly errors are 18% to 36% (most between 21% and 29%), against 36% to 52% monthly. Six quarters are too few to rank the methods, so this shows only the effect of aggregation.",
     "The month-to-month swings largely cancel out over a quarter.",
     "Quarterly planning is more reliable than monthly planning for this data."),
 20: ("fig20_future.png", "Six-month forecast beyond the data",
     "ensemble forecast and 80% interval for September 2015 to February 2016",
     "Forecasts are the purpose of the project; showing them against recent history places them in context.",
     "The orange line is the average of the Decision Tree, Random Forest and 12-month average forecasts.",
     f"The forecast is about ${f1(FUT['Ensemble'].min())}M to ${f1(FUT['Ensemble'].max())}M a month. The interval is wide: for September 2015 it runs from ${f1(FUT.loc[0, 'lower_80'])}M to ${f1(FUT.loc[0, 'upper_80'])}M.",
     "The forecast is a level of about $22M with the wide band that the noise calls for. It cannot be verified because the data ends in August 2015.",
     "A planner should read this as a planning level plus a range, not a promise for each month.",
     "Plan around the central level and keep flexibility up to the upper end of the range."),
}
LABELS = ["Variables analysed", "Why this chart", "What it displays", "Patterns observed",
          "Interpretation", "Logistics relevance", "Operational implication"]


def build(pages):
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Inches(0.9))
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = "Calibri", Pt(11)
    normal.paragraph_format.space_after = Pt(5)
    for name, size in (("Heading 1", 16), ("Heading 2", 12.5)):
        style = doc.styles[name]
        style.font.name, style.font.size, style.font.color.rgb = "Calibri", Pt(size), BLUE
        fonts = style.element.rPr.rFonts
        for key in list(fonts.attrib):
            del fonts.attrib[key]
        fonts.set(qn("w:ascii"), "Calibri")
        fonts.set(qn("w:hAnsi"), "Calibri")
    para = doc.add_paragraph
    headings = []

    def h1(text):
        headings.append(f"{len(headings) + 1}. {text}")
        doc.add_heading(headings[-1], 1)

    def h2(text):
        doc.add_heading(text, 2)

    def bullets(items):
        for item in items:
            para(item, style="List Bullet")

    def table(rows, widths):
        t = doc.add_table(rows=len(rows), cols=len(rows[0]))
        t.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                cell = t.cell(i, j)
                cell.width = Inches(widths[j])
                cell.text = str(value)
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(0)
                p.runs[0].font.size = Pt(8.5)
                if i == 0:
                    p.runs[0].bold = True
                    shade(cell._tc.get_or_add_tcPr(), "D9E5F3")
        t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        para("")

    def code(function, note):
        para(note)
        p = para()
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(inspect.getsource(function).rstrip())
        run.font.name, run.font.size = "Consolas", Pt(7.5)
        shade(p._p.get_or_add_pPr(), "F2F2F2")

    def text_block(text):
        p = para()
        p.paragraph_format.line_spacing = 1.0
        run = p.add_run(text.rstrip())
        run.font.name, run.font.size = "Consolas", Pt(8)
        shade(p._p.get_or_add_pPr(), "F2F2F2")

    def figure(n):
        filename, title, *details = FIGS[n]
        h2(f"Figure {n}: {title}")
        doc.add_picture(str(small_copy(FIG / filename)), width=Inches(6.0))
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        cap = para()
        run = cap.add_run(f"Figure {n}. {title}")
        run.italic, run.font.size = True, Pt(9)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for label, text in zip(LABELS, details):
            p = para()
            p.paragraph_format.space_after = Pt(2)
            p.add_run(label + ": ").bold = True
            p.add_run(text)

    def metrics_table(frame_, cols, widths):
        rows = [["Model"] + cols]
        for name, r in frame_.iterrows():
            rows.append([name] + [f"{r[c]:.2f}" for c in cols])
        table(rows, widths)

    # ---------------- cover ----------------
    for text, size, space in [("Logistics Data Science Analyst Internship", 16, 90), ("YUVA Intern", 13, 4),
                              ("Week 3: Predictive Modeling for Demand Forecasting in Logistics", 25, 40),
                              ("Student Name: Daem Anas", 14, 90), ("Domain: Logistics Data Science", 12, 8),
                              ("Technology: Python, Pandas, NumPy, scikit-learn, statsmodels", 12, 8),
                              ("Submission Date: 12 December 2026", 12, 8)]:
        p = para()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(space)
        run = p.add_run(text)
        run.font.size, run.font.color.rgb, run.bold = Pt(size), BLUE, size >= 14
    para().add_run().add_break(WD_BREAK.PAGE)
    sec.different_first_page_header_footer = True
    sec.header.paragraphs[0].text = "Week 3: Logistics Demand Forecasting | Daem Anas"
    sec.header.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
    foot = sec.footer.paragraphs[0]
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    foot.add_run("Page ")
    page_field(foot)
    run = para().add_run("Table of Contents")
    run.font.size, run.bold, run.font.color.rgb = Pt(16), True, BLUE
    anchor = para()
    anchor.add_run().add_break(WD_BREAK.PAGE)

    # ---------------- 1 abstract ----------------
    h1("Abstract")
    para(f"This report builds and evaluates demand forecasting models for a real logistics operation: the "
         f"USAID supply chain shipment history cleaned in Week 1. Delivered order value was aggregated into "
         f"{len(y)} monthly values (January 2007 to August 2015). Twelve forecasting methods were compared, "
         f"from a naive rule to SARIMA, Ridge regression, a decision tree, a random forest and gradient "
         f"boosting, using time-ordered validation, a final test on 20 unseen months and forecast horizons of "
         f"1, 3 and 6 months.")
    para(f"Demand has a strong upward trend (trend strength {S['trend_strength']:.2f}) but no significant "
         f"seasonality (p = {S['anova_p']:.2f}) and is very lumpy. The 12-month moving average had the lowest "
         f"test error (MAE ${f2(H1.loc['Moving average (12)', 'MAE'])}M on a mean of ${f2(E['test_mean'])}M); "
         f"the best learned models were within about ${f2(H1.loc['Ridge', 'MAE'] - H1.loc['Moving average (12)', 'MAE'])}M to "
         f"${f2(H1.loc['Decision Tree', 'MAE'] - H1.loc['Moving average (12)', 'MAE'])}M of it, a difference that bootstrap intervals show "
         f"is not statistically reliable. The report therefore recommends a three-model ensemble with a "
         f"transparent uncertainty range, and explains why a simple forecast plus a well-sized buffer is the "
         f"sound choice for this data.")

    h1("Introduction")
    para("Demand forecasts decide how much warehouse space, transport capacity and stock a logistics network "
         "must hold. If a forecast is too low, shipments are delayed or expedited at high cost; if too high, "
         "capital and space are wasted. The accuracy of a forecast is therefore only useful when it is measured "
         "honestly and compared with a simple alternative.")
    para("Weeks 1 and 2 collected, cleaned and explored the shipment data. Week 3 uses the same dataset to ask "
         "a forward-looking question: given the history to date, how much demand will be delivered next month, "
         "and in the next six months? The work follows the key steps of the assignment: select data, "
         "pre-process and engineer features, choose and implement models, evaluate them, visualise the "
         "forecasts and explain the approach, challenges and insights.")

    h1("Project Objectives")
    bullets(["Define a measurable demand series from the real shipment data.",
             "Engineer features that use only information available at forecast time.",
             "Compare simple, statistical and machine-learning models fairly, using time-ordered validation.",
             "Evaluate accuracy with several metrics, uncertainty estimates and several horizons.",
             "Show forecasts against actual data and interpret the errors.",
             "Convert the results into practical logistics planning advice."])

    h1("Problem Definition")
    table([["Item", "Choice", "Reason"],
           ["Demand measure", "Total order value (USD million) delivered in each calendar month",
            "Money is comparable across product types; quantity mixes pills with test kits"],
           ["Time stamp", "Delivered-to-client date", "Every line in the data is delivered, so months up to August 2015 are complete"],
           ["Period", "January 2007 to August 2015 (104 months)", "65 lines before 2007 (ramp-up) and 21 lines after August 2015 (incomplete month) are excluded"],
           ["Forecast horizons", "1, 3 and 6 months ahead", "Short-term operations and medium-term planning"],
           ["Primary metric", "Mean absolute error (MAE) in USD million", "Easy to read and robust to outliers"],
           ["Benchmark", "Moving average of the last 12 months", "A rule a planner could apply without a model"]],
          [1.3, 2.7, 2.3])
    para("The word demand is used for delivered volume: the dataset records what was shipped, not unfilled "
         "requests, so it measures fulfilled demand. This is a limitation discussed later.")

    h1("Dataset Source and Selection Rationale")
    para("Source: USAID Supply Chain Shipment Pricing Data, https://data.usaid.gov/d/a3rc-nmf6, downloaded from a "
         "public copy (https://github.com/MatheusNelvam/DB2-RDF-Project) and cleaned in Week 1. The task allows "
         "selecting a public dataset or simulating one; a real public dataset was chosen because simulated data "
         "would contain only the patterns put into it, which would make a forecasting evaluation meaningless.")
    para("The same data continues from Weeks 1 and 2 so that cleaning decisions (typed dates, documented missing "
         "values, flagged records) carry through. The dataset page lists a CC BY-ND 4.0 licence, so the "
         "cleaned file and the derived monthly series are not published in the repository; the code recreates them.")

    h1("Tools and Technologies")
    table([["Tool", "Use in this project"],
           ["Python 3, Pandas, NumPy", "Aggregation, feature engineering, metrics"],
           ["scikit-learn", "Ridge, decision tree, random forest, gradient boosting, grid search, time-series cross-validation, permutation importance"],
           ["statsmodels", "Holt-Winters, SARIMA, ADF test, Ljung-Box test, decomposition"],
           ["SciPy", "ANOVA and Kruskal-Wallis seasonality tests"],
           ["Matplotlib, Seaborn", "All figures"], ["python-docx", "This report"]], [2.0, 4.3])

    h1("Project Folder Structure")
    text_block("Week-3-Logistics-Demand-Forecasting/\n  dataset/         cleaned data (not committed)\n"
               "  src/             data_preparation.py  forecasting.py  train_models.py\n"
               "                   experiments.py  final_forecast.py  plots.py  generate_report.py\n"
               "  figures/         20 charts (PNG, 200 dpi)\n"
               "  output/          monthly series, metrics, predictions, experiment results\n"
               "  reports/         Week_3_Final_Report.docx, submission_description.txt\n"
               "  README.md  requirements.txt  .gitignore")
    para("Scripts are run in order: data_preparation, train_models, experiments, final_forecast, plots, "
         "generate_report. The random seed is fixed (42) and every result in this report is read from files "
         "that the scripts write.")

    # ---------------- data prep ----------------
    h1("Data Preparation")
    para("The Week 1 file holds one row per shipment line. The monthly table is created by summing line values "
         "and quantities by delivery month. The audit below was written by the script.")
    code(dp.build_monthly_table, "Annotated code: monthly aggregation. Each demand measure is the sum over the lines delivered in that month.")
    table([["Check", "Result"],
           ["Shipment lines in cleaned file", "10,324"], ["Lines delivered before January 2007 (excluded)", "65"],
           ["Lines delivered after August 2015 (excluded)", "21"], ["Months in series", f"{len(y)}"],
           ["Months with no deliveries", "0"], ["Lines used", "10,238"]], [4.0, 2.3])
    h2("Summary of the target series")
    d = y.describe()
    table([["Statistic", "Whole series", "Training 2007-2013", "Test 2014-2015"],
           ["Months", len(y), len(TR), len(TE)], ["Mean (USD M)", f2(d["mean"]), f2(TR['value_musd'].mean()), f2(TE['value_musd'].mean())],
           ["Median", f2(d["50%"]), f2(TR['value_musd'].median()), f2(TE['value_musd'].median())],
           ["Std deviation", f2(d["std"]), f2(TR['value_musd'].std()), f2(TE['value_musd'].std())],
           ["Minimum", f2(d["min"]), f2(TR['value_musd'].min()), f2(TE['value_musd'].min())],
           ["Maximum", f2(d["max"]), f2(TR['value_musd'].max()), f2(TE['value_musd'].max())]], [1.6, 1.5, 1.7, 1.5])
    para(f"The test period has a mean {E['test_mean'] / E['train_mean'] - 1:.0%} above the training period. This "
         f"change in level is the central difficulty of the project: methods must forecast a level they "
         f"have rarely seen.")
    cols = ["value_musd", "lines", "quantity_m", "avg_line_value_k"]
    for label, part in [("First five months", frame.head()), ("Last five months", frame.tail())]:
        para(label)
        table([["Month", "Value (USD M)", "Lines", "Quantity (M packs)", "Avg line value (USD k)"]] +
              [[i.strftime("%b %Y")] + [f2(r[c]) for c in cols] for i, r in part.iterrows()], [1.1, 1.3, 1.0, 1.5, 1.5])
    h2("Data decisions and their reasons")
    bullets(["Delivered date instead of scheduled date: scheduled dates continue into late 2015 for lines not yet delivered at the end of data collection, which would make recent months look artificially small.",
             "2006 excluded: the programme was starting up (65 lines in eight months), a different regime.",
             "September 2015 excluded: data ends on 14 September, so only 21 lines are present.",
             "Value in USD rather than packs: units differ between product types."])

    h1("Exploratory Analysis of Demand")
    for n in (1, 2, 3, 4):
        figure(n)

    h1("Feature Engineering")
    para("A forecasting model can use only information that exists when the forecast is made. For a forecast "
         "h months ahead, every feature is built from values dated h months earlier or before. The feature "
         "table is rebuilt for each horizon, so a six-month-ahead model never sees the last five months.")
    table([["Group", "Features", "Idea"],
           ["lags", "value 1, 2, 3, 6 and 12 months before (shifted by horizon)", "Recent and year-ago demand"],
           ["rolling", "3, 6 and 12-month means, 3-month standard deviation, ratio of last value to 12-month mean", "Level and volatility"],
           ["calendar", "month as sine and cosine, December flag, quarter", "Seasonality in a form models can use"],
           ["trend", "month counter", "Growth over time"],
           ["activity", "delivered line count and average line value", "Workload and order size"],
           ["pipeline (tested only)", "value first quoted, value of purchase orders sent", "Early warning of future deliveries"]],
          [1.2, 3.3, 1.8])
    code(fc.build_features, "Annotated code: feature engineering with the no-leakage rule. 'past' is the series moved forward by the horizon, so every rolling statistic ends h months before the target month.")
    X1, _ = fc.build_features(frame, dp.TARGET, 1)
    sample = ["lag_1", "lag_12", "roll_mean_3", "roll_mean_12", "roll_std_3", "month_sin", "time_index"]
    para("Concrete example: the first and last rows of the one-month-ahead feature table.")
    table([["Month"] + sample] + [[i.strftime("%b %Y")] + [f2(r[c]) for c in sample]
                                  for i, r in pd.concat([X1.head(2), X1.tail(2)]).iterrows()],
          [0.9] + [0.78] * len(sample))
    para(f"The table has {X1.shape[0]} rows (January 2008 to August 2015), because the first twelve months are "
         f"needed to compute the longest lag and rolling window, and {X1.shape[1]} columns.")
    figure(5)

    h1("Modelling Strategy")
    h2("Candidate models")
    table([["Model", "Type", "Reason for including"],
           ["Naive", "Benchmark", "Last observed month"], ["Seasonal naive", "Benchmark", "Same month last year"],
           ["Moving average (3 and 12)", "Benchmark", "Smoothed level; the 12-month version is a strong rule"],
           ["Holt-Winters", "Statistical", "Damped trend and additive seasonality on log value"],
           ["SARIMA(1,1,1)(0,1,1)12", "Statistical", "Standard time-series model with differencing"],
           ["Ridge regression", "Linear ML", "Handles many correlated features through a penalty"],
           ["Decision tree", "Tree ML", "Simple and interpretable rules"],
           ["Random forest", "Ensemble ML", "Averages many trees, reduces variance"],
           ["Gradient boosting", "Ensemble ML", "Builds trees sequentially on the errors"],
           ["Ensemble of Ridge, GB and HW", "Combination", "Averaging often reduces error"]], [1.8, 1.2, 3.3])
    h2("Validation design")
    para("Random shuffling would let the model learn from months after the one it predicts. Instead, all "
         "evaluation is rolling-origin: for each month to forecast, the model is refitted using only months "
         "that were already known at the forecast origin, then asked for that one month. The process then "
         "moves forward by one month. This is repeated for every month in the evaluation window.")
    figure(6)
    para("Model selection followed a rule fixed in advance. Settings were tuned on 2008-2010 and models were "
         "ranked by MAE over 2011-2013; the best model by this rule is the selected model. Settings were "
         "then re-tuned on 2008-2013 and all models were scored once on 2014 to August 2015.")
    para(f"The selected model by this rule is the {SEL}. The two-step design prevents the test months from "
         f"influencing the choice.")
    h2("Evaluation metrics")
    table([["Metric", "Definition", "Use"],
           ["MAE", "average of |actual - forecast|", "Typical error in USD million"],
           ["RMSE", "square root of the mean squared error", "Penalises large misses"],
           ["MAPE", "average of |error| / actual", "Percentage error; inflated by low-demand months"],
           ["sMAPE", "average of 2|error| / (|actual| + |forecast|)", "Percentage error less sensitive to low actuals"],
           ["MASE", "MAE divided by the in-sample MAE of the seasonal naive forecast", "Below 1: better than that benchmark"],
           ["R-squared", "1 minus residual sum of squares over total sum of squares", "Negative means worse than the mean of the test months"],
           ["Bias", "average of forecast - actual", "Positive: over-forecasting"]], [0.9, 3.4, 2.0])
    h2("Hyperparameter search")
    para("Each learner was tuned with a grid search and expanding-window cross-validation (folds of six months). "
         "The target was tried on its raw scale and as log(1 + value); the raw scale had the lower average "
         f"cross-validated MAE and was used.")
    tt = pd.read_csv(OUT / "transform_experiment.csv").pivot(index="model", columns="target", values="cv_mae")
    table([["Model", "Raw target CV MAE", "Log target CV MAE"]] +
          [[m, f2(r["raw"]), f2(r["log1p"])] for m, r in tt.iterrows()], [2.2, 2.0, 2.0])
    table([["Model", "Settings chosen (2008-2010)", "Settings chosen (2008-2013)", "CV MAE (2008-2013)"]] +
          [[m, str(VP[m]["params"]), str(BP["models"][m]["params"]), f2(BP["models"][m]["cv_mae"])]
           for m in fc.SEED_MODELS], [1.4, 2.0, 2.0, 0.9])
    figure(7)

    h1("Python Implementation")
    para("Key functions are shown with their comments. Every function is small, takes the data as an "
         "argument, and returns a table or series so that it can be reused across horizons, models and series.")
    code(fc.make_model, "Model factory: one place that defines every learner and the optional log transform.")
    code(fc.rolling_ml, "Rolling-origin evaluation. 'usable' keeps only rows whose target was already known at the forecast origin, which is the main protection against leakage.")
    code(fc.stat_forecast, "Statistical models are refitted at every origin on the logged history.")
    code(fc.metrics, "All error measures in one function.")
    code(tm.tune, "Grid search with expanding-window cross-validation on data up to a chosen end date.")
    code(ff.future_forecast, "Forecast beyond the data: the series is extended with empty future rows, features are computed from known months only, and the model is trained on rows with known targets.")

    h1("Model Results")
    para("Results for one-month-ahead forecasts on the 20 test months, January 2014 to August 2015.")
    show = ["MAE", "RMSE", "MAPE_%", "sMAPE_%", "MASE", "R2", "Bias"]
    ordered = H1.sort_values("MAE")
    table([["Model", "MAE", "RMSE", "MAPE %", "sMAPE %", "MASE", "R2", "Bias"]] +
          [[m] + [f2(r[c]) for c in show] for m, r in ordered.iterrows()] +
          [["Top-3 validation ensemble"] + [f2(E["ensemble_test"][c]) for c in show]],
          [1.8, 0.55, 0.55, 0.65, 0.65, 0.55, 0.55, 0.55])
    para(f"The Top-3 validation ensemble (Decision Tree, Random Forest and 12-month average, the three best on "
         f"validation) was added after the single-model test results had been seen, so its test score should "
         f"be read with caution.")
    para("Validation results (2011-2013), on which the selection was made:")
    metrics_table(VAL.sort_values("MAE"), ["MAE", "RMSE", "MAPE_%", "MASE"], [2.3, 1, 1, 1, 1])
    for n in (8, 9, 10, 11, 12):
        figure(n)
    h2("Is the difference between models real?")
    table([["Model", "MAE", "95% interval", "Difference vs 12-month average", "Months better than it (of 20)"]] +
          [[m, f2(r["MAE"]), f"{r['MAE_low']:.1f} to {r['MAE_high']:.1f}",
            f"{r['diff_vs_Moving average (12)']:+.2f} ({r['diff_low_Moving average (12)']:+.1f} to {r['diff_high_Moving average (12)']:+.1f})",
            int(r["wins_vs_Moving average (12)"])] for m, r in SIG.iterrows()], [1.7, 0.6, 1.1, 1.8, 1.1])
    para("For every learned model the interval for the difference includes zero, so the ranking in the table "
         "is not statistically established. What is established is that none of the models is clearly better "
         "than the 12-month moving average.")
    h2("Stability across years")
    years = ["2011", "2012", "2013", "2014", "2015"]
    by_year = E["by_year"]
    table([["Model"] + years] + [[m] + [f2(by_year[m][y_]) for y_ in years]
                                 for m in ["Moving average (12)", "Ridge", "Decision Tree", "Random Forest", "Holt-Winters"]],
          [2.0, 0.8, 0.8, 0.8, 0.8, 0.8])
    para("MAE of one-step forecasts by year (settings for 2011-2013 were tuned on earlier data; 2014-2015 are the "
         "test months). Errors of every model are larger in 2014-2015, when demand reached a higher and more "
         "volatile level. The Decision Tree is best in 2012 and 2013 but not in 2014-2015, which shows why one "
         "good period is not enough to choose a model.")

    h1("Forecast Horizon Analysis")
    figure(13)
    piv = MET.pivot(index="model", columns="horizon", values="MAE")
    table([["Model", "1 month", "3 months", "6 months"]] +
          [[m] + [f2(r[h]) for h in (1, 3, 6)] for m, r in piv.sort_values(1).iterrows()], [2.4, 1.2, 1.2, 1.2])

    h1("Feature Selection Analysis")
    para("Feature selection was approached in four ways: correlation screening (Figure 5), regularisation inside "
         "the models, ablation of feature groups, and importance measures.")
    figure(14)
    table([["Feature set", "Features", "Ridge", "Decision Tree", "Random Forest"]] +
          [[r["variant"], int(r["features"]), f2(r["Ridge"]), f2(r["Decision Tree"]), f2(r["Random Forest"])]
           for _, r in ABL.iterrows()], [2.3, 0.8, 0.8, 1.2, 1.2])
    para("Decision: the final models use the default 17-feature set because it was fixed before the ablation "
         "was run. The ablation suggests a smaller set would do as well; this was not used to change the "
         "reported results, to avoid tuning on the test months.")
    figure(15)

    h1("Worked Example of One Forecast")
    para(f"To make the models concrete, this section follows the forecast for {WE['month']} (March 2015), when "
         f"actual delivered value was ${f2(WE['actual'])}M. Models were trained with data up to February 2015.")
    feat = WE["features"]
    table([["Feature", "Value"]] + [[k, f2(feat[k])] for k in ["lag_1", "lag_2", "lag_3", "lag_12", "roll_mean_3",
                                                              "roll_mean_12", "roll_std_3", "lines_lag", "avg_line_value_lag"]],
          [2.5, 1.5])
    para(f"Ridge: the prediction is the intercept (${f2(WE['ridge_intercept'])}M) plus the sum of each standardised "
         f"feature times its coefficient. The largest contributions were:")
    table([["Feature", "Value", "Contribution (USD M)"]] +
          [[p["feature"], f2(p["value"]), f"{p['contribution']:+.2f}"] for p in WE["ridge_parts"][:6]], [2.2, 1.4, 1.6])
    para(f"The Ridge forecast was ${f2(WE['ridge_prediction'])}M, short of the actual by "
         f"${f2(WE['actual'] - WE['ridge_prediction'])}M. The decision tree follows these rules and predicted "
         f"${f2(WE['tree_prediction'])}M:")
    text_block(WE["tree_rules"])
    para("The tree sorts months into four levels using the 6-month average, line value and volatility. March 2015 "
         "was the second-largest miss of the whole evaluation: a month with demand 83% above the 12-month "
         "average cannot be predicted from smoothed history.")

    h1("Error Analysis and Diagnostics")
    figure(16)
    figure(17)
    h2("Do a few very large orders explain the errors?")
    para(f"The share of each month's value coming from its single largest line averages {LO['avg_top1_share']:.1%}. "
         f"Across the 56 out-of-sample months, the rank correlation between absolute forecast error and this share "
         f"is {LO['corr_top1']:.2f} (largest three lines: {LO['corr_top3']:.2f}). So single giant orders are not "
         f"the explanation: months are hard to forecast because many lines are delivered together, not "
         f"because of one huge order.")
    table([["Month", "Absolute error (USD M)", "Largest line share", "Top-3 lines share"]] +
          [[w["month"][:7], f2(w["abs_error"]), f"{w['top1_share']:.1%}", f"{w['top3_share']:.1%}"] for w in LO["worst"]],
          [1.2, 1.6, 1.5, 1.5])
    h2("Bias and level shift")
    para(f"The tree and forest models under-forecast the test months by ${abs(H1.loc['Decision Tree', 'Bias']):.2f}M and "
         f"${abs(H1.loc['Random Forest', 'Bias']):.2f}M a month on average, while the 12-month average under-forecasts by "
         f"${abs(H1.loc['Moving average (12)', 'Bias']):.2f}M. Tree-based models cannot predict values higher than "
         f"those in their training data; this is a known weakness when a series is still growing.")

    h1("Prediction Intervals and Safety Buffers")
    para(f"An 80% interval was built from the validation-period forecast errors by multiplying the forecast by "
         f"the 10th and 90th percentile of actual/forecast ({np.exp(IV['log_q10']):.2f} and {np.exp(IV['log_q90']):.2f}). On the test months it "
         f"covered {IV['coverage']:.0%} of actual values, below the 80% target (Figure 9). The three-model "
         f"ensemble was also checked at six horizons:")
    table([["Horizon (months)", "Share of test months inside the 80% interval", "Backtest MAE 2011-2015", "Lower factor", "Upper factor"]] +
          [[int(r["horizon"]), f"{r['coverage_test_%']:.0f}%", f2(r["mae_backtest"]), f2(np.exp(r["q10"])), f2(np.exp(r["q90"]))]
           for _, r in CAL.iterrows()], [1.1, 2.2, 1.3, 0.9, 0.9])
    para("Coverage is between 60% and 80%, below the nominal level at most horizons, because errors in 2014-2015 "
         "were larger than in the calibration years. Intervals from a short history should be treated as "
         "optimistic; a practical rule is to add a margin.")
    para(f"Safety-buffer example: for a forecast of ${f1(FUT.loc[0, 'Ensemble'])}M in September 2015, the interval "
         f"reaches ${f1(FUT.loc[0, 'upper_80'])}M. A planner who wants to cover demand 9 months in 10 would "
         f"reserve capacity for about ${f1(FUT.loc[0, 'upper_80'])}M, which is {FUT.loc[0, 'upper_80'] / FUT.loc[0, 'Ensemble'] - 1:.0%} above the point forecast.")

    h1("Robustness Checks")
    figure(18)
    figure(19)
    h2("Forecasting relative to the recent average")
    para("A common idea is to forecast demand as a ratio of the last 12 months' average, so that the model does "
         "not need to extrapolate. This was tested for three series and three learners:")
    rel = REL.pivot_table(index=["series", "model"], columns="target_form", values="MAE").reset_index()
    table([["Series", "Model", "MAE on level", "MAE on ratio"]] +
          [[r["series"], r["model"], f2(r["level"]), f2(r["relative"])] for _, r in rel.iterrows()], [1.5, 2.0, 1.4, 1.4])
    para("The ratio form helps in some cases (Random Forest on value, 7.67 to 7.39) and hurts in others "
         "(Ridge on value, 7.55 to 8.27). It is not a consistent improvement, so it was not adopted.")

    h1("Forecast and Planning Use")
    figure(20)
    table([["Month", "Decision Tree", "Random Forest", "12-month average", "Ensemble", "80% interval"]] +
          [[r["month"][:7], f1(r["Decision Tree"]), f1(r["Random Forest"]), f1(r["Moving average (12)"]),
            f1(r["Ensemble"]), f"{f1(r['lower_80'])} to {f1(r['upper_80'])}"] for _, r in FUT.iterrows()],
          [0.9, 1.1, 1.1, 1.2, 0.9, 1.3])
    para("Figures in USD million. The models agree closely for the next three months and diverge for January "
         "and February 2016, where the Random Forest and Decision Tree see more demand. Because the data "
         "ends in 2015, these forecasts illustrate the method and cannot be checked.")

    h1("Logistics Insights")
    bullets([f"Planning level: average delivered value of about ${f1(FUT['Ensemble'].mean())}M a month, with a one-in-ten chance that a month exceeds about ${f1(FUT['upper_80'].mean())}M.",
             "Demand is driven by order cycles, not seasons (ANOVA p = 0.26), so inventory should follow the rolling level rather than a calendar pattern.",
             "Month-to-month swings are large; quarterly totals cut percentage error by roughly a third or more compared with monthly figures (36.0% to 23.7% for the Decision Tree, 36.1% to 25.1% for the 12-month average).",
             "Order counts are easier to predict than order value (MASE 0.87 to 0.98 against 1.14 or more), so workload planning for handling staff can be more precise than cost planning.",
             "Supply from regional distribution centres is the most volatile channel (MASE up to 2.01), consistent with it absorbing demand peaks; it is where buffer stock matters most.",
             "Week 2 found late deliveries concentrated in the distribution-centre channel. Together, these results suggest that volatility and lateness are linked in that channel; the data cannot show whether one causes the other."])

    h1("Challenges Encountered")
    table([["Challenge", "How it was handled"],
           ["Only 104 months of data; 72 usable training rows", "Simple models, strong regularisation, bootstrap intervals, and honest statements about uncertainty"],
           ["Risk of leakage through lag features", "Features rebuilt for every horizon; training rows limited to months known at the origin"],
           ["Level of demand rose 68% between training and test", "Tested relative targets; reported tree-model bias"],
           ["Early-warning series affected by missing undelivered lines", "Used only in an ablation; excluded from final models"],
           ["Choosing a model without peeking at the test set", "Two-stage procedure with a validation window"],
           ["Comparing raw and log targets caused a parameter-name error in the grid search", "Every model is wrapped in the same target-transform object so parameter names are identical"],
           ["Hyperparameter grids growing large", "Small grids; chosen values reported"]], [2.8, 3.5])

    h1("Limitations")
    bullets(["Only delivered shipments are recorded, so unfilled or cancelled demand is not visible.",
             "20 test months are few; intervals for differences between models include zero.",
             "No external drivers (funding, disease burden, prices, country programmes) are in the data.",
             "The interval calibration in the final-forecast step uses settings tuned on 2008-2013 to produce errors for 2011-2013, so those intervals are slightly optimistic.",
             "The three-model ensemble and the ablation were run after the single-model test results were seen.",
             "The publisher cautions that line-level and lead-time conclusions by country or product are unreliable; forecasts here are for total demand only.",
             "The dataset ends in 2015, so the forecasts are a demonstration."])

    h1("Learning Outcomes")
    bullets(["How to turn transaction records into a time series and decide what counts as demand.",
             "Why features must be built from information available at forecast time.",
             "Why time-ordered validation is required, and how rolling-origin evaluation works.",
             "That a simple benchmark can be very hard to beat, and why it must always be included.",
             "How to quantify uncertainty with bootstrap intervals and prediction intervals.",
             "How to test an idea (ablation, relative targets, aggregation) instead of assuming it helps."])

    h1("Conclusion")
    para(f"Demand for this logistics programme grew strongly and is highly irregular from month to month. Twelve "
         f"models were compared and none was clearly better than a 12-month moving average, whose test MAE "
         f"was ${f2(H1.loc['Moving average (12)', 'MAE'])}M on a monthly mean of ${f2(E['test_mean'])}M. Machine-learning models "
         f"added no reliable accuracy because the history is short, there is no seasonality and the "
         f"month-to-month noise is large. The useful products of the analysis are a defensible planning level, "
         f"uncertainty ranges, evidence that quarterly forecasts are far more reliable than monthly ones, and a "
         f"clear list of the data that would be needed to do better: order books, funding cycles and "
         f"stock-out records.")

    h1("References")
    for ref in ["USAID. Supply Chain Shipment Pricing Data. https://data.usaid.gov/d/a3rc-nmf6",
                "Downloaded copy. https://github.com/MatheusNelvam/DB2-RDF-Project",
                "Hyndman, R. J. and Athanasopoulos, G. Forecasting: Principles and Practice, 3rd edition. https://otexts.com/fpp3/",
                "Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast accuracy. International Journal of Forecasting, 22(4).",
                "scikit-learn documentation, TimeSeriesSplit and permutation importance. https://scikit-learn.org/stable/",
                "statsmodels documentation. https://www.statsmodels.org/stable/",
                "pandas documentation. https://pandas.pydata.org/docs/",
                "python-docx documentation. https://python-docx.readthedocs.io/"]:
        para(ref, style="List Number")

    for heading in headings:
        p = anchor.insert_paragraph_before(f"{heading}\t{pages.get(heading, '')}")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.tab_stops.add_tab_stop(Inches(6.3), 2, 1)
    doc.save(REPORT)
    return headings


def measure_pages(headings):
    """Find heading page numbers with LibreOffice, if available."""
    if not (shutil.which("soffice") and shutil.which("pdftotext")):
        return {}
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", tmp, str(REPORT)],
                       check=True, capture_output=True)
        text = subprocess.run(["pdftotext", "-layout", str(Path(tmp) / (REPORT.stem + ".pdf")), "-"],
                              check=True, capture_output=True, text=True).stdout.split("\f")
    return {h: n for n, page in enumerate(text, 1) for line in page.splitlines()
            for h in headings if line.strip() == h}


if __name__ == "__main__":
    found = measure_pages(build({}))
    build(found)
    print(f"Saved {REPORT}; {len(found)} headings paginated")
