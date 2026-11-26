from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1] / "outputs/sector-rotation"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Task 3 · Financial features and supervised learning datasets

This notebook constructs and audits inputs for a future **opportunity classifier** (next-three-month
industry outperformance) and **risk regressor** (next-three-month annualized realized volatility).
There are exactly 15 unique raw features: 14 numeric and one categorical industry identifier.
No models, encoders, scalers, imputers, automated feature selectors or new investment strategies
are fitted or implemented.

Run `python src/download_data.py`, `python src/preprocess_data.py --daily-factors-only`,
`python src/build_ml_dataset.py`, then the test suite before running this notebook in the project kernel.
Training outcomes cover 1990–2009, validation outcomes 2010–2014, and historical evaluation outcomes
2015–2025. The last period was already inspected in Task 2 and is **not an untouched holdout**.
""")
code("""
from pathlib import Path
import json
import hashlib
import sys
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
assert (ROOT / "src/build_ml_dataset.py").exists()
sys.path.insert(0, str(ROOT / "src"))
PROCESSED, OUT = ROOT / "data/processed", ROOT / "results/features"
""")
md("""
## A. Data transformation and provenance

We use all four processed financial inputs. Monthly industry returns determine momentum and future
returns; daily industry returns determine historical and future risk. Monthly factors supply market
returns and factor spreads; daily factors supply daily RF and market returns for beta and market risk.
Raw ZIPs and CSV bytes are preserved. The fourth source was added to the existing download/parser
pipeline. The following actual raw excerpt and inspection report establish its table boundaries.
""")
code("""
raw = ROOT / "data/raw/F-F_Research_Data_Factors_daily.csv"
lines = raw.read_text().splitlines()
print("\\n".join(f"{i+1}: {line}" for i, line in enumerate(lines[:10])))
ingestion = json.loads((OUT / "daily_factor_validation.json").read_text())
display(pd.DataFrame(ingestion["tables"]).drop(columns="columns"))
display(ingestion["summary"])
display(ingestion["alignment"])
""")
code("""
industry_monthly = pd.read_csv(PROCESSED / "industry_returns_monthly.csv", index_col="date", parse_dates=["date"])
industry_daily = pd.read_csv(PROCESSED / "industry_returns_daily.csv", index_col="date", parse_dates=["date"])
factors_monthly = pd.read_csv(PROCESSED / "market_factors_monthly.csv", index_col="date", parse_dates=["date"])
factors_daily = pd.read_csv(PROCESSED / "market_factors_daily.csv", index_col="date", parse_dates=["date"])
inputs = {"industry_monthly": industry_monthly, "industry_daily": industry_daily,
          "factors_monthly": factors_monthly, "factors_daily": factors_daily}
display(pd.DataFrame([{ "dataset": name, "rows": len(frame), "columns": frame.shape[1],
                       "first_date": frame.index.min(), "last_date": frame.index.max()}
                     for name, frame in inputs.items()]))
display(factors_daily.head())
""")
code("""
# A wide monthly matrix becomes industry-date observations; this is a view, not an extra predictor.
long_returns = industry_monthly.loc["1990":"2025"].reset_index().melt(
    id_vars="date", var_name="industry", value_name="monthly_return")
long_returns = long_returns.rename(columns={"date": "decision_date"})
display(long_returns.head())
print("Long monthly return rows:", len(long_returns))
date_columns = ["decision_date", "target_start_date", "target_end_date"]
panel = pd.read_csv(PROCESSED / "industry_ml_panel.csv", parse_dates=date_columns,
                    dtype={"industry": "category", "target_outperformance": "Int64"})
quarterly = pd.read_csv(PROCESSED / "industry_ml_quarterly.csv", parse_dates=date_columns,
                        dtype={"industry": "category", "target_outperformance": "Int64"})
assert not panel.duplicated(["decision_date", "industry"]).any()
assert quarterly.is_quarter_end.all()
display(panel.head(3))
""")
md("""
One observation is **one industry at one calendar month-end decision date**. The full panel keeps
432 decision dates from January 1990 through December 2025. Earlier history supplies rolling windows.
The quarterly view simply filters quarter-end decisions; it retains excluded rows and their flags.
Industry is an unordered category. CSV does not store categorical dtype, so it is explicitly restored
when loading. Targets and metadata are separate from predictors.
""")
code("""
manifest = json.loads((OUT / "feature_manifest.json").read_text())
dictionary = pd.read_csv(OUT / "feature_dictionary.csv")
opportunity_features = manifest["opportunity_features"]
risk_features = manifest["risk_features"]
numeric_features = [name for name in manifest["unique_raw_features"] if name != "industry"]
print("Opportunity:", opportunity_features)
print("Risk:", risk_features)
display(manifest["opportunity_ablation_groups"])
assert len(opportunity_features) == 13 and len(risk_features) == 8
assert len(set(opportunity_features) | set(risk_features)) == 15
assert not set(manifest["prohibited_model_inputs"]) & set(opportunity_features + risk_features)
""")
md("""
## B. Feature engineering

Every feature uses observations through the decision date only. Monthly windows use complete calendar
months. Daily windows use the observed industry/factor date union; a date mismatch remains missing,
not silently removed or forward-filled. Required windows must be fully valid.

The three groups below preserve the requested raw feature set. Future opportunity ablations may use
A, A+B and A+B+C, but no experiment is run here. `volatility_21d` and `volatility_252d` are additional
risk-model inputs already included in the union of 15; they are not extra opportunity predictors.
""")
code("""
pd.set_option("display.max_colwidth", 100)
display(dictionary[["feature", "financial_interpretation", "formula", "historical_lookback", "unit", "model_membership", "missing_handling"]])
""")
md("""
### Momentum: recent return, six months, and the exact 12–1 convention

`momentum_1m` is the completed decision-month return. `momentum_6m` compounds six returns including
that month. `momentum_12_1` compounds **11 returns from t−11 through t−1**: for 31 December 2019,
January through November 2019. This excludes the latest month rather than using a different common
12–1 naming convention. Compounding is product(1+r)−1, not summation.

The following worked calculation uses actual Softw observations. This evaluation-period example is
an integrity check of fixed definitions, not feature discovery.
""")
code("""
date, industry = pd.Timestamp("2019-12-31"), "Softw"
record = panel[(panel.decision_date == date) & (panel.industry == industry)].iloc[0]
month_returns = industry_monthly.loc["2019-01":"2019-12", industry]
display(month_returns.to_frame())
manual_momentum = {"momentum_1m": month_returns.iloc[-1],
                   "momentum_6m": np.prod(1 + month_returns.loc["2019-07":"2019-12"]) - 1,
                   "momentum_12_1": np.prod(1 + month_returns.loc["2019-01":"2019-11"]) - 1}
for name, value in manual_momentum.items():
    assert np.isclose(record[name], value, atol=1e-12)
display(pd.Series(manual_momentum, name="Independently calculated"))
""")
md("""
### Absolute historical risk, relative volatility and drawdown

Daily volatilities use sample standard deviation (`ddof=1`) times sqrt(252). Absolute volatility
measures return dispersion on an annualized scale. The 21/252 ratio compares recent dispersion with
the industry's own longer history: above 1 means recent risk is higher, below 1 lower. A zero long-run
denominator produces NaN, never infinity. Drawdown compounds 252 daily returns and includes the
initial wealth of 1 when measuring running peaks. Losses are negative decimals.
""")
code("""
history = industry_daily.loc[:date, industry].tail(252)
manual_risk = {f"volatility_{n}d": history.tail(n).std(ddof=1) * np.sqrt(252) for n in [21, 63, 252]}
manual_risk["volatility_ratio_21_252"] = manual_risk["volatility_21d"] / manual_risk["volatility_252d"]
wealth = np.r_[1.0, np.cumprod(1 + history.to_numpy())]
manual_risk["drawdown_252d"] = np.min(wealth / np.maximum.accumulate(wealth) - 1)
for name, value in manual_risk.items():
    assert np.isclose(record[name], value, atol=1e-12)
display(pd.Series(manual_risk))
print("Historical window:", history.index.min(), "through", history.index.max(), "observations:", len(history))
""")
md("""
### Daily beta: 252 matched excess-return pairs

Beta divides sample covariance of industry excess returns and market excess returns by sample
variance of market excess returns. Both use daily RF on exactly the same 252 dates. This is roughly
one trading year and the specified historical window; using monthly market returns would mix
frequencies and invalidate the calculation. Zero market variance or any missing pair yields NaN.
""")
code("""
aligned_market = factors_daily.reindex(history.index)
industry_excess = history - aligned_market.risk_free_rate
market_excess = aligned_market.market_return - aligned_market.risk_free_rate
covariance = np.cov(industry_excess, market_excess, ddof=1)[0, 1]
variance = np.var(market_excess, ddof=1)
manual_beta = covariance / variance
assert np.isclose(record.beta_252d, manual_beta, atol=1e-12)
display(pd.Series({"sample_covariance": covariance, "sample_market_variance": variance, "beta_252d": manual_beta}))
""")
md("""
### Market context and financial factor spreads

Market momentum compounds total market returns for the latest three months. Market volatility uses
the latest 63 daily total market returns. Breadth is the fraction of eligible industries with strictly
positive compounded three-month returns. Eligibility requires all three months; exactly zero is not
positive. The eligible industry count is audit metadata, not an additional feature.

SMB and HML are three-month **sums of return spreads**, not compounded investable-portfolio returns.
All five market-context variables have the same value for every industry on a decision date.
""")
code("""
market_months = factors_monthly.loc["2019-10":"2019-12"]
industry_months = industry_monthly.loc["2019-10":"2019-12"]
eligible = industry_months.notna().all()
three_month_returns = (1 + industry_months.loc[:, eligible]).prod() - 1
manual_context = {"market_momentum_3m": np.prod(1 + market_months.market_return) - 1,
                  "market_volatility_63d": factors_daily.loc[:date, "market_return"].tail(63).std(ddof=1) * np.sqrt(252),
                  "market_breadth_3m": (three_month_returns > 0).sum() / eligible.sum(),
                  "smb_3m": market_months.size_factor_return.sum(), "hml_3m": market_months.value_factor_return.sum()}
for name, value in manual_context.items():
    assert np.isclose(record[name], value, atol=1e-12)
display(pd.Series(manual_context))
print("Positive industries:", (three_month_returns > 0).sum(), "Eligible industries:", eligible.sum())
display(market_months[["market_return", "size_factor_return", "value_factor_return"]])
""")
md("""
## C. Target construction and temporal separation

Historical feature window **→ decision date → next three complete calendar months**.
For 31 December 2019 the target period is 1 January–31 March 2020. Industry and market returns
compound separately. Their difference is future excess return *relative to the market*, not a
risk-free excess return. Strict industry outperformance yields class 1; ties yield 0. If either future
return is missing, the class remains missing (`Int64` with NA), never zero.

Future volatility uses actual reference trading dates inside those calendar bounds. It requires
valid industry returns on every daily market-factor date, all three months, and reference coverage
through the endpoint. Extra industry dates absent from the reference also invalidate coverage.
This uses neither a fixed 63-day horizon nor historical volatility as a substitute target.
""")
code("""
start, end = record.target_start_date, record.target_end_date
future_industry = industry_monthly.loc[start:end, industry]
future_market = factors_monthly.loc[start:end, "market_return"]
reference_dates = factors_daily.loc[start:end].index
future_daily = industry_daily.reindex(reference_dates)[industry]
manual_targets = {"future_industry_return_3m": np.prod(1 + future_industry) - 1,
                  "future_market_return_3m": np.prod(1 + future_market) - 1,
                  "target_volatility_3m": future_daily.std(ddof=1) * np.sqrt(252)}
manual_targets["future_excess_return_3m"] = manual_targets["future_industry_return_3m"] - manual_targets["future_market_return_3m"]
manual_targets["target_outperformance"] = int(manual_targets["future_industry_return_3m"] > manual_targets["future_market_return_3m"])
for name, value in manual_targets.items():
    assert np.isclose(record[name], value, atol=1e-12)
print("Future window:", start, "through", end, "daily observations:", len(reference_dates))
display(pd.Series(manual_targets))
""")
md("""
### Three worked historical examples

These examples were independently recomputed from the original processed returns. Banks in January
1990 checks the first allowed decision boundary. Oil in September 2008 checks a stressed training
window. Softw in December 2019 checks the specified timing example and a subsequent high-volatility
quarter. The different daily counts illustrate why the future volatility target uses actual dates.
""")
code("""
examples = json.loads((OUT / "worked_examples.json").read_text())
for example in examples:
    display(Markdown(f"**{example['decision_date']} · {example['industry']}**"))
    display(pd.Series(example["six_month_raw_returns"], name="Actual six-month input returns"))
    display(pd.Series(example["manual_checks"], name="Independent calculations"))
    display(pd.Series(example["targets"], name="Future outcomes"))
    print("12–1 months:", example["momentum_12_1_start"], "to", example["momentum_12_1_end"])
    print("Target dates:", example["target_start"], "to", example["target_end"], "daily count:", example["future_daily_count"])
""")
md("""
### Outcome-based chronological partitions and purging

Training target windows must be entirely inside January 1990–December 2009; validation inside
January 2010–December 2014; historical evaluation inside January 2015–December 2025.
October and November 2009/2014 decisions cross these boundaries and are purged. December 2009
belongs to validation; December 2014 belongs to historical evaluation. No December 1989 decision
is invented: the first January 1990 observation predicts February–April 1990.

October–December 2025 observations retain features but have unavailable targets. Although the
source extends into 2026, none of those outcomes enter the panels. Every industry on a decision date
has the same temporal split. Model-specific eligibility flags additionally require complete features
and the corresponding target. A temporal split name alone is not an eligibility filter.
""")
code("""
boundary_dates = pd.to_datetime(["1990-01-31", "2009-09-30", "2009-10-31", "2009-11-30", "2009-12-31",
                               "2014-09-30", "2014-10-31", "2014-11-30", "2014-12-31",
                               "2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"])
boundary = panel[(panel.industry == "Banks") & panel.decision_date.isin(boundary_dates)]
display(boundary[["decision_date", "target_start_date", "target_end_date", "split", "eligible_supervised", "exclusion_reason"]])
assert panel.groupby("decision_date").split.nunique().eq(1).all()
assert (panel.target_start_date > panel.decision_date).all()
assert panel.loc[panel.target_end_date > "2025-12-31", ["target_outperformance", "target_volatility_3m"]].isna().all().all()
""")
md("""
## D. Training-period exploratory analysis

The following distributions, correlations, industry rates and time series use **only eligible training
observations**. No validation or historical evaluation data are used for feature discovery. Adjacent
monthly targets overlap, industries share shocks, and market features repeat within dates; pooled
row counts do not represent independent observations. The plots are descriptive, not hypothesis tests.
""")
code("""
training = panel[panel.split.eq("train") & panel.eligible_supervised].copy()
assert training.target_end_date.max() <= pd.Timestamp("2009-12-31")
print("Training rows:", len(training), "Decision coverage:", training.decision_date.min(), training.decision_date.max())
display(Image(filename=str(OUT / "charts/01_feature_distributions.png"), width=1100))
""")
code("""
correlation = pd.read_csv(OUT / "feature_correlation.csv", index_col="feature")
np.testing.assert_allclose(correlation, training[numeric_features].corr(), atol=1e-10)
display(Image(filename=str(OUT / "charts/02_feature_correlation.png"), width=1000))
display(pd.read_csv(OUT / "high_correlation_pairs.csv"))
""")
md("""
Pairs with absolute Pearson correlation above 0.85 are flagged. Short-, medium- and long-window
volatilities measure related quantities, so high correlation is economically plausible. No feature
is removed, and no transformed or additional predictor is introduced.

Missing counts below show both training and full-panel coverage. Final-period missing targets are
expected by design; they do not represent class 0. Classification balance outside training is reported
only for the requested descriptive comparison and dataset audit.
""")
code("""
display(pd.read_csv(OUT / "missing_values.csv"))
display(pd.read_csv(OUT / "class_balance.csv"))
display(Image(filename=str(OUT / "charts/03_class_balance.png"), width=700))
display(Image(filename=str(OUT / "charts/04_industry_outperformance.png"), width=700))
""")
code("""
display(training.target_volatility_3m.describe(percentiles=[.05, .25, .5, .75, .95]))
display(Image(filename=str(OUT / "charts/05_future_volatility.png"), width=900))
display(Image(filename=str(OUT / "charts/06_historical_future_volatility.png"), width=750))
""")
md("""
Future realized volatility is an annualized decimal and can exceed 1 (100%) in unusually volatile
windows. Such values are not silently capped. The scatter compares historical and future volatility
within training only; no regression is fitted. The following beta and breadth charts also stop at the
last training decision date. Breadth counts industries with positive returns, not weights or market caps.
""")
code("""
display(Image(filename=str(OUT / "charts/07_rolling_beta.png"), width=1000))
display(Image(filename=str(OUT / "charts/08_market_breadth.png"), width=1000))
""")
md("""
## E. Unconditional quarterly class balance versus momentum Precision@5

The comparison uses the same 44 complete outcome quarters, January 2015–December 2025, represented
by December 2014–September 2025 decisions. For each quarter the denominator is all 49 industries.
Uniform random selection has an expected hit fraction equal to that universe fraction by linearity
of expectation, even without assuming independent industry outcomes. This is a descriptive reference,
not our primary investment benchmark and not a new simulated random strategy.

The previously inspected momentum shortlist outcomes were joined on decision date and industry;
both the industry and market future returns reconcile to the Task 2 records. No baseline files changed.
""")
code("""
comparison = json.loads((OUT / "baseline_class_balance_comparison.json").read_text())
display(comparison)
universe = quarterly[(quarterly.split == "historical_evaluation") & quarterly.eligible_opportunity]
assert universe.decision_date.nunique() == 44 and len(universe) == 44 * 49
assert np.isclose(universe.target_outperformance.mean(), comparison["unconditional_outperformance_rate"])
display(Markdown(f"Unconditional hit rate: **{comparison['unconditional_outperformance_rate']:.2%}**; "
                 f"momentum Precision@5: **{comparison['momentum_precision_at_5']:.2%}**. "
                 "This difference is not a statistical significance claim."))
""")
md("""
## F. Dataset summary, leakage tests and safe use of the manifests

The monthly panel has 34 columns, but only the explicit lists supply model inputs. Dates, target
returns, split, eligibility flags, coverage counts and reasons are prohibited predictors. The industry
identifier is both a key and one categorical feature; no ordinal code or encoder is fitted.
The quarterly subset keeps both eligible and excluded quarter-end observations, clearly marked.
""")
code("""
display(pd.read_csv(OUT / "split_summary.csv"))
report = json.loads((OUT / "feature_validation_report.json").read_text())
display(report)
print("Monthly shape:", panel.shape, "Quarterly shape:", quarterly.shape)
print("Industries:", panel.industry.nunique(), "Decision dates:", panel.decision_date.nunique())
print("Opportunity feature count:", len(opportunity_features), "Risk feature count:", len(risk_features))
""")
code("""
# Selection of model-ready data only: no estimator is fitted.
opportunity_train = panel.loc[panel.split.eq("train") & panel.eligible_opportunity]
risk_train = panel.loc[panel.split.eq("train") & panel.eligible_risk]
X_opportunity = opportunity_train[opportunity_features]
y_opportunity = opportunity_train["target_outperformance"]
X_risk = risk_train[risk_features]
y_risk = risk_train["target_volatility_3m"]
print("Opportunity inputs / target:", X_opportunity.shape, y_opportunity.shape)
print("Risk inputs / target:", X_risk.shape, y_risk.shape)
assert not set(X_opportunity.columns) & set(manifest["prohibited_model_inputs"])
assert not set(X_risk.columns) & set(manifest["prohibited_model_inputs"])
""")
code("""
for filename, expected in report["source_sha256"].items():
    assert hashlib.sha256((PROCESSED / filename).read_bytes()).hexdigest() == expected
print((OUT / "test_execution.log").read_text())
""")
md("""
The tests cover exact financial formulas, aligned excess-return beta, zero denominators, incomplete
windows, ties and missing targets. Perturbing future industry returns and future factors leaves
historical features unchanged. Truncating future data also leaves historical features unchanged.
Target tests enforce nonoverlap with history, outcome-based partition membership and the 2025 cutoff.
Existing ingestion and baseline tests run alongside the new tests.

Kenneth French portfolios are research portfolios, not directly tradable ETFs. All history is a revised
snapshot. Month-end information availability follows Task 2's assumption; historical publication
timestamps have not been independently established. Using factor dates as the calendar detects
source mismatches, but cannot independently detect a date absent from both sources. No imputation,
scaling, encoding, selection, training, hyperparameter search, volatility model, portfolio optimization
or ML backtest has been performed. Task 3 stops with construction and validation of these datasets.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"display_name": "Python (sector-rotation)", "language": "python", "name": "sector-rotation"}
nbf.write(notebook, root / "notebooks/03_feature_engineering.ipynb")
print(f"Created {len(cells)} cells")
