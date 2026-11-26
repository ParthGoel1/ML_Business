from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1] / "outputs" / "sector-rotation"
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md("""
# Task 2 · Momentum sector rotation and financial baselines

We evaluate fixed traditional strategies using the validated Task 1 CSVs: quarterly top-5
six-month momentum, quarterly equal-weight 49 industries, and the broad market total-return benchmark.
This notebook implements no ML models, supervised labels, optimization or parameter searches.
All inputs remain unchanged. Synthetic data appear only in unit tests.

**Study:** January 1990–December 2025. **Development:** 1990–2009. **Validation:** 2010–2014.
**Historical evaluation:** 2015–2025. These are reporting partitions, not trained models.
The simulation runs continuously across boundaries; earlier data supply the first lookback.

Run `python src/backtest.py` followed by `python src/evaluation.py` from the project root first.
Then select the project kernel and run all cells below. The figures and summary describe the fixed
configuration saved with these outputs; no parameters are chosen from evaluation-period performance.
""")
code("""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
import pandas as pd
from IPython.display import display, Markdown, Image

ROOT = Path.cwd().resolve()
if ROOT.name == "notebooks":
    ROOT = ROOT.parent
assert (ROOT / "src/backtest.py").exists(), "Start from the project root or notebooks directory"
sys.path.insert(0, str(ROOT / "src")))
""".replace('str(ROOT / "src")))', 'str(ROOT / "src"))'))
code("""
from baseline_strategies import momentum_at, select_top_k, equal_weights
from backtest import buy_and_hold, one_way_turnover
from evaluation import investment_metrics, verify_accounting, CONVENTIONS
OUT = ROOT / "results/baseline"
config = json.loads((OUT / "config.json").read_text())
display({key: value for key, value in config.items() if key != "input_sha256"})
""")
md("""
## 1. Inspect the unchanged inputs

Both industry and market returns are monthly simple returns in decimal units. The market series
already includes the risk-free component. Daily data are retained in the project but not needed for
this monthly-accounted baseline. A month-end date labels the return month, not verified historical
availability. The initial January 1990 allocation uses July–December 1989 returns.
""")
code("""
industry = pd.read_csv(ROOT / "data/processed/industry_returns_monthly.csv", index_col="date", parse_dates=["date"])
factors = pd.read_csv(ROOT / "data/processed/market_factors_monthly.csv", index_col="date", parse_dates=["date"])
print("Industry shape:", industry.shape, "Factor shape:", factors.shape)
display(industry.loc["1989-07":"1990-01", ["Trans", "Rtail", "Clths", "Guns", "Hlth"]])
display(factors.loc["1989-12":"1990-03", ["market_excess_return", "risk_free_rate", "market_return"]])
""")
code("""
for filename, expected_hash in config["input_sha256"].items():
    actual_hash = hashlib.sha256((ROOT / "data/processed" / filename).read_bytes()).hexdigest()
    assert actual_hash == expected_hash, f"Changed input snapshot: {filename}"
print("All three processed input hashes match the recorded backtest snapshot.")
print("Study missing cells:", industry.loc["1990":"2025"].isna().sum().sum())
""")
md("""
## 2. Financial intuition and decision timing

Momentum ranks industries by their recent compounded performance. For decision month t,
**score(i,t) = product from j=t−5 through t of (1+r(i,j)) − 1**. We do not sum returns,
skip the latest month, or use the following quarter's returns in selection. The intuition is that
recent relative strength may persist; whether it does is an empirical question, not an assumption
that guarantees returns.

The highest five scores receive initial 20% weights. Equal scores sort by ascending industry
identifier. Each name must have six finite calendar-month observations. Exclusions are logged.
Fewer than five eligible names causes an explicit failure. The equal-weight baseline allocates 1/49
to every industry. Neither baseline uses leverage or short selling.
""")
code("""
scores, exclusions = momentum_at(industry, "2014-12", lookback=config["lookback"])
shortlist = select_top_k(scores, config["k"])
display(shortlist)
display(exclusions)
assert shortlist.industry.tolist() == ["Trans", "Rtail", "Clths", "Guns", "Hlth"]
""")
code("""
# Independent direct calculation from July–December 2014, with no holding returns.
signal_window = industry.loc["2014-07":"2014-12"]
manual_scores = (1 + signal_window).prod(axis=0) - 1
np.testing.assert_allclose(scores.loc[shortlist.industry], manual_scores.loc[shortlist.industry])
truncated_scores, _ = momentum_at(industry.loc[:"2014-12"], "2014-12", config["lookback"])
pd.testing.assert_series_equal(scores, truncated_scores)
print("Signals are identical after removing all post-decision observations.")
""")
md("""
## 3. Buy-and-hold accounting within each quarter

An industry starts with dollar holding w(i,0). Its subsequent value is
**V(i,m) = w(i,0) × product(1+r(i,j))** through month m. Portfolio return in a month is
sum(V(i,m))/sum(V(i,m−1))−1. End weights are V(i,m)/sum(V(i,m)). There is no monthly
reset to equal weights.

Quarterly return must independently equal **sum_i w(i,0) × [product(1+r(i,m))−1]**.
The first evaluation quarter below is reconstructed directly from source returns to demonstrate
this identity, then compared with the saved accounting outputs.
""")
code("""
initial = equal_weights(shortlist.industry)
holding_returns = industry.loc["2015-01":"2015-03", initial.index]
accounting = buy_and_hold(holding_returns, initial)
display(pd.DataFrame({"initial_weight": initial, "quarterly_industry_return": (1 + holding_returns).prod() - 1,
                      "end_weight": accounting["ending_weights"].iloc[-1]}))
display(accounting["returns"].rename("gross_monthly_portfolio_return").to_frame())
display(accounting["beginning_weights"])
""")
code("""
direct_quarter_return = float(initial @ ((1 + holding_returns).prod() - 1))
monthly_compound = float((1 + accounting["returns"]).prod() - 1)
assert np.isclose(direct_quarter_return, monthly_compound, atol=1e-12)
print(f"2015 Q1 gross return: {direct_quarter_return:.8%}")
print("All initial, beginning and ending weights sum to one:")
print(initial.sum(), accounting["beginning_weights"].sum(axis=1).tolist(), accounting["ending_weights"].sum(axis=1).tolist())
""")
md("""
## 4. Inspect full backtest records

Incomplete calendar quarters are excluded explicitly. Missing returns for an already selected
holding cause failure; replacing that name based on future availability would introduce hindsight.
The delivered study has complete calendar coverage, no eligibility exclusions, and no missing
realized returns. All three strategies use the same 144 quarters.

The CSVs record decisions, holding bounds, ranked scores, realized returns, monthly weight drift,
pre-rebalance turnover and assumed fee fractions. Cost-adjusted returns appear alongside gross
returns in the monthly and quarterly return tables.
""")
code("""
tables = {}
for name in ["monthly_portfolio_returns", "quarterly_portfolio_returns", "quarterly_selections", "portfolio_weights", "turnover"]:
    frame = pd.read_csv(OUT / f"{name}.csv")
    for column in ["date", "decision_date", "holding_start", "holding_end"]:
        if column in frame:
            frame[column] = pd.to_datetime(frame[column])
    tables[name] = frame
monthly, quarterly = tables["monthly_portfolio_returns"], tables["quarterly_portfolio_returns"]
selections, weights, turnover = tables["quarterly_selections"], tables["portfolio_weights"], tables["turnover"]
display(pd.DataFrame({name: {"rows": len(frame), "columns": len(frame.columns)} for name, frame in tables.items()}).T)
""")
code("""
display(selections.loc[selections.holding_end == "2015-03-31"])
for name in ["eligibility_exclusions", "excluded_holding_periods"]:
    frame = pd.read_csv(OUT / f"{name}.csv")
    print(name, "rows:", len(frame))
display(verify_accounting(monthly, quarterly, weights))
""")
md("""
## 5. Turnover and illustrative trading costs

One-way turnover is half the absolute target-versus-drifted weight changes, including residual cash.
Initial investment from cash is 100% turnover. Subsequent complete replacement is also 100%.
Gross traded risky notional, counting buys and sells separately, is additionally recorded and is
usually twice one-way turnover after initial formation.

The assumed 10/25 basis points apply **once to one-way turnover**, not to each buy and sell leg.
The cost is an ex-ante target-weight approximation charged to pre-rebalance portfolio wealth:
**fee fraction = (bps/10000) × turnover**. First holding-month net return is
**(1−fee fraction)(1+gross return)−1**; later monthly returns are unchanged. Relative holdings
still drift identically because fees proportionally reduce invested wealth. This does not model exact
share trades, costs of fee-funded sales, price impact, taxes or capacity. Market benchmark costs are
not modeled because it is a published series rather than a specified tradable product.

There is one initial formation in 1990. Reported subperiod wealth is rebased to $100 without resetting
holdings or turnover at the development/validation/evaluation boundaries.
""")
code("""
previous = weights[(weights.strategy == "momentum") & (weights.date == "2014-12-31")].set_index("industry").ending_weight
target = selections[selections.holding_end == "2015-03-31"].set_index("industry").initial_weight
manual_turnover = one_way_turnover(previous, target)
record = turnover[(turnover.strategy == "momentum") & (turnover.holding_end == "2015-03-31")].iloc[0]
assert np.isclose(manual_turnover, record.one_way_turnover)
display(record.to_frame("2015 Q1 rebalance"))
""")
code("""
first_month = monthly[(monthly.strategy == "momentum") & (monthly.date == "2015-01-31")].iloc[0]
for rate in config["cost_bps"]:
    fee = manual_turnover * rate / 10000
    independently_computed_net = (1 - fee) * (1 + first_month.gross_return) - 1
    assert np.isclose(first_month[f"net_return_{rate}bps"], independently_computed_net, atol=1e-12)
    print(f"{rate} bps: turnover {manual_turnover:.4%}, wealth haircut {fee:.6%}, January net return {independently_computed_net:.6%}")
""")
md("""
## 6. Evaluation conventions and period results

Monthly-frequency metrics are primary. CAGR and terminal wealth agree under monthly or quarterly
compounding, but volatility, Sharpe, Sortino and observed drawdown can differ by frequency.
The return and RF series are matched at each frequency; quarterly RF compounds three monthly rates.
Drawdown includes initial wealth before the first return, so an immediate loss is counted.
""")
code("""
display(Markdown(CONVENTIONS[CONVENTIONS.index("For N observations"):CONVENTIONS.index("## Limitations")]))
performance = pd.read_csv(OUT / "strategy_performance.csv")
metric_columns = ["period", "strategy", "cumulative_return", "cagr", "annualized_volatility", "sharpe_ratio",
                  "maximum_drawdown", "sortino_ratio", "positive_quarter_fraction", "outperform_market_quarter_fraction", "final_wealth_100"]
display(performance.query("frequency == 'monthly' and return_type == 'gross_return'")[metric_columns].round(4))
""")
code("""
evaluation_metrics = performance.query("period == 'evaluation' and return_type == 'gross_return'")
display(evaluation_metrics[["strategy", "frequency", "observations", "cagr", "annualized_volatility", "sharpe_ratio", "maximum_drawdown", "sortino_ratio", "final_wealth_100"]].round(5))
for strategy in ["momentum", "equal_weight", "market"]:
    rows = evaluation_metrics[evaluation_metrics.strategy == strategy]
    assert np.ptp(rows.final_wealth_100) < 1e-7
    assert np.ptp(rows.cagr) < 1e-10
""")
md("""
## 7. Independent reference comparison

The supplied references are rounded quarterly-frequency verification values. The implementation
was not calibrated to them. A tolerance of 0.006 percentage points for CAGR/volatility, 0.0006 for
Sharpe and $0.01 for terminal wealth allows for the supplied rounding. The complete comparison
also checks the first evaluation-quarter return. Monthly Sharpe and volatility are not expected
to equal quarterly estimates because the sampling frequency differs.
""")
code("""
reference = pd.read_csv(OUT / "reference_comparison.csv")
display(reference)
assert reference.within_rounding_tolerance.all()
print("All supplied reference comparisons pass within rounding tolerance.")
""")
md("""
## 8. Wealth, drawdowns and annual returns

All figures below show the untouched historical evaluation window, 2015–2025. Each wealth chart
starts at $100 immediately before January 2015. The drawdown chart uses monthly observations and
includes that initial wealth. Annual bars compound the 12 observed monthly strategy returns.
""")
code("""
display(Image(filename=str(OUT / "01_cumulative_wealth.png"), width=1000))
display(Image(filename=str(OUT / "02_drawdowns.png"), width=1000))
""")
code("""
display(Image(filename=str(OUT / "03_annual_returns.png"), width=1000))
display(pd.read_csv(OUT / "annual_returns_evaluation.csv").round(4))
""")
md("""
## 9. Realized volatility and selection patterns

Rolling volatility is a descriptive statistic over the last 12 observed monthly returns, annualized
by sqrt(12). The first 11 evaluation months are omitted from this plot because a full window is
required. It is not a volatility forecasting model.

Frequency counts include all 49 industries, even those never selected. The heatmap has industries
as rows and holding quarters as columns; each column has exactly five selected names. Precision@5
means selected names' gross realized returns beating the market, not a supervised model score.
""")
code("""
display(Image(filename=str(OUT / "04_rolling_volatility.png"), width=1000))
diagnostics = pd.read_csv(OUT / "momentum_diagnostics.csv")
display(diagnostics.round(4))
""")
code("""
display(Image(filename=str(OUT / "05_selection_frequency.png"), width=650))
display(Image(filename=str(OUT / "06_quarterly_selections.png"), width=1100))
""")
md("""
## 10. Turnover, costs and periods of weak performance

The turnover chart uses weights drifted from the preceding quarter. Even an unchanged shortlist
may trade because quarterly rebalancing restores equal weights. The all-industry baseline also
trades to restore 1/49 weights. Cost-adjusted curves use multiplicative wealth haircuts at quarterly
starts; these are illustrative scenarios rather than measured historical implementation costs.
""")
code("""
display(Image(filename=str(OUT / "07_turnover.png"), width=1000))
display(Image(filename=str(OUT / "08_gross_vs_net.png"), width=1100))
display(performance.query("period == 'evaluation' and frequency == 'monthly'")[["strategy", "return_type", "cagr", "annualized_volatility", "sharpe_ratio", "final_wealth_100"]].round(5))
""")
code("""
evaluation_quarters = quarterly[(quarterly.strategy == "momentum") & quarterly.date.between("2015-01-01", "2025-12-31")].copy()
evaluation_quarters["relative_to_market"] = evaluation_quarters.gross_return - evaluation_quarters.market_return
display(evaluation_quarters.nsmallest(5, "gross_return")[["date", "gross_return", "market_return", "relative_to_market"]])
display(evaluation_quarters.nsmallest(5, "relative_to_market")[["date", "gross_return", "market_return", "relative_to_market"]])
""")
md("""
## 11. Findings, verification and limitations

The generated summary below answers the financial questions using the fixed baseline configuration.
The monthly Sharpe comparison matters alongside returns: a modest CAGR advantage accompanied by
substantially more volatility may offer a worse historical risk-adjusted tradeoff. Turnover costs can
absorb a small gross advantage. These findings are not used to alter parameters on the evaluation period.
""")
code("""
summary = (OUT / "baseline_summary.md").read_text()
financial_findings = summary[summary.index("## Financial findings"):summary.index("## Independent quarterly reference checks")]
display(Markdown(financial_findings))
print((OUT / "test_execution.log").read_text())
""")
code("""
display(Markdown(CONVENTIONS[CONVENTIONS.index("## Limitations"):]))
display(json.loads((OUT / "accounting_validation.json").read_text()))
print("Task 2 ends here. No ML models, optimization or further project phase is implemented.")
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata["kernelspec"] = {"display_name": "Python (sector-rotation)", "language": "python", "name": "sector-rotation"}
nbf.write(notebook, root / "notebooks/02_momentum_baseline.ipynb")
print(f"Created {len(cells)} cells")
