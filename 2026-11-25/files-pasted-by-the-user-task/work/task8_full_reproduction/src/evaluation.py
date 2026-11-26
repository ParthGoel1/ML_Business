"""Evaluate fixed financial baselines at monthly and quarterly frequencies."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # File-based figures also work on headless machines.
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns

from baseline_strategies import compounded_return
from backtest import DEFAULT_OUTPUT

LABELS = {"momentum": "Top-K momentum", "equal_weight": "Equal-weight industries", "market": "Broad market"}
COLORS = {"momentum": "#2364aa", "equal_weight": "#d78122", "market": "#35816b"}


def drawdown_series(returns):
    """Include wealth=1 before the first return when determining running peaks."""
    wealth = (1 + returns).cumprod()
    peaks = np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:]
    return wealth / peaks - 1


def investment_metrics(returns, risk_free, periods_per_year):
    if not returns.index.equals(risk_free.index) or returns.empty:
        raise ValueError("Nonempty, aligned return and risk-free series required")
    if not np.isfinite(returns).all() or not np.isfinite(risk_free).all() or (returns <= -1).any():
        raise ValueError("Invalid metric inputs")
    excess = returns - risk_free
    final_wealth = float((1 + returns).prod())
    volatility = float(returns.std(ddof=1))
    excess_std = float(excess.std(ddof=1))
    downside = float(np.sqrt(np.mean(np.minimum(excess, 0) ** 2)))
    annualizer = np.sqrt(periods_per_year)
    return {"observations": len(returns), "cumulative_return": final_wealth - 1,
            "cagr": final_wealth ** (periods_per_year / len(returns)) - 1,
            "annualized_volatility": volatility * annualizer,
            "sharpe_ratio": float(excess.mean() / excess_std * annualizer) if excess_std > 0 else np.nan,
            "maximum_drawdown": float(drawdown_series(returns).min()),
            "sortino_ratio": float(excess.mean() / downside * annualizer) if downside > 0 else np.nan,
            "final_wealth_100": 100 * final_wealth}


def period_subset(frame, bounds, date_column="date"):
    months = frame[date_column].dt.to_period("M")
    return frame.loc[(months >= pd.Period(bounds[0], "M")) & (months <= pd.Period(bounds[1], "M"))].copy()


def evaluate_tables(monthly, quarterly, selections, turnover, config, industry_ids):
    periods = {"full_study": [config["start"], config["end"]],
               **{name: config[name] for name in ("development", "validation", "evaluation")}}
    performance_rows, diagnostic_rows, frequency_rows = [], [], []
    for period_name, bounds in periods.items():
        chosen = period_subset(selections, bounds, "holding_end")
        if chosen.empty:
            continue
        quarter_hits = chosen.groupby("holding_end").outperformed_market.sum()
        sets = chosen.groupby("holding_end").industry.apply(set)
        overlaps = [len(a & b) for a, b in zip(sets.iloc[:-1], sets.iloc[1:])]
        trades = period_subset(turnover[turnover.strategy == "momentum"], bounds, "holding_end")
        ongoing = trades.loc[~trades.initial_formation]
        diagnostic_rows.append({"period": period_name, "quarters": len(quarter_hits),
                                "average_selected_outperformers": quarter_hits.mean(),
                                "precision_at_k": chosen.outperformed_market.mean(),
                                "k": config["k"], "average_turnover": trades.one_way_turnover.mean(),
                                "average_turnover_excluding_initial_formation": ongoing.one_way_turnover.mean(),
                                "average_shortlist_overlap_count": np.mean(overlaps) if overlaps else np.nan,
                                "average_shortlist_overlap_fraction": np.mean(overlaps) / config["k"] if overlaps else np.nan})
        counts = chosen.industry.value_counts().reindex(industry_ids, fill_value=0)
        for industry, count in counts.items():
            frequency_rows.append({"period": period_name, "industry": industry, "selected_quarters": int(count),
                                   "fraction_of_quarters": count / len(quarter_hits)})
        for strategy in LABELS:
            quarter = period_subset(quarterly[quarterly.strategy == strategy], bounds).sort_values("date")
            variants = ["gross_return"] if strategy == "market" else ["gross_return", *[f"net_return_{rate}bps" for rate in config["cost_bps"]]]
            for column in variants:
                for frequency, source, annualizer in [("monthly", monthly, 12), ("quarterly", quarterly, 4)]:
                    frame = period_subset(source[source.strategy == strategy], bounds).sort_values("date").set_index("date")
                    if frame.empty:
                        continue
                    metrics = investment_metrics(frame[column], frame.risk_free_rate, annualizer)
                    performance_rows.append({"period": period_name, "strategy": strategy, "return_type": column,
                                             "frequency": frequency, "first_date": frame.index.min(), "last_date": frame.index.max(),
                                             **metrics, "positive_quarter_fraction": (quarter[column] > 0).mean(),
                                             "outperform_market_quarter_fraction": (quarter[column] > quarter.market_return + 1e-12).mean()})
    return pd.DataFrame(performance_rows), pd.DataFrame(diagnostic_rows), pd.DataFrame(frequency_rows)


def reference_comparison(performance, selections, quarterly, config):
    """Report differences without calibrating code or parameters to target values."""
    if config["k"] != 5 or config["lookback"] != 6 or config["evaluation"] != ["2015-01", "2025-12"]:
        return pd.DataFrame(columns=["strategy", "metric", "actual", "reference", "difference", "within_rounding_tolerance"])
    references = {
        "momentum": {"cagr": .1362, "annualized_volatility": .2177, "sharpe_ratio": .610, "final_wealth_100": 407.42},
        "market": {"cagr": .1332, "annualized_volatility": .1616, "sharpe_ratio": .752, "final_wealth_100": 395.52},
        "equal_weight": {"cagr": .1157, "annualized_volatility": .1714, "sharpe_ratio": .622, "final_wealth_100": 333.39},
    }
    subset = performance.query("period == 'evaluation' and frequency == 'quarterly' and return_type == 'gross_return'")
    if len(subset) != 3 or not (subset.observations == 44).all():
        return pd.DataFrame(columns=["strategy", "metric", "actual", "reference", "difference", "within_rounding_tolerance"])
    rows = []
    for row in subset.itertuples():
        for metric, expected in references[row.strategy].items():
            actual = getattr(row, metric)
            tolerance = .01 if metric == "final_wealth_100" else (.0006 if metric == "sharpe_ratio" else .00006)
            rows.append({"strategy": row.strategy, "metric": metric, "actual": actual, "reference": expected,
                         "difference": actual - expected, "within_rounding_tolerance": abs(actual - expected) <= tolerance})
    q1 = quarterly[(quarterly.strategy == "momentum") & (quarterly.date == pd.Timestamp("2015-03-31"))].iloc[0]
    rows.append({"strategy": "momentum", "metric": "2015Q1_return", "actual": q1.gross_return, "reference": .04087,
                 "difference": q1.gross_return - .04087, "within_rounding_tolerance": abs(q1.gross_return - .04087) < .00001})
    return pd.DataFrame(rows)


def verify_accounting(monthly, quarterly, weights):
    differences = []
    columns = [column for column in monthly if column == "gross_return" or column.startswith("net_return_")]
    for (strategy, end), group in monthly.groupby(["strategy", "holding_end"]):
        if len(group) != 3:
            raise ValueError("Incomplete quarter in saved monthly returns")
        quarter = quarterly[(quarterly.strategy == strategy) & (quarterly.date == end)].iloc[0]
        for column in columns:
            difference = compounded_return(group[column]) - quarter[column]
            differences.append(abs(difference))
            np.testing.assert_allclose(difference, 0, atol=5e-12, rtol=0)
    weight_sums = weights.groupby(["strategy", "date"])[["initial_weight", "beginning_weight", "ending_weight"]].sum()
    np.testing.assert_allclose(weight_sums, 1, atol=5e-11, rtol=0)
    return {"max_monthly_quarterly_error": max(differences), "weight_sums_passed": True}


def make_plots(monthly, quarterly, selections, turnover, frequencies, config, output):
    sns.set_theme(style="whitegrid", context="notebook")
    bounds = config["evaluation"]
    evaluation = period_subset(monthly, bounds)
    if evaluation.empty:
        return
    gross = evaluation.pivot(index="date", columns="strategy", values="gross_return").sort_index()
    first_date = gross.index.min() - pd.offsets.MonthEnd(1)
    title_period = f"{gross.index.min().year}–{gross.index.max().year}"

    def finish(fig, filename):
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    for strategy in LABELS:
        wealth = pd.concat([pd.Series([100.0], index=[first_date]), 100 * (1 + gross[strategy]).cumprod()])
        ax.plot(wealth, label=LABELS[strategy], color=COLORS[strategy])
    ax.set(title=f"Gross wealth from $100 · {title_period}", xlabel="Year", ylabel="Portfolio wealth ($)")
    ax.legend()
    finish(fig, "01_cumulative_wealth.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    for strategy in LABELS:
        dd = pd.concat([pd.Series([0.0], index=[first_date]), drawdown_series(gross[strategy])])
        ax.plot(dd, label=LABELS[strategy], color=COLORS[strategy])
    ax.set(title=f"Drawdowns from prior wealth peaks · {title_period}", xlabel="Year", ylabel="Drawdown")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    finish(fig, "02_drawdowns.png")

    annual = gross.groupby(gross.index.year).agg(lambda values: compounded_return(values))
    annual.to_csv(output / "annual_returns_evaluation.csv", index_label="year")
    fig, ax = plt.subplots(figsize=(12, 5))
    annual.rename(columns=LABELS).plot.bar(ax=ax, color=[COLORS[c] for c in annual.columns], width=.8)
    ax.set(title=f"Gross calendar-year returns · {title_period}", xlabel="Year", ylabel="Annual return")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title=None)
    finish(fig, "03_annual_returns.png")

    fig, ax = plt.subplots(figsize=(12, 5))
    rolling = gross.rolling(12, min_periods=12).std(ddof=1) * np.sqrt(12)
    for strategy in LABELS:
        ax.plot(rolling[strategy], label=LABELS[strategy], color=COLORS[strategy])
    ax.set(title=f"Trailing 12-month realized volatility · {title_period}", xlabel="Year", ylabel="Annualized volatility")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    finish(fig, "04_rolling_volatility.png")

    counts = frequencies[frequencies.period == "evaluation"].sort_values(["selected_quarters", "industry"])
    fig, ax = plt.subplots(figsize=(10, 13))
    ax.barh(counts.industry, counts.selected_quarters, color=COLORS["momentum"])
    ax.set(title=f"Industry selection frequency · {title_period}", xlabel="Number of quarters selected", ylabel="Industry")
    ax.grid(axis="y", visible=False)
    finish(fig, "05_selection_frequency.png")

    selected = period_subset(selections, bounds, "holding_end")
    matrix = pd.crosstab(selected.industry, selected.holding_end).reindex(index=sorted(frequencies.industry.unique()), fill_value=0)
    matrix.columns = matrix.columns.to_period("Q").astype(str)
    fig, ax = plt.subplots(figsize=(17, 13))
    sns.heatmap(matrix, cmap=["#f0f2f5", COLORS["momentum"]], vmin=0, vmax=1,
                linewidths=.3, linecolor="white", cbar_kws={"ticks": [0, 1], "label": "Selected (1) / unselected (0)"}, ax=ax)
    ax.set(title=f"Quarterly momentum shortlists · {title_period}", xlabel="Holding quarter", ylabel="Industry")
    ax.tick_params(axis="both", labelsize=8)
    ax.tick_params(axis="x", rotation=90)
    finish(fig, "06_quarterly_selections.png")

    trades = period_subset(turnover, bounds, "holding_end")
    fig, ax = plt.subplots(figsize=(12, 5))
    for strategy in ("momentum", "equal_weight"):
        group = trades[trades.strategy == strategy]
        ax.plot(group.holding_start, group.one_way_turnover, label=LABELS[strategy], color=COLORS[strategy])
    ax.set(title=f"Quarterly one-way turnover from drifted weights · {title_period}", xlabel="Rebalance quarter", ylabel="One-way turnover")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend()
    finish(fig, "07_turnover.png")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    for strategy, ax in zip(("momentum", "equal_weight"), axes):
        group = evaluation[evaluation.strategy == strategy].set_index("date").sort_index()
        for column in ["gross_return", *[f"net_return_{rate}bps" for rate in config["cost_bps"]]]:
            label = "Gross" if column == "gross_return" else column.replace("net_return_", "Net ")
            values = pd.concat([pd.Series([100.0], index=[first_date]), 100 * (1 + group[column]).cumprod()])
            ax.plot(values, label=label)
        ax.plot(100 * (1 + gross.market).cumprod(), color=COLORS["market"], linestyle="--", label="Market benchmark")
        ax.set(title=LABELS[strategy], xlabel="Year", ylabel="Wealth from $100")
        ax.legend()
    fig.suptitle(f"Illustrative trading-cost sensitivity · {title_period}")
    finish(fig, "08_gross_vs_net.png")


CONVENTIONS = """## Accounting and metric conventions

Momentum compounds exactly six calendar months through the quarter-end decision date. The next
three calendar months are held, with no skipped signal month. Ties sort by ascending industry
identifier. Incomplete lookbacks are excluded and logged. Fewer than K eligible names causes failure.
Missing realized returns cause failure rather than a hindsight substitution. Only complete calendar
quarters are admitted; internal coverage gaps fail rather than silently joining discontinuous periods.

Each quarter starts equally weighted. Monthly dollar holdings compound independently; weights drift.
Quarter return is the initial-weighted average of each industry's compounded three-month return.
The broad-market benchmark uses the supplied total market return, not Mkt-RF alone.

One-way turnover T = 0.5 × [sum_i |target_i − drifted_i| + |target_cash − prior_cash|].
Initial formation from cash has T=1 and incurs the assumed cost. Subsequent portfolios are fully
invested; a complete replacement has T=1. Gross risky traded notional (buys plus sells) is also
reported and is generally 2T after formation. The quoted 10/25 bps rates apply to T, not separately
to both buy and sell legs. A fee of cT of pre-rebalance NAV is debited before the first holding-month
return: r_net,1=(1−cT)(1+r_gross,1)−1. Later monthly returns are unchanged. Relative stock weights
are unchanged by this proportional wealth haircut. This is an illustrative target-weight cost
approximation, not an exact execution-cost or share-rounding model. Cost fractions are recorded in
turnover.csv. No fund or execution costs are imputed to the published market benchmark.

One continuous simulation begins in January 1990. Period reports rebase wealth to $100 but retain
the actual turnover from the preceding quarter; there is no new cash formation at split boundaries.
Average turnover includes every rebalance in the period; a second diagnostic excludes initial formation.
Overlap is the intersection count of consecutive shortlists within each reporting period, also divided
by K for its fractional version. Precision@K uses gross selected-industry returns versus the market.

For N observations and f=12 (monthly) or 4 (quarterly):
- Wealth multiple W = product(1+r); cumulative return W−1; CAGR = W^(f/N)−1.
- Annualized volatility = sample standard deviation(r, ddof=1) × sqrt(f).
- Sharpe = mean(r−RF) / sample standard deviation(r−RF, ddof=1) × sqrt(f).
- Sortino = mean(r−RF) / sqrt(mean(min(r−RF,0)^2)) × sqrt(f). The denominator
  includes all periods, with zero for nonnegative excess returns; the target is the matching RF return.
  Undefined zero-denominator ratios are NaN, not infinity.
- Maximum drawdown = min(W_t / running_max(1,W_1,...,W_t)−1), including initial wealth.
  Quarterly drawdown observes only quarter ends and can miss intra-quarter monthly losses.
- Quarterly RF is product(1+monthly RF)−1. Quarterly excess return is quarterly return minus
  quarterly RF. Monthly-frequency investment metrics are primary; quarterly metrics are a cross-check.
- Positive-quarter and market-outperformance fractions use complete holding quarters at both
  reporting frequencies. Ties do not outperform (numerical tolerance 1e-12 for portfolio comparisons).
- Rolling 12-month volatility is descriptive sample standard deviation × sqrt(12), not a forecast.
  The first 11 evaluation months lack a full window and are not plotted.

## Limitations

These are research portfolios, not directly tradable ETFs. Historical returns are a revised snapshot.
Month-end observations label return periods, not verified historical publication times. The simulation
assumes decision-month returns can be acted upon at the next quarter's start; historical data-release
lags are not established. Trading costs are assumptions, not observed costs. Taxes, fund fees, market
impact, liquidity, capacity and execution delays are not modeled. These portfolios cannot establish
implementable returns. Historical evaluation performance does not guarantee future returns. Parameters
were fixed in advance, with no optimization on 2015–2025. Development/validation labels partition
reporting only; no ML training or tuning occurs.
"""


def write_summary(performance, diagnostics, frequencies, quarterly, selections, reference, config, output):
    summary = ["# Momentum baseline results\n", f"Configuration: K={config['k']}, lookback={config['lookback']} months, "
               f"quarterly rebalancing, study {config['start']} through {config['end']}.\n",
               "## Historical evaluation: monthly-frequency gross metrics\n",
               "| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Final $100 wealth |\n|---|---:|---:|---:|---:|---:|---:|"]
    evaluation = performance.query("period == 'evaluation' and frequency == 'monthly' and return_type == 'gross_return'")
    for row in evaluation.itertuples():
        summary.append(f"| {LABELS[row.strategy]} | {row.cagr:.2%} | {row.annualized_volatility:.2%} | {row.sharpe_ratio:.3f} | "
                       f"{row.sortino_ratio:.3f} | {row.maximum_drawdown:.2%} | ${row.final_wealth_100:.2f} |")
    if len(evaluation) == 3:
        momentum = evaluation.set_index("strategy").loc["momentum"]
        market = evaluation.set_index("strategy").loc["market"]
        detail = diagnostics[diagnostics.period == "evaluation"].iloc[0]
        frequent = frequencies[frequencies.period == "evaluation"].sort_values(["selected_quarters", "industry"], ascending=[False, True]).head(5)
        summary.extend(["\n## Financial findings\n",
                        f"- Momentum outperformed the market in {momentum.outperform_market_quarter_fraction:.2%} of quarters; "
                        f"{momentum.positive_quarter_fraction:.2%} of its quarters were positive.",
                        f"- Average selected-industry outperformers: {detail.average_selected_outperformers:.3f} of {config['k']}; "
                        f"Precision@{config['k']}: {detail.precision_at_k:.2%}.",
                        f"- Average one-way turnover: {detail.average_turnover:.2%}; average shortlist overlap: "
                        f"{detail.average_shortlist_overlap_count:.3f} names ({detail.average_shortlist_overlap_fraction:.2%}).",
                        "- Most frequent selections: " + ", ".join(f"{row.industry} ({row.selected_quarters} quarters)" for row in frequent.itertuples()) + ".",
                        f"- Gross momentum CAGR minus market CAGR is {(momentum.cagr-market.cagr)*100:.2f} percentage points; "
                        f"its volatility difference is {(momentum.annualized_volatility-market.annualized_volatility)*100:.2f} points. "
                        f"Sharpe ratios are {momentum.sharpe_ratio:.3f} versus {market.sharpe_ratio:.3f}; "
                        "higher terminal wealth alone does not establish better risk-adjusted performance."])
        q = period_subset(quarterly[quarterly.strategy == "momentum"], config["evaluation"])
        q["relative_return"] = q.gross_return - q.market_return
        summary.append("\nWorst momentum quarters by absolute gross return:")
        for row in q.nsmallest(3, "gross_return").itertuples():
            summary.append(f"- {row.date.to_period('Q')}: momentum {row.gross_return:.2%}, market {row.market_return:.2%}.")
        summary.append("\nWorst momentum quarters relative to market:")
        for row in q.nsmallest(3, "relative_return").itertuples():
            summary.append(f"- {row.date.to_period('Q')}: momentum {row.gross_return:.2%}, market {row.market_return:.2%}, "
                           f"gap {row.relative_return*100:.2f} percentage points.")
    summary.extend(["\n## Illustrative cost sensitivity\n", "| Strategy | Return series | CAGR | Final $100 wealth |\n|---|---|---:|---:|"])
    for row in performance.query("period == 'evaluation' and frequency == 'monthly'").itertuples():
        summary.append(f"| {LABELS[row.strategy]} | {row.return_type} | {row.cagr:.2%} | ${row.final_wealth_100:.2f} |")
    summary.append("\n## Independent quarterly reference checks\n")
    if reference.empty:
        summary.append("Reference comparison is not applicable to this configuration or available evaluation coverage.")
    else:
        summary.append("| Strategy | Metric | Calculated | Supplied reference | Difference | Within rounding |\n|---|---|---:|---:|---:|---|")
        for row in reference.itertuples():
            summary.append(f"| {row.strategy} | {row.metric} | {row.actual:.8f} | {row.reference:.8f} | {row.difference:+.8f} | {row.within_rounding_tolerance} |")
        first = selections[selections.holding_end == pd.Timestamp("2015-03-31")].sort_values("rank")
        summary.append("\n2015 Q1 ranking: " + ", ".join(first.industry) + ". Expected: Trans, Rtail, Clths, Guns, Hlth.")
        summary.append("\nDifferences within the stated rounding tolerances reflect rounded reference values and CSV serialization. "
                       "Any False row requires investigation; no parameter changes are made to match references.")
    summary.extend(["\nDevelopment (1990–2009), validation (2010–2014), full-study and quarterly-frequency metrics "
                    "are included in strategy_performance.csv. Figures show the historical evaluation window.\n", CONVENTIONS])
    (output / "baseline_summary.md").write_text("\n".join(summary) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output_dir
    config = json.loads((output / "config.json").read_text())
    tables = {}
    for name in ("monthly_portfolio_returns", "quarterly_portfolio_returns", "quarterly_selections", "portfolio_weights", "turnover"):
        frame = pd.read_csv(output / f"{name}.csv")
        for column in ("date", "decision_date", "holding_start", "holding_end"):
            if column in frame:
                frame[column] = pd.to_datetime(frame[column])
        tables[name] = frame
    monthly, quarterly = tables["monthly_portfolio_returns"], tables["quarterly_portfolio_returns"]
    selections, weights, turnover = tables["quarterly_selections"], tables["portfolio_weights"], tables["turnover"]
    verification = verify_accounting(monthly, quarterly, weights)
    industry_ids = sorted(weights.loc[weights.strategy == "equal_weight", "industry"].unique())
    performance, diagnostics, frequencies = evaluate_tables(monthly, quarterly, selections, turnover, config, industry_ids)
    reference = reference_comparison(performance, selections, quarterly, config)
    for name, frame in [("strategy_performance", performance), ("momentum_diagnostics", diagnostics),
                        ("industry_selection_frequency", frequencies), ("reference_comparison", reference)]:
        frame.to_csv(output / f"{name}.csv", index=False, float_format="%.12f")
    first = selections[selections.holding_end == pd.Timestamp("2015-03-31")].sort_values("rank").industry.tolist()
    verification["first_2015_selection"] = first
    verification["reference_checks_passed"] = bool(reference.within_rounding_tolerance.all()) if len(reference) else None
    (output / "accounting_validation.json").write_text(json.dumps(verification, indent=2) + "\n")
    make_plots(monthly, quarterly, selections, turnover, frequencies, config, output)
    write_summary(performance, diagnostics, frequencies, quarterly, selections, reference, config, output)
    print(performance.query("period == 'evaluation' and return_type == 'gross_return'")[["strategy", "frequency", "cagr", "annualized_volatility", "sharpe_ratio", "final_wealth_100"]].to_string(index=False))
    print("Accounting validation:", verification)


if __name__ == "__main__":
    main()
