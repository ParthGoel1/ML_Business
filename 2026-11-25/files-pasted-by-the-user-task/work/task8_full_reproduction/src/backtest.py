"""Quarterly baseline backtesting with monthly buy-and-hold accounting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_strategies import compounded_return, equal_weights, momentum_at, monthly_index, select_top_k

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "baseline"
DEFAULT_CONFIG = {"start": "1990-01", "end": "2025-12", "k": 5, "lookback": 6,
                  "cost_bps": [10, 25], "holding_months": 3,
                  "development": ["1990-01", "2009-12"],
                  "validation": ["2010-01", "2014-12"],
                  "evaluation": ["2015-01", "2025-12"]}


def one_way_turnover(previous, target):
    """Half L1 distance including residual cash; cash-to-full-investment is 1."""
    identifiers = previous.index.union(target.index)
    old = previous.reindex(identifiers, fill_value=0.0)
    new = target.reindex(identifiers, fill_value=0.0)
    for weights in (old, new):
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() > 1 + 1e-10:
            raise ValueError("Weights must be finite, long-only and unlevered")
    risky_trade = float((new - old).abs().sum())
    cash_trade = abs(float((1 - new.sum()) - (1 - old.sum())))
    return 0.5 * (risky_trade + cash_trade)


def buy_and_hold(holding_returns, initial_weights):
    """Normalize dollar holdings after each month's returns, without rebalancing."""
    frame = holding_returns.loc[:, initial_weights.index]
    if frame.empty or not np.isfinite(frame.to_numpy()).all() or (frame < -1).any().any():
        raise ValueError("Missing/invalid realized holding returns; do not select using future availability")
    if (initial_weights < 0).any() or not np.isclose(initial_weights.sum(), 1):
        raise ValueError("Initial weights must be nonnegative and sum to one")
    dollars = initial_weights.copy()
    monthly_returns, beginning, ending = [], [], []
    for date, returns in frame.iterrows():
        wealth_before = float(dollars.sum())
        beginning.append(dollars / wealth_before)
        dollars = dollars * (1 + returns)
        wealth_after = float(dollars.sum())
        if wealth_after <= 0:
            raise ValueError("Portfolio wealth exhausted")
        monthly_returns.append(wealth_after / wealth_before - 1)
        ending.append(dollars / wealth_after)
    realized = (1 + frame).prod(axis=0) - 1
    quarterly = float(initial_weights @ realized)
    np.testing.assert_allclose(compounded_return(monthly_returns), quarterly, rtol=0, atol=1e-12)
    return {"returns": pd.Series(monthly_returns, index=frame.index), "quarterly_return": quarterly,
            "beginning_weights": pd.DataFrame(beginning, index=frame.index),
            "ending_weights": pd.DataFrame(ending, index=frame.index), "industry_returns": realized}


def apply_cost(monthly_returns, turnover, basis_points):
    """Debit c*T from pre-rebalance NAV, then invest the remaining wealth."""
    fee = turnover * basis_points / 10000
    if not 0 <= fee < 1 or basis_points < 0:
        raise ValueError("Invalid transaction cost")
    net = monthly_returns.copy()
    net.iloc[0] = (1 - fee) * (1 + net.iloc[0]) - 1
    return net


def quarter_schedule(industries, factors, start, end):
    """Use only complete calendar quarters within requested and source coverage."""
    start, end = pd.Period(start, "M"), pd.Period(end, "M")
    if start > end:
        raise ValueError("start must not be after end")
    schedules, excluded = [], []
    for quarter in pd.period_range(start.asfreq("Q"), end.asfreq("Q"), freq="Q"):
        months = pd.period_range(quarter.asfreq("M", "start"), periods=3, freq="M")
        complete = months[0] >= start and months[-1] <= end
        complete = complete and months.isin(industries.index).all() and months.isin(factors.index).all()
        if not complete:
            excluded.append({"quarter": str(quarter), "reason": "Incomplete holding calendar within requested/source coverage"})
        else:
            schedules.append((months[0] - 1, months))
    return schedules, excluded


def run_backtest(industries, factors, config=None, additional_allocations=None):
    config = {**DEFAULT_CONFIG, **(config or {})}
    if config["holding_months"] != 3:
        raise ValueError("This baseline implements quarterly, three-month holding periods")
    rates = config["cost_bps"]
    if len(set(rates)) != len(rates) or any(not isinstance(rate, int) or rate < 0 for rate in rates):
        raise ValueError("Cost rates must be unique nonnegative integer basis points")
    industries, factors = monthly_index(industries), monthly_index(factors)
    schedules, skipped = quarter_schedule(industries, factors, config["start"], config["end"])
    if not schedules:
        raise ValueError("No complete quarters")
    # A middle calendar gap must not become a hidden multi-month wealth jump.
    for previous, current in zip(schedules, schedules[1:]):
        if current[1][0] != previous[1][-1] + 1:
            raise ValueError("Internal missing quarter: cannot present discontinuous returns as a continuous backtest")
    previous_weights = {"momentum": pd.Series(dtype=float), "equal_weight": pd.Series(dtype=float),
                        "market": pd.Series(dtype=float)}
    additional_allocations = additional_allocations or {}
    if set(additional_allocations) & set(previous_weights):
        raise ValueError("Additional strategy names must not replace baseline strategies")
    for strategy in additional_allocations:
        previous_weights[strategy] = pd.Series(dtype=float)
    monthly_rows, quarterly_rows, selection_rows, weight_rows, turnover_rows, eligibility_rows = [], [], [], [], [], []
    for decision, months in schedules:
        decision_date = decision.to_timestamp("M")
        start = months[0].start_time.normalize()
        end = months[-1].to_timestamp("M")
        scores, excluded = momentum_at(industries.to_timestamp("M"), str(decision), config["lookback"])
        for row in excluded.to_dict("records"):
            eligibility_rows.append({"decision_date": decision_date, **row})
        shortlist = select_top_k(scores, config["k"])
        market_monthly = factors.loc[months, "market_return"]
        rf_monthly = factors.loc[months, "risk_free_rate"]
        market_quarter = compounded_return(market_monthly)
        rf_quarter = compounded_return(rf_monthly)
        targets = {"momentum": equal_weights(shortlist.industry), "equal_weight": equal_weights(industries.columns),
                   "market": pd.Series({"market_return": 1.0})}
        for strategy, allocations in additional_allocations.items():
            if decision_date not in allocations:
                raise ValueError(f"Missing {strategy} allocation for {decision_date.date()}")
            target = allocations[decision_date]
            if not target.index.is_unique or not target.index.isin(industries.columns).all():
                raise ValueError("Unknown or duplicate industry in additional allocation")
            targets[strategy] = target
        for strategy, target in targets.items():
            holding = factors.loc[months, ["market_return"]] if strategy == "market" else industries.loc[months, target.index]
            accounting = buy_and_hold(holding, target)
            old = previous_weights[strategy]
            turnover = one_way_turnover(old, target)
            all_ids = old.index.union(target.index)
            gross_trade = float((old.reindex(all_ids, fill_value=0) - target.reindex(all_ids, fill_value=0)).abs().sum())
            series = {"gross_return": accounting["returns"]}
            fees = {}
            for rate in rates:
                # The market is a published benchmark, not a specified tradable fund.
                charged_turnover = 0 if strategy == "market" else turnover
                series[f"net_return_{rate}bps"] = apply_cost(accounting["returns"], charged_turnover, rate)
                fees[f"cost_fraction_{rate}bps"] = charged_turnover * rate / 10000
            common = {"strategy": strategy, "decision_date": decision_date, "holding_start": start, "holding_end": end}
            quarter_values = {column: compounded_return(values) for column, values in series.items()}
            quarterly_rows.append({**common, "date": end, **quarter_values,
                                   "risk_free_rate": rf_quarter, "market_return": market_quarter})
            turnover_rows.append({**common, "one_way_turnover": turnover, "gross_risky_traded_notional": gross_trade,
                                  "initial_formation": old.empty, "cost_modeled": strategy != "market", **fees})
            for month in months:
                date = month.to_timestamp("M")
                monthly_rows.append({**common, "date": date, **{key: values.loc[month] for key, values in series.items()},
                                     "risk_free_rate": rf_monthly.loc[month], "market_return": market_monthly.loc[month]})
                for industry in target.index:
                    weight_rows.append({**common, "date": date, "industry": industry,
                                        "initial_weight": target[industry],
                                        "beginning_weight": accounting["beginning_weights"].loc[month, industry],
                                        "ending_weight": accounting["ending_weights"].loc[month, industry],
                                        "realized_monthly_return": holding.loc[month, industry]})
            if strategy == "momentum":
                for rank, row in enumerate(shortlist.itertuples(index=False), start=1):
                    realized = accounting["industry_returns"][row.industry]
                    selection_rows.append({**common, "industry": row.industry, "rank": rank, "momentum_score": row.momentum,
                                           "initial_weight": target[row.industry],
                                           "end_weight": accounting["ending_weights"].iloc[-1][row.industry],
                                           "realized_quarterly_return": realized, "market_quarterly_return": market_quarter,
                                           "outperformed_market": bool(realized > market_quarter)})
            previous_weights[strategy] = accounting["ending_weights"].iloc[-1]
    return {"monthly_portfolio_returns": pd.DataFrame(monthly_rows),
            "quarterly_portfolio_returns": pd.DataFrame(quarterly_rows),
            "quarterly_selections": pd.DataFrame(selection_rows), "portfolio_weights": pd.DataFrame(weight_rows),
            "turnover": pd.DataFrame(turnover_rows),
            "eligibility_exclusions": pd.DataFrame(eligibility_rows, columns=["decision_date", "industry", "valid_lookback_months", "required_months", "reason"]),
            "excluded_holding_periods": pd.DataFrame(skipped, columns=["quarter", "reason"])}


def load_inputs():
    directory = ROOT / "data" / "processed"
    industries = pd.read_csv(directory / "industry_returns_monthly.csv", index_col="date", parse_dates=["date"])
    factors = pd.read_csv(directory / "market_factors_monthly.csv", index_col="date", parse_dates=["date"])
    if industries.shape[1] != 49:
        raise ValueError("Expected 49 industry portfolios")
    np.testing.assert_allclose(factors.market_return, factors.market_excess_return + factors.risk_free_rate, atol=1e-12)
    return industries, factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_CONFIG["start"])
    parser.add_argument("--end", default=DEFAULT_CONFIG["end"])
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--lookback", type=int, default=6)
    parser.add_argument("--cost-bps", type=int, nargs="+", default=[10, 25])
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    config = {**DEFAULT_CONFIG, "start": args.start, "end": args.end, "k": args.k,
              "lookback": args.lookback, "cost_bps": args.cost_bps}
    industries, factors = load_inputs()
    outputs = run_backtest(industries, factors, config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_csv(args.output_dir / f"{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.12f")
    config["input_sha256"] = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (ROOT / "data" / "processed").glob("*.csv")}
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Saved {len(outputs['monthly_portfolio_returns']) // 3} months, "
          f"{len(outputs['quarterly_portfolio_returns']) // 3} quarters per strategy to {args.output_dir}")
    print(f"Eligibility exclusions: {len(outputs['eligibility_exclusions'])}; incomplete quarters: {len(outputs['excluded_holding_periods'])}")


if __name__ == "__main__":
    main()
