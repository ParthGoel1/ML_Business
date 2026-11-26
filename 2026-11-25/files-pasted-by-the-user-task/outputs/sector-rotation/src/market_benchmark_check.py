"""Post-evaluation check of the frozen LR strategy (B) against the broad market; no fitting or selection."""
from pathlib import Path
import numpy as np
import pandas as pd
from evaluation import investment_metrics
from robustness_analysis import block_indices, bootstrap_statistics
from train_opportunity_models import sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/diagnostic_market_benchmark'
SOURCE = ROOT / 'results/risk_aware/monthly_portfolio_returns.csv'
COSTS = [0, 25]
BLOCKS = [4, 2, 8]  # Task 7 primary block length first, then its sensitivities.
REPLICATIONS = 10000
METRICS = ['cagr', 'annualized_volatility', 'sharpe_ratio']


def load_returns():
    """Frozen Task 6 monthly returns; B and market share dates and RF."""
    frame = pd.read_csv(SOURCE, parse_dates=['date']).sort_values('date')
    strategy = frame[frame.strategy.eq('B')].set_index('date')
    market = frame[frame.strategy.eq('market')].set_index('date')
    if len(strategy) != 132 or not strategy.index.equals(market.index):
        raise ValueError('Expected 132 aligned months for B and the market')
    np.testing.assert_allclose(strategy.risk_free_rate, market.risk_free_rate, atol=0, rtol=0)
    np.testing.assert_allclose(strategy.market_return, market.gross_return, atol=2e-12, rtol=0)
    return strategy, market


def alpha_beta(strategy, market, rf):
    """OLS of excess returns on market excess returns along the last axis; alpha is annualized."""
    x, m = strategy - rf, market - rf
    dx, dm = x - x.mean(axis=-1, keepdims=True), m - m.mean(axis=-1, keepdims=True)
    beta = (dx * dm).sum(axis=-1) / (dm ** 2).sum(axis=-1)
    return (x.mean(axis=-1) - beta * m.mean(axis=-1)) * 12, beta


def without_year(series, year):
    """Drop one calendar year; the remaining months are a disconnected descriptive aggregate."""
    return series[series.index.year != year]


def leave_one_year_out(strategy, market, rf):
    rows = []
    for year in [None, *sorted(set(strategy.index.year))]:
        s, m, r = [(x if year is None else without_year(x, year)) for x in (strategy, market, rf)]
        left, right = investment_metrics(s, r, 12), investment_metrics(m, r, 12)
        rows.append(dict(excluded_year='none' if year is None else year, months=len(s),
                         **{f'lr_{k}': left[k] for k in METRICS}, **{f'market_{k}': right[k] for k in METRICS},
                         **{f'{k}_difference': left[k] - right[k] for k in METRICS}))
    return pd.DataFrame(rows)


def quarters(series):
    return series.to_numpy().reshape(44, 3)


def bootstrap_differences(strategy, market, rf, block, replications=REPLICATIONS):
    """Paired Task 7 moving-block draws applied identically to B, market and RF."""
    indices = block_indices(44, block, replications)
    s, m, r = quarters(strategy), quarters(market), quarters(rf)
    left, right = bootstrap_statistics(s, r, indices), bootstrap_statistics(m, r, indices)
    result = {k: left[k] - right[k] for k in METRICS}
    quarterly = np.expm1(np.log1p(s).sum(axis=1)) - np.expm1(np.log1p(m).sum(axis=1))
    result['mean_quarterly_return'] = quarterly[indices].mean(axis=1)
    flat = [x[indices].reshape(len(indices), -1) for x in (s, m, r)]
    result['annualized_alpha'], result['beta'] = alpha_beta(*flat)
    return result


def point_estimates(strategy, market, rf):
    left, right = investment_metrics(strategy, rf, 12), investment_metrics(market, rf, 12)
    q = np.expm1(np.log1p(quarters(strategy)).sum(axis=1)) - np.expm1(np.log1p(quarters(market)).sum(axis=1))
    alpha, beta = alpha_beta(strategy.to_numpy(), market.to_numpy(), rf.to_numpy())
    return {**{k: left[k] - right[k] for k in METRICS}, 'mean_quarterly_return': q.mean(),
            'annualized_alpha': float(alpha), 'beta': float(beta)}, q


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame_b, frame_m = load_returns()
    rf, market = frame_b.risk_free_rate, frame_m.gross_return
    intervals, loyo, summary, years = [], [], [], []
    for cost in COSTS:
        strategy = frame_b[f'net_return_{cost}bps']
        points, q = point_estimates(strategy, market, rf)
        summary.append(dict(cost_bps=cost, **{f'lr_{k}': v for k, v in investment_metrics(strategy, rf, 12).items()},
                            **{f'market_{k}': v for k, v in investment_metrics(market, rf, 12).items()},
                            **{f'{k}_estimate': v for k, v in points.items()},
                            quarters_beating_market=int((q > 1e-12).sum()), quarters=len(q)))
        loyo.append(leave_one_year_out(strategy, market, rf).assign(cost_bps=cost))
        for year, g in strategy.groupby(strategy.index.year):
            m = market.loc[g.index]
            lr_return, market_return = (1 + g).prod() - 1, (1 + m).prod() - 1
            years.append(dict(cost_bps=cost, year=year, lr_return=lr_return, market_return=market_return,
                              difference=lr_return - market_return))
        for block in BLOCKS:
            for metric, values in bootstrap_differences(strategy, market, rf, block).items():
                low, high = np.quantile(values, [.025, .975])
                reference = 1 if metric == 'beta' else 0
                intervals.append(dict(cost_bps=cost, block_quarters=block, replications=REPLICATIONS, metric=metric,
                                      estimate=points[metric], lower_95=low, upper_95=high, reference_value=reference,
                                      interval_includes_reference=bool(low <= reference <= high)))
    for name, data in [('summary', pd.DataFrame(summary)), ('bootstrap_intervals', pd.DataFrame(intervals)),
                       ('leave_one_year_out', pd.concat(loyo, ignore_index=True)), ('calendar_year_returns', pd.DataFrame(years))]:
        data.to_csv(OUT / f'{name}.csv', index=False)
    write_json(OUT / 'diagnostic_config.json', dict(
        status='Exploratory: proposed after inspecting historical evaluation results, including the 2022 concentration',
        comparison='Frozen LR opportunity strategy (B) minus uncharged broad market', evaluation=['2015-01', '2025-12'],
        months=132, quarters=44, cost_bps=COSTS, seed=42, replications=REPLICATIONS, blocks=BLOCKS,
        method='Task 7 paired noncircular overlapping moving blocks; three months per quarter kept together',
        models_retrained=False, strategy_changed=False,
        input_sha256={str(SOURCE.relative_to(ROOT)): sha256(SOURCE)}))
    write_report(pd.DataFrame(summary), pd.DataFrame(intervals), pd.concat(loyo), pd.DataFrame(years))


def write_report(summary, intervals, loyo, years):
    gross = summary[summary.cost_bps.eq(0)].iloc[0]
    primary = intervals[intervals.block_quarters.eq(4)]
    percent = {'cagr', 'annualized_volatility', 'mean_quarterly_return', 'annualized_alpha'}
    labels = {'cagr': 'CAGR difference', 'annualized_volatility': 'Volatility difference', 'sharpe_ratio': 'Sharpe difference',
              'mean_quarterly_return': 'Mean quarterly return difference', 'annualized_alpha': 'Annualized alpha', 'beta': 'Beta'}

    def show(metric, value):
        return f'{value * 100:+.2f} pp' if metric in percent else f'{value:.3f}' if metric == 'beta' else f'{value:+.3f}'

    def interval_rows(cost):
        return '\n'.join(f'| {labels[r.metric]} | {show(r.metric, r.estimate)} | {show(r.metric, r.lower_95)} to {show(r.metric, r.upper_95)} | '
                         f'{"yes" if r.interval_includes_reference else "no"} |' for r in primary[primary.cost_bps.eq(cost)].itertuples())

    def loyo_rows(cost):
        return '\n'.join(f'| {r.excluded_year} | {r.lr_cagr:.2%} | {r.market_cagr:.2%} | {r.cagr_difference * 100:+.2f} pp | '
                         f'{r.lr_sharpe_ratio:.3f} | {r.market_sharpe_ratio:.3f} |' for r in loyo[loyo.cost_bps.eq(cost)].itertuples())

    g = years[years.cost_bps.eq(0)]
    excluded = loyo[loyo.cost_bps.eq(0) & loyo.excluded_year.ne('none')]
    negative = excluded[excluded.cagr_difference < 0].excluded_year.astype(str).tolist()
    lower_sharpe = excluded[excluded.sharpe_ratio_difference < 0].excluded_year.astype(str).tolist()
    sensitivity = intervals[intervals.block_quarters.ne(4) & intervals.metric.isin(['cagr', 'sharpe_ratio', 'annualized_alpha'])]
    agree = 'all include zero' if sensitivity.interval_includes_reference.all() else 'do not all include zero; see the CSV'
    return_metrics = primary[primary.metric.isin(['cagr', 'sharpe_ratio', 'mean_quarterly_return', 'annualized_alpha'])]
    verdict = ('Every primary interval for a return advantage includes zero, gross and at 25 bps.' if return_metrics.interval_includes_reference.all()
               else 'Some primary return-advantage intervals exclude zero; see the table.')
    text = f'''# LR opportunity strategy versus the broad market — exploratory check

Frozen strategy B (LR opportunity) against the uncharged broad market, January 2015–December 2025: 132 months, 44 quarters.
No model, strategy or parameter was changed. This check was proposed **after** inspecting the evaluation results, including the
2022 concentration it examines, so it is descriptive rather than confirmatory. Task 7 compared LR with momentum only.

## Result

Gross, LR earned {gross.lr_cagr:.2%} a year against the market's {gross.market_cagr:.2%}, with volatility {gross.lr_annualized_volatility:.2%} versus {gross.market_annualized_volatility:.2%}
and Sharpe {gross.lr_sharpe_ratio:.3f} versus {gross.market_sharpe_ratio:.3f}. It beat the market in {int(gross.quarters_beating_market)} of {int(gross.quarters)} quarters and {int((g.difference > 0).sum())} of {len(g)} calendar years.

{verdict} Two- and eight-quarter block sensitivities for CAGR, Sharpe and alpha {agree}.
The evidence does not establish that LR beats the market.

## Paired bootstrap, four-quarter blocks: gross

| Metric (LR minus market) | Estimate | 95% interval | Includes zero (one for beta)? |
|---|---:|---:|---|
{interval_rows(0)}

## Paired bootstrap, four-quarter blocks: 25 bps

| Metric (LR minus market) | Estimate | 95% interval | Includes zero (one for beta)? |
|---|---:|---:|---|
{interval_rows(25)}

Alpha and beta come from regressing LR excess returns on market excess returns. A beta near one means LR's return is not
explained by taking much more or less market exposure; it does not establish skill.

## Leaving out one calendar year: gross

Every year is excluded in turn, rather than only the year that motivated the check.

| Excluded year | LR CAGR | Market CAGR | Difference | LR Sharpe | Market Sharpe |
|---|---:|---:|---:|---:|---:|
{loyo_rows(0)}

- Years whose removal puts LR's gross CAGR below the market's: {', '.join(negative) or 'none'}.
- Years whose removal puts LR's gross Sharpe below the market's: {', '.join(lower_sharpe) or 'none'}.

Removing a year joins non-adjacent months, so these are descriptive aggregates, not tradable periods. Removing the best relative
year always hurts a strategy; the useful information is how much of the advantage depends on one year.

## Calendar-year gross returns

| Year | LR | Market | Difference |
|---|---:|---:|---:|
''' + '\n'.join(f'| {r.year} | {r.lr_return:.2%} | {r.market_return:.2%} | {r.difference * 100:+.2f} pp |' for r in g.itertuples()) + '''

## Limits

- Only 44 dependent quarters; intervals are conditional on the frozen strategy and this sample, and exclude model-selection uncertainty.
- The bootstrap reuses Task 7's seed, 10,000 paired draws and block method. Intervals including zero do not prove LR has no edge.
- Market returns carry no modeled costs. LR costs are the project's illustrative one-way-turnover charges.
- Industry portfolios are research series, not tradable securities, and the data are a revised vintage.

## Reproduce

```bash
.venv/bin/python src/market_benchmark_check.py
.venv/bin/python -m unittest discover -s tests -p "test_market_benchmark.py" -v
```
'''
    (OUT / 'diagnostic_report.md').write_text(text)


if __name__ == '__main__':
    main()
