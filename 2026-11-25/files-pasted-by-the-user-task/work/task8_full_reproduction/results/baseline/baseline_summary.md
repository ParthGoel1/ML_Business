# Momentum baseline results

Configuration: K=5, lookback=6 months, quarterly rebalancing, study 1990-01 through 2025-12.

## Historical evaluation: monthly-frequency gross metrics

| Strategy | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Final $100 wealth |
|---|---:|---:|---:|---:|---:|---:|
| Top-K momentum | 13.62% | 21.22% | 0.618 | 1.014 | -25.24% | $407.42 |
| Equal-weight industries | 11.57% | 16.57% | 0.631 | 0.985 | -25.64% | $333.39 |
| Broad market | 13.32% | 15.54% | 0.764 | 1.196 | -24.84% | $395.52 |

## Financial findings

- Momentum outperformed the market in 47.73% of quarters; 77.27% of its quarters were positive.
- Average selected-industry outperformers: 2.295 of 5; Precision@5: 45.91%.
- Average one-way turnover: 67.36%; average shortlist overlap: 1.651 names (33.02%).
- Most frequent selections: Coal (15 quarters), Fun (12 quarters), Gold (12 quarters), Autos (10 quarters), FabPr (9 quarters).
- Gross momentum CAGR minus market CAGR is 0.31 percentage points; its volatility difference is 5.68 points. Sharpe ratios are 0.618 versus 0.764; higher terminal wealth alone does not establish better risk-adjusted performance.

Worst momentum quarters by absolute gross return:
- 2020Q1: momentum -23.45%, market -20.20%.
- 2018Q4: momentum -20.23%, market -14.54%.
- 2022Q2: momentum -19.59%, market -17.22%.

Worst momentum quarters relative to market:
- 2024Q2: momentum -5.69%, market 3.61%, gap -9.31 percentage points.
- 2016Q4: momentum -2.89%, market 4.67%, gap -7.57 percentage points.
- 2015Q3: momentum -14.58%, market -7.47%, gap -7.12 percentage points.

## Illustrative cost sensitivity

| Strategy | Return series | CAGR | Final $100 wealth |
|---|---|---:|---:|
| Top-K momentum | gross_return | 13.62% | $407.42 |
| Top-K momentum | net_return_10bps | 13.32% | $395.52 |
| Top-K momentum | net_return_25bps | 12.86% | $378.30 |
| Equal-weight industries | gross_return | 11.57% | $333.39 |
| Equal-weight industries | net_return_10bps | 11.55% | $332.93 |
| Equal-weight industries | net_return_25bps | 11.53% | $332.25 |
| Broad market | gross_return | 13.32% | $395.52 |

## Independent quarterly reference checks

| Strategy | Metric | Calculated | Supplied reference | Difference | Within rounding |
|---|---|---:|---:|---:|---|
| momentum | cagr | 0.13620997 | 0.13620000 | +0.00000997 | True |
| momentum | annualized_volatility | 0.21768928 | 0.21770000 | -0.00001072 | True |
| momentum | sharpe_ratio | 0.61042165 | 0.61000000 | +0.00042165 | True |
| momentum | final_wealth_100 | 407.42208784 | 407.42000000 | +0.00208784 | True |
| equal_weight | cagr | 0.11568291 | 0.11570000 | -0.00001709 | True |
| equal_weight | annualized_volatility | 0.17142754 | 0.17140000 | +0.00002754 | True |
| equal_weight | sharpe_ratio | 0.62225813 | 0.62200000 | +0.00025813 | True |
| equal_weight | final_wealth_100 | 333.38694097 | 333.39000000 | -0.00305903 | True |
| market | cagr | 0.13315206 | 0.13320000 | -0.00004794 | True |
| market | annualized_volatility | 0.16157821 | 0.16160000 | -0.00002179 | True |
| market | sharpe_ratio | 0.75173183 | 0.75200000 | -0.00026817 | True |
| market | final_wealth_100 | 395.52150481 | 395.52000000 | +0.00150481 | True |
| momentum | 2015Q1_return | 0.04087333 | 0.04087000 | +0.00000333 | True |

2015 Q1 ranking: Trans, Rtail, Clths, Guns, Hlth. Expected: Trans, Rtail, Clths, Guns, Hlth.

Differences within the stated rounding tolerances reflect rounded reference values and CSV serialization. Any False row requires investigation; no parameter changes are made to match references.

Development (1990–2009), validation (2010–2014), full-study and quarterly-frequency metrics are included in strategy_performance.csv. Figures show the historical evaluation window.

## Accounting and metric conventions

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

