# LR opportunity strategy versus the broad market — exploratory check

Frozen strategy B (LR opportunity) against the uncharged broad market, January 2015–December 2025: 132 months, 44 quarters.
No model, strategy or parameter was changed. This check was proposed **after** inspecting the evaluation results, including the
2022 concentration it examines, so it is descriptive rather than confirmatory. Task 7 compared LR with momentum only.

## Result

Gross, LR earned 16.35% a year against the market's 13.32%, with volatility 18.84% versus 15.54%
and Sharpe 0.799 versus 0.764. It beat the market in 22 of 44 quarters and 7 of 11 calendar years.

Every primary interval for a return advantage includes zero, gross and at 25 bps. Two- and eight-quarter block sensitivities for CAGR, Sharpe and alpha all include zero.
The evidence does not establish that LR beats the market.

## Paired bootstrap, four-quarter blocks: gross

| Metric (LR minus market) | Estimate | 95% interval | Includes zero (one for beta)? |
|---|---:|---:|---|
| CAGR difference | +3.04 pp | -5.18 pp to +12.49 pp | yes |
| Volatility difference | +3.30 pp | +2.11 pp to +4.56 pp | no |
| Sharpe difference | +0.035 | -0.453 to +0.500 | yes |
| Mean quarterly return difference | +0.78 pp | -1.09 pp to +2.96 pp | yes |
| Annualized alpha | +3.53 pp | -4.49 pp to +12.51 pp | yes |
| Beta | 0.974 | 0.868 to 1.058 | yes |

## Paired bootstrap, four-quarter blocks: 25 bps

| Metric (LR minus market) | Estimate | 95% interval | Includes zero (one for beta)? |
|---|---:|---:|---|
| CAGR difference | +2.37 pp | -5.85 pp to +11.83 pp | yes |
| Volatility difference | +3.29 pp | +2.10 pp to +4.53 pp | no |
| Sharpe difference | +0.005 | -0.486 to +0.471 | yes |
| Mean quarterly return difference | +0.63 pp | -1.24 pp to +2.82 pp | yes |
| Annualized alpha | +2.96 pp | -5.06 pp to +11.97 pp | yes |
| Beta | 0.973 | 0.866 to 1.057 | yes |

Alpha and beta come from regressing LR excess returns on market excess returns. A beta near one means LR's return is not
explained by taking much more or less market exposure; it does not establish skill.

## Leaving out one calendar year: gross

Every year is excluded in turn, rather than only the year that motivated the check.

| Excluded year | LR CAGR | Market CAGR | Difference | LR Sharpe | Market Sharpe |
|---|---:|---:|---:|---:|---:|
| none | 16.35% | 13.32% | +3.04 pp | 0.799 | 0.764 |
| 2015 | 17.54% | 14.72% | +2.82 pp | 0.829 | 0.823 |
| 2016 | 16.60% | 13.29% | +3.31 pp | 0.791 | 0.737 |
| 2017 | 16.24% | 12.45% | +3.78 pp | 0.765 | 0.683 |
| 2018 | 19.17% | 15.33% | +3.84 pp | 0.924 | 0.881 |
| 2019 | 14.93% | 11.72% | +3.21 pp | 0.727 | 0.668 |
| 2020 | 15.45% | 12.29% | +3.15 pp | 0.789 | 0.761 |
| 2021 | 15.54% | 12.31% | +3.23 pp | 0.738 | 0.679 |
| 2022 | 16.35% | 17.32% | -0.97 pp | 0.858 | 1.056 |
| 2023 | 15.94% | 12.06% | +3.88 pp | 0.789 | 0.709 |
| 2024 | 17.47% | 12.21% | +5.26 pp | 0.872 | 0.707 |
| 2025 | 14.73% | 12.90% | +1.83 pp | 0.723 | 0.741 |

- Years whose removal puts LR's gross CAGR below the market's: 2022.
- Years whose removal puts LR's gross Sharpe below the market's: 2022, 2025.

Removing a year joins non-adjacent months, so these are descriptive aggregates, not tradable periods. Removing the best relative
year always hurts a strategy; the useful information is how much of the advantage depends on one year.

## Calendar-year gross returns

| Year | LR | Market | Difference |
|---|---:|---:|---:|
| 2015 | 5.11% | 0.21% | +4.90 pp |
| 2016 | 13.88% | 13.58% | +0.29 pp |
| 2017 | 17.52% | 22.32% | -4.80 pp |
| 2018 | -8.43% | -5.03% | -3.40 pp |
| 2019 | 31.55% | 30.56% | +0.99 pp |
| 2020 | 25.81% | 24.07% | +1.74 pp |
| 2021 | 24.82% | 23.86% | +0.96 pp |
| 2022 | 16.42% | -19.92% | +36.34 pp |
| 2023 | 20.60% | 26.69% | -6.09 pp |
| 2024 | 5.73% | 25.02% | -19.28 pp |
| 2025 | 33.93% | 17.54% | +16.39 pp |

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
