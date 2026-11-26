# Task 7: robustness, attribution and explainability

Diagnostic only. Frozen LR, frozen XGBoost risk model, lambda=0.75 and all existing experiments remain unchanged. Two additional simple benchmarks were proposed after historical inspection and are explicitly exploratory.

## Concise cross-task findings

Tasks 1–3 established the revised French research data, financial baselines, leakage-controlled features and outcome-based partitions. Task 4 selected LR by validation; historical outperformance classification was weak despite stronger realized portfolio wealth. Task 5 improved volatility MAE and cross-sectional risk ranking, but all forecasts severely underestimated COVID volatility. Task 6 reduced portfolio risk and turnover with forecast-risk ranking while sacrificing return. Task 7 finds wide conditional uncertainty and nonuniform subperiod advantages, limiting claims of reliable ML superiority.

## Exploratory simple benchmarks

| strategy | cost_bps | cagr | annualized_volatility | sharpe_ratio | maximum_drawdown | final_wealth_100 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0.13621 | 0.21219 | 0.61849 | -0.25237 | 407.42209 |
| A | 25 | 0.12852 | 0.21197 | 0.58667 | -0.26019 | 378.10781 |
| B | 0 | 0.16353 | 0.18843 | 0.79922 | -0.22089 | 529.09613 |
| B | 25 | 0.15681 | 0.18829 | 0.76864 | -0.22089 | 496.47370 |
| momentum_12_1 | 0 | 0.14174 | 0.21390 | 0.63869 | -0.27673 | 429.76221 |
| momentum_12_1 | 25 | 0.13619 | 0.21374 | 0.61603 | -0.27673 | 407.34236 |
| risk_adjusted_momentum | 0 | 0.10268 | 0.19974 | 0.49476 | -0.30824 | 293.03798 |
| risk_adjusted_momentum | 25 | 0.09482 | 0.19946 | 0.45915 | -0.30997 | 270.86883 |

12–1 momentum improves gross CAGR over six-month momentum (14.17% versus 13.62%), but remains below LR (16.35%). Risk-adjusted six-month momentum yields 10.27%. These rules do not reproduce the full LR result here; the 12–1 result shows some improvement is achievable by a simple alternative. This is not independent confirmatory evidence and no benchmark was tuned.

## Paired comparisons: gross and 25-bps net

| comparison | cost_bps | mean_quarterly_return_difference | median_quarterly_return_difference | fraction_positive | best_decision_date | best_difference | worst_decision_date | worst_difference | turnover_difference | cagr_difference | annualized_volatility_difference | sharpe_ratio_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-A | 0 | 0.00460 | 0.00886 | 0.65909 | 2021-12-31 | 0.18009 | 2020-09-30 | -0.22340 | -0.10012 | 0.02732 | -0.02376 | 0.18072 |
| F-B | 0 | -0.01600 | 0.00018 | 0.50000 | 2022-09-30 | 0.10781 | 2021-12-31 | -0.26143 | -0.10369 | -0.06151 | -0.05980 | -0.12850 |
| F-D | 0 | -0.00137 | -0.00348 | 0.34091 | 2018-06-30 | 0.03353 | 2021-09-30 | -0.02490 | -0.12124 | -0.00493 | -0.00939 | 0.00321 |
| E-C | 0 | -0.00173 | 0.00000 | 0.40909 | 2021-12-31 | 0.04001 | 2019-12-31 | -0.04819 | -0.11678 | -0.00781 | -0.00716 | -0.03223 |
| B-A | 25 | 0.00486 | 0.00838 | 0.65909 | 2021-12-31 | 0.18162 | 2020-09-30 | -0.22295 | -0.10012 | 0.02829 | -0.02367 | 0.18198 |
| F-B | 25 | -0.01572 | -0.00028 | 0.50000 | 2022-09-30 | 0.10933 | 2021-12-31 | -0.26178 | -0.10369 | -0.06001 | -0.05975 | -0.13454 |
| F-D | 25 | -0.00106 | -0.00325 | 0.38636 | 2018-06-30 | 0.03400 | 2022-03-31 | -0.02527 | -0.12124 | -0.00357 | -0.00946 | 0.00990 |
| E-C | 25 | -0.00144 | 0.00001 | 0.50000 | 2021-12-31 | 0.03950 | 2019-12-31 | -0.04732 | -0.11678 | -0.00651 | -0.00713 | -0.02551 |

Quarterly distributions are saved in quarterly_return_differences.csv. Dates in best/worst columns are decision dates; outcomes occur over the following three months.

## Conditional moving-block uncertainty

| comparison | cost_bps | block_quarters | replications | metric | estimate | lower_95 | upper_95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-A | 0 | 4 | 10000 | cagr | 0.02732 | -0.07670 | 0.11119 |
| B-A | 0 | 4 | 10000 | sharpe_ratio | 0.18072 | -0.13278 | 0.52778 |
| B-A | 0 | 4 | 10000 | annualized_volatility | -0.02376 | -0.05612 | 0.00584 |
| B-A | 0 | 4 | 10000 | mean_quarterly_return | 0.00460 | -0.01992 | 0.02549 |
| B-A | 0 | 4 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.11364 |
| F-B | 0 | 4 | 10000 | cagr | -0.06151 | -0.13219 | 0.01417 |
| F-B | 0 | 4 | 10000 | sharpe_ratio | -0.12850 | -0.46847 | 0.27528 |
| F-B | 0 | 4 | 10000 | annualized_volatility | -0.05980 | -0.08187 | -0.04000 |
| F-B | 0 | 4 | 10000 | mean_quarterly_return | -0.01600 | -0.03216 | 0.00186 |
| F-B | 0 | 4 | 10000 | precision_at_5 | -0.04091 | -0.14545 | 0.06364 |
| F-D | 0 | 4 | 10000 | cagr | -0.00493 | -0.02349 | 0.01058 |
| F-D | 0 | 4 | 10000 | sharpe_ratio | 0.00321 | -0.12703 | 0.12317 |
| F-D | 0 | 4 | 10000 | annualized_volatility | -0.00939 | -0.01395 | -0.00465 |
| F-D | 0 | 4 | 10000 | mean_quarterly_return | -0.00137 | -0.00557 | 0.00217 |
| F-D | 0 | 4 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.02273 |
| E-C | 0 | 4 | 10000 | cagr | -0.00781 | -0.03548 | 0.01142 |
| E-C | 0 | 4 | 10000 | sharpe_ratio | -0.03223 | -0.24885 | 0.12804 |
| E-C | 0 | 4 | 10000 | annualized_volatility | -0.00716 | -0.01782 | 0.00516 |
| E-C | 0 | 4 | 10000 | mean_quarterly_return | -0.00173 | -0.00797 | 0.00255 |
| E-C | 0 | 4 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.03636 |
| B-A | 0 | 2 | 10000 | cagr | 0.02732 | -0.07069 | 0.11945 |
| B-A | 0 | 2 | 10000 | sharpe_ratio | 0.18072 | -0.14465 | 0.57814 |
| B-A | 0 | 2 | 10000 | annualized_volatility | -0.02376 | -0.05436 | 0.00528 |
| B-A | 0 | 2 | 10000 | mean_quarterly_return | 0.00460 | -0.01853 | 0.02734 |
| B-A | 0 | 2 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.12727 |
| F-B | 0 | 2 | 10000 | cagr | -0.06151 | -0.15266 | 0.01400 |
| F-B | 0 | 2 | 10000 | sharpe_ratio | -0.12850 | -0.59463 | 0.26698 |
| F-B | 0 | 2 | 10000 | annualized_volatility | -0.05980 | -0.08019 | -0.04176 |
| F-B | 0 | 2 | 10000 | mean_quarterly_return | -0.01600 | -0.03643 | 0.00186 |
| F-B | 0 | 2 | 10000 | precision_at_5 | -0.04091 | -0.15455 | 0.06364 |
| F-D | 0 | 2 | 10000 | cagr | -0.00493 | -0.02419 | 0.01363 |
| F-D | 0 | 2 | 10000 | sharpe_ratio | 0.00321 | -0.13504 | 0.13190 |
| F-D | 0 | 2 | 10000 | annualized_volatility | -0.00939 | -0.01412 | -0.00492 |
| F-D | 0 | 2 | 10000 | mean_quarterly_return | -0.00137 | -0.00569 | 0.00290 |
| F-D | 0 | 2 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.03182 |
| E-C | 0 | 2 | 10000 | cagr | -0.00781 | -0.03328 | 0.01370 |
| E-C | 0 | 2 | 10000 | sharpe_ratio | -0.03223 | -0.22699 | 0.15577 |
| E-C | 0 | 2 | 10000 | annualized_volatility | -0.00716 | -0.01688 | 0.00406 |
| E-C | 0 | 2 | 10000 | mean_quarterly_return | -0.00173 | -0.00753 | 0.00308 |
| E-C | 0 | 2 | 10000 | precision_at_5 | 0.00000 | -0.05000 | 0.03636 |
| B-A | 0 | 8 | 10000 | cagr | 0.02732 | -0.06489 | 0.08410 |
| B-A | 0 | 8 | 10000 | sharpe_ratio | 0.18072 | -0.08238 | 0.39462 |
| B-A | 0 | 8 | 10000 | annualized_volatility | -0.02376 | -0.05252 | -0.00056 |
| B-A | 0 | 8 | 10000 | mean_quarterly_return | 0.00460 | -0.01726 | 0.01926 |
| B-A | 0 | 8 | 10000 | precision_at_5 | 0.02273 | -0.05455 | 0.10000 |
| F-B | 0 | 8 | 10000 | cagr | -0.06151 | -0.11640 | 0.00640 |
| F-B | 0 | 8 | 10000 | sharpe_ratio | -0.12850 | -0.33150 | 0.24134 |
| F-B | 0 | 8 | 10000 | annualized_volatility | -0.05980 | -0.08185 | -0.03937 |
| F-B | 0 | 8 | 10000 | mean_quarterly_return | -0.01600 | -0.02838 | -0.00009 |
| F-B | 0 | 8 | 10000 | precision_at_5 | -0.04091 | -0.15000 | 0.05909 |
| F-D | 0 | 8 | 10000 | cagr | -0.00493 | -0.02300 | 0.00677 |
| F-D | 0 | 8 | 10000 | sharpe_ratio | 0.00321 | -0.12997 | 0.10019 |
| F-D | 0 | 8 | 10000 | annualized_volatility | -0.00939 | -0.01306 | -0.00410 |
| F-D | 0 | 8 | 10000 | mean_quarterly_return | -0.00137 | -0.00547 | 0.00130 |
| F-D | 0 | 8 | 10000 | precision_at_5 | -0.00909 | -0.05000 | 0.00000 |
| E-C | 0 | 8 | 10000 | cagr | -0.00781 | -0.03578 | 0.00796 |
| E-C | 0 | 8 | 10000 | sharpe_ratio | -0.03223 | -0.25409 | 0.09522 |
| E-C | 0 | 8 | 10000 | annualized_volatility | -0.00716 | -0.01743 | 0.00566 |
| E-C | 0 | 8 | 10000 | mean_quarterly_return | -0.00173 | -0.00805 | 0.00183 |
| E-C | 0 | 8 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.02727 |
| B-A | 25 | 4 | 10000 | cagr | 0.02829 | -0.07524 | 0.11187 |
| B-A | 25 | 4 | 10000 | sharpe_ratio | 0.18198 | -0.13610 | 0.53414 |
| B-A | 25 | 4 | 10000 | annualized_volatility | -0.02367 | -0.05590 | 0.00589 |
| B-A | 25 | 4 | 10000 | mean_quarterly_return | 0.00486 | -0.01968 | 0.02576 |
| B-A | 25 | 4 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.11364 |
| F-B | 25 | 4 | 10000 | cagr | -0.06001 | -0.13090 | 0.01536 |
| F-B | 25 | 4 | 10000 | sharpe_ratio | -0.13454 | -0.47800 | 0.27149 |
| F-B | 25 | 4 | 10000 | annualized_volatility | -0.05975 | -0.08155 | -0.04016 |
| F-B | 25 | 4 | 10000 | mean_quarterly_return | -0.01572 | -0.03191 | 0.00219 |
| F-B | 25 | 4 | 10000 | precision_at_5 | -0.04091 | -0.14545 | 0.06364 |
| F-D | 25 | 4 | 10000 | cagr | -0.00357 | -0.02233 | 0.01209 |
| F-D | 25 | 4 | 10000 | sharpe_ratio | 0.00990 | -0.12068 | 0.13314 |
| F-D | 25 | 4 | 10000 | annualized_volatility | -0.00946 | -0.01409 | -0.00474 |
| F-D | 25 | 4 | 10000 | mean_quarterly_return | -0.00106 | -0.00533 | 0.00255 |
| F-D | 25 | 4 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.02273 |
| E-C | 25 | 4 | 10000 | cagr | -0.00651 | -0.03413 | 0.01232 |
| E-C | 25 | 4 | 10000 | sharpe_ratio | -0.02551 | -0.24114 | 0.13049 |
| E-C | 25 | 4 | 10000 | annualized_volatility | -0.00713 | -0.01764 | 0.00499 |
| E-C | 25 | 4 | 10000 | mean_quarterly_return | -0.00144 | -0.00767 | 0.00280 |
| E-C | 25 | 4 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.03636 |
| B-A | 25 | 2 | 10000 | cagr | 0.02829 | -0.06936 | 0.12014 |
| B-A | 25 | 2 | 10000 | sharpe_ratio | 0.18198 | -0.14537 | 0.58295 |
| B-A | 25 | 2 | 10000 | annualized_volatility | -0.02367 | -0.05424 | 0.00528 |
| B-A | 25 | 2 | 10000 | mean_quarterly_return | 0.00486 | -0.01822 | 0.02762 |
| B-A | 25 | 2 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.12727 |
| F-B | 25 | 2 | 10000 | cagr | -0.06001 | -0.15076 | 0.01549 |
| F-B | 25 | 2 | 10000 | sharpe_ratio | -0.13454 | -0.60235 | 0.26231 |
| F-B | 25 | 2 | 10000 | annualized_volatility | -0.05975 | -0.08002 | -0.04185 |
| F-B | 25 | 2 | 10000 | mean_quarterly_return | -0.01572 | -0.03616 | 0.00218 |
| F-B | 25 | 2 | 10000 | precision_at_5 | -0.04091 | -0.15455 | 0.06364 |
| F-D | 25 | 2 | 10000 | cagr | -0.00357 | -0.02280 | 0.01528 |
| F-D | 25 | 2 | 10000 | sharpe_ratio | 0.00990 | -0.12833 | 0.14153 |
| F-D | 25 | 2 | 10000 | annualized_volatility | -0.00946 | -0.01429 | -0.00501 |
| F-D | 25 | 2 | 10000 | mean_quarterly_return | -0.00106 | -0.00540 | 0.00328 |
| F-D | 25 | 2 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.03182 |
| E-C | 25 | 2 | 10000 | cagr | -0.00651 | -0.03169 | 0.01465 |
| E-C | 25 | 2 | 10000 | sharpe_ratio | -0.02551 | -0.21888 | 0.15958 |
| E-C | 25 | 2 | 10000 | annualized_volatility | -0.00713 | -0.01668 | 0.00391 |
| E-C | 25 | 2 | 10000 | mean_quarterly_return | -0.00144 | -0.00720 | 0.00335 |
| E-C | 25 | 2 | 10000 | precision_at_5 | 0.00000 | -0.05000 | 0.03636 |
| B-A | 25 | 8 | 10000 | cagr | 0.02829 | -0.06363 | 0.08460 |
| B-A | 25 | 8 | 10000 | sharpe_ratio | 0.18198 | -0.08460 | 0.39766 |
| B-A | 25 | 8 | 10000 | annualized_volatility | -0.02367 | -0.05242 | -0.00062 |
| B-A | 25 | 8 | 10000 | mean_quarterly_return | 0.00486 | -0.01699 | 0.01946 |
| B-A | 25 | 8 | 10000 | precision_at_5 | 0.02273 | -0.05455 | 0.10000 |
| F-B | 25 | 8 | 10000 | cagr | -0.06001 | -0.11525 | 0.00765 |
| F-B | 25 | 8 | 10000 | sharpe_ratio | -0.13454 | -0.33758 | 0.23680 |
| F-B | 25 | 8 | 10000 | annualized_volatility | -0.05975 | -0.08148 | -0.03946 |
| F-B | 25 | 8 | 10000 | mean_quarterly_return | -0.01572 | -0.02812 | 0.00029 |
| F-B | 25 | 8 | 10000 | precision_at_5 | -0.04091 | -0.15000 | 0.05909 |
| F-D | 25 | 8 | 10000 | cagr | -0.00357 | -0.02221 | 0.00835 |
| F-D | 25 | 8 | 10000 | sharpe_ratio | 0.00990 | -0.12442 | 0.11123 |
| F-D | 25 | 8 | 10000 | annualized_volatility | -0.00946 | -0.01314 | -0.00417 |
| F-D | 25 | 8 | 10000 | mean_quarterly_return | -0.00106 | -0.00532 | 0.00174 |
| F-D | 25 | 8 | 10000 | precision_at_5 | -0.00909 | -0.05000 | 0.00000 |
| E-C | 25 | 8 | 10000 | cagr | -0.00651 | -0.03438 | 0.00864 |
| E-C | 25 | 8 | 10000 | sharpe_ratio | -0.02551 | -0.24655 | 0.09674 |
| E-C | 25 | 8 | 10000 | annualized_volatility | -0.00713 | -0.01712 | 0.00544 |
| E-C | 25 | 8 | 10000 | mean_quarterly_return | -0.00144 | -0.00776 | 0.00202 |
| E-C | 25 | 8 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.02727 |

Seed 42; 10,000 paired replications for overlapping noncircular blocks of four quarters, with two/eight-quarter sensitivity. Draw block starts uniformly from the valid consecutive blocks, concatenate, and trim to 44 quarters. All three months stay together. The same quarter indices sample every strategy, market, RF and complete-quarter hit counts. Monthly-frequency CAGR, sample-volatility and excess-return Sharpe are recomputed on each sample. Precision@5 samples quarter hit fractions, never independent industries. Realized net returns and costs are resampled without inventing trades at bootstrap block joins.

Intervals are 2.5th/97.5th percentiles conditional on fixed fitted strategies and the observed sample; they do not encompass all selection uncertainty, revisions or future regimes. Noncircular block sampling also weights boundary quarters differently from interior quarters. Only 44 quarters and multiple comparisons preclude strong significance claims. A bootstrap interval excluding zero is not a comprehensive proof of superiority.

For B−A gross CAGR, the point difference is +2.73 pp and primary interval −7.67 to +11.12 pp; Sharpe difference +0.181 has interval −0.133 to +0.528. The Precision@5 difference +2.27 pp has interval −7.27 to +11.36 pp. F−D portfolio volatility difference −0.94 pp has a primary interval entirely below zero, but its CAGR and Sharpe differences span zero. Forecast risk can have risk-reduction value without demonstrated superior returns.

## Subperiod persistence

| period | strategy | cost_bps | observations | cumulative_return | cagr | annualized_volatility | sharpe_ratio | maximum_drawdown | sortino_ratio | final_wealth_100 | average_quarterly_market_excess | precision_at_5 | turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2015-2019 | A | 0 | 60 | 0.41228 | 0.07148 | 0.13988 | 0.49393 | -0.20515 | 0.73539 | 141.22827 | -0.00886 | 0.43000 | 0.71053 |
| 2015-2019 | B | 0 | 60 | 0.69443 | 0.11123 | 0.14744 | 0.72356 | -0.17434 | 1.22794 | 169.44279 | -0.00051 | 0.51000 | 0.58846 |
| 2015-2019 | F | 0 | 60 | 0.74232 | 0.11744 | 0.10135 | 1.05260 | -0.08844 | 1.80220 | 174.23241 | -0.00025 | 0.49000 | 0.48543 |
| 2015-2019 | momentum_12_1 | 0 | 60 | 0.52328 | 0.08782 | 0.14125 | 0.59760 | -0.17628 | 0.98704 | 152.32787 | -0.00535 | 0.49000 | 0.53056 |
| 2015-2019 | risk_adjusted_momentum | 0 | 60 | 0.65397 | 0.10587 | 0.13554 | 0.73996 | -0.16998 | 1.15181 | 165.39665 | -0.00161 | 0.43000 | 0.66086 |
| 2020-2021 | A | 0 | 24 | 1.10891 | 0.45221 | 0.29071 | 1.42941 | -0.24665 | 2.74034 | 210.89073 | 0.04912 | 0.55000 | 0.60117 |
| 2020-2021 | B | 0 | 24 | 0.57040 | 0.25315 | 0.22377 | 1.11159 | -0.22089 | 1.84838 | 157.03973 | 0.00421 | 0.40000 | 0.55954 |
| 2020-2021 | F | 0 | 24 | 0.40808 | 0.18663 | 0.19065 | 0.97963 | -0.19171 | 1.65229 | 140.80800 | -0.01321 | 0.40000 | 0.58268 |
| 2020-2021 | momentum_12_1 | 0 | 24 | 0.58560 | 0.25921 | 0.30736 | 0.89404 | -0.27673 | 1.54818 | 158.55975 | 0.01191 | 0.37500 | 0.44356 |
| 2020-2021 | risk_adjusted_momentum | 0 | 24 | 0.51495 | 0.23083 | 0.30081 | 0.83364 | -0.30824 | 1.35458 | 151.49478 | 0.00605 | 0.52500 | 0.75023 |
| 2022-2025 | A | 0 | 48 | 0.36793 | 0.08147 | 0.23621 | 0.28386 | -0.20164 | 0.43528 | 136.79349 | -0.00476 | 0.45000 | 0.67629 |
| 2022-2025 | B | 0 | 48 | 0.98839 | 0.18748 | 0.21569 | 0.72500 | -0.15544 | 1.24682 | 198.83917 | 0.01991 | 0.48750 | 0.57435 |
| 2022-2025 | F | 0 | 48 | 0.18666 | 0.04371 | 0.12190 | 0.09204 | -0.11601 | 0.14404 | 118.66606 | -0.01571 | 0.40000 | 0.40643 |
| 2022-2025 | momentum_12_1 | 0 | 48 | 0.77933 | 0.15495 | 0.23493 | 0.56569 | -0.19272 | 0.91271 | 177.93275 | 0.01449 | 0.48750 | 0.45350 |
| 2022-2025 | risk_adjusted_momentum | 0 | 48 | 0.16950 | 0.03992 | 0.20685 | 0.10334 | -0.17407 | 0.14840 | 116.94981 | -0.01585 | 0.35000 | 0.76359 |

LR beats momentum in 2015–2019 (11.12% versus 7.15% CAGR) and 2022–2025 (18.75% versus 8.15%), but trails in 2020–2021 (25.32% versus 45.22%). Its advantage is not uniform. Subperiods retain realized continuous evaluation turnover/costs rather than starting from cash again. Wealth is rebased for descriptive metrics; initial wealth is included in each subperiod drawdown. Short windows are unstable. calendar_year_returns.csv and quarterly_performance.csv provide full timing detail.

## Industry and quarter attribution

| industry | A | B | B_minus_A_arithmetic_contribution | selection_count_A | selection_count_B |
| --- | --- | --- | --- | --- | --- |
| Guns | 0.02330 | 0.27655 | 0.25325 | 9 | 30 |
| Chips | 0.08919 | 0.22181 | 0.13262 | 8 | 16 |
| Clths | -0.00718 | 0.10972 | 0.11690 | 6 | 7 |
| MedEq | -0.01626 | 0.08260 | 0.09887 | 5 | 5 |
| Steel | -0.00955 | 0.08335 | 0.09290 | 7 | 2 |
| Coal | 0.35342 | 0.42717 | 0.07376 | 15 | 16 |
| Fin | 0.02164 | 0.09335 | 0.07171 | 5 | 10 |
| Oil | 0.05305 | 0.10620 | 0.05315 | 6 | 7 |
| Hlth | -0.02429 | 0.01450 | 0.03879 | 4 | 2 |
| Ships | 0.00000 | 0.03813 | 0.03813 | 0 | 9 |
| RlEst | -0.03793 | 0.00000 | 0.03793 | 5 | 0 |
| Softw | 0.12064 | 0.15558 | 0.03494 | 7 | 9 |
| ElcEq | 0.04842 | 0.07501 | 0.02659 | 2 | 11 |
| FabPr | 0.08639 | 0.10915 | 0.02276 | 9 | 8 |
| Boxes | -0.01500 | 0.00000 | 0.01500 | 2 | 0 |
| Insur | -0.01205 | 0.00000 | 0.01205 | 1 | 0 |
| Soda | 0.01811 | 0.02795 | 0.00983 | 5 | 9 |
| Agric | -0.00483 | 0.00388 | 0.00871 | 3 | 3 |
| Trans | -0.00574 | 0.00203 | 0.00776 | 2 | 4 |
| Mines | -0.02093 | -0.01495 | 0.00598 | 9 | 4 |
| Aero | 0.05329 | 0.05604 | 0.00275 | 3 | 8 |
| BusSv | -0.00177 | 0.00000 | 0.00177 | 1 | 0 |
| Smoke | 0.05679 | 0.05810 | 0.00131 | 8 | 4 |
| Toys | -0.01671 | -0.01547 | 0.00123 | 7 | 4 |
| Other | 0.00066 | 0.00000 | -0.00066 | 2 | 0 |
| Mach | 0.03682 | 0.03562 | -0.00120 | 2 | 3 |
| Books | 0.00122 | 0.00000 | -0.00122 | 1 | 0 |
| Util | 0.00156 | 0.00000 | -0.00156 | 2 | 0 |
| Banks | 0.05888 | 0.05175 | -0.00714 | 4 | 6 |
| Hshld | 0.02099 | 0.00101 | -0.01998 | 4 | 1 |
| Txtls | -0.05185 | -0.07223 | -0.02038 | 5 | 6 |
| Telcm | 0.02333 | 0.00000 | -0.02333 | 2 | 0 |
| Rtail | 0.03035 | 0.00594 | -0.02441 | 6 | 1 |
| Beer | 0.03817 | 0.01331 | -0.02486 | 3 | 2 |
| Rubbr | 0.02613 | 0.00000 | -0.02613 | 3 | 0 |
| BldMt | 0.01853 | -0.01082 | -0.02936 | 2 | 1 |
| Hardw | -0.01621 | -0.05944 | -0.04323 | 3 | 4 |
| Meals | 0.04656 | 0.00240 | -0.04416 | 2 | 2 |
| Drugs | 0.02293 | -0.02827 | -0.05119 | 3 | 2 |
| Cnstr | 0.08022 | 0.00000 | -0.08022 | 8 | 0 |
| LabEq | 0.05754 | -0.02410 | -0.08165 | 5 | 8 |
| Fun | 0.17006 | 0.01947 | -0.15059 | 12 | 2 |
| Gold | 0.16213 | 0.00119 | -0.16093 | 12 | 5 |
| Autos | 0.19975 | 0.03565 | -0.16410 | 10 | 9 |

| comparison | cost_bps | decision_date | return_difference |
| --- | --- | --- | --- |
| B-A | 0 | 2020-09-30 | -0.22340 |
| B-A | 0 | 2022-12-31 | -0.10682 |
| B-A | 0 | 2020-06-30 | -0.10496 |
| B-A | 0 | 2018-03-31 | -0.09558 |
| B-A | 0 | 2024-09-30 | -0.08228 |
| B-A | 0 | 2022-03-31 | 0.08233 |
| B-A | 0 | 2023-06-30 | 0.08594 |
| B-A | 0 | 2023-09-30 | 0.10720 |
| B-A | 0 | 2015-06-30 | 0.11578 |
| B-A | 0 | 2021-12-31 | 0.18009 |

| strategy | selected | outperformed | observations | mean_realized_return | mean_market_excess |
| --- | --- | --- | --- | --- | --- |
| A | False | False | 1038 | -0.02806 | -0.06298 |
| A | False | True | 898 | 0.09862 | 0.06352 |
| A | True | False | 119 | -0.04679 | -0.07646 |
| A | True | True | 101 | 0.13828 | 0.09700 |
| B | False | False | 1043 | -0.02900 | -0.06313 |
| B | False | True | 893 | 0.09929 | 0.06327 |
| B | True | False | 114 | -0.03901 | -0.07568 |
| B | True | True | 106 | 0.13073 | 0.09753 |

Each selected-industry quarterly contribution is 0.20×its compounded three-month return. Contributions reconcile to gross portfolio quarter returns. B−A arithmetic contributions sum across quarters; they do not sum to compounded wealth advantage. Guns, Chips, Clths, MedEq and Steel are the leading positive arithmetic contributors. Shared names cancel when both hold them at the same initial weight. Selection frequencies and negative contributors are reported explicitly. Outperformance/underperformance refers to market-relative outcomes, so an outperforming industry can still lose money; mean absolute returns and market excess are reported separately. Contributions are observational, not causal.

## Shortlist differences

| decision_date | comparison | overlap | entered | left |
| --- | --- | --- | --- | --- |
| 2014-12-31 | B-A | Guns, Hlth, Trans | LabEq, Ships | Clths, Rtail |
| 2014-12-31 | F-B | nan | Beer, Food, Hshld, Meals, Rtail | Guns, Hlth, LabEq, Ships, Trans |
| 2014-12-31 | F-A | Rtail | Beer, Food, Hshld, Meals | Clths, Guns, Hlth, Trans |
| 2019-12-31 | B-A | Chips, Toys | ElcEq, Guns, LabEq | Autos, Gold, RlEst |
| 2019-12-31 | F-B | nan | Beer, Food, Hshld, Meals, Util | Chips, ElcEq, Guns, LabEq, Toys |
| 2019-12-31 | F-A | nan | Beer, Food, Hshld, Meals, Util | Autos, Chips, Gold, RlEst, Toys |
| 2021-12-31 | B-A | Coal | Guns, Oil, Steel, Txtls | Autos, Chips, Hardw, Hshld |
| 2021-12-31 | F-B | nan | Beer, Drugs, Food, Smoke, Soda | Coal, Guns, Oil, Steel, Txtls |
| 2021-12-31 | F-A | nan | Beer, Drugs, Food, Smoke, Soda | Autos, Chips, Coal, Hardw, Hshld |

| decision_date | industry | rank | predicted_probability | logit | selected |
| --- | --- | --- | --- | --- | --- |
| 2014-12-31 | Hlth | 4 | 0.51211 | 0.04847 | True |
| 2014-12-31 | LabEq | 5 | 0.50923 | 0.03693 | True |
| 2014-12-31 | Boxes | 6 | 0.50709 | 0.02836 | False |
| 2014-12-31 | Chips | 7 | 0.50456 | 0.01823 | False |
| 2019-12-31 | Chips | 4 | 0.55773 | 0.23197 | True |
| 2019-12-31 | Toys | 5 | 0.55718 | 0.22972 | True |
| 2019-12-31 | Softw | 6 | 0.55317 | 0.21349 | False |
| 2019-12-31 | Clths | 7 | 0.55265 | 0.21138 | False |
| 2021-12-31 | Steel | 4 | 0.57592 | 0.30606 | True |
| 2021-12-31 | Txtls | 5 | 0.55850 | 0.23509 | True |
| 2021-12-31 | Mines | 6 | 0.55783 | 0.23237 | False |
| 2021-12-31 | Fin | 7 | 0.54762 | 0.19108 | False |

A ranks historical compounded six-month momentum; B ranks the frozen LR probability; F gives 75% weight to forecast-risk attractiveness percentile and 25% to LR opportunity percentile. The three example decisions retain all 49 candidates for A/B/F in shortlist_explanations.csv. Outcomes are deliberately separate in shortlist_outcomes.csv. LR cutoff examples include ranks 4–7, covering selected and rejected candidates.

The logit decomposition uses the fitted numerical scaler, industry encoder and coefficients: transformed_feature×coefficient, plus intercept. Every contribution sum matches decision_function within 1e−12. All 147 example industry-date pairs and all encoded terms are saved. Zero dummy terms remain explicit. These terms explain the fitted score, not causal economic drivers. Numerical terms for ranks 4–7 are plotted; categorical terms and intercept must also be included for the complete decision.

## Cost robustness

| strategy | cost_bps | cagr | sharpe_ratio |
| --- | --- | --- | --- |
| A | 0 | 0.13621 | 0.61849 |
| A | 10 | 0.13313 | 0.60578 |
| A | 25 | 0.12852 | 0.58667 |
| A | 50 | 0.12087 | 0.55467 |
| A | 100 | 0.10569 | 0.49020 |
| B | 0 | 0.16353 | 0.79922 |
| B | 10 | 0.16084 | 0.78701 |
| B | 25 | 0.15681 | 0.76864 |
| B | 50 | 0.15013 | 0.73789 |
| B | 100 | 0.13684 | 0.67589 |
| C | 0 | 0.09074 | 0.57164 |
| C | 10 | 0.08815 | 0.55418 |
| C | 25 | 0.08427 | 0.52787 |
| C | 50 | 0.07783 | 0.48376 |
| C | 100 | 0.06502 | 0.39471 |
| D | 0 | 0.10694 | 0.66751 |
| D | 10 | 0.10431 | 0.65022 |
| D | 25 | 0.10037 | 0.62421 |
| D | 50 | 0.09381 | 0.58067 |
| D | 100 | 0.08079 | 0.49308 |
| E | 0 | 0.08293 | 0.53941 |
| E | 10 | 0.08086 | 0.52462 |
| E | 25 | 0.07777 | 0.50236 |
| E | 50 | 0.07262 | 0.46505 |
| E | 100 | 0.06237 | 0.38980 |
| F | 0 | 0.10202 | 0.67071 |
| F | 10 | 0.09993 | 0.65610 |
| F | 25 | 0.09680 | 0.63411 |
| F | 50 | 0.09160 | 0.59727 |
| F | 100 | 0.08125 | 0.52303 |
| equal_weight | 0 | 0.11568 | 0.63106 |
| equal_weight | 10 | 0.11545 | 0.62974 |
| equal_weight | 25 | 0.11509 | 0.62775 |
| equal_weight | 50 | 0.11450 | 0.62444 |
| equal_weight | 100 | 0.11331 | 0.61777 |
| market | 0 | 0.13315 | 0.76412 |
| market | 10 | 0.13315 | 0.76412 |
| market | 25 | 0.13315 | 0.76412 |
| market | 50 | 0.13315 | 0.76412 |
| market | 100 | 0.13315 | 0.76412 |
| momentum_12_1 | 0 | 0.14174 | 0.63869 |
| momentum_12_1 | 10 | 0.13952 | 0.62964 |
| momentum_12_1 | 25 | 0.13619 | 0.61603 |
| momentum_12_1 | 50 | 0.13066 | 0.59327 |
| momentum_12_1 | 100 | 0.11966 | 0.54748 |
| risk_adjusted_momentum | 0 | 0.10268 | 0.49476 |
| risk_adjusted_momentum | 10 | 0.09953 | 0.48055 |
| risk_adjusted_momentum | 25 | 0.09482 | 0.45915 |
| risk_adjusted_momentum | 50 | 0.08700 | 0.42334 |
| risk_adjusted_momentum | 100 | 0.07149 | 0.35121 |

Costs of 0/10/25/50/100 bps apply to existing one-way turnover, with initial cash formation charged and market uncharged. Fees multiply first-month wealth; later months in each quarter have no additional rebalance fee. Existing 0/10/25-bps returns reconcile. This sensitivity is descriptive and does not select a strategy.

## What is justified and what remains unproven

LR has higher realized full-period wealth than momentum, but its advantage is not persistent across every subperiod and conditional intervals are wide. Simple 12–1 momentum achieves some improvement, while the tested risk-adjusted momentum rule underperforms. Better volatility forecasts can support lower-risk and lower-turnover shortlists, but did not establish improved investment returns. Drivers are concentrated in specific industries and quarters and may not recur. No statistical significance, causal relationship or future-performance guarantee is established. Publication timing, revised research portfolios, illustrative costs, overlapping training outcomes, validation selection and prior historical inspection remain limitations. No retraining, new predictive feature, macro data or optimizer was introduced.
