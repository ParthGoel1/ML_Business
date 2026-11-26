# Task 3: financial features and supervised datasets

Monthly panel: 21,168 observations, 432 decision dates, 49 industries. Quarterly panel: 7,056 observations. Both retain excluded rows with eligibility flags.

Exactly 15 raw features: 14 numeric and the original categorical industry identifier. Opportunity uses 13; risk uses 8. No model or preprocessing estimator is fitted.

## Chronological partitions

| Frequency | Split | Decision dates | Rows | Eligible both models | First decision | Last decision |
|---|---|---:|---:|---:|---|---|
| monthly | train | 237 | 11613 | 11613 | 1990-01-31 | 2009-09-30 |
| monthly | purged_boundary | 4 | 196 | 0 | 2009-10-31 | 2014-11-30 |
| monthly | validation | 58 | 2842 | 2842 | 2009-12-31 | 2014-09-30 |
| monthly | historical_evaluation | 130 | 6370 | 6370 | 2014-12-31 | 2025-09-30 |
| monthly | excluded_after_cutoff | 3 | 147 | 0 | 2025-10-31 | 2025-12-31 |
| quarterly | train | 79 | 3871 | 3871 | 1990-03-31 | 2009-09-30 |
| quarterly | validation | 20 | 980 | 980 | 2009-12-31 | 2014-09-30 |
| quarterly | historical_evaluation | 44 | 2156 | 2156 | 2014-12-31 | 2025-09-30 |
| quarterly | excluded_after_cutoff | 1 | 49 | 0 | 2025-12-31 | 2025-12-31 |

Target periods must lie entirely in training (1990-01-01–2009-12-31), validation (2010-01-01–2014-12-31), or historical evaluation (2015-01-01–2025-12-31). October/November 2009 and 2014 decisions are purged. December decisions move to the next partition. The first requested decision is January 1990, so the first training target starts February 1990. October–December 2025 decisions retain features but have no targets; no 2026 outcomes are used.

## Exact feature lists

Opportunity: momentum_1m, momentum_6m, momentum_12_1, volatility_63d, volatility_ratio_21_252, drawdown_252d, beta_252d, market_momentum_3m, market_volatility_63d, market_breadth_3m, smb_3m, hml_3m, industry.

Risk: volatility_21d, volatility_63d, volatility_252d, volatility_ratio_21_252, drawdown_252d, beta_252d, market_volatility_63d, industry.

## Training-only correlation findings

- volatility_21d / volatility_63d: Pearson r = 0.8994.
- volatility_63d / volatility_252d: Pearson r = 0.8554.

These are flags, not feature-removal decisions. All specified predictors are retained. Shared market features repeat across industries; panel observations are dependent.

## Class balance

| Frequency | Split | Observations | Class 1 rate |
|---|---|---:|---:|
| monthly | train | 11613 | 50.2626% |
| monthly | validation | 2842 | 51.7241% |
| monthly | historical_evaluation | 6370 | 45.4474% |
| quarterly | train | 3871 | 49.9613% |
| quarterly | validation | 980 | 51.6327% |
| quarterly | historical_evaluation | 2156 | 46.3358% |

Across the same 44 complete 2015–2025 quarters, the unconditional universe rate is 46.3358%, versus momentum Precision@5 of 45.9091%. The unconditional rate is the expected hit rate of uniform random selection; random selection is not the primary investment benchmark. This is descriptive, not evidence of significance or a new strategy.

## Training future-volatility distribution

- count: 11613.000000
- mean: 0.218575
- std: 0.128335
- min: 0.045377
- 5%: 0.098158
- 25%: 0.137150
- 50%: 0.182894
- 75%: 0.257000
- 95%: 0.459681
- max: 1.586310

Volatility is an annualized decimal (0.25 means 25%). Windows use actual daily reference dates, not a fixed 63-day count.

## Missingness and coverage

Numeric feature missing cells: 0. Missing classification targets: 147; missing risk targets: 147. Reasons and eligible industry/trading-day counts remain audit metadata, never predictors.

Historical daily windows use the union of source industry and factor dates; any missing entry remains NaN. Beta needs 252 exact aligned pairs. No forward-fill or dropping invalid dates to extend a window. Zero volatility denominators and zero market variance yield NaN. All observed source dates align in this snapshot.

Future volatility requires reference-calendar coverage through the target calendar endpoint, observations in all three months, at least two dates, no extra industry dates outside that reference and valid industry returns on every reference date. Reference availability after an endpoint can certify calendar completeness, but no post-end return value enters the target. A missing reference trading day cannot be detected independently if absent from both files; no external exchange-calendar audit is claimed.

## Three worked historical checks

- 1990-01-31 Banks: momentum_6m=-0.187068, momentum_12_1=0.124773, beta_252d=1.012871; target 1990-02-01–1990-04-30 has 61 daily observations, industry return=-0.036635, market return=0.014196, class=0, future volatility=0.133262.
- 2008-09-30 Oil: momentum_6m=-0.118085, momentum_12_1=-0.018731, beta_252d=0.925484; target 2008-10-01–2008-12-31 has 64 daily observations, industry return=-0.176197, market return=-0.221562, class=1, future volatility=0.977559.
- 2019-12-31 Softw: momentum_6m=0.104528, momentum_12_1=0.357240, beta_252d=1.212742; target 2020-01-01–2020-03-31 has 62 daily observations, industry return=-0.099418, market return=-0.202001, class=1, future volatility=0.584556.

Detailed raw observations and independent recomputations are in worked_examples.json and the notebook.

## Usage and limitations

Read the panel with industry as an unordered category. Filter the appropriate eligibility flag and split, then select only the model's explicit feature list. Do not use target returns, counts, eligibility flags, split or dates as predictors. No scaler, encoder, imputer or feature selector has been fitted. The 12–1 convention is 11 returns from t−11 through t−1; SMB/HML are three-month sums of spreads.

Adjacent monthly target windows overlap. All industries share many shocks, so neither row-wise independence nor random splitting is appropriate. Training charts and correlations use training rows only. Validation and historical evaluation are inspected only for coverage, integrity and requested descriptive reporting. 2015–2025 was already inspected in Task 2 and is historical evaluation, not an untouched holdout.

Kenneth French portfolios are research portfolios, not directly tradable ETFs. The source is a revised historical snapshot. Month-end labels are assumed available at decisions, but historical publication timestamps are not established. No training, feature selection, additional predictors, strategy changes or ML backtests are implemented.
