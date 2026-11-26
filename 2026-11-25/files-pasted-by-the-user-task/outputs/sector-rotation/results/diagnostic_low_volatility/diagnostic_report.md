# Pure low-volatility benchmarks — exploratory diagnostic

Evaluation: January 2015–December 2025; 44 decisions from 31 December 2014 through 30 September 2025; 49 eligible industries at every decision, five holdings at 20% each. No missing dates or excluded candidates.

Historical-only chooses the five lowest 63-day volatilities. Forecast-only chooses the five lowest frozen XGBoost predicted volatilities. These are the existing average-percentile scoring rule at lambda=1; ties use industry identifier ascending. The opportunity term has exactly zero weight.

| strategy           | label                      | gross_cagr   | net_cagr_25bps   | annualized_volatility   |   gross_sharpe |   net_sharpe_25bps | maximum_drawdown   | net_maximum_drawdown_25bps   | average_turnover   | precision_at_5   |
|:-------------------|:---------------------------|:-------------|:-----------------|:------------------------|---------------:|-------------------:|:-------------------|:-----------------------------|:-------------------|:-----------------|
| low_vol_historical | Historical risk only       | 8.52%        | 7.97%            | 13.29%                  |          0.539 |              0.501 | -19.34%            | -19.34%                      | 51.12%             | 42.27%           |
| low_vol_predicted  | Forecast risk only         | 7.62%        | 7.14%            | 13.03%                  |          0.482 |              0.448 | -19.96%            | -19.96%                      | 43.87%             | 40.91%           |
| C                  | Momentum + historical risk | 9.07%        | 8.43%            | 13.45%                  |          0.572 |              0.528 | -16.67%            | -16.92%                      | 59.45%             | 41.82%           |
| D                  | LR + historical risk       | 10.69%       | 10.04%           | 13.80%                  |          0.668 |              0.624 | -20.78%            | -20.78%                      | 59.56%             | 45.00%           |
| E                  | Momentum + forecast risk   | 8.29%        | 7.78%            | 12.74%                  |          0.539 |              0.502 | -19.56%            | -19.56%                      | 47.78%             | 41.82%           |
| F                  | LR + forecast risk         | 10.20%       | 9.68%            | 12.86%                  |          0.671 |              0.634 | -19.17%            | -19.17%                      | 47.44%             | 44.09%           |

Volatility and unqualified maximum drawdown above use gross monthly returns. Net drawdown is supplied separately. Turnover is average one-way quarterly turnover including initial cash-to-invested formation. Precision@5 uses strict next-quarter compounded industry outperformance over the market. Shortlist overlap below is contemporaneous shared holdings divided by five, not consecutive-quarter retention. Costs reuse the original multiplicative first-month debit and drifted holdings.

| strategy           | comparison   |   mean_common_holdings |   mean_overlap_fraction |   identical_quarters |   quarters |
|:-------------------|:-------------|-----------------------:|------------------------:|---------------------:|-----------:|
| low_vol_historical | C            |                3.40909 |                0.681818 |                    5 |         44 |
| low_vol_historical | D            |                3.43182 |                0.686364 |                    4 |         44 |
| low_vol_historical | E            |                3.13636 |                0.627273 |                    3 |         44 |
| low_vol_historical | F            |                2.77273 |                0.554545 |                    2 |         44 |
| low_vol_predicted  | C            |                2.95455 |                0.590909 |                    3 |         44 |
| low_vol_predicted  | D            |                2.97727 |                0.595455 |                    3 |         44 |
| low_vol_predicted  | E            |                3.56818 |                0.713636 |                    4 |         44 |
| low_vol_predicted  | F            |                3.31818 |                0.663636 |                    3 |         44 |

## Answers to the diagnostic questions

1. **Opportunity signals improved realized CAGR and Sharpe over matching risk-only selection, but not every metric.** C versus historical-only added 0.55 percentage points gross CAGR and 0.027 gross Sharpe; D added 2.17 points and 0.129. E versus forecast-only added 0.68 points and 0.058; F added 2.59 points and 0.189. At 25 bps the CAGR increments were 0.46, 2.07, 0.63 and 2.54 points respectively. C slightly lowered Precision@5; D had greater volatility and a worse maximum drawdown than historical-only. The LR opportunity signal showed the larger realized gain, but this is not proof of future incremental skill.

2. **Predicted volatility did not improve risk-only return or Sharpe.** Forecast-only versus historical-only had lower gross CAGR (7.62% versus 8.52%), lower 25-bps CAGR (7.14% versus 7.97%), lower gross/net Sharpe (0.482/0.448 versus 0.539/0.501), lower Precision@5 (40.91% versus 42.27%) and a slightly worse gross maximum drawdown (−19.96% versus −19.34%). It reduced portfolio volatility from 13.29% to 13.03% and average turnover from 51.12% to 43.87%. This is a tradeoff, not dominance.

3. **F is materially related to low-volatility selection, but is not an identical shortlist.** F shares an average 3.32 of five holdings (66.36%) with forecast-only, with identical sets in only 3 of 44 quarters. Against historical-only it shares 2.77 holdings (55.45%), with identical sets in 2 quarters. Relative to forecast-only, F's gross CAGR is 2.59 points higher and portfolio volatility 0.17 points lower, while turnover is 3.57 points higher. Thus the risk preference explains much of its holdings, while the opportunity component changes roughly one to two names per quarter and materially changes realized performance. “Substantially different” has no predeclared threshold here; the overlap does not establish economic independence or statistically reliable value.

## Exploratory low-volatility diagnostic — added after Task 8

These two lambda=1 benchmarks were proposed after inspecting the 2015–2025 historical evaluation. They are exploratory; neither replaces the validation-selected lambda=0.75, changes the selected model, nor establishes a new preferred strategy. There are only 44 dependent quarterly decisions, shared shocks and repeated retrospective comparisons. No new statistical significance test, parameter search, model fitting or additional experiment was performed. The observed CAGR/Sharpe differences cannot establish reliable incremental opportunity-model skill.

The comparison separates risk-only ranking from opportunity-plus-risk ranking, but does not establish causality or covariance-aware risk management. Five equal-weight industries, monthly weight drift, revised source data and illustrative transaction costs remain the same limitations as before. Forecast-only risk reduces turnover slightly but does not dominate historical volatility. F remains substantially exposed to the same low-volatility preference; it should not be described as wholly distinct from a simple low-volatility strategy.

The original limitations, final reports, selected lambda and presentation remain preserved. This directory contains a versioned limitations document and updated presentation copy; the original 11 main slides remain unchanged.

## Reproduce

```bash
.venv/bin/python src/low_vol_diagnostic.py
.venv/bin/python src/report_low_vol_diagnostic.py
.venv/bin/python -m unittest discover -s tests -v
```

Outputs are written only to results/diagnostic_low_volatility. See preservation_check.json and test_execution.log for verification. No new data downloads or model retraining are required.

## Verification

All 118 tests passed (112 existing plus six new diagnostic tests), with zero failures. Checks cover direct bottom-five ranking, deterministic ties, opportunity/outcome invariance, lambda=1 equivalence, overlap arithmetic, actual coverage, first-month costs and preservation of C–F metrics. SHA-256 checks verified 339 prior files unchanged. The original 11 main slide and note XML files are byte-identical in the versioned deck. Updated appendix slides and limitations were rendered and visually inspected; PDF export succeeded (52 pages). No further experiments were performed.
