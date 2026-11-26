# Limitations

- The five-industry mandate is assumed, not a verified restriction at a named fund.
- Research portfolios are not directly tradable securities.
- Historical source data are revised; publication-time availability is unverified.
- Monthly training outcomes overlap and industries are cross-sectionally dependent.
- Only 20 validation quarters and 44 historical evaluation quarters are available.
- Baseline evaluation was previously inspected; this is not an untouched holdout.
- Repeated validation selection introduces additional model-selection uncertainty.
- Opportunity classifiers have weak discrimination and binary labels ignore return magnitudes.
- Fixed models do not adapt to changing relationships.
- Volatility forecasts severely underestimate unexpected shocks.
- Percentile scores discard magnitudes; individual-industry volatility does not model portfolio covariance.
- Costs are illustrative; taxes, liquidity, market impact and execution lags are not fully modeled.
- Bootstrap intervals are conditional on fitted strategies and this historical sample.

## Exploratory low-volatility diagnostic — added after Task 8

These two lambda=1 benchmarks were proposed after inspecting the 2015–2025 historical evaluation. They are exploratory; neither replaces the validation-selected lambda=0.75, changes the selected model, nor establishes a new preferred strategy. There are only 44 dependent quarterly decisions, shared shocks and repeated retrospective comparisons. No new statistical significance test, parameter search, model fitting or additional experiment was performed. The observed CAGR/Sharpe differences cannot establish reliable incremental opportunity-model skill.

The comparison separates risk-only ranking from opportunity-plus-risk ranking, but does not establish causality or covariance-aware risk management. Five equal-weight industries, monthly weight drift, revised source data and illustrative transaction costs remain the same limitations as before. Forecast-only risk reduces turnover slightly but does not dominate historical volatility. F remains substantially exposed to the same low-volatility preference; it should not be described as wholly distinct from a simple low-volatility strategy.

The original limitations, final reports, selected lambda and presentation remain preserved. This directory contains a versioned limitations document and updated presentation copy; the original 11 main slides remain unchanged.
