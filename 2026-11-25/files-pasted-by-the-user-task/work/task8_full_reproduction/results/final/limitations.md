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