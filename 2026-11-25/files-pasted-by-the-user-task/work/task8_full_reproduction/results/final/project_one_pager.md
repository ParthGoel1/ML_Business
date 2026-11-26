# ML-Driven Industry Rotation: Opportunity Prediction and Risk-Aware Prospect Selection

**Machine Learning for Business Analytics · MS in AI · Plaksha University**

A hypothetical US fund must choose five of 49 industry opportunities every quarter. We compare momentum with ML probabilities and risk-aware rankings using four public Kenneth French datasets. Each supervised row is an industry at a historical month-end. Training uses outcomes 1990–2009, validation 2010–2014, historical evaluation 2015–2025.

LR predicts outperformance probability; XGBoost forecasts volatility. Final models and lambda=.75 remain frozen. Five selected industries receive equal initial allocations, drift monthly and rebalance quarterly. Costs are explicit.

LR has 16.35% gross historical CAGR versus momentum 13.62%, but pooled classification AUC is 0.4983 and the CAGR difference interval spans zero. Risk forecasting reduces MAE about 13.6% versus recent persistence, yet misses the COVID shock. Combining risk and opportunity lowers volatility but sacrifices return: F CAGR 10.20%, volatility 12.86%, Sharpe 0.671 versus LR Sharpe 0.799.

The central lesson is that better prediction metrics do not automatically improve business outcomes. Simple models are competitive. No reliable future market-beating claim is justified.

The five-slot mandate is assumed; portfolios are not directly tradable. Revised data, unverified publication timing, overlapping labels, dependence, limited quarters, repeated validation selection and illustrative costs limit inference. No covariance optimization or live deployment is implemented.

Deliverables: editable 12-minute presentation with technical appendix, reproducible code, data-source/checksum manifest, validated results and Q&A preparation. Team members must divide speaking sections and confirm data submission permissions.
