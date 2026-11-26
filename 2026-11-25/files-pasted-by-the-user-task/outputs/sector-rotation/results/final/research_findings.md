# Research findings

Opportunity prediction remains weak: LR pooled AUC 0.4983, within-quarter AUC 0.5339, Precision@5 48.18% versus momentum 45.91%. Five extra hits in 220 selections are not strong evidence of reliable prediction. Binary outperformance probability differs from expected excess return. LR gross CAGR 16.35% is encouraging but highly uncertain.

Complexity did not consistently help. LR beat XGBoost opportunity portfolios; adding market context reduced best validation Precision@5. HAR was competitive with volatility XGBoost. The validation-selected risk model used only three historical volatility inputs.

XGBoost risk MAE was 5.862 pp versus recent persistence 6.788 pp, a 13.6% reduction. HAR's 5.796 pp was slightly better historically, but selection remains validation-based. Persistence already ranks industry risk strongly. Oil at December 2019 was forecast at 18.48% volatility and realized 82.24%: shocks remain difficult.

Risk-aware selection reduced historical portfolio volatility and forecast risk reduced turnover, with return sacrifice. F gross CAGR/volatility/Sharpe were 10.20%/12.86%/0.671 versus B's 16.35%/18.84%/0.799. Better risk prediction did not improve this business outcome across every objective.

LR-minus-momentum primary conditional CAGR interval spans −7.67 to +11.12 pp around +2.73 pp. The corresponding Sharpe, mean quarterly return and Precision@5 intervals all include zero. Relative performance varied by subperiod. This statement refers to the LR return-advantage intervals, not every interval across all metrics: F−D volatility intervals excluded zero in Task 7.

ML can support information processing and risk decisions without reliably forecasting future absolute market returns. Practical value depends on the business objective, prediction target, decision policy, costs and risk-return preferences. This historical simulation does not establish a live market-beating strategy.
