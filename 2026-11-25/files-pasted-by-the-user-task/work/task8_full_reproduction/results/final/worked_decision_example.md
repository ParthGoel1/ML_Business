# A real decision: 31 December 2014

The hypothetical fund has five slots. All inputs below precede January–March 2015 outcomes. Labels use official French descriptions.

| strategy | rank | industry | official_description | predicted_probability | momentum_6m | momentum_12_1 | volatility_63d | beta_252d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | 1 | Trans | Transportation | 0.52411 | 0.17813 | 0.29632 | 0.19587 | 1.12474 | 0.16301 | 1.00000 | 0.00000 | 1.00000 |
| A | 2 | Rtail | Retail | 0.48086 | 0.17642 | 0.11469 | 0.13380 | 0.85623 | 0.13786 | 0.97917 | 0.00000 | 0.97917 |
| A | 3 | Clths | Apparel | 0.49399 | 0.17258 | 0.12523 | 0.15710 | 0.97711 | 0.16042 | 0.95833 | 0.00000 | 0.95833 |
| A | 4 | Guns | Defense | 0.52038 | 0.16540 | 0.25983 | 0.16244 | 0.86836 | 0.17094 | 0.93750 | 0.00000 | 0.93750 |
| A | 5 | Hlth | Healthcare | 0.51211 | 0.14130 | 0.25079 | 0.17979 | 0.84032 | 0.16040 | 0.91667 | 0.00000 | 0.91667 |
| B | 1 | Ships | Shipbuilding, Railroad Equipment | 0.54993 | -0.06400 | 0.21832 | 0.34127 | 1.64908 | 0.26654 | 1.00000 | 0.00000 | 1.00000 |
| B | 2 | Trans | Transportation | 0.52411 | 0.17813 | 0.29632 | 0.19587 | 1.12474 | 0.16301 | 0.97917 | 0.00000 | 0.97917 |
| B | 3 | Guns | Defense | 0.52038 | 0.16540 | 0.25983 | 0.16244 | 0.86836 | 0.17094 | 0.95833 | 0.00000 | 0.95833 |
| B | 4 | Hlth | Healthcare | 0.51211 | 0.14130 | 0.25079 | 0.17979 | 0.84032 | 0.16040 | 0.93750 | 0.00000 | 0.93750 |
| B | 5 | LabEq | Measuring and Control Equipment | 0.50923 | 0.05462 | 0.11729 | 0.18405 | 1.21317 | 0.16484 | 0.91667 | 0.00000 | 0.91667 |
| F | 1 | Rtail | Retail | 0.48086 | 0.17642 | 0.11469 | 0.13380 | 0.85623 | 0.13786 | 0.43750 | 0.95833 | 0.82812 |
| F | 2 | Food | Food Products | 0.48122 | 0.05534 | 0.17523 | 0.13652 | 0.78600 | 0.13814 | 0.45833 | 0.93750 | 0.81771 |
| F | 3 | Beer | Beer & Liquor | 0.48558 | 0.06348 | 0.26859 | 0.14004 | 0.58466 | 0.13947 | 0.52083 | 0.89583 | 0.80208 |
| F | 4 | Hshld | Consumer Goods | 0.46543 | 0.09880 | 0.09397 | 0.11314 | 0.58295 | 0.12223 | 0.20833 | 1.00000 | 0.80208 |
| F | 5 | Meals | Restaurants, Hotels, Motels | 0.48134 | 0.04997 | 0.11175 | 0.14122 | 0.79822 | 0.14096 | 0.47917 | 0.87500 | 0.77604 |

Momentum chooses Trans, Rtail, Clths, Guns and Hlth. LR chooses Ships, Trans, Guns, Hlth and LabEq. Ships and LabEq replace Rtail and Clths because their total fitted logits rank higher, not because their later returns were known. Ships benefits from +0.10074 for standardized 63-day volatility, +0.07632 for its industry category and +0.05774 for six-month momentum, whereas Retail has −0.06466 and −0.05454 for those numeric terms. These are fitted associations, not causal financial rules. The next table provides their actual nonzero contributions, including industry effects and intercept. Compare conditional coefficients rather than one feature in isolation.

| decision_date | industry | feature | contribution |
| --- | --- | --- | --- |
| 2014-12-31 | Clths | industry__industry_Clths | 0.06031 |
| 2014-12-31 | Clths | intercept | 0.02224 |
| 2014-12-31 | Clths | numeric__volatility_ratio_21_252 | 0.00682 |
| 2014-12-31 | Clths | numeric__momentum_12_1 | 0.00621 |
| 2014-12-31 | Clths | numeric__drawdown_252d | -0.00083 |
| 2014-12-31 | Clths | numeric__beta_252d | -0.00197 |
| 2014-12-31 | Clths | numeric__momentum_1m | -0.01798 |
| 2014-12-31 | Clths | numeric__volatility_63d | -0.04609 |
| 2014-12-31 | Clths | numeric__momentum_6m | -0.05275 |
| 2014-12-31 | LabEq | industry__industry_LabEq | 0.09639 |
| 2014-12-31 | LabEq | intercept | 0.02224 |
| 2014-12-31 | LabEq | numeric__momentum_6m | 0.00234 |
| 2014-12-31 | LabEq | numeric__momentum_12_1 | 0.00210 |
| 2014-12-31 | LabEq | numeric__drawdown_252d | -0.00082 |
| 2014-12-31 | LabEq | numeric__momentum_1m | -0.00891 |
| 2014-12-31 | LabEq | numeric__beta_252d | -0.01637 |
| 2014-12-31 | LabEq | numeric__volatility_63d | -0.02460 |
| 2014-12-31 | LabEq | numeric__volatility_ratio_21_252 | -0.03543 |
| 2014-12-31 | Rtail | intercept | 0.02224 |
| 2014-12-31 | Rtail | numeric__momentum_1m | 0.01393 |
| 2014-12-31 | Rtail | industry__industry_Rtail | 0.00951 |
| 2014-12-31 | Rtail | numeric__beta_252d | 0.00540 |
| 2014-12-31 | Rtail | numeric__momentum_12_1 | 0.00076 |
| 2014-12-31 | Rtail | numeric__drawdown_252d | -0.00090 |
| 2014-12-31 | Rtail | numeric__volatility_ratio_21_252 | -0.00833 |
| 2014-12-31 | Rtail | numeric__momentum_6m | -0.05454 |
| 2014-12-31 | Rtail | numeric__volatility_63d | -0.06466 |
| 2014-12-31 | Ships | numeric__volatility_63d | 0.10074 |
| 2014-12-31 | Ships | industry__industry_Ships | 0.07632 |
| 2014-12-31 | Ships | numeric__momentum_6m | 0.05774 |
| 2014-12-31 | Ships | numeric__momentum_12_1 | 0.05438 |
| 2014-12-31 | Ships | intercept | 0.02224 |
| 2014-12-31 | Ships | numeric__drawdown_252d | 0.00022 |
| 2014-12-31 | Ships | numeric__volatility_ratio_21_252 | -0.02058 |
| 2014-12-31 | Ships | numeric__beta_252d | -0.04296 |
| 2014-12-31 | Ships | numeric__momentum_1m | -0.04771 |

Retail enters F with opportunity percentile 0.4375, risk attractiveness 0.958333 and score 0.25×0.4375+0.75×0.958333=0.828125. The risk-heavy heuristic changes priorities toward relatively stable industries. It does not estimate an expected return or Sharpe.

## Subsequent evidence, separate from the decision

| strategy | gross_return | net_return_25bps | market_return |
| --- | --- | --- | --- |
| A | 0.04087 | 0.03827 | 0.01698 |
| market | 0.01698 | 0.01698 | 0.01698 |
| B | 0.06079 | 0.05814 | 0.01698 |
| F | 0.03518 | 0.03259 | 0.01698 |

The complete December 2019 and December 2021 examples are in worked_shortlist_comparison.csv. Future returns are never used to explain original entries.