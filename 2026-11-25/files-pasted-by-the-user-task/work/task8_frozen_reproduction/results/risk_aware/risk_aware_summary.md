# Task 6: risk-aware prospect selection

Shared validation-selected risk weight: **0.75**. This is a multi-criteria percentile-ranking heuristic, not expected return, a Sharpe forecast or mean-variance optimization.

Strategy mapping: {'A': 'A Momentum', 'B': 'B LR probability', 'C': 'C Momentum + historical risk', 'D': 'D LR + historical risk', 'E': 'E Momentum + forecast risk', 'F': 'F LR + forecast risk', 'equal_weight': 'Equal-weight 49', 'market': 'Market'}

## Alignment and timing

Validation has 980 aligned rows across 20 quarters; historical evaluation has 2,156 rows across 44 quarters, with 49 unique industries each. Saved training-only Logistic Regression was used for validation. The already-selected XGBoost configuration was reconstructed on 11,613 training-only rows to verify its saved validation predictions; no hyperparameter search was repeated. Final pipelines and earlier artifacts are unchanged. All decisions use only momentum, LR probability, historical volatility and forecast volatility. Outcomes are joined after scoring.

## Validation risk-weight choice

| risk_weight | strategy | sharpe_ratio | cagr | annualized_volatility |
| --- | --- | --- | --- | --- |
| 0.00000 | C | 0.92335 | 0.14021 | 0.15540 |
| 0.00000 | D | 1.03929 | 0.22786 | 0.22294 |
| 0.00000 | E | 0.92335 | 0.14021 | 0.15540 |
| 0.00000 | F | 1.03929 | 0.22786 | 0.22294 |
| 0.10000 | C | 0.93521 | 0.14404 | 0.15741 |
| 0.10000 | D | 1.06036 | 0.22724 | 0.21685 |
| 0.10000 | E | 1.03391 | 0.15576 | 0.15143 |
| 0.10000 | F | 1.09519 | 0.23634 | 0.21683 |
| 0.25000 | C | 1.05869 | 0.13464 | 0.12709 |
| 0.25000 | D | 1.08403 | 0.20009 | 0.18490 |
| 0.25000 | E | 1.03983 | 0.13303 | 0.12808 |
| 0.25000 | F | 1.08242 | 0.18946 | 0.17532 |
| 0.50000 | C | 1.31083 | 0.15416 | 0.11463 |
| 0.50000 | D | 1.32883 | 0.18130 | 0.13244 |
| 0.50000 | E | 1.33638 | 0.15780 | 0.11485 |
| 0.50000 | F | 1.49108 | 0.19744 | 0.12675 |
| 0.75000 | C | 1.59841 | 0.18062 | 0.10789 |
| 0.75000 | D | 1.72321 | 0.19584 | 0.10760 |
| 0.75000 | E | 1.52446 | 0.16821 | 0.10597 |
| 0.75000 | F | 1.75149 | 0.19323 | 0.10439 |

| risk_weight | mean_25bps_monthly_sharpe |
| --- | --- |
| 0.00000 | 0.98132 |
| 0.10000 | 1.03116 |
| 0.25000 | 1.06624 |
| 0.50000 | 1.36678 |
| 0.75000 | 1.64939 |

The zero-weight result is a reference, not a selection candidate. Positive candidates were 0.10, 0.25, 0.50 and 0.75. Maximize mean C–F net monthly Sharpe at 25 bps, then prefer smaller lambda for exact ties. The weight was locked before this task’s historical evaluation. No historical sensitivity tuning was performed.

## Historical portfolio results

| strategy | cost_bps | cagr | annualized_volatility | sharpe_ratio | sortino_ratio | maximum_drawdown | final_wealth_100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0.13621 | 0.21219 | 0.61849 | 1.01396 | -0.25237 | 407.42209 |
| A | 10 | 0.13313 | 0.21210 | 0.60578 | 0.99047 | -0.25551 | 395.43962 |
| A | 25 | 0.12852 | 0.21197 | 0.58667 | 0.95538 | -0.26019 | 378.10781 |
| B | 0 | 0.16353 | 0.18843 | 0.79922 | 1.34982 | -0.22089 | 529.09613 |
| B | 10 | 0.16084 | 0.18837 | 0.78701 | 1.32523 | -0.22089 | 515.80392 |
| B | 25 | 0.15681 | 0.18829 | 0.76864 | 1.28851 | -0.22089 | 496.47370 |
| C | 0 | 0.09074 | 0.13454 | 0.57164 | 0.92986 | -0.16668 | 259.98338 |
| C | 10 | 0.08815 | 0.13444 | 0.55418 | 0.89751 | -0.16771 | 253.26824 |
| C | 25 | 0.08427 | 0.13432 | 0.52787 | 0.84930 | -0.16924 | 243.51112 |
| D | 0 | 0.10694 | 0.13802 | 0.66751 | 1.09454 | -0.20781 | 305.76406 |
| D | 10 | 0.10431 | 0.13801 | 0.65022 | 1.06207 | -0.20781 | 297.85211 |
| D | 25 | 0.10037 | 0.13801 | 0.62421 | 1.01365 | -0.20781 | 286.35671 |
| E | 0 | 0.08293 | 0.12738 | 0.53941 | 0.85766 | -0.19561 | 240.22052 |
| E | 10 | 0.08086 | 0.12730 | 0.52462 | 0.83144 | -0.19561 | 235.22209 |
| E | 25 | 0.07777 | 0.12719 | 0.50236 | 0.79227 | -0.19561 | 227.91354 |
| F | 0 | 0.10202 | 0.12863 | 0.67071 | 1.10741 | -0.19171 | 291.12719 |
| F | 10 | 0.09993 | 0.12859 | 0.65610 | 1.07961 | -0.19171 | 285.11184 |
| F | 25 | 0.09680 | 0.12854 | 0.63411 | 1.03809 | -0.19171 | 276.31502 |
| equal_weight | 0 | 0.11568 | 0.16570 | 0.63106 | 0.98483 | -0.25639 | 333.38694 |
| equal_weight | 10 | 0.11545 | 0.16571 | 0.62974 | 0.98249 | -0.25641 | 332.60885 |
| equal_weight | 25 | 0.11509 | 0.16573 | 0.62775 | 0.97898 | -0.25644 | 331.44446 |
| market | 0 | 0.13315 | 0.15544 | 0.76412 | 1.19637 | -0.24845 | 395.52150 |
| market | 10 | 0.13315 | 0.15544 | 0.76412 | 1.19637 | -0.24845 | 395.52150 |
| market | 25 | 0.13315 | 0.15544 | 0.76412 | 1.19637 | -0.24845 | 395.52150 |

| strategy | precision_at_5 | quarterly_market_outperformance | average_quarterly_excess_return | average_quarterly_turnover | shortlist_overlap | predicted_industry_volatility | realized_industry_volatility |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A | 0.45909 | 0.47727 | 0.00317 | 0.67820 | 1.65116 | 0.23946 | 0.27659 |
| B | 0.48182 | 0.50000 | 0.00777 | 0.57807 | 2.20930 | 0.24393 | 0.26408 |
| C | 0.41818 | 0.40909 | -0.01101 | 0.59454 | 2.09302 | 0.15906 | 0.16059 |
| D | 0.45000 | 0.40909 | -0.00686 | 0.59563 | 2.09302 | 0.15862 | 0.16553 |
| E | 0.41818 | 0.36364 | -0.01274 | 0.47775 | 2.69767 | 0.15583 | 0.15730 |
| F | 0.44091 | 0.43182 | -0.00823 | 0.47438 | 2.72093 | 0.15697 | 0.16188 |
| equal_weight | nan | 0.34091 | -0.00354 | 0.05309 | nan | nan | nan |
| market | nan | 0.00000 | 0.00000 | nan | nan | nan | nan |

All quantities are decimals except ratios, overlap counts and dollar wealth. Portfolio volatility is computed from monthly portfolio returns; average individual-industry volatility is a distinct quantity, not a portfolio risk estimate. Quarterly excess return above uses the broad market; RF-relative excess is separately saved. Precision@5 is gross individual outperformance. These shortlist metrics are undefined for the 49-industry and market benchmarks and remain blank.

## Incremental decision value of forecast risk

| comparison | cost_bps | cagr | annualized_volatility | sharpe_ratio | average_quarterly_turnover |
| --- | --- | --- | --- | --- | --- |
| E minus C | 0 | -0.00781 | -0.00716 | -0.03223 | -0.11678 |
| E minus C | 10 | -0.00729 | -0.00715 | -0.02956 | -0.11678 |
| E minus C | 25 | -0.00651 | -0.00713 | -0.02551 | -0.11678 |
| F minus D | 0 | -0.00493 | -0.00939 | 0.00321 | -0.12124 |
| F minus D | 10 | -0.00438 | -0.00942 | 0.00588 | -0.12124 |
| F minus D | 25 | -0.00357 | -0.00946 | 0.00990 | -0.12124 |

The paired E−C and F−D differences isolate forecast versus historical risk with the same opportunity signal and lambda. These are retrospective comparisons, not new strategy-selection rules. No final strategy is selected by its historical winner.

## Research interpretation

C versus A: portfolio volatility changes by -7.77 pp, CAGR by -4.55 pp, Sharpe by -0.047, and quarterly turnover by -8.37 pp. A negative CAGR difference is return sacrificed; positive means no realized return sacrifice in this sample.

D versus B: portfolio volatility changes by -5.04 pp, CAGR by -5.66 pp, Sharpe by -0.132, and quarterly turnover by +1.76 pp. A negative CAGR difference is return sacrificed; positive means no realized return sacrifice in this sample.

E versus A: portfolio volatility changes by -8.48 pp, CAGR by -5.33 pp, Sharpe by -0.079, and quarterly turnover by -20.04 pp. A negative CAGR difference is return sacrificed; positive means no realized return sacrifice in this sample.

F versus B: portfolio volatility changes by -5.98 pp, CAGR by -6.15 pp, Sharpe by -0.129, and quarterly turnover by -10.37 pp. A negative CAGR difference is return sacrificed; positive means no realized return sacrifice in this sample.

## Financial stress

| strategy | period | quarters | gross_return | net_return_25bps | mean_quarterly_market_excess |
| --- | --- | --- | --- | --- | --- |
| A | 2020Q1 | 1 | -0.23446 | -0.23599 | -0.03246 |
| A | 2022 | 4 | -0.10970 | -0.11550 | 0.02765 |
| A | remaining | 39 | 4.97778 | 4.59523 | 0.00158 |
| B | 2020Q1 | 1 | -0.21818 | -0.21974 | -0.01618 |
| B | 2022 | 4 | 0.16422 | 0.15823 | 0.09761 |
| B | remaining | 39 | 4.81290 | 4.49369 | -0.00083 |
| C | 2020Q1 | 1 | -0.14223 | -0.14352 | 0.05978 |
| C | 2022 | 4 | -0.06897 | -0.07369 | 0.03532 |
| C | remaining | 39 | 2.25543 | 2.06932 | -0.01757 |
| D | 2020Q1 | 1 | -0.20198 | -0.20281 | 0.00002 |
| D | 2022 | 4 | 0.03137 | 0.02769 | 0.06079 |
| D | remaining | 39 | 2.71500 | 2.49527 | -0.01398 |
| E | 2020Q1 | 1 | -0.19042 | -0.19083 | 0.01158 |
| E | 2022 | 4 | -0.01999 | -0.02345 | 0.04766 |
| E | remaining | 39 | 2.02775 | 1.88429 | -0.01956 |
| F | 2020Q1 | 1 | -0.17870 | -0.17913 | 0.02330 |
| F | 2022 | 4 | 0.03267 | 0.02848 | 0.06128 |
| F | remaining | 39 | 2.43257 | 2.27291 | -0.01617 |
| equal_weight | 2020Q1 | 1 | -0.25639 | -0.25644 | -0.05439 |
| equal_weight | 2022 | 4 | -0.11627 | -0.11664 | 0.02412 |
| equal_weight | remaining | 39 | 4.07318 | 4.04611 | -0.00508 |
| market | 2020Q1 | 1 | -0.20200 | -0.20200 | 0.00000 |
| market | 2022 | 4 | -0.19917 | -0.19917 | 0.00000 |
| market | remaining | 39 | 5.18908 | 5.18908 | 0.00000 |

COVID is 2020 Q1; the 2022 column compounds all four quarters. Remaining-quarter compounded return is a disconnected descriptive aggregate, not a continuous tradable holding period. Risk ranking can lower exposure to historically volatile industries but cannot foresee a common shock; Task 5 forecasts substantially underestimated COVID volatility.

## Scoring and shortlist explanations

For each quarter, average ranks handle input ties and (rank−1)/(49−1) normalizes them. Opportunity ranks ascend and volatility ranks descend. Combined score = (1−lambda)×opportunity percentile + lambda×risk attractiveness. Final ties resolve by ascending industry. At lambda 0 the ordering matches the relevant opportunity-only baseline. Every quarter selects five unique industries with 20% initial weights.

### 2014-12-31 · strategy C

Entered: Hshld, Smoke, Other, Food. Left: Clths, Guns, Hlth, Trans.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hshld | 0.09880 | 0.46543 | 0.11314 | 0.12223 | 0.75000 | 1.00000 | 0.93750 | entered |
| Smoke | 0.07217 | 0.47855 | 0.13132 | 0.14464 | 0.64583 | 0.97917 | 0.89583 | entered |
| Other | 0.08335 | 0.42114 | 0.13707 | 0.13652 | 0.68750 | 0.91667 | 0.85938 | entered |
| Food | 0.05534 | 0.48122 | 0.13652 | 0.13814 | 0.56250 | 0.93750 | 0.84375 | entered |
| Clths | 0.17258 | 0.49399 | 0.15710 | 0.16042 | 0.95833 | 0.72917 | 0.78646 | left |
| Guns | 0.16540 | 0.52038 | 0.16244 | 0.17094 | 0.93750 | 0.66667 | 0.73438 | left |
| Hlth | 0.14130 | 0.51211 | 0.17979 | 0.16040 | 0.91667 | 0.52083 | 0.61979 | left |
| Trans | 0.17813 | 0.52411 | 0.19587 | 0.16301 | 1.00000 | 0.35417 | 0.51562 | left |

### 2014-12-31 · strategy D

Entered: Rtail, Smoke, Food, Beer, Hshld. Left: Guns, Hlth, LabEq, Trans, Ships.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rtail | 0.17642 | 0.48086 | 0.13380 | 0.13786 | 0.43750 | 0.95833 | 0.82812 | entered |
| Smoke | 0.07217 | 0.47855 | 0.13132 | 0.14464 | 0.37500 | 0.97917 | 0.82812 | entered |
| Food | 0.05534 | 0.48122 | 0.13652 | 0.13814 | 0.45833 | 0.93750 | 0.81771 | entered |
| Beer | 0.06348 | 0.48558 | 0.14004 | 0.13947 | 0.52083 | 0.89583 | 0.80208 | entered |
| Hshld | 0.09880 | 0.46543 | 0.11314 | 0.12223 | 0.20833 | 1.00000 | 0.80208 | entered |
| Guns | 0.16540 | 0.52038 | 0.16244 | 0.17094 | 0.95833 | 0.66667 | 0.73958 | left |
| Hlth | 0.14130 | 0.51211 | 0.17979 | 0.16040 | 0.93750 | 0.52083 | 0.62500 | left |
| LabEq | 0.05462 | 0.50923 | 0.18405 | 0.16484 | 0.91667 | 0.47917 | 0.58854 | left |
| Trans | 0.17813 | 0.52411 | 0.19587 | 0.16301 | 0.97917 | 0.35417 | 0.51042 | left |
| Ships | -0.06400 | 0.54993 | 0.34127 | 0.26654 | 1.00000 | 0.04167 | 0.28125 | left |

### 2014-12-31 · strategy E

Entered: Hshld, Other, Food, Beer. Left: Hlth, Clths, Trans, Guns.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Hshld | 0.09880 | 0.46543 | 0.11314 | 0.12223 | 0.75000 | 1.00000 | 0.93750 | entered |
| Other | 0.08335 | 0.42114 | 0.13707 | 0.13652 | 0.68750 | 0.97917 | 0.90625 | entered |
| Food | 0.05534 | 0.48122 | 0.13652 | 0.13814 | 0.56250 | 0.93750 | 0.84375 | entered |
| Beer | 0.06348 | 0.48558 | 0.14004 | 0.13947 | 0.62500 | 0.89583 | 0.82812 | entered |
| Hlth | 0.14130 | 0.51211 | 0.17979 | 0.16040 | 0.91667 | 0.64583 | 0.71354 | left |
| Clths | 0.17258 | 0.49399 | 0.15710 | 0.16042 | 0.95833 | 0.61458 | 0.70052 | left |
| Trans | 0.17813 | 0.52411 | 0.19587 | 0.16301 | 1.00000 | 0.58333 | 0.68750 | left |
| Guns | 0.16540 | 0.52038 | 0.16244 | 0.17094 | 0.93750 | 0.39583 | 0.53125 | left |

### 2014-12-31 · strategy F

Entered: Rtail, Food, Beer, Hshld, Meals. Left: Hlth, Trans, LabEq, Guns, Ships.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Rtail | 0.17642 | 0.48086 | 0.13380 | 0.13786 | 0.43750 | 0.95833 | 0.82812 | entered |
| Food | 0.05534 | 0.48122 | 0.13652 | 0.13814 | 0.45833 | 0.93750 | 0.81771 | entered |
| Beer | 0.06348 | 0.48558 | 0.14004 | 0.13947 | 0.52083 | 0.89583 | 0.80208 | entered |
| Hshld | 0.09880 | 0.46543 | 0.11314 | 0.12223 | 0.20833 | 1.00000 | 0.80208 | entered |
| Meals | 0.04997 | 0.48134 | 0.14122 | 0.14096 | 0.47917 | 0.87500 | 0.77604 | entered |
| Hlth | 0.14130 | 0.51211 | 0.17979 | 0.16040 | 0.93750 | 0.64583 | 0.71875 | left |
| Trans | 0.17813 | 0.52411 | 0.19587 | 0.16301 | 0.97917 | 0.58333 | 0.68229 | left |
| LabEq | 0.05462 | 0.50923 | 0.18405 | 0.16484 | 0.91667 | 0.52083 | 0.61979 | left |
| Guns | 0.16540 | 0.52038 | 0.16244 | 0.17094 | 0.95833 | 0.39583 | 0.53646 | left |
| Ships | -0.06400 | 0.54993 | 0.34127 | 0.26654 | 1.00000 | 0.06250 | 0.29688 | left |

### 2019-12-31 · strategy C

Entered: Telcm, Food, Drugs, Util, Rtail. Left: RlEst, Chips, Autos, Gold, Toys.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Telcm | 0.09650 | 0.50026 | 0.09447 | 0.12069 | 0.60417 | 1.00000 | 0.90104 | entered |
| Food | 0.08635 | 0.52766 | 0.09521 | 0.12300 | 0.54167 | 0.97917 | 0.86979 | entered |
| Drugs | 0.10227 | 0.52484 | 0.10344 | 0.13300 | 0.64583 | 0.89583 | 0.83333 | entered |
| Util | 0.06946 | 0.51413 | 0.09605 | 0.11607 | 0.43750 | 0.95833 | 0.82812 | entered |
| Rtail | 0.06200 | 0.51907 | 0.10008 | 0.13462 | 0.41667 | 0.93750 | 0.80729 | entered |
| RlEst | 0.17635 | 0.52864 | 0.14700 | 0.16367 | 0.95833 | 0.45833 | 0.58333 | left |
| Chips | 0.32326 | 0.55773 | 0.15192 | 0.17855 | 1.00000 | 0.37500 | 0.53125 | left |
| Autos | 0.16648 | 0.49458 | 0.17408 | 0.18058 | 0.91667 | 0.20833 | 0.38542 | left |
| Gold | 0.17215 | 0.49927 | 0.19827 | 0.20448 | 0.93750 | 0.12500 | 0.32812 | left |
| Toys | 0.18133 | 0.55718 | 0.29927 | 0.25421 | 0.97917 | 0.02083 | 0.26042 | left |

### 2019-12-31 · strategy D

Entered: Food, Meals, Telcm, Beer, Fin. Left: Guns, Chips, LabEq, ElcEq, Toys.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Food | 0.08635 | 0.52766 | 0.09521 | 0.12300 | 0.41667 | 0.97917 | 0.83854 | entered |
| Meals | 0.02675 | 0.54596 | 0.10469 | 0.12069 | 0.70833 | 0.85417 | 0.81771 | entered |
| Telcm | 0.09650 | 0.50026 | 0.09447 | 0.12069 | 0.14583 | 1.00000 | 0.78646 | entered |
| Beer | 0.05351 | 0.53160 | 0.10447 | 0.13021 | 0.50000 | 0.87500 | 0.78125 | entered |
| Fin | 0.11044 | 0.54906 | 0.11446 | 0.14151 | 0.81250 | 0.77083 | 0.78125 | entered |
| Guns | 0.07990 | 0.57319 | 0.12592 | 0.14734 | 0.97917 | 0.64583 | 0.72917 | left |
| Chips | 0.32326 | 0.55773 | 0.15192 | 0.17855 | 0.93750 | 0.37500 | 0.51562 | left |
| LabEq | 0.07882 | 0.57399 | 0.15552 | 0.15679 | 1.00000 | 0.33333 | 0.50000 | left |
| ElcEq | 0.14111 | 0.56486 | 0.15961 | 0.16628 | 0.95833 | 0.31250 | 0.47396 | left |
| Toys | 0.18133 | 0.55718 | 0.29927 | 0.25421 | 0.91667 | 0.02083 | 0.24479 | left |

### 2019-12-31 · strategy E

Entered: Telcm, Util, Food, Hshld, Meals. Left: RlEst, Chips, Autos, Gold, Toys.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Telcm | 0.09650 | 0.50026 | 0.09447 | 0.12069 | 0.60417 | 0.96875 | 0.87760 | entered |
| Util | 0.06946 | 0.51413 | 0.09605 | 0.11607 | 0.43750 | 1.00000 | 0.85938 | entered |
| Food | 0.08635 | 0.52766 | 0.09521 | 0.12300 | 0.54167 | 0.93750 | 0.83854 | entered |
| Hshld | 0.08941 | 0.54431 | 0.12496 | 0.13113 | 0.56250 | 0.87500 | 0.79688 | entered |
| Meals | 0.02675 | 0.54596 | 0.10469 | 0.12069 | 0.25000 | 0.96875 | 0.78906 | entered |
| RlEst | 0.17635 | 0.52864 | 0.14700 | 0.16367 | 0.95833 | 0.45833 | 0.58333 | left |
| Chips | 0.32326 | 0.55773 | 0.15192 | 0.17855 | 1.00000 | 0.27083 | 0.45312 | left |
| Autos | 0.16648 | 0.49458 | 0.17408 | 0.18058 | 0.91667 | 0.22917 | 0.40104 | left |
| Gold | 0.17215 | 0.49927 | 0.19827 | 0.20448 | 0.93750 | 0.12500 | 0.32812 | left |
| Toys | 0.18133 | 0.55718 | 0.29927 | 0.25421 | 0.97917 | 0.02083 | 0.26042 | left |

### 2019-12-31 · strategy F

Entered: Meals, Hshld, Beer, Food, Util. Left: Guns, LabEq, ElcEq, Chips, Toys.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Meals | 0.02675 | 0.54596 | 0.10469 | 0.12069 | 0.70833 | 0.96875 | 0.90365 | entered |
| Hshld | 0.08941 | 0.54431 | 0.12496 | 0.13113 | 0.64583 | 0.87500 | 0.81771 | entered |
| Beer | 0.05351 | 0.53160 | 0.10447 | 0.13021 | 0.50000 | 0.91667 | 0.81250 | entered |
| Food | 0.08635 | 0.52766 | 0.09521 | 0.12300 | 0.41667 | 0.93750 | 0.80729 | entered |
| Util | 0.06946 | 0.51413 | 0.09605 | 0.11607 | 0.20833 | 1.00000 | 0.80208 | entered |
| Guns | 0.07990 | 0.57319 | 0.12592 | 0.14734 | 0.97917 | 0.62500 | 0.71354 | left |
| LabEq | 0.07882 | 0.57399 | 0.15552 | 0.15679 | 1.00000 | 0.52083 | 0.64062 | left |
| ElcEq | 0.14111 | 0.56486 | 0.15961 | 0.16628 | 0.95833 | 0.39583 | 0.53646 | left |
| Chips | 0.32326 | 0.55773 | 0.15192 | 0.17855 | 0.93750 | 0.27083 | 0.43750 | left |
| Toys | 0.18133 | 0.55718 | 0.29927 | 0.25421 | 0.91667 | 0.02083 | 0.24479 | left |

### 2021-12-31 · strategy C

Entered: Beer, Util, Drugs, LabEq. Left: Hardw, Chips, Autos, Coal.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Beer | 0.11430 | 0.51715 | 0.12993 | 0.13878 | 0.70833 | 0.97917 | 0.91146 | entered |
| Util | 0.13112 | 0.50905 | 0.13707 | 0.14101 | 0.75000 | 0.89583 | 0.85938 | entered |
| Drugs | 0.03833 | 0.51051 | 0.12944 | 0.14499 | 0.37500 | 1.00000 | 0.84375 | entered |
| LabEq | 0.15563 | 0.53614 | 0.15915 | 0.17969 | 0.85417 | 0.81250 | 0.82292 | entered |
| Hardw | 0.21983 | 0.53531 | 0.20119 | 0.19321 | 0.93750 | 0.56250 | 0.65625 | left |
| Chips | 0.26056 | 0.50900 | 0.24554 | 0.25324 | 0.95833 | 0.27083 | 0.44271 | left |
| Autos | 0.39052 | 0.50966 | 0.49040 | 0.39699 | 0.97917 | 0.02083 | 0.26042 | left |
| Coal | 0.55060 | 0.63579 | 0.50668 | 0.36139 | 1.00000 | 0.00000 | 0.25000 | left |

### 2021-12-31 · strategy D

Entered: Food, Beer, Drugs, Smoke, LabEq. Left: Guns, Oil, Txtls, Steel, Coal.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Food | 0.02690 | 0.52261 | 0.13129 | 0.13163 | 0.56250 | 0.95833 | 0.85938 | entered |
| Beer | 0.11430 | 0.51715 | 0.12993 | 0.13878 | 0.47917 | 0.97917 | 0.85417 | entered |
| Drugs | 0.03833 | 0.51051 | 0.12944 | 0.14499 | 0.39583 | 1.00000 | 0.84896 | entered |
| Smoke | 0.00056 | 0.54604 | 0.15329 | 0.15963 | 0.85417 | 0.83333 | 0.83854 | entered |
| LabEq | 0.15563 | 0.53614 | 0.15915 | 0.17969 | 0.75000 | 0.81250 | 0.79688 | entered |
| Guns | -0.06412 | 0.57721 | 0.23361 | 0.17411 | 0.95833 | 0.31250 | 0.47396 | left |
| Oil | 0.07425 | 0.58545 | 0.26346 | 0.25379 | 0.97917 | 0.18750 | 0.38542 | left |
| Txtls | -0.04085 | 0.55850 | 0.31834 | 0.27021 | 0.91667 | 0.08333 | 0.29167 | left |
| Steel | 0.12373 | 0.57592 | 0.31931 | 0.28311 | 0.93750 | 0.06250 | 0.28125 | left |
| Coal | 0.55060 | 0.63579 | 0.50668 | 0.36139 | 1.00000 | 0.00000 | 0.25000 | left |

### 2021-12-31 · strategy E

Entered: Beer, Util, Food, Soda. Left: Hardw, Chips, Coal, Autos.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Beer | 0.11430 | 0.51715 | 0.12993 | 0.13878 | 0.70833 | 0.95833 | 0.89583 | entered |
| Util | 0.13112 | 0.50905 | 0.13707 | 0.14101 | 0.75000 | 0.93750 | 0.89062 | entered |
| Food | 0.02690 | 0.52261 | 0.13129 | 0.13163 | 0.29167 | 1.00000 | 0.82292 | entered |
| Soda | 0.10124 | 0.52509 | 0.15072 | 0.15484 | 0.62500 | 0.85417 | 0.79688 | entered |
| Hardw | 0.21983 | 0.53531 | 0.20119 | 0.19321 | 0.93750 | 0.56250 | 0.65625 | left |
| Chips | 0.26056 | 0.50900 | 0.24554 | 0.25324 | 0.95833 | 0.18750 | 0.38021 | left |
| Coal | 0.55060 | 0.63579 | 0.50668 | 0.36139 | 1.00000 | 0.02083 | 0.26562 | left |
| Autos | 0.39052 | 0.50966 | 0.49040 | 0.39699 | 0.97917 | 0.00000 | 0.24479 | left |

### 2021-12-31 · strategy F

Entered: Food, Beer, Smoke, Soda, Drugs. Left: Guns, Oil, Txtls, Steel, Coal.

| industry | momentum_6m | predicted_probability | volatility_63d | predicted_volatility | opportunity_percentile | risk_attractiveness_percentile | combined_score | shortlist_change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Food | 0.02690 | 0.52261 | 0.13129 | 0.13163 | 0.56250 | 1.00000 | 0.89062 | entered |
| Beer | 0.11430 | 0.51715 | 0.12993 | 0.13878 | 0.47917 | 0.95833 | 0.83854 | entered |
| Smoke | 0.00056 | 0.54604 | 0.15329 | 0.15963 | 0.85417 | 0.81250 | 0.82292 | entered |
| Soda | 0.10124 | 0.52509 | 0.15072 | 0.15484 | 0.60417 | 0.85417 | 0.79167 | entered |
| Drugs | 0.03833 | 0.51051 | 0.12944 | 0.14499 | 0.39583 | 0.91667 | 0.78646 | entered |
| Guns | -0.06412 | 0.57721 | 0.23361 | 0.17411 | 0.95833 | 0.72917 | 0.78646 | left |
| Oil | 0.07425 | 0.58545 | 0.26346 | 0.25379 | 0.97917 | 0.16667 | 0.36979 | left |
| Txtls | -0.04085 | 0.55850 | 0.31834 | 0.27021 | 0.91667 | 0.12500 | 0.32292 | left |
| Steel | 0.12373 | 0.57592 | 0.31931 | 0.28311 | 0.93750 | 0.06250 | 0.28125 | left |
| Coal | 0.55060 | 0.63579 | 0.50668 | 0.36139 | 1.00000 | 0.02083 | 0.26562 | left |

worked_shortlist_examples.csv retains all 49 selected/rejected candidates for all six strategies at the three predefined decisions. Each row includes its fifth-place cutoff and a decision-only explanation. Subsequent returns and realized volatility are separate evidence and never explain why an industry was selected.

## Accounting and safeguards

The existing Task 2 engine, buy-and-hold accounting and cost functions are reused. All active strategies start in cash at each comparison period, have initial one-way turnover 1, and drift for three months. Cost c×turnover is charged before the first holding-month return. Market is an uncharged benchmark. A and B reproduce Task 4 monthly gross and 10/25-bps returns within numerical tolerance. Monthly-frequency metrics are primary; drawdown includes initial wealth.

## Limitations

Twenty validation quarters support a further lambda selection on top of prior model selection; uncertainty and validation overfitting remain. Training labels overlap and industries share shocks. The historical evaluation period was inspected in previous tasks and is not untouched. The high selected lambda heavily emphasizes relative low risk; percentile scores discard risk magnitudes and do not estimate covariance or optimize capital. Reduced individual-industry volatility does not guarantee better portfolio risk or returns. Research portfolios are revised, publication timing is unverified, and transaction costs are illustrative. No statistical significance, causation or live-performance claim is made. No macro variables, new predictors, walk-forward retraining or advanced optimization were added.
