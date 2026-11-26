# Task 5: industry volatility forecasts

Validation-selected preferred approach: **xgb_A_d2_n100_lr0.03**.

Twenty fitted candidates (four HAR-style and sixteen XGBoost), plus two fixed persistence baselines. Candidates fit 11,613 monthly training rows; validation uses 980 rows over 20 quarters. Selected models refit 14,455 eligible monthly train-plus-validation rows, then remain fixed over 44 evaluation quarters (2,156 rows per approach).

## Selection and validation

| model | mae | rmse | mae_percentage_points | rmse_percentage_points |
| --- | --- | --- | --- | --- |
| xgb_A_d2_n100_lr0.03 | 0.05081 | 0.07337 | 5.08082 | 7.33692 |
| xgb_A_d2_n100_lr0.05 | 0.05119 | 0.07378 | 5.11939 | 7.37755 |
| xgb_A_d2_n200_lr0.03 | 0.05130 | 0.07385 | 5.12995 | 7.38499 |
| xgb_A_d3_n100_lr0.03 | 0.05156 | 0.07402 | 5.15553 | 7.40151 |
| xgb_A_d2_n200_lr0.05 | 0.05157 | 0.07410 | 5.15718 | 7.40998 |
| xgb_B_d3_n100_lr0.03 | 0.05191 | 0.07528 | 5.19122 | 7.52819 |
| har_ridge_10 | 0.05208 | 0.07432 | 5.20784 | 7.43183 |
| har_ridge_1 | 0.05208 | 0.07432 | 5.20820 | 7.43205 |
| har_ridge_0.1 | 0.05208 | 0.07432 | 5.20824 | 7.43207 |
| har_ols | 0.05208 | 0.07432 | 5.20824 | 7.43207 |
| xgb_B_d2_n100_lr0.03 | 0.05227 | 0.07562 | 5.22745 | 7.56176 |
| xgb_B_d2_n100_lr0.05 | 0.05229 | 0.07617 | 5.22887 | 7.61743 |
| xgb_A_d3_n100_lr0.05 | 0.05231 | 0.07458 | 5.23074 | 7.45793 |
| xgb_A_d3_n200_lr0.03 | 0.05239 | 0.07468 | 5.23868 | 7.46806 |
| xgb_B_d2_n200_lr0.03 | 0.05239 | 0.07592 | 5.23950 | 7.59172 |
| xgb_A_d3_n200_lr0.05 | 0.05286 | 0.07505 | 5.28553 | 7.50502 |
| xgb_B_d3_n100_lr0.05 | 0.05383 | 0.07733 | 5.38340 | 7.73331 |
| xgb_B_d3_n200_lr0.03 | 0.05474 | 0.07821 | 5.47397 | 7.82061 |
| xgb_B_d2_n200_lr0.05 | 0.05518 | 0.07856 | 5.51772 | 7.85553 |
| persistence_63d | 0.05986 | 0.08570 | 5.98557 | 8.57048 |
| xgb_B_d3_n200_lr0.05 | 0.06041 | 0.08511 | 6.04096 | 8.51143 |
| persistence_252d | 0.06694 | 0.09105 | 6.69383 | 9.10497 |

Selection minimizes original-scale MAE, then RMSE, then identifier. Decisions and model hashes are recorded before historical evaluation. No evaluation outcome changes the selected approach.

Selected configurations: [{"id": "persistence_63d", "family": "persistence", "features": ["volatility_63d"], "parameters": {}}, {"id": "persistence_252d", "family": "persistence", "features": ["volatility_252d"], "parameters": {}}, {"id": "har_ridge_10", "family": "har", "features": ["volatility_21d", "volatility_63d", "volatility_252d"], "parameters": {"alpha": 10.0}, "ridge": true}, {"id": "xgb_A_d2_n100_lr0.03", "family": "xgboost", "group": "A", "features": ["volatility_21d", "volatility_63d", "volatility_252d"], "parameters": {"objective": "reg:squarederror", "random_state": 42, "max_depth": 2, "n_estimators": 100, "learning_rate": 0.03, "min_child_weight": 10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0, "reg_alpha": 0.0, "gamma": 0.0, "tree_method": "hist", "device": "cpu", "n_jobs": 1, "max_bin": 256, "verbosity": 0}}]

## Forecast errors

| partition | model | mae | rmse | mae_percentage_points | rmse_percentage_points | r_squared | mean_prediction_error | median_absolute_error | mean_quarterly_spearman | pooled_pearson | qlike |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| validation | xgb_A_d2_n100_lr0.03 | 0.05081 | 0.07337 | 5.08082 | 7.33692 | 0.38335 | -0.00270 | 0.03380 | 0.86077 | 0.62140 | 0.23364 |
| validation | har_ridge_10 | 0.05208 | 0.07432 | 5.20784 | 7.43183 | 0.36729 | -0.00236 | 0.03550 | 0.85589 | 0.61866 | 0.24314 |
| validation | persistence_63d | 0.05986 | 0.08570 | 5.98557 | 8.57048 | 0.15856 | 0.00113 | 0.04130 | 0.84169 | 0.57955 | 0.32704 |
| validation | persistence_252d | 0.06694 | 0.09105 | 6.69383 | 9.10497 | 0.05034 | 0.02426 | 0.04692 | 0.86354 | 0.54260 | 0.26648 |
| historical_evaluation | persistence_63d | 0.06788 | 0.11013 | 6.78763 | 11.01257 | 0.17948 | -0.00114 | 0.04274 | 0.79824 | 0.58735 | 0.61445 |
| historical_evaluation | persistence_252d | 0.07199 | 0.10973 | 7.19888 | 10.97286 | 0.18539 | 0.00389 | 0.04801 | 0.82030 | 0.53511 | 0.44516 |
| historical_evaluation | har_ridge_10 | 0.05796 | 0.09916 | 5.79571 | 9.91642 | 0.33470 | -0.01182 | 0.03621 | 0.82400 | 0.60130 | 0.50862 |
| historical_evaluation | xgb_A_d2_n100_lr0.03 | 0.05862 | 0.09925 | 5.86210 | 9.92539 | 0.33349 | -0.01489 | 0.03655 | 0.82442 | 0.59387 | 0.45581 |

Error is forecast minus actual; negative bias means underprediction. QLIKE uses strictly positive annualized variances: ratio = actual² / forecast²; loss = ratio − log(ratio) − 1. MAE 0.05 means five percentage points. Undefined quarterly Spearman correlations are excluded from their mean and counted in regression_metrics.csv; none occur for full quarterly evaluation universes in this run.

## Risk-ranking diagnostics

| model | spearman | least_overlap | most_overlap | predicted_least_actual_volatility | predicted_most_actual_volatility |
| --- | --- | --- | --- | --- | --- |
| har_ridge_10 | 0.82400 | 2.50000 | 3.72727 | 0.15686 | 0.38338 |
| persistence_252d | 0.82030 | 2.56818 | 3.52273 | 0.15699 | 0.38129 |
| persistence_63d | 0.79824 | 2.54545 | 3.68182 | 0.15632 | 0.38251 |
| xgb_A_d2_n100_lr0.03 | 0.82442 | 2.54545 | 3.68182 | 0.15605 | 0.38157 |

Ranks ascend from least to most volatile; ties resolve by industry identifier. Overlap counts range from zero to five. Average actual volatility in predicted bottom/top five is reported above. These are diagnostics, not investment strategies.

## Predefined stress periods

| model | period | mae_percentage_points | mean_prediction_error | underprediction_fraction |
| --- | --- | --- | --- | --- |
| har_ridge_10 | 2022 decline | 5.96739 | -0.04693 | 0.75000 |
| har_ridge_10 | COVID 2020Q1 | 48.58771 | -0.48588 | 1.00000 |
| har_ridge_10 | Remaining quarters | 4.68088 | 0.00394 | 0.39403 |
| persistence_252d | 2022 decline | 6.31984 | -0.05356 | 0.79592 |
| persistence_252d | COVID 2020Q1 | 45.54779 | -0.45548 | 1.00000 |
| persistence_252d | Remaining quarters | 6.30573 | 0.02156 | 0.36421 |
| persistence_63d | 2022 decline | 5.94474 | -0.02252 | 0.68878 |
| persistence_63d | COVID 2020Q1 | 49.05469 | -0.49055 | 1.00000 |
| persistence_63d | Remaining quarters | 5.79031 | 0.01360 | 0.40450 |
| xgb_A_d2_n100_lr0.03 | 2022 decline | 6.35284 | -0.05168 | 0.76531 |
| xgb_A_d2_n100_lr0.03 | COVID 2020Q1 | 47.76534 | -0.47765 | 1.00000 |
| xgb_A_d2_n100_lr0.03 | Remaining quarters | 4.73733 | 0.00075 | 0.39560 |

COVID uses outcomes in 2020 Q1, 2022 decline includes all four 2022 quarters, and remaining covers 39 quarters. Negative mean errors show underprediction in the corresponding period, not proof that every quarter or industry is underestimated. realized_quantile_metrics.csv reports pooled actual-volatility quintiles as an evaluation-only descriptive diagnostic; these bins never enter model selection.

## Interpretation and research questions

Volatility clustering makes lagged volatility informative: persistent risk levels and cross-industry differences can be forecast even when relative return outperformance is difficult. Compare the positive volatility ranking correlations with Task 4 LR within-quarter outperformance Spearman 0.0587; these targets differ, and regression losses cannot be compared numerically with AUC or classification accuracy.

HAR improves validation MAE to 5.208 percentage points versus recent persistence 5.986 and long-term persistence 6.694. XGBoost improves validation MAE further to 5.081 points. In historical evaluation HAR has MAE 5.796 versus XGBoost 5.862, recent persistence 6.788 and long-term persistence 7.199. HAR therefore slightly beats XGBoost historically; the validation-selected XGBoost remains preferred. Long-term persistence has the lowest historical QLIKE (0.4452), showing that MAE selection does not guarantee best variance loss. All approaches underestimate every industry during COVID Q1; preferred XGBoost mean bias is −47.77 points then and −5.17 points during 2022. Its ranking Spearman is 0.8244 overall, but top/bottom-five overlaps average only 3.68/2.55 industries. These results support useful but imperfect relative-risk forecasts, not dependable protection against unexpected shocks.

Best XGBoost configurations by feature set: | group | model | mae | rmse |
| --- | --- | --- | --- |
| A | xgb_A_d2_n100_lr0.03 | 0.05081 | 0.07337 |
| B | xgb_B_d3_n100_lr0.03 | 0.05191 | 0.07528 |

The three-volatility configuration wins validation; additional risk features do not improve best validation MAE. The difference is small and not a significance claim. High cross-sectional rank correlation supports relative-risk diagnostics but does not ensure accurate stress forecasts or exact five-industry selections.

Use xgb_A_d2_n100_lr0.03 as the subsequent risk forecasting input because it won validation, with stress-underprediction limitations retained. preferred_risk_forecasts.csv contains only keys, selected model identifier, forecasts and forecast ranks. Its 2,156 unique keys match frozen Logistic Regression opportunity predictions; no combined investment policy is implemented.

## HAR adaptation and log transformation

HAR uses log historical 21/63/252-day volatility to predict log next-three-calendar-month volatility. This is a HAR-style adaptation, not an exact original HAR-RV replication. Ridge standardizes log predictors using permitted development rows only. OLS uses unstandardized logs. Exponentiating a log forecast does not generally estimate conditional arithmetic mean volatility; no smearing correction is applied. All nonpositive or nonfinite log inputs, targets, forecasts and QLIKE variances fail explicitly without silent replacement.

## Interpretation of coefficients

| model | kind | feature | value |
| --- | --- | --- | --- |
| har_ridge_10 | unstandardized_log_coefficient | intercept | -0.25146 |
| har_ridge_10 | unstandardized_log_coefficient | volatility_21d | 0.31266 |
| har_ridge_10 | unstandardized_log_coefficient | volatility_63d | 0.21138 |
| har_ridge_10 | unstandardized_log_coefficient | volatility_252d | 0.32210 |
| xgb_A_d2_n100_lr0.03 | encoded_gain | numeric__volatility_21d | 0.30649 |
| xgb_A_d2_n100_lr0.03 | encoded_gain | numeric__volatility_63d | 0.42386 |
| xgb_A_d2_n100_lr0.03 | encoded_gain | numeric__volatility_252d | 0.26965 |

HAR slopes are converted back to original log-predictor units; intercept is reported separately. Positive slopes raise forecast log volatility conditional on other inputs. XGBoost gain is descriptive split importance. Neither implies causation; correlated lookbacks complicate interpretation.

## Three historical examples

| decision_date | industry | model | volatility_21d | volatility_63d | volatility_252d | predicted_volatility | actual_volatility | prediction_error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2014-12-31 | Banks | persistence_63d | 0.18253 | 0.16625 | 0.14345 | 0.16625 | 0.18831 | -0.02206 |
| 2014-12-31 | Banks | persistence_252d | 0.18253 | 0.16625 | 0.14345 | 0.14345 | 0.18831 | -0.04486 |
| 2014-12-31 | Banks | har_ridge_10 | 0.18253 | 0.16625 | 0.14345 | 0.16730 | 0.18831 | -0.02101 |
| 2014-12-31 | Banks | xgb_A_d2_n100_lr0.03 | 0.18253 | 0.16625 | 0.14345 | 0.16408 | 0.18831 | -0.02423 |
| 2019-12-31 | Oil | persistence_63d | 0.16033 | 0.19557 | 0.20552 | 0.19557 | 0.82240 | -0.62684 |
| 2019-12-31 | Oil | persistence_252d | 0.16033 | 0.19557 | 0.20552 | 0.20552 | 0.82240 | -0.61689 |
| 2019-12-31 | Oil | har_ridge_10 | 0.16033 | 0.19557 | 0.20552 | 0.18668 | 0.82240 | -0.63573 |
| 2019-12-31 | Oil | xgb_A_d2_n100_lr0.03 | 0.16033 | 0.19557 | 0.20552 | 0.18484 | 0.82240 | -0.63757 |
| 2021-12-31 | Softw | persistence_63d | 0.25121 | 0.21408 | 0.19725 | 0.21408 | 0.35924 | -0.14516 |
| 2021-12-31 | Softw | persistence_252d | 0.25121 | 0.21408 | 0.19725 | 0.19725 | 0.35924 | -0.16199 |
| 2021-12-31 | Softw | har_ridge_10 | 0.25121 | 0.21408 | 0.19725 | 0.21609 | 0.35924 | -0.14315 |
| 2021-12-31 | Softw | xgb_A_d2_n100_lr0.03 | 0.25121 | 0.21408 | 0.19725 | 0.22094 | 0.35924 | -0.13830 |

Examples (Banks at December 2014, Oil at December 2019, Softw at December 2021) and representative series were fixed before model fitting. All eight available risk inputs are retained in worked_examples.csv.

## Limitations

Only 20 validation quarters support selection among 22 approaches. Monthly target windows overlap and industries share shocks. Models remain fixed across 11 years. The 2015–2025 period has been inspected previously and is historical evaluation, not an untouched holdout. French research portfolios are revised and historical publication-time availability is unverified. Exponentiation and MAE selection do not target conditional mean variance or stress-tail accuracy. No forecast interval, significance, causal or live investment-performance claim is made. No additional predictors, macro variables, GARCH, covariance, optimization or portfolio backtest is added. Frozen opportunity models remain unchanged.
