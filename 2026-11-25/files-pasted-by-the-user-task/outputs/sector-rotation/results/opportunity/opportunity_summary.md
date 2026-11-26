# Task 4: opportunity classification and portfolio results

Overall preferred configuration, selected before historical evaluation: **lr_B_C0.01**.

36 predefined candidates (12 Logistic Regression, 24 XGBoost). Training uses 11,613 monthly observations; selection uses 980 rows across 20 validation quarters. Winners are refitted on 14,455 eligible train+validation monthly rows and frozen for 2,156 rows across 44 historical evaluation quarters.

## Best validation candidate in each feature group

| Family | Group | Candidate | Precision@5 | Log loss |
|---|---|---|---:|---:|
| logistic_regression | A | lr_A_C0.01 | 52.00% | 0.692663 |
| logistic_regression | B | lr_B_C0.01 | 63.00% | 0.692023 |
| logistic_regression | C | lr_C_C0.01 | 58.00% | 0.692393 |
| xgboost | A | xgb_A_d3_n100_lr0.03 | 57.00% | 0.695911 |
| xgboost | B | xgb_B_d3_n200_lr0.03 | 61.00% | 0.695926 |
| xgboost | C | xgb_C_d3_n200_lr0.05 | 60.00% | 0.696942 |

Selection maximizes quarterly top-five hits, then minimizes validation log loss; remaining exact ties sort by candidate identifier. All 36 results are retained.

- logistic_regression: lr_B_C0.01, group B; parameters: `{"C": 0.01, "class_weight": null, "fit_intercept": true, "l1_ratio": 0.0, "max_iter": 5000, "random_state": 42, "solver": "lbfgs", "tol": 1e-06}`.
- xgboost: xgb_B_d3_n200_lr0.03, group B; parameters: `{"colsample_bytree": 0.8, "device": "cpu", "eval_metric": "logloss", "gamma": 0.0, "importance_type": "gain", "learning_rate": 0.03, "max_bin": 256, "max_depth": 3, "min_child_weight": 10, "n_estimators": 200, "n_jobs": 1, "objective": "binary:logistic", "random_state": 42, "reg_alpha": 0.0, "reg_lambda": 5.0, "scale_pos_weight": 1.0, "subsample": 0.8, "tree_method": "hist", "verbosity": 0}`.

## Classification and ranking

| Partition | Model | Pooled AUC | Within-quarter AUC | Accuracy | Log loss | Brier | Precision@5 | Within-quarter Spearman |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| validation | logistic_regression | 0.5294 | 0.5276 | 51.73% | 0.6920 | 0.2494 | 63.00% | 0.0694 |
| validation | xgboost | 0.5012 | 0.5136 | 49.39% | 0.6959 | 0.2513 | 61.00% | 0.0462 |
| historical_evaluation | logistic_regression | 0.4983 | 0.5339 | 49.54% | 0.6973 | 0.2520 | 48.18% | 0.0587 |
| historical_evaluation | xgboost | 0.5010 | 0.5236 | 49.44% | 0.6979 | 0.2524 | 47.73% | 0.0329 |

Accuracy, precision, recall and F1 use a fixed threshold of 0.5. Full metrics, TN/FP/FN/TP and undefined-quarter counts are in classification_metrics.csv. Quarterly AUC excludes single-class quarters; quarterly Spearman excludes constant scores or outcomes. Their actual dates are retained as missing values in quarterly_classification_metrics.csv. Pooled AUC includes between-date probability changes and is distinct from within-quarter ranking quality.

## Monthly-frequency investment metrics

| Strategy | Cost bps | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Final $100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Momentum | 0 | 13.62% | 21.22% | 0.618 | 1.014 | -25.24% | $407.42 |
| Momentum | 10 | 13.31% | 21.21% | 0.606 | 0.990 | -25.55% | $395.44 |
| Momentum | 25 | 12.85% | 21.20% | 0.587 | 0.955 | -26.02% | $378.11 |
| Logistic Regression | 0 | 16.35% | 18.84% | 0.799 | 1.350 | -22.09% | $529.10 |
| Logistic Regression | 10 | 16.08% | 18.84% | 0.787 | 1.325 | -22.09% | $515.80 |
| Logistic Regression | 25 | 15.68% | 18.83% | 0.769 | 1.289 | -22.09% | $496.47 |
| XGBoost | 0 | 12.38% | 21.35% | 0.565 | 0.950 | -34.86% | $361.23 |
| XGBoost | 10 | 12.10% | 21.35% | 0.553 | 0.927 | -34.98% | $351.14 |
| XGBoost | 25 | 11.66% | 21.35% | 0.535 | 0.893 | -35.16% | $336.53 |
| Equal-weight 49 | 0 | 11.57% | 16.57% | 0.631 | 0.985 | -25.64% | $333.39 |
| Equal-weight 49 | 10 | 11.54% | 16.57% | 0.630 | 0.982 | -25.64% | $332.61 |
| Equal-weight 49 | 25 | 11.51% | 16.57% | 0.628 | 0.979 | -25.64% | $331.44 |
| Broad market | 0 | 13.32% | 15.54% | 0.764 | 1.196 | -24.84% | $395.52 |
| Broad market | 10 | 13.32% | 15.54% | 0.764 | 1.196 | -24.84% | $395.52 |
| Broad market | 25 | 13.32% | 15.54% | 0.764 | 1.196 | -24.84% | $395.52 |

## Research questions

- Logistic Regression evaluation Precision@5 is 48.18%, versus momentum 45.91% (difference +2.27 percentage points). Validation group A→B changes best Precision@5 by +11.00 points; B→C changes it by -5.00 points. Each group has its own small prescribed parameter search, so this is a best-per-group comparison.
- Logistic Regression gross CAGR 16.35%, volatility 18.84%, Sharpe 0.799, average quarterly turnover 57.81%; momentum counterparts are 13.62%, 21.22%, 0.618 and 67.82%.
- XGBoost evaluation Precision@5 is 47.73%, versus momentum 45.91% (difference +1.82 percentage points). Validation group A→B changes best Precision@5 by +4.00 points; B→C changes it by -1.00 points. Each group has its own small prescribed parameter search, so this is a best-per-group comparison.
- XGBoost gross CAGR 12.38%, volatility 21.35%, Sharpe 0.565, average quarterly turnover 64.34%; momentum counterparts are 13.62%, 21.22%, 0.618 and 67.82%.
- XGBoost minus Logistic Regression: evaluation Precision@5 difference -0.45 points and gross CAGR difference -3.97 points. Higher hit rates need not imply higher wealth: return magnitudes, timing and turnover also matter. These finite-sample differences are not significance claims.
- Logistic Regression CAGR at 0/10/25 bps: 16.35% / 16.08% / 15.68%.
- XGBoost CAGR at 0/10/25 bps: 12.38% / 12.10% / 11.66%.

## Probability reliability

- validation, logistic_regression: mean probability 0.516, observed positive fraction 0.516, 10-bin ECE 0.0105. Mean predicted-class confidence is 0.86 percentage points above empirical accuracy, indicating overconfidence on this aggregate diagnostic.
- validation, xgboost: mean probability 0.522, observed positive fraction 0.516, 10-bin ECE 0.0438. Mean predicted-class confidence is 4.38 percentage points above empirical accuracy, indicating overconfidence on this aggregate diagnostic.
- historical_evaluation, logistic_regression: mean probability 0.506, observed positive fraction 0.463, 10-bin ECE 0.0422. Mean predicted-class confidence is 3.31 percentage points above empirical accuracy, indicating overconfidence on this aggregate diagnostic.
- historical_evaluation, xgboost: mean probability 0.508, observed positive fraction 0.463, 10-bin ECE 0.0450. Mean predicted-class confidence is 3.74 percentage points above empirical accuracy, indicating overconfidence on this aggregate diagnostic.

Reliability is not uniform across probability bins. Counts are saved in calibration_bins.csv; sparse bins and clustered financial observations make these estimates uncertain. No probability calibrator or optimized threshold was fitted.

## Interpretation of features

Logistic numerical coefficients multiply standardized features (one development-sample SD); categorical effects are one-hot log-odds terms relative to the common intercept with all categories retained under L2. Positive coefficients increase predicted log-odds and negative coefficients decrease them, conditional on the other inputs. They are not causal effects.

Shared market-context variables add the same logit offset to all industries at a date in an additive Logistic Regression model with fixed coefficients. They cannot directly reorder those industries, although they change probability levels. Refitting a different feature group can change the other coefficients and thus rankings. XGBoost may learn context-by-industry-feature interactions that alter relative rankings.

- logistic_numeric_coefficient: numeric__momentum_12_1=0.12442; numeric__volatility_63d=0.09758; numeric__momentum_6m=-0.08096; numeric__momentum_1m=0.07251; numeric__volatility_ratio_21_252=-0.07226.
- logistic_industry_coefficient: industry__industry_Gold=-0.23205; industry__industry_Other=-0.17395; industry__industry_Fin=0.11498; industry__industry_Cnstr=-0.11240; industry__industry_ElcEq=0.11130.
- xgboost_raw_aggregated_gain: industry=0.79458; momentum_12_1=0.03575; beta_252d=0.03209; drawdown_252d=0.02950; volatility_ratio_21_252=0.02839.
- validation_permutation: volatility_63d=-0.00272; momentum_6m=0.00089; drawdown_252d=0.00086; industry=0.00081; volatility_ratio_21_252=0.00037.

XGBoost gain is normalized across encoded inputs; industry dummy gains are summed as a descriptive group contribution. Validation permutation uses the training-only selected XGBoost, five repetitions, seed 42. Industry-varying features are shuffled within quarters; shared context values are permuted across whole quarters. Its importance is log-loss increase (also records Precision@5 decline). Correlated predictors and this small selection-used validation sample limit interpretation. No importance result changed features or models.

## Portfolio accounting and cash-start reconciliation

All portfolios use the original backtest.run_backtest engine with additional decision-date allocations. Core buy_and_hold, one_way_turnover, apply_cost and investment_metrics functions are reused. All four active strategies begin from cash in January 2015, initially incurring turnover=1; the market remains an uncharged published benchmark. The selected stocks start at 20% each and drift for three months without monthly rebalancing.

Gross baseline returns exactly reconcile to Task 2. Subsequent costs also match; only the initial January 2015 cost differs from Task 2's continuous-history portfolios. The terminal wealth ratio is (1−c)/(1−c*T_old_first). baseline_reconciliation.csv verifies this for all cost rates. Momentum's previously reported 67.36% average turnover belongs to continuous-history accounting; cash-start turnover is shown above. Prior files are not overwritten.

One-way turnover is half absolute changes in risky weights plus cash; fee=c*T is charged before first-month return, net=(1−fee)*(1+gross)−1. Rates apply once to one-way turnover, not separately to both sides. This is an illustrative proportional-cost approximation. Monthly volatility and Sharpe use sample standard deviations and sqrt(12); Sharpe uses matched RF excess returns. Sortino uses the RMS of negative RF excess returns over all observations and sqrt(12). CAGR compounds wealth; maximum drawdown includes initial wealth. Quarterly-frequency comparisons are also provided.

## Limitations

Only 20 validation quarters support selection among 36 candidates; small differences and multiple comparisons can overfit validation. Monthly training targets overlap and industries share shocks, so rows are not independent. Fixed models do not retrain during evaluation. 2015–2025 was already inspected for baseline results and is historical evaluation, not a pristine holdout. The revised French portfolios are research portfolios, not directly tradable ETFs; historical publication timestamps are unverified. Training and validation labels through December 2014 are assumed usable before January 2015, under the same month-end availability assumption. Transaction costs, capacity and timing are not empirical execution guarantees. No causal, significance or future-performance claim is made. No risk model, macro data, optimizer, calibration, new predictor or periodic refitting was added.
