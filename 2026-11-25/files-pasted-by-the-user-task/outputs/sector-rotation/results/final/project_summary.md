# ML-Driven Industry Rotation: Opportunity Prediction and Risk-Aware Prospect Selection

## 1. Executive summary

# Research findings

Opportunity prediction remains weak: LR pooled AUC 0.4983, within-quarter AUC 0.5339, Precision@5 48.18% versus momentum 45.91%. Five extra hits in 220 selections are not strong evidence of reliable prediction. Binary outperformance probability differs from expected excess return. LR gross CAGR 16.35% is encouraging but highly uncertain.

Complexity did not consistently help. LR beat XGBoost opportunity portfolios; adding market context reduced best validation Precision@5. HAR was competitive with volatility XGBoost. The validation-selected risk model used only three historical volatility inputs.

XGBoost risk MAE was 5.862 pp versus recent persistence 6.788 pp, a 13.6% reduction. HAR's 5.796 pp was slightly better historically, but selection remains validation-based. Persistence already ranks industry risk strongly. Oil at December 2019 was forecast at 18.48% volatility and realized 82.24%: shocks remain difficult.

Risk-aware selection reduced historical portfolio volatility and forecast risk reduced turnover, with return sacrifice. F gross CAGR/volatility/Sharpe were 10.20%/12.86%/0.671 versus B's 16.35%/18.84%/0.799. Better risk prediction did not improve this business outcome across every objective.

LR-minus-momentum primary conditional CAGR interval spans −7.67 to +11.12 pp around +2.73 pp. The corresponding Sharpe, mean quarterly return and Precision@5 intervals all include zero. Relative performance varied by subperiod. This statement refers to the LR return-advantage intervals, not every interval across all metrics: F−D volatility intervals excluded zero in Task 7.

ML can support information processing and risk decisions without reliably forecasting future absolute market returns. Practical value depends on the business objective, prediction target, decision policy, costs and risk-return preferences. This historical simulation does not establish a live market-beating strategy.


## 2. Business problem

A hypothetical concentrated US equity fund has N=49 industry prospects and an assumed K=5 allocation mandate. Quarterly long-only selections start at 20% each and hold three calendar months with monthly weight drift and quarterly rebalancing. This is research simulation, not a live recommendation.

## 3. Research questions

Can ML improve prospect selection over momentum, and can forecast risk improve decisions beyond historical risk?

## 4. Data sources

# Data sources and permissions

Four original datasets from the Kenneth French Data Library; September 2026 CRSP vintage acquired 25 November 2026. Raw archives and original CSV bytes are preserved. Research targets stop December 2025; earlier records provide lookbacks.

| archive | url | sha256 | download_utc |
| --- | --- | --- | --- |
| 49_Industry_Portfolios_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_CSV.zip | d1a3b0b9896e1e633ed2aa85e24ca144d7998f8ab2ff344e2379383ebeb7b836 | 2026-11-25T03:46:43.418540+00:00 |
| 49_Industry_Portfolios_daily_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_daily_CSV.zip | b9d36d571e968d71f7b03207e7fed6398554f953719b8c1bf3ee3ad8d00e7520 | 2026-11-25T03:46:45.262250+00:00 |
| F-F_Research_Data_Factors_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip | b03d39e4bb253dda0f14893db3b78e64b40b8d6549a0fc0fd4111dae84c98618 | 2026-11-25T03:46:45.585002+00:00 |
| F-F_Research_Data_Factors_daily_CSV.zip | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip | 96c23b88e651cbfff3740a53f8225e59ee39893371e96385a1d8125ec2cd9c89 | 2026-11-25T04:26:41.159166+00:00 |

| dataset | rows | csv_columns | data_columns | first_date | last_date | sha256 |
| --- | --- | --- | --- | --- | --- | --- |
| industry_returns_monthly | 1203 | 50 | 49 | 1926-07-31 | 2026-09-30 | 4156b79d9830c63e41e5b1dd2e6ee286e52aa916c29c4098a9a34421c4f6cc4e |
| industry_returns_daily | 26338 | 50 | 49 | 1926-07-01 | 2026-09-30 | dd481e0f9cd65197221e379a2987497f3cbfc8ec970e429e3caff6cd0bbb8ad7 |
| market_factors_monthly | 1203 | 6 | 5 | 1926-07-31 | 2026-09-30 | 7a5971a6e24871e5c856773886f04cb931f861cc942fabb295970d3a414cba67 |
| market_factors_daily | 26338 | 6 | 5 | 1926-07-01 | 2026-09-30 | 3af5f2b1c5881c60caf81d7e1d1f4af5029babec998bf716b8612dd19e33b676 |
| industry_ml_panel | 21168 | 34 | 33 | 1990-01-31 | 2025-12-31 | 57bded98aa2050ff68b54f50a280701a1a5851df2e6cacc4e6d7082bd928bd81 |
| industry_ml_quarterly | 7056 | 34 | 33 | 1990-03-31 | 2025-12-31 | 6d53bcde0f586faad0ad55f976015c0a90de938794039d4c3851c3dcbd908a5c |

Companies are value weighted within each industry. The strategy equal weights five industry allocations at formation, then allows monthly drift. Source percentages become decimals; −99.99/−999 sentinels become missing before conversion. No imputation or clipping; extreme returns are retained and flagged. Dates are sorted and aligned; historical publication availability is not independently verified.

Copyright Eugene F. Fama and Kenneth R. French appears on the library. An explicit data redistribution licence was not established. Public downloading is not permission to redistribute. The clean submission omits raw and processed financial datasets; the team must confirm an approved university process for submitting the preserved vintage separately. Acquisition URLs and checksums are included. Updated online vintages may differ.

## Verified methodological references

- [French data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html): Four financial datasets; copyright notice; no explicit redistribution grant found.

- [49-industry definitions](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes49.zip): Official identifiers and descriptions.

- [Fama and French (1993), Common risk factors in the returns on stocks and bonds](https://doi.org/10.1016/0304-405X(93)90023-5): Market, size and value factor interpretation.

- [Jegadeesh and Titman (1993), Returns to Buying Winners and Selling Losers](https://doi.org/10.1111/j.1540-6261.1993.tb04702.x): Momentum context; our industry long-only rules differ.

- [Corsi (2009), A Simple Approximate Long-Memory Model of Realized Volatility](https://doi.org/10.1093/jjfinec/nbp001): HAR inspiration; our horizon and target are an adaptation.

- [Chen and Guestrin (2016), XGBoost: A Scalable Tree Boosting System](https://arxiv.org/abs/1603.02754): Tree boosting.

- [Künsch (1989), The Jackknife and the Bootstrap for General Stationary Observations](https://doi.org/10.1214/aos/1176347265): Dependent-observation block resampling.

- [IMF Global Financial Stability Report, October 2024, Chapter 3](https://www.imf.org/en/Publications/GFSR/Issues/2024/10/22/global-financial-stability-report-october-2024): AI uses and risks in capital markets.

References verified 25 November 2026 via official publisher/repository/library or IMF pages. Corsi DOI redirect was blocked in one tool; its publisher search record verified title, author, year and DOI. No Gu/Kelly/Xiu citation is needed for implemented methods. The original assignment brief was not found in the repository; the supplied Task 8 academic context is used.

## 5. Data preprocessing

Raw bytes and checksums preserved; four actual financial datasets. One supervised row is one industry at a decision date. Features, identifiers, labels and evaluation metadata are separate. See dataset_summary.csv and target_definitions.md.

## 6. Traditional momentum benchmark

Compound six calendar months through decision month, rank descending, choose five; identifier breaks ties. A gross CAGR 13.62%, volatility 21.22%, Sharpe 0.618, Precision@5 45.91%. Market CAGR 13.32% and volatility 15.54%.

## 7. Financial features

| feature | financial_interpretation | formula | source_dataset | historical_lookback | unit | model_membership | missing_handling | available_opportunity | available_risk | selected_opportunity | selected_risk |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| momentum_1m | Recent movement/reversal | r[t] | industry_returns_monthly | Decision month | decimal return | opportunity | Require complete valid window; retain NaN; no imputation | True | False | True | False |
| momentum_6m | Medium-term persistence | product(1+r[t-5:t])-1 | industry_returns_monthly | 6 calendar months including decision month | decimal return | opportunity | Require complete valid window; retain NaN; no imputation | True | False | True | False |
| momentum_12_1 | Longer momentum excluding latest month | product(1+r[t-11:t-1])-1 | industry_returns_monthly | 11 returns; e.g. Jan-Nov for a December decision | decimal return | opportunity | Require complete valid window; retain NaN; no imputation | True | False | True | False |
| volatility_21d | Short-term absolute risk | std(r,ddof=1)*sqrt(252) | industry_returns_daily | Latest 21 trading observations | annualized decimal volatility | risk | Require complete valid window; retain NaN; no imputation | False | True | False | True |
| volatility_63d | Medium-term absolute risk | std(r,ddof=1)*sqrt(252) | industry_returns_daily | Latest 63 trading observations | annualized decimal volatility | opportunity;risk | Require complete valid window; retain NaN; no imputation | True | True | True | True |
| volatility_252d | Long-term absolute risk | std(r,ddof=1)*sqrt(252) | industry_returns_daily | Latest 252 trading observations | annualized decimal volatility | risk | Require complete valid window; retain NaN; no imputation | False | True | False | True |
| volatility_ratio_21_252 | Recent versus long-term risk | volatility_21d/volatility_252d | industry_returns_daily | Latest 21 and 252 trading observations | unitless ratio | opportunity;risk | NaN for missing input or zero long-run volatility | True | True | True | False |
| drawdown_252d | Historical downside distress | min(W/running_max(1,W)-1) | industry_returns_daily | Latest 252 trading observations; initial wealth=1 | nonpositive decimal drawdown | opportunity;risk | Require complete valid window; retain NaN; no imputation | True | True | True | False |
| beta_252d | Sensitivity to market excess returns | sample_cov(industry-RF,market-RF)/sample_var(market-RF) | industry_returns_daily;market_factors_daily | 252 complete aligned daily pairs through decision date | unitless beta | opportunity;risk | NaN for incomplete aligned pairs, zero/nonfinite market variance | True | True | True | False |
| market_momentum_3m | Broad-market direction | product(1+market_return[t-2:t])-1 | market_factors_monthly | Latest 3 calendar months including decision month | decimal return | opportunity | Require complete valid window; retain NaN; no imputation | True | False | False | False |
| market_volatility_63d | Market uncertainty | std(market_return,ddof=1)*sqrt(252) | market_factors_daily | Latest 63 trading observations | annualized decimal volatility | opportunity;risk | Require complete valid window; retain NaN; no imputation | True | True | False | False |
| market_breadth_3m | Breadth of positive participation | count(complete industry 3m compounded return>0)/count(eligible industries) | industry_returns_monthly | Latest 3 calendar months including decision month | fraction in [0,1] | opportunity | Exclude incomplete industries; report eligible count; NaN if none | True | False | False | False |
| smb_3m | Small versus large capitalization return spread | sum(SMB[t-2:t]) | market_factors_monthly | Latest 3 calendar months; summed, not compounded | decimal spread sum | opportunity | Require complete valid window; retain NaN; no imputation | True | False | False | False |
| hml_3m | Value versus growth return spread | sum(HML[t-2:t]) | market_factors_monthly | Latest 3 calendar months; summed, not compounded | decimal spread sum | opportunity | Require complete valid window; retain NaN; no imputation | True | False | False | False |
| industry | Original industry identity | Unencoded source identifier | industry_returns_monthly | Not applicable | unordered category | opportunity;risk | Require original identifier; categorical, never encoded in this task | True | True | True | False |

## 8. Prediction targets

# Targets and information timing

Opportunity: y=1 when product(1+industry returns over t+1:t+3) exceeds product(1+market returns over the same calendar months); ties are 0 and incomplete outcomes remain missing. LR estimates a conditional probability directly. It does not separately forecast market returns or absolute industry returns. Future market returns construct historical labels and evaluation outcomes only.

Risk: sample standard deviation (ddof=1) of daily industry returns during the next three calendar months, multiplied by sqrt(252). The window uses actual required daily dates, not a fixed 63-future-day assumption. HAR logs predictors and target; XGBoost logs only target. Forecasts exponentiate log predictions without bias correction and need not equal a conditional arithmetic mean. Invalid or nonpositive log inputs fail explicitly.

12–1 momentum in this implementation compounds 11 monthly returns from t−11 through t−1, excluding decision month t. Historical daily volatility uses sample SD times sqrt(252). Beta uses 252 aligned daily industry/market excess returns: covariance(industry−RF,market−RF)/variance(market−RF). SMB is a size spread (small minus big), HML a value spread (high minus low book-to-market); their three-month features sum monthly factor returns.

Outcome-defined partitions: 1990–2009 train (11,613 monthly, 3,871 quarterly); 2010–2014 validation (2,842 monthly, 980 quarterly); 2015–2025 historical evaluation (6,370 monthly, 2,156 quarterly). Cross-boundary windows are purged, all 2026 outcomes excluded. Monthly fitting and quarterly selection use eligible flags. Training-only preprocessing precedes refitting on 14,455 monthly development rows. Final models remain frozen. Monthly labels overlap and industries share shocks; random row splitting would mix related past/future outcomes. The historical period was previously inspected and is not pristine.


## 9. Experimental methodology

 1990–2009 train (11,613 monthly, 3,871 quarterly); 2010–2014 validation (2,842 monthly, 980 quarterly); 2015–2025 historical evaluation (6,370 monthly, 2,156 quarterly). Cross-boundary windows are purged, all 2026 outcomes excluded. Monthly fitting and quarterly selection use eligible flags. Training-only preprocessing precedes refitting on 14,455 monthly development rows. Final models remain frozen. Monthly labels overlap and industries share shocks; random row splitting would mix related past/future outcomes. The historical period was previously inspected and is not pristine.


## 10. Opportunity modeling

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


## 11. Volatility forecasting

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


## 12. Risk-aware decision methodology

S=(1−lambda)×opportunity percentile+lambda×reversed volatility percentile. Average ties normalized (rank−1)/(N−1). Lambda .75 selected by mean validation C–F monthly net Sharpe at 25 bps across 20 quarters, upper end of [.1,.25,.5,.75]. It is a heuristic that discards magnitudes and ignores covariance. A/B no risk, C/D historical risk, E/F forecast risk for momentum/LR respectively.

## 13. Actual shortlist comparisons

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

## 14. Historical financial outcomes

| label | category | cagr | annualized_volatility | sharpe_ratio | maximum_drawdown | final_wealth_100 |
| --- | --- | --- | --- | --- | --- | --- |
| Six-month momentum | core | 0.13621 | 0.21219 | 0.61849 | -0.25237 | 407.42209 |
| LR opportunity | core | 0.16353 | 0.18843 | 0.79922 | -0.22089 | 529.09613 |
| Momentum + historical risk | core | 0.09074 | 0.13454 | 0.57164 | -0.16668 | 259.98338 |
| LR + historical risk | core | 0.10694 | 0.13802 | 0.66751 | -0.20781 | 305.76406 |
| Momentum + forecast risk | core | 0.08293 | 0.12738 | 0.53941 | -0.19561 | 240.22052 |
| LR + forecast risk | core | 0.10202 | 0.12863 | 0.67071 | -0.19171 | 291.12719 |
| Equal-weight 49 | benchmark | 0.11568 | 0.16570 | 0.63106 | -0.25639 | 333.38694 |
| Broad market | benchmark | 0.13315 | 0.15544 | 0.76412 | -0.24845 | 395.52150 |
| XGBoost opportunity | core | 0.12385 | 0.21347 | 0.56509 | -0.34859 | 361.23142 |
| 12–1 momentum | exploratory | 0.14174 | 0.21390 | 0.63869 | -0.27673 | 429.76221 |
| Risk-adjusted momentum | exploratory | 0.10268 | 0.19974 | 0.49476 | -0.30824 | 293.03798 |

All 33 strategy/cost rows use common cash start and monthly-frequency metrics. Market has no modeled trading costs. Precision@5 and five-name overlap are not applicable to broad benchmarks. Existing metrics with different names were harmonized explicitly.

## 15. Robustness and uncertainty analysis

# Task 7: robustness, attribution and explainability

Diagnostic only. Frozen LR, frozen XGBoost risk model, lambda=0.75 and all existing experiments remain unchanged. Two additional simple benchmarks were proposed after historical inspection and are explicitly exploratory.

## Concise cross-task findings

Tasks 1–3 established the revised French research data, financial baselines, leakage-controlled features and outcome-based partitions. Task 4 selected LR by validation; historical outperformance classification was weak despite stronger realized portfolio wealth. Task 5 improved volatility MAE and cross-sectional risk ranking, but all forecasts severely underestimated COVID volatility. Task 6 reduced portfolio risk and turnover with forecast-risk ranking while sacrificing return. Task 7 finds wide conditional uncertainty and nonuniform subperiod advantages, limiting claims of reliable ML superiority.

## Exploratory simple benchmarks

| strategy | cost_bps | cagr | annualized_volatility | sharpe_ratio | maximum_drawdown | final_wealth_100 |
| --- | --- | --- | --- | --- | --- | --- |
| A | 0 | 0.13621 | 0.21219 | 0.61849 | -0.25237 | 407.42209 |
| A | 25 | 0.12852 | 0.21197 | 0.58667 | -0.26019 | 378.10781 |
| B | 0 | 0.16353 | 0.18843 | 0.79922 | -0.22089 | 529.09613 |
| B | 25 | 0.15681 | 0.18829 | 0.76864 | -0.22089 | 496.47370 |
| momentum_12_1 | 0 | 0.14174 | 0.21390 | 0.63869 | -0.27673 | 429.76221 |
| momentum_12_1 | 25 | 0.13619 | 0.21374 | 0.61603 | -0.27673 | 407.34236 |
| risk_adjusted_momentum | 0 | 0.10268 | 0.19974 | 0.49476 | -0.30824 | 293.03798 |
| risk_adjusted_momentum | 25 | 0.09482 | 0.19946 | 0.45915 | -0.30997 | 270.86883 |

12–1 momentum improves gross CAGR over six-month momentum (14.17% versus 13.62%), but remains below LR (16.35%). Risk-adjusted six-month momentum yields 10.27%. These rules do not reproduce the full LR result here; the 12–1 result shows some improvement is achievable by a simple alternative. This is not independent confirmatory evidence and no benchmark was tuned.

## Paired comparisons: gross and 25-bps net

| comparison | cost_bps | mean_quarterly_return_difference | median_quarterly_return_difference | fraction_positive | best_decision_date | best_difference | worst_decision_date | worst_difference | turnover_difference | cagr_difference | annualized_volatility_difference | sharpe_ratio_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-A | 0 | 0.00460 | 0.00886 | 0.65909 | 2021-12-31 | 0.18009 | 2020-09-30 | -0.22340 | -0.10012 | 0.02732 | -0.02376 | 0.18072 |
| F-B | 0 | -0.01600 | 0.00018 | 0.50000 | 2022-09-30 | 0.10781 | 2021-12-31 | -0.26143 | -0.10369 | -0.06151 | -0.05980 | -0.12850 |
| F-D | 0 | -0.00137 | -0.00348 | 0.34091 | 2018-06-30 | 0.03353 | 2021-09-30 | -0.02490 | -0.12124 | -0.00493 | -0.00939 | 0.00321 |
| E-C | 0 | -0.00173 | 0.00000 | 0.40909 | 2021-12-31 | 0.04001 | 2019-12-31 | -0.04819 | -0.11678 | -0.00781 | -0.00716 | -0.03223 |
| B-A | 25 | 0.00486 | 0.00838 | 0.65909 | 2021-12-31 | 0.18162 | 2020-09-30 | -0.22295 | -0.10012 | 0.02829 | -0.02367 | 0.18198 |
| F-B | 25 | -0.01572 | -0.00028 | 0.50000 | 2022-09-30 | 0.10933 | 2021-12-31 | -0.26178 | -0.10369 | -0.06001 | -0.05975 | -0.13454 |
| F-D | 25 | -0.00106 | -0.00325 | 0.38636 | 2018-06-30 | 0.03400 | 2022-03-31 | -0.02527 | -0.12124 | -0.00357 | -0.00946 | 0.00990 |
| E-C | 25 | -0.00144 | 0.00001 | 0.50000 | 2021-12-31 | 0.03950 | 2019-12-31 | -0.04732 | -0.11678 | -0.00651 | -0.00713 | -0.02551 |

Quarterly distributions are saved in quarterly_return_differences.csv. Dates in best/worst columns are decision dates; outcomes occur over the following three months.

## Conditional moving-block uncertainty

| comparison | cost_bps | block_quarters | replications | metric | estimate | lower_95 | upper_95 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-A | 0 | 4 | 10000 | cagr | 0.02732 | -0.07670 | 0.11119 |
| B-A | 0 | 4 | 10000 | sharpe_ratio | 0.18072 | -0.13278 | 0.52778 |
| B-A | 0 | 4 | 10000 | annualized_volatility | -0.02376 | -0.05612 | 0.00584 |
| B-A | 0 | 4 | 10000 | mean_quarterly_return | 0.00460 | -0.01992 | 0.02549 |
| B-A | 0 | 4 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.11364 |
| F-B | 0 | 4 | 10000 | cagr | -0.06151 | -0.13219 | 0.01417 |
| F-B | 0 | 4 | 10000 | sharpe_ratio | -0.12850 | -0.46847 | 0.27528 |
| F-B | 0 | 4 | 10000 | annualized_volatility | -0.05980 | -0.08187 | -0.04000 |
| F-B | 0 | 4 | 10000 | mean_quarterly_return | -0.01600 | -0.03216 | 0.00186 |
| F-B | 0 | 4 | 10000 | precision_at_5 | -0.04091 | -0.14545 | 0.06364 |
| F-D | 0 | 4 | 10000 | cagr | -0.00493 | -0.02349 | 0.01058 |
| F-D | 0 | 4 | 10000 | sharpe_ratio | 0.00321 | -0.12703 | 0.12317 |
| F-D | 0 | 4 | 10000 | annualized_volatility | -0.00939 | -0.01395 | -0.00465 |
| F-D | 0 | 4 | 10000 | mean_quarterly_return | -0.00137 | -0.00557 | 0.00217 |
| F-D | 0 | 4 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.02273 |
| E-C | 0 | 4 | 10000 | cagr | -0.00781 | -0.03548 | 0.01142 |
| E-C | 0 | 4 | 10000 | sharpe_ratio | -0.03223 | -0.24885 | 0.12804 |
| E-C | 0 | 4 | 10000 | annualized_volatility | -0.00716 | -0.01782 | 0.00516 |
| E-C | 0 | 4 | 10000 | mean_quarterly_return | -0.00173 | -0.00797 | 0.00255 |
| E-C | 0 | 4 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.03636 |
| B-A | 0 | 2 | 10000 | cagr | 0.02732 | -0.07069 | 0.11945 |
| B-A | 0 | 2 | 10000 | sharpe_ratio | 0.18072 | -0.14465 | 0.57814 |
| B-A | 0 | 2 | 10000 | annualized_volatility | -0.02376 | -0.05436 | 0.00528 |
| B-A | 0 | 2 | 10000 | mean_quarterly_return | 0.00460 | -0.01853 | 0.02734 |
| B-A | 0 | 2 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.12727 |
| F-B | 0 | 2 | 10000 | cagr | -0.06151 | -0.15266 | 0.01400 |
| F-B | 0 | 2 | 10000 | sharpe_ratio | -0.12850 | -0.59463 | 0.26698 |
| F-B | 0 | 2 | 10000 | annualized_volatility | -0.05980 | -0.08019 | -0.04176 |
| F-B | 0 | 2 | 10000 | mean_quarterly_return | -0.01600 | -0.03643 | 0.00186 |
| F-B | 0 | 2 | 10000 | precision_at_5 | -0.04091 | -0.15455 | 0.06364 |
| F-D | 0 | 2 | 10000 | cagr | -0.00493 | -0.02419 | 0.01363 |
| F-D | 0 | 2 | 10000 | sharpe_ratio | 0.00321 | -0.13504 | 0.13190 |
| F-D | 0 | 2 | 10000 | annualized_volatility | -0.00939 | -0.01412 | -0.00492 |
| F-D | 0 | 2 | 10000 | mean_quarterly_return | -0.00137 | -0.00569 | 0.00290 |
| F-D | 0 | 2 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.03182 |
| E-C | 0 | 2 | 10000 | cagr | -0.00781 | -0.03328 | 0.01370 |
| E-C | 0 | 2 | 10000 | sharpe_ratio | -0.03223 | -0.22699 | 0.15577 |
| E-C | 0 | 2 | 10000 | annualized_volatility | -0.00716 | -0.01688 | 0.00406 |
| E-C | 0 | 2 | 10000 | mean_quarterly_return | -0.00173 | -0.00753 | 0.00308 |
| E-C | 0 | 2 | 10000 | precision_at_5 | 0.00000 | -0.05000 | 0.03636 |
| B-A | 0 | 8 | 10000 | cagr | 0.02732 | -0.06489 | 0.08410 |
| B-A | 0 | 8 | 10000 | sharpe_ratio | 0.18072 | -0.08238 | 0.39462 |
| B-A | 0 | 8 | 10000 | annualized_volatility | -0.02376 | -0.05252 | -0.00056 |
| B-A | 0 | 8 | 10000 | mean_quarterly_return | 0.00460 | -0.01726 | 0.01926 |
| B-A | 0 | 8 | 10000 | precision_at_5 | 0.02273 | -0.05455 | 0.10000 |
| F-B | 0 | 8 | 10000 | cagr | -0.06151 | -0.11640 | 0.00640 |
| F-B | 0 | 8 | 10000 | sharpe_ratio | -0.12850 | -0.33150 | 0.24134 |
| F-B | 0 | 8 | 10000 | annualized_volatility | -0.05980 | -0.08185 | -0.03937 |
| F-B | 0 | 8 | 10000 | mean_quarterly_return | -0.01600 | -0.02838 | -0.00009 |
| F-B | 0 | 8 | 10000 | precision_at_5 | -0.04091 | -0.15000 | 0.05909 |
| F-D | 0 | 8 | 10000 | cagr | -0.00493 | -0.02300 | 0.00677 |
| F-D | 0 | 8 | 10000 | sharpe_ratio | 0.00321 | -0.12997 | 0.10019 |
| F-D | 0 | 8 | 10000 | annualized_volatility | -0.00939 | -0.01306 | -0.00410 |
| F-D | 0 | 8 | 10000 | mean_quarterly_return | -0.00137 | -0.00547 | 0.00130 |
| F-D | 0 | 8 | 10000 | precision_at_5 | -0.00909 | -0.05000 | 0.00000 |
| E-C | 0 | 8 | 10000 | cagr | -0.00781 | -0.03578 | 0.00796 |
| E-C | 0 | 8 | 10000 | sharpe_ratio | -0.03223 | -0.25409 | 0.09522 |
| E-C | 0 | 8 | 10000 | annualized_volatility | -0.00716 | -0.01743 | 0.00566 |
| E-C | 0 | 8 | 10000 | mean_quarterly_return | -0.00173 | -0.00805 | 0.00183 |
| E-C | 0 | 8 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.02727 |
| B-A | 25 | 4 | 10000 | cagr | 0.02829 | -0.07524 | 0.11187 |
| B-A | 25 | 4 | 10000 | sharpe_ratio | 0.18198 | -0.13610 | 0.53414 |
| B-A | 25 | 4 | 10000 | annualized_volatility | -0.02367 | -0.05590 | 0.00589 |
| B-A | 25 | 4 | 10000 | mean_quarterly_return | 0.00486 | -0.01968 | 0.02576 |
| B-A | 25 | 4 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.11364 |
| F-B | 25 | 4 | 10000 | cagr | -0.06001 | -0.13090 | 0.01536 |
| F-B | 25 | 4 | 10000 | sharpe_ratio | -0.13454 | -0.47800 | 0.27149 |
| F-B | 25 | 4 | 10000 | annualized_volatility | -0.05975 | -0.08155 | -0.04016 |
| F-B | 25 | 4 | 10000 | mean_quarterly_return | -0.01572 | -0.03191 | 0.00219 |
| F-B | 25 | 4 | 10000 | precision_at_5 | -0.04091 | -0.14545 | 0.06364 |
| F-D | 25 | 4 | 10000 | cagr | -0.00357 | -0.02233 | 0.01209 |
| F-D | 25 | 4 | 10000 | sharpe_ratio | 0.00990 | -0.12068 | 0.13314 |
| F-D | 25 | 4 | 10000 | annualized_volatility | -0.00946 | -0.01409 | -0.00474 |
| F-D | 25 | 4 | 10000 | mean_quarterly_return | -0.00106 | -0.00533 | 0.00255 |
| F-D | 25 | 4 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.02273 |
| E-C | 25 | 4 | 10000 | cagr | -0.00651 | -0.03413 | 0.01232 |
| E-C | 25 | 4 | 10000 | sharpe_ratio | -0.02551 | -0.24114 | 0.13049 |
| E-C | 25 | 4 | 10000 | annualized_volatility | -0.00713 | -0.01764 | 0.00499 |
| E-C | 25 | 4 | 10000 | mean_quarterly_return | -0.00144 | -0.00767 | 0.00280 |
| E-C | 25 | 4 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.03636 |
| B-A | 25 | 2 | 10000 | cagr | 0.02829 | -0.06936 | 0.12014 |
| B-A | 25 | 2 | 10000 | sharpe_ratio | 0.18198 | -0.14537 | 0.58295 |
| B-A | 25 | 2 | 10000 | annualized_volatility | -0.02367 | -0.05424 | 0.00528 |
| B-A | 25 | 2 | 10000 | mean_quarterly_return | 0.00486 | -0.01822 | 0.02762 |
| B-A | 25 | 2 | 10000 | precision_at_5 | 0.02273 | -0.07273 | 0.12727 |
| F-B | 25 | 2 | 10000 | cagr | -0.06001 | -0.15076 | 0.01549 |
| F-B | 25 | 2 | 10000 | sharpe_ratio | -0.13454 | -0.60235 | 0.26231 |
| F-B | 25 | 2 | 10000 | annualized_volatility | -0.05975 | -0.08002 | -0.04185 |
| F-B | 25 | 2 | 10000 | mean_quarterly_return | -0.01572 | -0.03616 | 0.00218 |
| F-B | 25 | 2 | 10000 | precision_at_5 | -0.04091 | -0.15455 | 0.06364 |
| F-D | 25 | 2 | 10000 | cagr | -0.00357 | -0.02280 | 0.01528 |
| F-D | 25 | 2 | 10000 | sharpe_ratio | 0.00990 | -0.12833 | 0.14153 |
| F-D | 25 | 2 | 10000 | annualized_volatility | -0.00946 | -0.01429 | -0.00501 |
| F-D | 25 | 2 | 10000 | mean_quarterly_return | -0.00106 | -0.00540 | 0.00328 |
| F-D | 25 | 2 | 10000 | precision_at_5 | -0.00909 | -0.05455 | 0.03182 |
| E-C | 25 | 2 | 10000 | cagr | -0.00651 | -0.03169 | 0.01465 |
| E-C | 25 | 2 | 10000 | sharpe_ratio | -0.02551 | -0.21888 | 0.15958 |
| E-C | 25 | 2 | 10000 | annualized_volatility | -0.00713 | -0.01668 | 0.00391 |
| E-C | 25 | 2 | 10000 | mean_quarterly_return | -0.00144 | -0.00720 | 0.00335 |
| E-C | 25 | 2 | 10000 | precision_at_5 | 0.00000 | -0.05000 | 0.03636 |
| B-A | 25 | 8 | 10000 | cagr | 0.02829 | -0.06363 | 0.08460 |
| B-A | 25 | 8 | 10000 | sharpe_ratio | 0.18198 | -0.08460 | 0.39766 |
| B-A | 25 | 8 | 10000 | annualized_volatility | -0.02367 | -0.05242 | -0.00062 |
| B-A | 25 | 8 | 10000 | mean_quarterly_return | 0.00486 | -0.01699 | 0.01946 |
| B-A | 25 | 8 | 10000 | precision_at_5 | 0.02273 | -0.05455 | 0.10000 |
| F-B | 25 | 8 | 10000 | cagr | -0.06001 | -0.11525 | 0.00765 |
| F-B | 25 | 8 | 10000 | sharpe_ratio | -0.13454 | -0.33758 | 0.23680 |
| F-B | 25 | 8 | 10000 | annualized_volatility | -0.05975 | -0.08148 | -0.03946 |
| F-B | 25 | 8 | 10000 | mean_quarterly_return | -0.01572 | -0.02812 | 0.00029 |
| F-B | 25 | 8 | 10000 | precision_at_5 | -0.04091 | -0.15000 | 0.05909 |
| F-D | 25 | 8 | 10000 | cagr | -0.00357 | -0.02221 | 0.00835 |
| F-D | 25 | 8 | 10000 | sharpe_ratio | 0.00990 | -0.12442 | 0.11123 |
| F-D | 25 | 8 | 10000 | annualized_volatility | -0.00946 | -0.01314 | -0.00417 |
| F-D | 25 | 8 | 10000 | mean_quarterly_return | -0.00106 | -0.00532 | 0.00174 |
| F-D | 25 | 8 | 10000 | precision_at_5 | -0.00909 | -0.05000 | 0.00000 |
| E-C | 25 | 8 | 10000 | cagr | -0.00651 | -0.03438 | 0.00864 |
| E-C | 25 | 8 | 10000 | sharpe_ratio | -0.02551 | -0.24655 | 0.09674 |
| E-C | 25 | 8 | 10000 | annualized_volatility | -0.00713 | -0.01712 | 0.00544 |
| E-C | 25 | 8 | 10000 | mean_quarterly_return | -0.00144 | -0.00776 | 0.00202 |
| E-C | 25 | 8 | 10000 | precision_at_5 | 0.00000 | -0.05909 | 0.02727 |

Seed 42; 10,000 paired replications for overlapping noncircular blocks of four quarters, with two/eight-quarter sensitivity. Draw block starts uniformly from the valid consecutive blocks, concatenate, and trim to 44 quarters. All three months stay together. The same quarter indices sample every strategy, market, RF and complete-quarter hit counts. Monthly-frequency CAGR, sample-volatility and excess-return Sharpe are recomputed on each sample. Precision@5 samples quarter hit fractions, never independent industries. Realized net returns and costs are resampled without inventing trades at bootstrap block joins.

Intervals are 2.5th/97.5th percentiles conditional on fixed fitted strategies and the observed sample; they do not encompass all selection uncertainty, revisions or future regimes. Noncircular block sampling also weights boundary quarters differently from interior quarters. Only 44 quarters and multiple comparisons preclude strong significance claims. A bootstrap interval excluding zero is not a comprehensive proof of superiority.

For B−A gross CAGR, the point difference is +2.73 pp and primary interval −7.67 to +11.12 pp; Sharpe difference +0.181 has interval −0.133 to +0.528. The Precision@5 difference +2.27 pp has interval −7.27 to +11.36 pp. F−D portfolio volatility difference −0.94 pp has a primary interval entirely below zero, but its CAGR and Sharpe differences span zero. Forecast risk can have risk-reduction value without demonstrated superior returns.

## Subperiod persistence

| period | strategy | cost_bps | observations | cumulative_return | cagr | annualized_volatility | sharpe_ratio | maximum_drawdown | sortino_ratio | final_wealth_100 | average_quarterly_market_excess | precision_at_5 | turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2015-2019 | A | 0 | 60 | 0.41228 | 0.07148 | 0.13988 | 0.49393 | -0.20515 | 0.73539 | 141.22827 | -0.00886 | 0.43000 | 0.71053 |
| 2015-2019 | B | 0 | 60 | 0.69443 | 0.11123 | 0.14744 | 0.72356 | -0.17434 | 1.22794 | 169.44279 | -0.00051 | 0.51000 | 0.58846 |
| 2015-2019 | F | 0 | 60 | 0.74232 | 0.11744 | 0.10135 | 1.05260 | -0.08844 | 1.80220 | 174.23241 | -0.00025 | 0.49000 | 0.48543 |
| 2015-2019 | momentum_12_1 | 0 | 60 | 0.52328 | 0.08782 | 0.14125 | 0.59760 | -0.17628 | 0.98704 | 152.32787 | -0.00535 | 0.49000 | 0.53056 |
| 2015-2019 | risk_adjusted_momentum | 0 | 60 | 0.65397 | 0.10587 | 0.13554 | 0.73996 | -0.16998 | 1.15181 | 165.39665 | -0.00161 | 0.43000 | 0.66086 |
| 2020-2021 | A | 0 | 24 | 1.10891 | 0.45221 | 0.29071 | 1.42941 | -0.24665 | 2.74034 | 210.89073 | 0.04912 | 0.55000 | 0.60117 |
| 2020-2021 | B | 0 | 24 | 0.57040 | 0.25315 | 0.22377 | 1.11159 | -0.22089 | 1.84838 | 157.03973 | 0.00421 | 0.40000 | 0.55954 |
| 2020-2021 | F | 0 | 24 | 0.40808 | 0.18663 | 0.19065 | 0.97963 | -0.19171 | 1.65229 | 140.80800 | -0.01321 | 0.40000 | 0.58268 |
| 2020-2021 | momentum_12_1 | 0 | 24 | 0.58560 | 0.25921 | 0.30736 | 0.89404 | -0.27673 | 1.54818 | 158.55975 | 0.01191 | 0.37500 | 0.44356 |
| 2020-2021 | risk_adjusted_momentum | 0 | 24 | 0.51495 | 0.23083 | 0.30081 | 0.83364 | -0.30824 | 1.35458 | 151.49478 | 0.00605 | 0.52500 | 0.75023 |
| 2022-2025 | A | 0 | 48 | 0.36793 | 0.08147 | 0.23621 | 0.28386 | -0.20164 | 0.43528 | 136.79349 | -0.00476 | 0.45000 | 0.67629 |
| 2022-2025 | B | 0 | 48 | 0.98839 | 0.18748 | 0.21569 | 0.72500 | -0.15544 | 1.24682 | 198.83917 | 0.01991 | 0.48750 | 0.57435 |
| 2022-2025 | F | 0 | 48 | 0.18666 | 0.04371 | 0.12190 | 0.09204 | -0.11601 | 0.14404 | 118.66606 | -0.01571 | 0.40000 | 0.40643 |
| 2022-2025 | momentum_12_1 | 0 | 48 | 0.77933 | 0.15495 | 0.23493 | 0.56569 | -0.19272 | 0.91271 | 177.93275 | 0.01449 | 0.48750 | 0.45350 |
| 2022-2025 | risk_adjusted_momentum | 0 | 48 | 0.16950 | 0.03992 | 0.20685 | 0.10334 | -0.17407 | 0.14840 | 116.94981 | -0.01585 | 0.35000 | 0.76359 |

LR beats momentum in 2015–2019 (11.12% versus 7.15% CAGR) and 2022–2025 (18.75% versus 8.15%), but trails in 2020–2021 (25.32% versus 45.22%). Its advantage is not uniform. Subperiods retain realized continuous evaluation turnover/costs rather than starting from cash again. Wealth is rebased for descriptive metrics; initial wealth is included in each subperiod drawdown. Short windows are unstable. calendar_year_returns.csv and quarterly_performance.csv provide full timing detail.

## Industry and quarter attribution

| industry | A | B | B_minus_A_arithmetic_contribution | selection_count_A | selection_count_B |
| --- | --- | --- | --- | --- | --- |
| Guns | 0.02330 | 0.27655 | 0.25325 | 9 | 30 |
| Chips | 0.08919 | 0.22181 | 0.13262 | 8 | 16 |
| Clths | -0.00718 | 0.10972 | 0.11690 | 6 | 7 |
| MedEq | -0.01626 | 0.08260 | 0.09887 | 5 | 5 |
| Steel | -0.00955 | 0.08335 | 0.09290 | 7 | 2 |
| Coal | 0.35342 | 0.42717 | 0.07376 | 15 | 16 |
| Fin | 0.02164 | 0.09335 | 0.07171 | 5 | 10 |
| Oil | 0.05305 | 0.10620 | 0.05315 | 6 | 7 |
| Hlth | -0.02429 | 0.01450 | 0.03879 | 4 | 2 |
| Ships | 0.00000 | 0.03813 | 0.03813 | 0 | 9 |
| RlEst | -0.03793 | 0.00000 | 0.03793 | 5 | 0 |
| Softw | 0.12064 | 0.15558 | 0.03494 | 7 | 9 |
| ElcEq | 0.04842 | 0.07501 | 0.02659 | 2 | 11 |
| FabPr | 0.08639 | 0.10915 | 0.02276 | 9 | 8 |
| Boxes | -0.01500 | 0.00000 | 0.01500 | 2 | 0 |
| Insur | -0.01205 | 0.00000 | 0.01205 | 1 | 0 |
| Soda | 0.01811 | 0.02795 | 0.00983 | 5 | 9 |
| Agric | -0.00483 | 0.00388 | 0.00871 | 3 | 3 |
| Trans | -0.00574 | 0.00203 | 0.00776 | 2 | 4 |
| Mines | -0.02093 | -0.01495 | 0.00598 | 9 | 4 |
| Aero | 0.05329 | 0.05604 | 0.00275 | 3 | 8 |
| BusSv | -0.00177 | 0.00000 | 0.00177 | 1 | 0 |
| Smoke | 0.05679 | 0.05810 | 0.00131 | 8 | 4 |
| Toys | -0.01671 | -0.01547 | 0.00123 | 7 | 4 |
| Other | 0.00066 | 0.00000 | -0.00066 | 2 | 0 |
| Mach | 0.03682 | 0.03562 | -0.00120 | 2 | 3 |
| Books | 0.00122 | 0.00000 | -0.00122 | 1 | 0 |
| Util | 0.00156 | 0.00000 | -0.00156 | 2 | 0 |
| Banks | 0.05888 | 0.05175 | -0.00714 | 4 | 6 |
| Hshld | 0.02099 | 0.00101 | -0.01998 | 4 | 1 |
| Txtls | -0.05185 | -0.07223 | -0.02038 | 5 | 6 |
| Telcm | 0.02333 | 0.00000 | -0.02333 | 2 | 0 |
| Rtail | 0.03035 | 0.00594 | -0.02441 | 6 | 1 |
| Beer | 0.03817 | 0.01331 | -0.02486 | 3 | 2 |
| Rubbr | 0.02613 | 0.00000 | -0.02613 | 3 | 0 |
| BldMt | 0.01853 | -0.01082 | -0.02936 | 2 | 1 |
| Hardw | -0.01621 | -0.05944 | -0.04323 | 3 | 4 |
| Meals | 0.04656 | 0.00240 | -0.04416 | 2 | 2 |
| Drugs | 0.02293 | -0.02827 | -0.05119 | 3 | 2 |
| Cnstr | 0.08022 | 0.00000 | -0.08022 | 8 | 0 |
| LabEq | 0.05754 | -0.02410 | -0.08165 | 5 | 8 |
| Fun | 0.17006 | 0.01947 | -0.15059 | 12 | 2 |
| Gold | 0.16213 | 0.00119 | -0.16093 | 12 | 5 |
| Autos | 0.19975 | 0.03565 | -0.16410 | 10 | 9 |

| comparison | cost_bps | decision_date | return_difference |
| --- | --- | --- | --- |
| B-A | 0 | 2020-09-30 | -0.22340 |
| B-A | 0 | 2022-12-31 | -0.10682 |
| B-A | 0 | 2020-06-30 | -0.10496 |
| B-A | 0 | 2018-03-31 | -0.09558 |
| B-A | 0 | 2024-09-30 | -0.08228 |
| B-A | 0 | 2022-03-31 | 0.08233 |
| B-A | 0 | 2023-06-30 | 0.08594 |
| B-A | 0 | 2023-09-30 | 0.10720 |
| B-A | 0 | 2015-06-30 | 0.11578 |
| B-A | 0 | 2021-12-31 | 0.18009 |

| strategy | selected | outperformed | observations | mean_realized_return | mean_market_excess |
| --- | --- | --- | --- | --- | --- |
| A | False | False | 1038 | -0.02806 | -0.06298 |
| A | False | True | 898 | 0.09862 | 0.06352 |
| A | True | False | 119 | -0.04679 | -0.07646 |
| A | True | True | 101 | 0.13828 | 0.09700 |
| B | False | False | 1043 | -0.02900 | -0.06313 |
| B | False | True | 893 | 0.09929 | 0.06327 |
| B | True | False | 114 | -0.03901 | -0.07568 |
| B | True | True | 106 | 0.13073 | 0.09753 |

Each selected-industry quarterly contribution is 0.20×its compounded three-month return. Contributions reconcile to gross portfolio quarter returns. B−A arithmetic contributions sum across quarters; they do not sum to compounded wealth advantage. Guns, Chips, Clths, MedEq and Steel are the leading positive arithmetic contributors. Shared names cancel when both hold them at the same initial weight. Selection frequencies and negative contributors are reported explicitly. Outperformance/underperformance refers to market-relative outcomes, so an outperforming industry can still lose money; mean absolute returns and market excess are reported separately. Contributions are observational, not causal.

## Shortlist differences

| decision_date | comparison | overlap | entered | left |
| --- | --- | --- | --- | --- |
| 2014-12-31 | B-A | Guns, Hlth, Trans | LabEq, Ships | Clths, Rtail |
| 2014-12-31 | F-B | nan | Beer, Food, Hshld, Meals, Rtail | Guns, Hlth, LabEq, Ships, Trans |
| 2014-12-31 | F-A | Rtail | Beer, Food, Hshld, Meals | Clths, Guns, Hlth, Trans |
| 2019-12-31 | B-A | Chips, Toys | ElcEq, Guns, LabEq | Autos, Gold, RlEst |
| 2019-12-31 | F-B | nan | Beer, Food, Hshld, Meals, Util | Chips, ElcEq, Guns, LabEq, Toys |
| 2019-12-31 | F-A | nan | Beer, Food, Hshld, Meals, Util | Autos, Chips, Gold, RlEst, Toys |
| 2021-12-31 | B-A | Coal | Guns, Oil, Steel, Txtls | Autos, Chips, Hardw, Hshld |
| 2021-12-31 | F-B | nan | Beer, Drugs, Food, Smoke, Soda | Coal, Guns, Oil, Steel, Txtls |
| 2021-12-31 | F-A | nan | Beer, Drugs, Food, Smoke, Soda | Autos, Chips, Coal, Hardw, Hshld |

| decision_date | industry | rank | predicted_probability | logit | selected |
| --- | --- | --- | --- | --- | --- |
| 2014-12-31 | Hlth | 4 | 0.51211 | 0.04847 | True |
| 2014-12-31 | LabEq | 5 | 0.50923 | 0.03693 | True |
| 2014-12-31 | Boxes | 6 | 0.50709 | 0.02836 | False |
| 2014-12-31 | Chips | 7 | 0.50456 | 0.01823 | False |
| 2019-12-31 | Chips | 4 | 0.55773 | 0.23197 | True |
| 2019-12-31 | Toys | 5 | 0.55718 | 0.22972 | True |
| 2019-12-31 | Softw | 6 | 0.55317 | 0.21349 | False |
| 2019-12-31 | Clths | 7 | 0.55265 | 0.21138 | False |
| 2021-12-31 | Steel | 4 | 0.57592 | 0.30606 | True |
| 2021-12-31 | Txtls | 5 | 0.55850 | 0.23509 | True |
| 2021-12-31 | Mines | 6 | 0.55783 | 0.23237 | False |
| 2021-12-31 | Fin | 7 | 0.54762 | 0.19108 | False |

A ranks historical compounded six-month momentum; B ranks the frozen LR probability; F gives 75% weight to forecast-risk attractiveness percentile and 25% to LR opportunity percentile. The three example decisions retain all 49 candidates for A/B/F in shortlist_explanations.csv. Outcomes are deliberately separate in shortlist_outcomes.csv. LR cutoff examples include ranks 4–7, covering selected and rejected candidates.

The logit decomposition uses the fitted numerical scaler, industry encoder and coefficients: transformed_feature×coefficient, plus intercept. Every contribution sum matches decision_function within 1e−12. All 147 example industry-date pairs and all encoded terms are saved. Zero dummy terms remain explicit. These terms explain the fitted score, not causal economic drivers. Numerical terms for ranks 4–7 are plotted; categorical terms and intercept must also be included for the complete decision.

## Cost robustness

| strategy | cost_bps | cagr | sharpe_ratio |
| --- | --- | --- | --- |
| A | 0 | 0.13621 | 0.61849 |
| A | 10 | 0.13313 | 0.60578 |
| A | 25 | 0.12852 | 0.58667 |
| A | 50 | 0.12087 | 0.55467 |
| A | 100 | 0.10569 | 0.49020 |
| B | 0 | 0.16353 | 0.79922 |
| B | 10 | 0.16084 | 0.78701 |
| B | 25 | 0.15681 | 0.76864 |
| B | 50 | 0.15013 | 0.73789 |
| B | 100 | 0.13684 | 0.67589 |
| C | 0 | 0.09074 | 0.57164 |
| C | 10 | 0.08815 | 0.55418 |
| C | 25 | 0.08427 | 0.52787 |
| C | 50 | 0.07783 | 0.48376 |
| C | 100 | 0.06502 | 0.39471 |
| D | 0 | 0.10694 | 0.66751 |
| D | 10 | 0.10431 | 0.65022 |
| D | 25 | 0.10037 | 0.62421 |
| D | 50 | 0.09381 | 0.58067 |
| D | 100 | 0.08079 | 0.49308 |
| E | 0 | 0.08293 | 0.53941 |
| E | 10 | 0.08086 | 0.52462 |
| E | 25 | 0.07777 | 0.50236 |
| E | 50 | 0.07262 | 0.46505 |
| E | 100 | 0.06237 | 0.38980 |
| F | 0 | 0.10202 | 0.67071 |
| F | 10 | 0.09993 | 0.65610 |
| F | 25 | 0.09680 | 0.63411 |
| F | 50 | 0.09160 | 0.59727 |
| F | 100 | 0.08125 | 0.52303 |
| equal_weight | 0 | 0.11568 | 0.63106 |
| equal_weight | 10 | 0.11545 | 0.62974 |
| equal_weight | 25 | 0.11509 | 0.62775 |
| equal_weight | 50 | 0.11450 | 0.62444 |
| equal_weight | 100 | 0.11331 | 0.61777 |
| market | 0 | 0.13315 | 0.76412 |
| market | 10 | 0.13315 | 0.76412 |
| market | 25 | 0.13315 | 0.76412 |
| market | 50 | 0.13315 | 0.76412 |
| market | 100 | 0.13315 | 0.76412 |
| momentum_12_1 | 0 | 0.14174 | 0.63869 |
| momentum_12_1 | 10 | 0.13952 | 0.62964 |
| momentum_12_1 | 25 | 0.13619 | 0.61603 |
| momentum_12_1 | 50 | 0.13066 | 0.59327 |
| momentum_12_1 | 100 | 0.11966 | 0.54748 |
| risk_adjusted_momentum | 0 | 0.10268 | 0.49476 |
| risk_adjusted_momentum | 10 | 0.09953 | 0.48055 |
| risk_adjusted_momentum | 25 | 0.09482 | 0.45915 |
| risk_adjusted_momentum | 50 | 0.08700 | 0.42334 |
| risk_adjusted_momentum | 100 | 0.07149 | 0.35121 |

Costs of 0/10/25/50/100 bps apply to existing one-way turnover, with initial cash formation charged and market uncharged. Fees multiply first-month wealth; later months in each quarter have no additional rebalance fee. Existing 0/10/25-bps returns reconcile. This sensitivity is descriptive and does not select a strategy.

## What is justified and what remains unproven

LR has higher realized full-period wealth than momentum, but its advantage is not persistent across every subperiod and conditional intervals are wide. Simple 12–1 momentum achieves some improvement, while the tested risk-adjusted momentum rule underperforms. Better volatility forecasts can support lower-risk and lower-turnover shortlists, but did not establish improved investment returns. Drivers are concentrated in specific industries and quarters and may not recur. No statistical significance, causal relationship or future-performance guarantee is established. Publication timing, revised research portfolios, illustrative costs, overlapping training outcomes, validation selection and prior historical inspection remain limitations. No retraining, new predictive feature, macro data or optimizer was introduced.


## 16. Business implications

# Research findings

Opportunity prediction remains weak: LR pooled AUC 0.4983, within-quarter AUC 0.5339, Precision@5 48.18% versus momentum 45.91%. Five extra hits in 220 selections are not strong evidence of reliable prediction. Binary outperformance probability differs from expected excess return. LR gross CAGR 16.35% is encouraging but highly uncertain.

Complexity did not consistently help. LR beat XGBoost opportunity portfolios; adding market context reduced best validation Precision@5. HAR was competitive with volatility XGBoost. The validation-selected risk model used only three historical volatility inputs.

XGBoost risk MAE was 5.862 pp versus recent persistence 6.788 pp, a 13.6% reduction. HAR's 5.796 pp was slightly better historically, but selection remains validation-based. Persistence already ranks industry risk strongly. Oil at December 2019 was forecast at 18.48% volatility and realized 82.24%: shocks remain difficult.

Risk-aware selection reduced historical portfolio volatility and forecast risk reduced turnover, with return sacrifice. F gross CAGR/volatility/Sharpe were 10.20%/12.86%/0.671 versus B's 16.35%/18.84%/0.799. Better risk prediction did not improve this business outcome across every objective.

LR-minus-momentum primary conditional CAGR interval spans −7.67 to +11.12 pp around +2.73 pp. The corresponding Sharpe, mean quarterly return and Precision@5 intervals all include zero. Relative performance varied by subperiod. This statement refers to the LR return-advantage intervals, not every interval across all metrics: F−D volatility intervals excluded zero in Task 7.

ML can support information processing and risk decisions without reliably forecasting future absolute market returns. Practical value depends on the business objective, prediction target, decision policy, costs and risk-return preferences. This historical simulation does not establish a live market-beating strategy.


## 17. Limitations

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

## 18. Future research

Not implemented: expected-excess-return regression, point-in-time fundamentals, macro interactions, walk-forward retraining, covariance-aware and cost-aware allocation, tradable ETFs.

## 19. Reproduction instructions

Run python reproduce_project.py --help. Default uses an isolated copy and preserved local vintage. --frozen-experiment avoids hyperparameter selection or refitting; --full-rebuild reproduces prescribed historical searches in isolation. --updated-data is explicit opt-in and changes vintage. See README and SUBMISSION_CHECKLIST.md.