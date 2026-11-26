# Presentation Q&A preparation

Use six minutes for questions. Answers distinguish observed historical results from evidence of generalizable skill. Numerical sources: final_strategy_performance.csv, model_comparison.csv, robustness_summary.csv and the linked Task 4–7 reports.

1. **Why is this prospect selection?** The decision is which five of 49 industries deserve limited capital. ML ranks prospects under an assumed capacity constraint.
2. **Why five?** It is a fixed business mandate for this study, not an optimized number or an actual named firm's policy.
3. **Why quarterly?** It fixes a manageable decision frequency and aligns forecasts, targets and holding periods. We did not optimize frequency.
4. **Why equal weights?** Twenty percent per selected industry isolates selection from allocation optimization; weights subsequently drift.
5. **Why industries rather than stocks?** Public long-history portfolios allow consistent comparisons with less individual-stock complexity, but cannot establish stock-selection skill.
6. **What can a manager use?** A transparent shortlist, risk ranking and documented uncertainty; these are decision support, not a deployment recommendation.
7. **Where are the data from?** Kenneth French's public Data Library: 49 value-weighted industry returns and Fama–French factors, each at daily and monthly frequency. See data_sources.md for exact URLs and preserved checksums.
8. **What is a research portfolio?** A rules-based collection of securities assigned to an industry. Firms are value weighted within the portfolio; our allocation across five industries is initially equal weighted.
9. **Can these be traded directly?** No. Implementing holdings or mapping to ETFs introduces additional tracking, liquidity, timing and cost issues.
10. **Why daily and monthly data?** Monthly data support return compounding and decisions; daily observations support volatility, drawdown and aligned beta estimates.
11. **What are the Fama–French factors?** Market excess return, small-minus-big and high-minus-low factor returns, plus the risk-free rate. Total market return is market excess return plus risk-free return in matching units.
12. **What is one observation?** One industry at one month-end decision date, with historical features and later three-month targets. Quarterly panels retain only quarter-end decisions.
13. **How are missing values treated?** Invalid or incomplete required windows remain missing. Eligibility flags identify exclusions; no future filling or silent target imputation is used.
14. **Why 1990–2025?** It is the fixed modeling horizon. Earlier source data supply historical lookbacks; outcomes after 2025 are excluded.
15. **Is the dataset point-in-time?** No. The preserved September 2026 vintage can contain historical revisions. Publication availability at every decision date is not established.
16. **What is momentum?** Compounded prior returns. The primary baseline uses six months; the model also includes one-month and 12–1 momentum.
17. **Why 12–1 momentum?** It omits the most recent month to distinguish longer persistence from short-term reversal. For a December decision, the implemented window contains January–November returns.
18. **What is volatility?** Sample standard deviation of daily returns, annualized by √252. It measures fluctuation, not direction or a guaranteed maximum loss.
19. **What is beta?** Covariance of aligned industry and market excess daily returns divided by market excess-return variance over 252 observations. Zero or invalid denominator produces a missing value.
20. **What is drawdown?** Loss from a previous wealth peak, including initial wealth. The historical feature uses the specified trailing daily window; portfolio drawdown uses the monthly wealth path.
21. **What does the opportunity model predict?** The probability the industry's compounded next-three-month return exceeds the market's compounded return over exactly those months.
22. **Does it separately forecast the market?** No. Future market returns define labels and evaluation outcomes only; they are not inputs or a separate forecast.
23. **How is future volatility constructed?** Sample daily-return standard deviation across the next three complete calendar months, multiplied by √252. Missing or incomplete windows are rejected.
24. **Why classification rather than return regression?** The prescribed task prioritizes relative outperformance ranking. It loses payoff magnitude information; expected-return regression is future work.
25. **Why no random split?** Overlapping targets and common industry shocks would place related observations across partitions. Chronological partitions and boundary purging reduce this leakage.
26. **How is leakage prevented?** Features stop at the decision date; targets begin afterward; boundary-crossing targets are purged; preprocessing fits permitted development data only; future-perturbation tests verify invariance.
27. **Why train monthly and invest quarterly?** Monthly training adds examples, while the fixed decision mandate is quarterly. Overlapping monthly labels reduce effective independent information.
28. **What are overlapping labels?** Adjacent monthly decisions share two of their three outcome months. Rows are not independent just because their dates differ.
29. **Why frozen models?** After selection on 2010–2014 validation outcomes and development refit, configurations remain fixed throughout 2015–2025 evaluation. This avoids retrospective tuning but allows model staleness.
30. **How were parameters selected?** Only the original bounded candidate grids were evaluated on validation data. The opportunity criterion was quarterly Precision@5; risk and risk-weight criteria are documented in their frozen experiment configurations.
31. **Why prefer Logistic Regression?** The risk-augmented, strongly regularized LR configuration won opportunity validation. Simpler structure also supports additive explanations; historical outcomes did not select the winner.
32. **Why prefer XGBoost for volatility if HAR had lower historical error?** XGBoost won validation. Switching to HAR after seeing evaluation would change the experiment retrospectively.
33. **What is CAGR?** The annual compound rate connecting starting and ending wealth. It hides variation along the path and is not an arithmetic average return.
34. **What is Sharpe?** Annualized mean monthly excess return divided by monthly excess-return standard deviation. The project's exact implementation and risk-free alignment are in the preserved evaluation code.
35. **What is maximum drawdown?** The worst observed decline from a prior wealth peak. Monthly sampling can miss intramonth losses.
36. **What is turnover?** Half the sum of absolute changes from drifted pretrade weights to target weights, including cash. Initial cash-to-invested turnover equals one.
37. **How are costs charged?** First-month net return is (1 − cost × turnover)(1 + gross return) − 1. Core comparisons use 0, 10 and 25 basis points; sensitivity extends to 50 and 100. Market returns have no modeled trading costs.
38. **How can weak classification coexist with higher wealth?** Hit counts ignore return sizes, timing and compounding. A few large payoffs can dominate wealth despite pooled AUC near chance; chance is another plausible explanation.
39. **Why did risk-aware returns fall?** The selected 0.75 risk weight favors low-volatility prospects and changes exposure. Historically that sacrificed return; this is an observed tradeoff, not proof that low risk causes low returns.
40. **Is lower volatility always better?** No. Investors care about return, loss, costs and objectives. F reduced volatility but had lower CAGR and Sharpe than B in this evaluation.
41. **Why use a block bootstrap?** Resampling whole quarter blocks retains each quarter's three months and some serial dependence, while paired sampling preserves strategy comparisons. Primary block length is four quarters, with two/eight sensitivities.
42. **Why do LR-minus-momentum intervals include zero?** The 44-quarter sample is noisy and the estimated advantage is imprecise under this resampling design. It does not establish zero effect or statistical superiority.
43. **Is LR statistically better than momentum?** The reported conditional bootstrap intervals do not establish its superiority on the examined advantage metrics. Realized CAGR alone is insufficient evidence.
44. **Could results be luck?** Yes. Short evaluation history, repeated candidate comparisons and dependence all limit inference. Bootstrap intervals do not fully account for research selection uncertainty.
45. **Why different subperiod outcomes?** Industries, shocks and payoff concentrations differ. LR led in 2015–2019 and 2022–2025, while momentum led in 2020–2021. These windows are descriptive, not newly optimized regimes.
46. **Could a simpler rule work as well?** Yes. Exploratory 12–1 and risk-adjusted momentum comparisons test that concern, but were added after evaluation inspection and are not new selected champions.
47. **Why do institutions use AI if returns are hard to predict?** AI also supports information processing, monitoring, risk estimation and execution. The IMF October 2024 GFSR Chapter 3 discusses such applications and their risks; this project makes no proprietary-profit claim.
48. **Where else can AI add value?** Reducing information-processing costs and organizing risk information can help decisions without accurate absolute-price forecasts. Operational benefits require their own measurement.
49. **What happened in the crash?** All examined risk approaches underpredicted COVID-Q1 volatility across industries. A useful cross-sectional ranking is not a reliable shock forecast or protection guarantee.
50. **Can this be deployed now?** No deployment is established. Tradable instruments, point-in-time availability, realistic costs, execution, constraints and fresh prospective evaluation would need testing.
51. **What would you improve?** Point-in-time data, walk-forward evaluation, expected-excess-return modeling, covariance-aware allocation and realistic execution studies. None were added in consolidation.
52. **What is the strongest defensible conclusion?** Relative risk forecasting was more stable than outperformance classification; risk-aware ranking changed shortlists and reduced historical portfolio volatility, while sacrificing return. Historical LR wealth superiority is uncertain.
53. **Did you choose lambda using 2015–2025?** No. Validation selected 0.75 using mean net monthly Sharpe across the four risk-aware strategies. It is the top of the prescribed grid, not a proven global optimum.
54. **Why not interpret LR coefficients causally?** Correlated features and a predictive fitted objective identify conditional associations, not interventions. Actual transformed contributions reconcile scores but do not explain economic causation.
55. **Is 2015–2025 an untouched holdout?** No. It was inspected in earlier baseline stages. We explicitly call it historical evaluation and disclose research-selection uncertainty.
56. **Are bootstrap intervals universal confidence claims?** No. They condition on frozen predictions, chosen strategies, data vintage and the specified dependence approximation. Some risk-reduction intervals exclude zero even though LR advantage intervals include it.
57. **Why not let the risk forecast directly set weights?** The mandate fixes equal weights and a rank-based shortlist. Inverse-risk allocation and covariance optimization were outside scope.
58. **Are probabilities calibrated?** Not reliably. Calibration diagnostics are descriptive; no post-evaluation calibration or threshold tuning was performed.
59. **Did Task 8 improve the model?** No. It consolidates, verifies and explains the frozen research. The isolated full rebuild reruns only the already-prescribed experiments.
60. **Can the public data be redistributed with the submission?** Public access alone does not establish permission. The library has a copyright notice; sources and checksums are supplied, and redistribution requires the team's institutional/rights check.

## Added after Task 8

Numerical source: `results/diagnostic_market_benchmark/diagnostic_report.md` (exploratory; proposed after inspecting the evaluation).

61. **Does LR beat the market?** Not reliably. Before costs, LR earned 16.35% a year versus 13.32%, but the +3.04-point difference has a 95% paired block-bootstrap interval of −5.18 to +12.49 points. Sharpe was 0.799 versus 0.764, and at 25 bps the difference is only +0.005. LR beat the market in 22 of 44 quarters and 7 of 11 years. The lead depends heavily on 2022: without that year LR earns 16.35% versus the market's 17.32%, while excluding any other single year leaves it 1.8 to 5.3 points ahead. Intervals that include zero do not prove there is no edge; 44 quarters are too few to establish one.
