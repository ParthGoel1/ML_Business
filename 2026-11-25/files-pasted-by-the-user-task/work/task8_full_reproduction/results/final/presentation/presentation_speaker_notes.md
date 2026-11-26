# Speaker script

Main duration: 720 seconds (12 minutes). Q&A: six minutes. Generic division: Speaker 1 slides 1–3; Speaker 2 slides 4–7; Speaker 3 slides 8–11. Adjust sections to actual team size so every member participates. No names assumed.

## Slide 1: Choosing 5 Investment Opportunities from 49 Industries

Suggested time: 45 seconds.

Imagine a concentrated US equity fund with more opportunities than it can pursue. It can allocate to only five of 49 industries. That five-slot limit is our assumed business mandate, not a rule at a named firm. Every quarter the fund ranks prospects and initially invests twenty percent in each selected industry. Our question is whether machine learning improves that selection over traditional momentum, and whether forecasts of risk improve the decisions. This is a historical simulation, not live investment advice. We begin with the data behind those decisions.

Source: Task 8 business mandate; project_one_pager.md

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 2: 36 Years of Historical Financial Evidence

Suggested time: 60 seconds.

We use four public Kenneth French datasets: daily and monthly industry returns and daily and monthly market factors. Companies are value weighted within each research industry portfolio. Our five industry allocations are equal weighted at formation, which is a different weighting level. The research period is 1990 through 2025. One supervised row represents one industry at one decision date. We have 21,168 monthly rows and 7,056 quarterly rows, including excluded rows retained for audit. These are research portfolios, not directly tradable ETFs, and the preserved data are a revised September 2026 vintage. Next, what can a simple financial rule achieve?

Source: dataset_summary.csv; Kenneth French Data Library

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 3: What Can We Achieve Without Machine Learning?

Suggested time: 60 seconds.

Momentum means recent winners may continue doing well. At each quarter end we compound each industry’s six monthly returns, rank all 49 and select five. We initially allocate twenty percent to each, then let their weights drift as prices change over the next three months. Momentum achieved 13.62 percent annual compound growth, versus 13.32 for the market. But annualized portfolio volatility was 21.22 percent versus 15.54, and its hit rate was 45.91 percent. That hit rate is the fraction of selected industries that beat the market. This gives us a meaningful, imperfect benchmark rather than an artificially weak comparison. We now build historical inputs for machine learning.

Source: results/baseline; results/risk_aware/portfolio_performance.csv

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 4: Transforming Financial History into ML Inputs

Suggested time: 75 seconds.

Our fifteen raw features describe momentum, historical industry risk, market conditions and industry identity. The opportunity target is a binary label: did the industry’s compounded next-quarter return exceed the market? The classifier directly predicts that probability. We do not separately forecast future market returns, and future returns never enter the decision inputs. The risk target is annualized daily volatility over the next three calendar months. Volatility measures the size of fluctuations, not the direction of returns. For example, our December 2019 Oil risk forecast was 18.48 percent, while later volatility was 82.24 percent. The historical inputs and subsequent outcome are deliberately separated. The next issue is how we avoid looking into the future.

Source: feature_dictionary.csv; target_definitions.md; Oil example in results/risk/worked_examples.csv

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 5: Learning from the Past Without Looking into the Future

Suggested time: 60 seconds.

Candidate models fit monthly training observations with outcomes through 2009. We select configurations on twenty quarterly validation decisions from 2010 through 2014. Selected models are then refitted on combined development data and frozen for forty-four historical evaluation quarters. Target windows that cross a boundary are purged. Scalers and encoders fit only permitted development rows. Random splitting would mix overlapping outcomes and shared industry shocks across partitions. The evaluation period had already been inspected for baselines, so we call it historical evaluation rather than a pristine holdout. We use the same chronology for both modeling problems. Let us look at opportunity prediction first.

Source: results/features/split_summary.csv; model provenance records

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 6: Predicting Market Outperformance Is Difficult

Suggested time: 75 seconds.

Logistic Regression adds weighted historical inputs and converts the total into an outperformance probability. XGBoost combines shallow decision trees and can model nonlinear interactions. We tested thirty-six prescribed candidates. Adding historical risk improved best validation Precision at five, but adding market context did not. Validation selected strongly regularized Logistic Regression with eight raw inputs and C equal to 0.01. Historically its hit rate was 48.18 percent against momentum’s 45.91 percent, only five additional hits across 220 selections. Its pooled AUC was 0.4983, approximately chance. Within-quarter ranking was modestly better. These results are encouraging for the shortlist but do not establish reliable return prediction. Risk forecasting offers a different test.

Source: results/opportunity/ablation_best_candidates.csv; classification_metrics.csv

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 7: Investment Risk Is More Predictably Structured

Suggested time: 60 seconds.

Volatility often clusters: a turbulent month is commonly followed by another turbulent month, even when return direction remains unpredictable. Recent historical volatility is therefore a strong baseline. The preferred XGBoost risk model uses only three historical volatility horizons. It reduced historical absolute forecast error from 6.788 to 5.862 percentage points, about 13.6 percent. HAR Ridge was slightly better historically, but XGBoost stays preferred because it won validation. The quarterly risk-ranking correlation was 0.8244, with persistence already close. All approaches severely underestimated the COVID shock. Useful relative-risk information is not the same as reliable crash prediction. We next connect these forecasts to decisions.

Source: results/risk/regression_metrics.csv; worked_examples.csv

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 8: From ML Predictions to Investment Selection

Suggested time: 75 seconds.

We turn opportunity into a cross-industry percentile and reverse the volatility rank so lower risk is more attractive. The combined score is a weighted average of those two percentiles. Validation selected lambda equal to 0.75, the upper end of our tested grid. Risk therefore receives seventy-five percent of the ranking weight. The selection criterion was mean net monthly Sharpe across the four risk-aware strategies, using twenty validation quarters. The two-by-three design compares momentum or LR with no risk adjustment, historical risk or forecast risk. It isolates the incremental role of each component. This score is a ranking heuristic, not expected return, a Sharpe forecast or covariance optimization. A real shortlist makes the change more concrete.

Source: results/risk_aware/selected_risk_weight.json

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 9: How Does ML Change an Actual Investment Decision?

Suggested time: 90 seconds.

For the December 2014 decision, momentum selected Transportation, Retail, Apparel, Defense and Healthcare. LR retained Transportation, Defense and Healthcare, but replaced Retail and Apparel with Shipbuilding and Railroad Equipment and Measuring and Control Equipment. We computed the actual transformed-feature contributions and intercept; they sum to the model logit. Ships and LabEq entered because their total fitted scores exceeded the cutoff, not because later returns were known. The appendix shows the numerical and categorical terms. With forecast risk, Retail returns alongside Food, Beer, Consumer Goods and Restaurants, Hotels and Motels. Retail’s opportunity percentile was 0.4375 and risk attractiveness 0.9583, yielding a score of 0.8281. Subsequent returns are separate evidence: momentum earned 4.09 percent, LR 6.08 percent and the market 1.70 percent. We now ask whether these decisions helped over the full period.

Source: worked_shortlist_comparison.csv; logistic_feature_contributions.csv

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 10: Better Predictions Do Not Guarantee Better Investments

Suggested time: 90 seconds.

LR produced the highest core historical growth, 16.35 percent, with 18.84 percent portfolio volatility and a Sharpe of 0.799. Sharpe measures average return above cash relative to fluctuations in that excess return. XGBoost opportunity was weaker. Adding forecast risk to LR reduced volatility to 12.86 percent and turnover to 47.44 percent, but CAGR fell to 10.20 percent and Sharpe to 0.671. Historical risk gave similar trade-offs. Costs reduce all active results and the market benchmark is uncharged. More importantly, the LR-minus-momentum CAGR advantage of 2.73 percentage points has a paired block-bootstrap interval from minus 7.67 to plus 11.12. It spans zero, and the advantage changes across subperiods. These are conditional historical findings, not statistically established superiority. Our conclusion follows from that distinction.

Source: final_strategy_performance.csv; robustness_summary.csv (4-quarter blocks)

If time is low: state the slide’s central result and transition; leave technical details for the appendix.

## Slide 11: Machine Learning Is Decision Support, Not a Crystal Ball

Suggested time: 30 seconds.

Machine learning supplies information, but the decision rule and business objective determine its value. Return discrimination was weak; risk forecasts were useful but missed shocks. Simpler models were competitive. Revised data, limited dependent decisions, repeated validation selection and illustrative costs limit what we can claim. This project does not establish a reliable market-beating strategy. Thank you; the appendix supports questions about methodology, actual decisions and reproducibility.

Source: research_findings.md; limitations.md

If time is low: state the slide’s central result and transition; leave technical details for the appendix.