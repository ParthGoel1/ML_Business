# Speaker notes

Talk: 13 slides, 720 seconds (12 minutes). Speakers are not assigned; divide the slides among your team.

## Slide 1: Can machine learning choose 5 of 49 industries?

Suggested time: 20 seconds.

Imagine a concentrated US equity fund that can hold only five of 49 industries each quarter. That five-slot limit is our assumed business mandate. We ask whether machine learning chooses those five better than simple rules, and whether forecasting risk improves the decision. The lit tiles are one real decision from the study.

## Slide 2: ML forecasts risk well, but does not reliably pick winners

Suggested time: 60 seconds.

Three numbers summarize the project. Opportunity prediction is close to a coin flip: pooled AUC 0.498. Risk ranking is strong: 0.82 rank correlation and 13.6% lower error than persistence. LR grew 3.04 points a year faster than the market, but the 95 percent interval runs from -5.2 to 12.5, so the lead is not established. The rest of the talk explains how we know.

## Slide 3: Five slots, 49 industries, one ranking every quarter

Suggested time: 40 seconds.

The decision repeats every quarter. At quarter end we look only at past data, score all 49 industries, buy the top five at twenty percent each, and hold for three months while weights drift. Costs are charged on turnover. Three research questions follow: can ML pick winners, can it forecast risk, and does combining the two improve the outcome.

## Slide 4: Models learn from 1990–2014 and are judged on 2015–2025

Suggested time: 60 seconds.

Four public datasets give 21,168 industry-month rows. Candidates train on outcomes through 2009, are selected on twenty validation quarters, then refit and frozen for 44 evaluation quarters. Rows whose three-month outcome crosses a boundary are removed. The evaluation period had been viewed for baselines, so we call it historical evaluation, not a pristine holdout.

## Slide 5: Fifteen inputs per industry, two targets one quarter ahead

Suggested time: 60 seconds.

Fourteen numbers plus industry identity describe each industry at month end. Two targets look forward three months: a yes or no for beating the market, and realized volatility. The example is real: Ships at December 2014 had weak six-month momentum but strong 12–1 momentum and high volatility. The model gave it 55.0%, the highest of 49. It then returned 16.4% against the market’s 1.7%.

## Slide 6: Momentum barely beat the market, with far more risk

Suggested time: 50 seconds.

Momentum means recent winners may keep winning. It grew 13.62% a year against 13.32% for the market, but with 21.2% volatility against 15.5%. Its Sharpe ratio was lower, and only 45.9% of its picks beat the market, slightly below a random pick. It is an honest benchmark to beat.

## Slide 7: Picking winners: strong in validation, near chance after

Suggested time: 70 seconds.

We tested 36 predefined candidates. Validation chose a strongly regularized logistic regression with eight inputs. Its top-five hit rate was 63% in validation but 48.2% in evaluation. A random pick would hit 46.3%. That is about four extra hits in 220 selections. Pooled AUC is 0.498. The within-quarter rank correlation stayed near 0.06 in both periods, which suggests a small signal, and that hit rate was a noisy way to choose a model.

## Slide 8: Forecasting risk works, until an unexpected shock

Suggested time: 75 seconds.

Volatility clusters, so recent risk is informative. XGBoost, using three volatility horizons, cuts error from 6.79 to 5.86 points, 13.6% lower. HAR Ridge is slightly better in evaluation, but XGBoost won validation and stays preferred. Ranking correlation is 0.82. In the scatter, the COVID quarter sits far to the right: every industry was under-forecast, by 48 points on average.

## Slide 9: Two forecasts, one ranking: 75% of the weight is risk

Suggested time: 60 seconds.

We convert opportunity and risk into percentiles across the 49 industries and take a weighted average. Validation chose a risk weight of 0.75, the top of the grid we allowed, because net Sharpe rose at every step: 0.98, 1.03, 1.07, 1.37, 1.65. Six strategies cross two opportunity signals with no risk control, historical risk or forecast risk. This is a ranking heuristic: it drops magnitudes and ignores how industries move together.

## Slide 10: One real decision: 49 industries, three shortlists

Suggested time: 60 seconds.

At December 2014, momentum picked Transportation, Retail, Apparel, Defense and Healthcare. LR kept three and swapped in Ships and measuring equipment. Adding risk changes almost everything: Retail returns, joined by food, beer, consumer goods and restaurants. The quarter that followed favored LR, but one quarter proves nothing; it only shows what each rule does.

## Slide 11: Risk control cut volatility by a third, growth by more

Suggested time: 75 seconds.

LR alone grew fastest: 16.35% with a Sharpe of 0.799. Adding forecast risk cut volatility by 32% but growth by 38%, so Sharpe fell to 0.671. Every risk-aware version trails the market on both growth and Sharpe. They did what they were told, reduce risk, but the return given up was larger than the risk saved.

## Slide 12: LR led the market, but the lead is unproven

Suggested time: 60 seconds.

The natural question is whether LR beats the market. It led by 3.04 points a year, but the interval runs from -5.2 to 12.5. 2022 alone contributed a 36-point lead, when the model held coal and oil while the market fell. Leave that year out and LR trails, 16.35% to 17.32%; leave out any other single year and it stays 1.8 to 5.3 points ahead. We designed this check after seeing the results, so it is exploratory. Zero in the interval does not prove there is no edge; 44 quarters are simply too few.

## Slide 13: ML is decision support, not a crystal ball

Suggested time: 30 seconds.

Risk was forecastable, winners barely were, and a better forecast did not guarantee a better portfolio. We do not claim a market-beating strategy. The next step we would take is a single test of the frozen model on 1970 to 1989 data that the project has never used for modeling. Thank you; the appendix supports questions.

## Slide 14: Appendix

Backup slides for questions.

## Slide 15: A1 · The 49 industries

All 49 industries with the short codes used throughout the deck.

## Slide 16: A2 · All 15 features and who uses them

Feature definitions. A tick means the selected model uses the input.

## Slide 17: A3 · Targets and the purged time split

Exact target definitions and row counts for every partition.

## Slide 18: A4 · Model specifications

Grids were recorded before fitting; selection was locked before evaluation.

## Slide 19: A5 · Validation: risk inputs helped, context did not

Best candidate per family and feature group. Differences of a few hits on 100 selections are within noise.

## Slide 20: A6 · Classification: discrimination and calibration

ROC curves hug the diagonal; calibration bins with few observations are noisy.

## Slide 21: A7 · What the logistic regression learned

Coefficients are per one standard deviation of the input. Contributions plus the intercept sum exactly to the model score.

## Slide 22: A8 · Risk forecasts: full metrics and stress behavior

HAR slightly beats XGBoost in evaluation, but the validation winner stays preferred. Long-term persistence has the best QLIKE.

## Slide 23: A9 · Portfolio accounting and trading costs

Costs are illustrative. The market benchmark is uncharged.

## Slide 24: A10 · Every strategy, gross and net

All eleven portfolios at zero, ten and twenty-five basis points.

## Slide 25: A11 · Wealth and drawdowns

LR ends highest. F has the lowest final wealth of the four lines.

## Slide 26: A12 · Results change with the period

No strategy leads in every window.

## Slide 27: A13 · Which differences stand clear of zero?

Only volatility differences have intervals that exclude zero.

## Slide 28: A14 · LR against the market, leaving out one year

Every year is dropped in turn, not just the one that prompted the check.

## Slide 29: A15 · Is strategy F just low-volatility investing?

F shares two thirds of its holdings with a pure low-forecast-volatility rule, but the opportunity signal changes one or two names a quarter.

## Slide 30: A16 · Two more decisions: before COVID and 2022

December 2019 preceded COVID; December 2021 preceded the 2022 decline.

## Slide 31: A17 · Limitations and proposed next steps

Limits are disclosed throughout; next steps are ordered by how much they would strengthen the evidence.

## Slide 32: A18 · Sources, reproducibility and verification

Everything in the deck is read from saved result files by the build script.
