"""Assemble the executed Task 4 narrative from reproducible project artifacts."""
from pathlib import Path
import nbformat as nbf

root = Path(__file__).resolve().parents[1] / "outputs/sector-rotation"
cells = []
def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))
def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))

md("""
# Task 4 — Industry outperformance prediction

## 1. Business problem and prediction target

Rank 49 Kenneth French industry research portfolios at each quarter end and select five equal-weight holdings for the next three calendar months. The binary label is **1 only when the industry's compounded three-month return exceeds the broad market's compounded return**. Ties receive 0; missing targets remain excluded by Task 3 eligibility.

We compare fixed Logistic Regression and XGBoost classifiers with six-month momentum, equal-weight 49 industries, and the broad market. This notebook reads the completed, predeclared experiment; it does not search again or refit on evaluation data. Reproduction is `train_opportunity_models.py --stage train`, then `--stage evaluate`, then `opportunity_backtest.py`.

The overall validation-selected model is Logistic Regression, group B, C=0.01. Historical evaluation is January 2015–December 2025. This period was previously inspected for Task 2 baselines and is **not a pristine holdout**.
""")
code("""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from IPython.display import display, Image, Markdown

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT / "src"))
from train_opportunity_models import (load_manifest, load_panel, filter_partition,
    model_matrix, predict_matrix, sha256, FAMILIES, TARGET)
from evaluation import verify_accounting
OUT = ROOT / "results/opportunity"
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 150)
pd.set_option("display.float_format", lambda value: f"{value:.6f}")

def read_result(name, **kwargs):
    return pd.read_csv(OUT / f"{name}.csv", **kwargs)

def chart(name):
    display(Image(filename=str(OUT / "charts" / name), width=1050))
""")
md("""
## 2. Loading and inspecting the supervised dataset

One monthly observation is one industry's information at a month-end decision date and its following three-month outcome. The quarterly panel contains quarter-end decisions only. `eligible_opportunity` is authoritative; excluded and purged observations remain in the source panel for audit.

All experiment predictors come from the Task 3 opportunity manifest. Industry is one unordered categorical raw feature, subsequently represented by fitted one-hot indicators. The 13 raw inputs are distinct from the larger encoded dimension. No new feature is engineered here.
""")
code("""
manifest = load_manifest()
monthly = load_panel()
quarterly = load_panel(quarterly=True)
display(pd.DataFrame({"dataset": ["monthly", "quarterly"],
                      "rows": [len(monthly), len(quarterly)],
                      "columns": [monthly.shape[1], quarterly.shape[1]]}))
display(monthly[["decision_date", "industry", "split", "eligible_opportunity", TARGET]].head())
display(pd.DataFrame({"raw_opportunity_feature": manifest["opportunity_features"]}))
display(pd.DataFrame({"group": list("ABC"),
                      "features": [manifest["future_ablation_experiments"][g] for g in "ABC"],
                      "raw_count": [4, 8, 13]}))
""")
md("""
## 3. Temporal partitions and leakage prevention

Partitions are defined by the **whole outcome window**: training 1990–2009, validation 2010–2014, historical evaluation 2015–2025. Cross-boundary windows were purged in Task 3. The December 2014 decision belongs to evaluation because its outcomes are January–March 2015.

Candidates fit 11,613 eligible monthly training rows. Model and feature-group selection uses 980 quarterly validation rows (20 quarters). The selected configurations are refitted on 14,455 eligible monthly training plus validation rows, then frozen for 2,156 quarterly evaluation rows (44 quarters). No 2026 outcome is used. There is no random split or periodic retraining.

Scalers and encoders fit only inside each pipeline on the permitted development data. Outcome metadata is attached **after** predicting from the explicit feature matrix. Monthly labels overlap, and industries share shocks: row counts are not independent sample sizes.
""")
code("""
partition_rows = []
for split in ["train", "validation", "historical_evaluation"]:
    m = filter_partition(monthly, [split])
    q = filter_partition(quarterly, [split])
    partition_rows.append({"partition": split, "monthly_rows": len(m), "quarterly_rows": len(q),
                           "quarterly_dates": q.decision_date.nunique(),
                           "first_quarterly_decision": q.decision_date.min(),
                           "last_quarterly_decision": q.decision_date.max(),
                           "first_outcome": m.target_start_date.min(),
                           "last_outcome": m.target_end_date.max()})
display(pd.DataFrame(partition_rows))
display(monthly.groupby(["split", "eligible_opportunity"], dropna=False).size().rename("rows").reset_index())
""")
code("""
config = json.loads((OUT / "experiment_config.json").read_text())
selection = json.loads((OUT / "selected_model_configs.json").read_text())
provenance = json.loads((OUT / "model_provenance.json").read_text())
audit = json.loads((OUT / "evaluation_audit.json").read_text())
assert selection["experiment_config_sha256"] == sha256(OUT / "experiment_config.json")
assert provenance["selected_configs_sha256"] == sha256(OUT / "selected_model_configs.json")
assert config["recorded_before_training_utc"] < selection["selected_before_evaluation_utc"] < provenance["frozen_utc"] < audit["evaluated_utc"]
for filename, checksum in config["input_sha256"].items():
    assert sha256(ROOT / "data/processed" / filename) == checksum
display(pd.DataFrame([{"stage": "grid recorded", "utc": config["recorded_before_training_utc"]},
                      {"stage": "selection locked", "utc": selection["selected_before_evaluation_utc"]},
                      {"stage": "models frozen", "utc": provenance["frozen_utc"]},
                      {"stage": "historical evaluation", "utc": audit["evaluated_utc"]}]))
""")
md("""
## 4. Logistic Regression intuition and implementation

The model computes an additive score (log-odds), then applies the logistic function to produce a probability. Numerical features are standardized using development-sample means and standard deviations. Industry enters through an unordered OneHotEncoder. L2 regularization shrinks coefficients; smaller C means stronger shrinkage. The prescribed values are 0.01, 0.1, 1 and 10 for each feature group.

The implementation uses a ColumnTransformer inside a Pipeline. In the installed scikit-learn 1.9 API, `l1_ratio=0` selects pure L2; `solver='lbfgs'`, `max_iter=5000`, `tol=1e-6` and seed 42 are recorded. There is no class weighting, resampling or threshold tuning.

Shared market-context features contribute the same logit offset to every industry at a date. **With fixed coefficients they cannot directly change relative rankings**, though they can change probabilities. Refitting a different feature set may also change other coefficients and therefore rankings.
""")
code("""
models = {family: joblib.load(OUT / "models" / f"{family}.joblib") for family in FAMILIES}
for family, model in models.items():
    assert sha256(OUT / "models" / f"{family}.joblib") == provenance["models"][family]["sha256"]
    assert model.fit_audit_["rows"] == 14455
    assert model.fit_audit_["splits"] == ["train", "validation"]
    assert model.fit_audit_["last_target_date"] <= "2014-12-31"
display(models["logistic_regression"])
display(pd.Series(selection["selected"]["logistic_regression"]["parameters"], name="selected LR parameters"))
""")
md("""
## 5. XGBoost intuition and implementation

XGBoost combines shallow decision trees into a nonlinear probability score. Unlike additive Logistic Regression, trees can learn interactions between market context and industry-specific features. Numerical inputs pass through unchanged; industry still uses one-hot encoding.

The grid contains depths 2/3, 100/200 trees and learning rates 0.03/0.05: eight configurations per group. Fixed conservative settings are min_child_weight=10, subsample=0.8, colsample_bytree=0.8 and reg_lambda=5. Objective is binary logistic; evaluation loss is log loss; seed is 42. CPU histogram training uses one worker. There is no early-stopping search, extensive tuning or evaluation-driven redesign.
""")
code("""
display(pd.Series(selection["selected"]["xgboost"]["parameters"], name="selected XGBoost parameters"))
display(pd.Series(config["package_versions"], name="recorded package version"))
""")
md("""
## 6. Feature ablation results

Group A contains three momentum inputs plus industry identity. B adds four historical risk features. C adds five shared market-context features. Every group receives the same temporal split and the prescribed family-specific grid; comparisons below use the validation-best candidate within each group.

Risk inputs improve validation Precision@5 from 52% to 63% for Logistic Regression and from 57% to 61% for XGBoost. Adding context reduces it to 58% and 60%, respectively. Both winners therefore use group B (eight raw features). This is a small, selection-used validation sample; the differences are descriptive, not evidence of statistical significance.
""")
code("""
experiments = read_result("validation_experiments")
ablation = read_result("ablation_best_candidates").sort_values(["model_family", "feature_group"])
assert len(experiments) == 36
display(ablation[["model_family", "feature_group", "candidate_id", "raw_feature_count",
                  "mean_quarterly_precision_at_5", "log_loss", "roc_auc"]])
chart("01_validation_ablation.png")
""")
md("""
## 7. Hyperparameter selection

The predeclared primary criterion is mean quarterly Precision@5 over 20 validation quarters. With exactly five selections per quarter this is exactly total top-five hits divided by 100, avoiding floating-point ambiguity for ties. The tie-breaker is lower validation log loss, then candidate identifier for any exact remaining tie.

Logistic Regression B/C=0.01 has 63 hits out of 100; XGBoost B/depth 3/200 trees/rate 0.03 has 61. Logistic Regression is the overall preferred model. This choice was recorded before historical evaluation and has not been changed. The validation predictions below always come from **training-only candidate fits**, not the train-plus-validation refits.
""")
code("""
display(experiments[["candidate_id", "model_family", "feature_group", "top5_hits",
                     "mean_quarterly_precision_at_5", "log_loss"]].sort_values(
                         ["top5_hits", "log_loss", "candidate_id"], ascending=[False, True, True]))
print("Overall preferred:", selection["overall_preferred_candidate"])
for family in FAMILIES:
    print(family, selection["selected"][family]["features"])
""")
md("""
## 8. Historical probability predictions

Each frozen pipeline predicts all 49 industries at each decision date. Probabilities sort descending; industry identifiers sort ascending to break exact ties. Exactly five unique industries are selected at 20% initial weight each. The next three calendar months are held without monthly rebalancing; weights drift with returns.

The check below reconstructs probabilities directly from the feature-only matrix, compares saved predictions, and confirms that model inputs contain no targets, future returns, dates or audit metadata.
""")
code("""
predictions = read_result("evaluation_predictions", parse_dates=["decision_date", "target_start_date", "target_end_date"])
evaluation = filter_partition(quarterly, ["historical_evaluation"])
assert len(predictions) == 4312
assert predictions.groupby(["model_id", "decision_date"]).size().eq(49).all()
assert predictions[predictions.selected].groupby(["model_id", "decision_date"]).industry.nunique().eq(5).all()
for family, model in models.items():
    X = model_matrix(evaluation, model.opportunity_features_, manifest)
    assert not set(X.columns) & set(manifest["prohibited_model_inputs"])
    actual = predict_matrix(model, X)
    saved = predictions[predictions.model_id == family].set_index(["decision_date", "industry"])
    expected = saved.loc[pd.MultiIndex.from_frame(evaluation[["decision_date", "industry"]]), "predicted_probability"]
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)
display(predictions.head(10))
""")
md("""
### Three worked quarterly examples

The first evaluation quarter, 2020 Q1 and the last evaluation quarter were specified in the experiment configuration before evaluation. They were not selected after seeing model success. Each example shows both models' five selected industries, historical features, predicted probabilities and subsequent outcomes. Returns and volatility features use decimal units; beta and volatility ratio are unitless. Gross portfolio returns are the arithmetic mean of the five compounded industry returns because initial allocations are equal and held for the quarter.
""")
code("""
examples = read_result("worked_prediction_examples", parse_dates=["decision_date", "holding_end"])
quarter_returns = read_result("quarterly_portfolio_returns", parse_dates=["decision_date", "holding_end", "date"])
feature_columns = [feature for feature in selection["selected"]["logistic_regression"]["features"] if feature != "industry"]

def worked_quarter(end):
    sample = examples[examples.holding_end == pd.Timestamp(end)]
    display(Markdown(f"#### Holding quarter ending {end}; decision {sample.decision_date.iloc[0].date()}"))
    for family in FAMILIES:
        chosen = sample[sample.strategy == family].sort_values("rank")
        display(Markdown(f"**{family} — five selected industries**"))
        display(chosen[["rank", "industry", "predicted_probability", "realized_quarterly_return",
                        "market_quarterly_return", "future_excess_return_3m", "outperformed_market"]])
        display(chosen[["industry", *feature_columns]])
        actual = quarter_returns[(quarter_returns.strategy == family) & (quarter_returns.holding_end == pd.Timestamp(end))]
        np.testing.assert_allclose(chosen.realized_quarterly_return.mean(), actual.gross_return.iloc[0], atol=2e-12)
    display(quarter_returns[quarter_returns.holding_end == pd.Timestamp(end)][
        ["strategy", "gross_return", "net_return_10bps", "net_return_25bps", "market_return"]])
""")
for quarter in ["2015-03-31", "2020-03-31", "2025-12-31"]:
    code(f'worked_quarter("{quarter}")')
md("""
## 9. Classification and ranking evaluation

Classification uses the fixed probability threshold 0.5. Pooled ROC-AUC compares all rows, including between-date changes in probability levels. Mean within-quarter AUC and Spearman against future excess returns describe cross-industry ranking more directly. Precision@5 measures only the selected shortlist.

Quarterly AUC is undefined for a single-class quarter; Spearman is undefined for constant scores or outcomes. Such quarters are excluded only from the respective mean, and their dates are reported below. There are **no undefined quarters** for the selected models in this run.
""")
code("""
classification = read_result("classification_metrics")
display(classification[["partition", "model_id", "roc_auc", "accuracy", "balanced_accuracy",
                        "precision", "recall", "f1", "log_loss", "brier_score"]])
display(classification[["partition", "model_id", "tn", "fp", "fn", "tp",
                        "mean_quarterly_precision_at_5", "mean_quarterly_roc_auc", "mean_quarterly_spearman"]])
per_quarter = read_result("quarterly_classification_metrics")
undefined = per_quarter[per_quarter.roc_auc.isna() | per_quarter.spearman.isna()]
display(undefined[["partition", "model_id", "decision_date", "roc_auc", "spearman"]])
chart("02_roc_curves.png")
""")
code("""
display(read_result("calibration_summary"))
display(read_result("calibration_bins"))
chart("03_probability_calibration.png")
chart("06_quarterly_precision.png")
""")
md("""
Historical Precision@5 is 48.18% (106/220) for Logistic Regression and 47.73% (105/220) for XGBoost, compared with momentum's 45.91% (101/220). The unconditional industry outperformance rate is 46.34%; this is the expected hit rate of uniform random selection, not the primary investment benchmark.

Pooled AUC is approximately 0.50 for both models; within-quarter AUC is 0.5339 and 0.5236. Weak classification discrimination can coexist with a slightly better selected shortlist. Neither difference establishes statistical significance.

The ten fixed reliability bins indicate imperfect calibration. Logistic Regression's validation ECE is 0.0105 versus 0.0438 for XGBoost; evaluation ECE rises to 0.0422 and 0.0450. Evaluation mean probabilities are 0.5055/0.5084 against an actual positive fraction of 0.4634. Predicted-class confidence exceeds accuracy by 3.31/3.74 percentage points, suggesting aggregate overconfidence. Sparse bins and clustered observations limit this diagnostic. No calibrator or threshold optimizer was fitted.
""")
md("""
## 10. Portfolio backtesting

The existing Task 2 engine accepts the two additional allocation maps; buy-and-hold accounting, weight drift, one-way turnover, costs and metric functions are reused. All four active strategies begin from cash in January 2015; the published market benchmark remains uncharged.

One-way turnover is half the L1 change in risky plus cash weights. Initial cash-to-invested turnover is 1. At each quarterly rebalance, a fee `cost_rate × turnover` is deducted before the first monthly return: `net = (1 − fee) × (1 + gross) − 1`. Subsequent months incur no additional rebalance fee. Rates are 0, 10 and 25 basis points, applied once to this turnover convention.

Monthly metrics are primary: volatility uses sample standard deviation times sqrt(12); Sharpe uses matched RF excess returns; Sortino uses the RMS of negative excess returns over all months. Drawdown includes initial wealth. Quarterly-frequency counterparts are provided separately.
""")
code("""
performance = read_result("portfolio_performance")
display(performance[performance.frequency == "monthly"][["strategy", "cost_bps", "cumulative_return", "cagr",
    "annualized_volatility", "sharpe_ratio", "sortino_ratio", "maximum_drawdown", "final_wealth_100"]])
display(performance[(performance.frequency == "monthly") & (performance.cost_bps == 0)][[
    "strategy", "quarterly_market_outperformance", "precision_at_5", "average_selected_future_excess_return",
    "average_quarterly_turnover", "average_shortlist_overlap"]])
display(performance[(performance.frequency == "quarterly") & (performance.cost_bps == 0)][[
    "strategy", "annualized_volatility", "sharpe_ratio", "sortino_ratio", "maximum_drawdown"]])
""")
code("""
display(read_result("baseline_reconciliation"))
display(read_result("industry_selection_frequency"))
monthly_returns = read_result("monthly_portfolio_returns", parse_dates=["date", "holding_end"])
weights = read_result("portfolio_weights", parse_dates=["date", "holding_end"])
display(verify_accounting(monthly_returns, quarter_returns, weights))
chart("07_cumulative_wealth.png")
chart("08_drawdowns.png")
chart("09_turnover.png")
""")
md("""
Gross momentum and equal-weight baseline returns match Task 2. Only the January 2015 transaction fee differs from continuous-history accounting. The terminal wealth ratio is `(1−c)/(1−c × original_first_turnover)`. Subsequent monthly net returns reconcile exactly within rounding tolerance. The old results remain untouched. Momentum's cash-start mean quarterly turnover is 67.82%, versus its original continuous-history 67.36%.

Logistic Regression has gross CAGR 16.35%, volatility 18.84%, Sharpe 0.799 and maximum drawdown −22.09%. Momentum has 13.62%, 21.22%, 0.618 and −25.24%. XGBoost has 12.38%, 21.35%, 0.565 and −34.86%. XGBoost's slightly better hit rate than momentum did not translate into better wealth: return magnitudes and timing matter.

Mean quarterly turnover is 57.81% for Logistic Regression and 64.34% for XGBoost, below momentum but far above equal-weight 49 (5.31%). The ML portfolios remain concentrated and more volatile than the market (15.54%). Cost assumptions reduce CAGR to 16.08%/15.68% for LR and 12.10%/11.66% for XGBoost at 10/25 bps. These are illustrative costs, not measured executable costs.
""")
md("""
## 11. Financial interpretation

Numerical LR coefficients measure conditional log-odds changes per one development-sample SD. Positive values raise predicted outperformance probability; negative values lower it. Industry effects are separate one-hot coefficients with all categories retained under L2 regularization. Coefficients are not causal.

XGBoost normalized gain describes split usage in the final model. Industry dummy gains are summed for a descriptive raw-feature aggregate; the 49-column group has many opportunities to accrue importance. Validation permutation uses the selected **training-only** XGBoost, five repetitions, seed 42. Industry-varying raw features are shuffled within each validation quarter; shared context values would be shuffled across whole quarters. It records increases in log loss and decreases in Precision@5, with no refitting. The winning group B contains no shared context features.
""")
code("""
importance = read_result("feature_importance")
for kind in ["logistic_numeric_coefficient", "logistic_industry_coefficient",
             "xgboost_raw_aggregated_gain", "validation_permutation"]:
    display(Markdown(f"**{kind}**"))
    table = importance[importance.kind == kind]
    columns = ["feature", "importance"] + (["std", "precision_at_5_decrease", "repeats"] if kind == "validation_permutation" else [])
    display(table[columns].sort_values("importance", ascending=False))
chart("04_logistic_coefficients.png")
chart("05_xgboost_importance.png")
""")
md("""
The largest numerical LR effect is positive 12–1 momentum (+0.1244), followed by positive 63-day volatility (+0.0976); six-month momentum is negative (−0.0810) conditional on other features. Gold has the most negative industry effect (−0.2320). These conditional signs can reflect correlated inputs and sample composition.

Aggregated industry dummy gain is 79.46% for XGBoost; the leading numerical gain is 12–1 momentum (3.58%). Validation permutation effects are small and unstable: permuting volatility_63d actually *improves* log loss by about 0.00272. Negative importance indicates this feature can hurt this selected model on that diagnostic, not a reason to remove it retrospectively. No evaluation-period importance was used to redesign models.
""")
md("""
## 12. Limitations and conclusions

1. Both classifiers slightly exceed momentum's selected-industry hit rate; the absolute differences are only five and four extra hits over 220 selections. Logistic Regression is the validation-selected preferred model and has better realized investment results here. XGBoost provides no demonstrated incremental benefit in this experiment.
2. Historical risk improves best-per-group validation Precision@5; shared market context does not improve it. Only 20 validation quarters support selection among 36 candidates, so validation overfitting remains a concern.
3. Pooled discrimination is weak and probabilities show aggregate overconfidence during evaluation. Better hit rates do not guarantee better wealth, as XGBoost demonstrates.
4. Monthly targets overlap, industries share shocks, and models remain fixed for 11 evaluation years. These limitations preclude interpreting ordinary row counts as independent evidence or claiming significance.
5. The historical evaluation period was already inspected for baseline results. French portfolios are revised research portfolios, not directly tradable ETFs. Historical publication timestamps are unverified; month-end data and development labels through December 2014 are assumed usable for January 2015 investment.
6. Costs are illustrative and do not establish capacity, execution timing, taxes or live performance. No causal or future-performance claim is made.

All existing 58 tests and 20 new Task 4 tests pass. Tests cover feature contracts, forbidden predictors, partition boundaries, permitted preprocessing fits, finite probabilities, full-quarter predictions, deterministic top-five ranking, Precision@5, future-outcome perturbations, both pipeline reloads and reused accounting/costs. No macroeconomic data, additional features, volatility model, calibration fitting, walk-forward retraining or portfolio optimizer was added. Task 4 stops here.
""")
code("""
test_log = (OUT / "test_execution.log").read_text()
assert "Ran 78 tests" in test_log and test_log.rstrip().endswith("OK")
print(chr(10).join(test_log.strip().splitlines()[-4:]))
assert len(list((OUT / "charts").glob("*.png"))) == 9
print("Verified: nine charts, frozen model hashes, feature-only predictions, complete 44-quarter universes, and portfolio accounting.")
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python (sector-rotation)", "language": "python", "name": "sector-rotation"},
                                             "language_info": {"name": "python"}})
nbf.write(nb, root / "notebooks/04_opportunity_modeling.ipynb")
print(f"Created {len(cells)} cells ({sum(c.cell_type == 'code' for c in cells)} code).")
