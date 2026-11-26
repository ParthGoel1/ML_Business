"""Backtest frozen probability selections through the existing Task 2 engine."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns
from sklearn.metrics import roc_curve

from baseline_strategies import equal_weights
from backtest import load_inputs, run_backtest
from evaluation import investment_metrics, drawdown_series, verify_accounting
from train_opportunity_models import OUT, ROOT, FAMILIES, TARGET, load_manifest, write_json

LABELS = {"momentum": "Momentum", "logistic_regression": "Logistic Regression", "xgboost": "XGBoost",
          "equal_weight": "Equal-weight 49", "market": "Broad market"}
COLORS = dict(zip(LABELS, ["#777777", "#2563a6", "#c96720", "#9773aa", "#23856b"]))


def allocations_from_predictions(predictions, expected_quarters=44):
    allocations = {}
    for family, frame in predictions.groupby("model_id"):
        if frame.decision_date.nunique() != expected_quarters:
            raise ValueError("Unexpected number of evaluation quarters")
        allocations[family] = {}
        for date, quarter in frame.groupby("decision_date"):
            if len(quarter) != 49 or quarter.industry.nunique() != 49:
                raise ValueError("Need 49 unique predictions")
            chosen = quarter.loc[quarter.selected].sort_values("predicted_rank")
            if len(chosen) != 5 or chosen.industry.nunique() != 5:
                raise ValueError("Need exactly five selections")
            allocations[family][date] = equal_weights(chosen.industry)
    return allocations


def selection_records(predictions, outputs):
    ml = predictions.loc[predictions.selected].rename(columns={"model_id": "strategy", "predicted_rank": "rank",
                                                               "future_industry_return_3m": "realized_quarterly_return",
                                                               "future_market_return_3m": "market_quarterly_return",
                                                               "target_start_date": "holding_start", "target_end_date": "holding_end"}).copy()
    ml["initial_weight"] = .2
    ml["outperformed_market"] = ml[TARGET].astype(bool)
    weights = outputs["portfolio_weights"]
    end_weights = weights.loc[weights.date == weights.holding_end, ["strategy", "decision_date", "industry", "ending_weight"]]
    ml = ml.merge(end_weights, on=["strategy", "decision_date", "industry"], validate="one_to_one").rename(columns={"ending_weight": "end_weight"})
    momentum = outputs["quarterly_selections"].copy()
    momentum["future_excess_return_3m"] = momentum.realized_quarterly_return - momentum.market_quarterly_return
    selected = pd.concat([momentum, ml], ignore_index=True).sort_values(["decision_date", "strategy", "rank"])
    comparisons = []
    for strategy, frame in selected.groupby("strategy"):
        previous = None
        for date, quarter in frame.groupby("decision_date", sort=True):
            names = set(quarter.industry)
            comparisons.append({"strategy": strategy, "decision_date": date, "holding_end": quarter.holding_end.iloc[0],
                                "precision_at_5": quarter.outperformed_market.mean(),
                                "selected_hits": int(quarter.outperformed_market.sum()),
                                "average_selected_future_excess_return": quarter.future_excess_return_3m.mean(),
                                "shortlist_overlap_count": len(names & previous) if previous is not None else np.nan,
                                "shortlist_overlap_fraction": len(names & previous) / 5 if previous is not None else np.nan,
                                "selected_industries": ", ".join(quarter.sort_values("rank").industry)})
            previous = names
    return selected, pd.DataFrame(comparisons)


def portfolio_metrics(outputs, comparison):
    result = []
    monthly, quarterly, turnover = [outputs[name] for name in ["monthly_portfolio_returns", "quarterly_portfolio_returns", "turnover"]]
    for strategy in LABELS:
        month = monthly[monthly.strategy == strategy].sort_values("date").set_index("date")
        quarter = quarterly[quarterly.strategy == strategy].sort_values("date").set_index("date")
        selections = comparison[comparison.strategy == strategy]
        trades = turnover[turnover.strategy == strategy]
        for rate in [0, 10, 25]:
            column = "gross_return" if rate == 0 else f"net_return_{rate}bps"
            for frequency, data, f in [("monthly", month, 12), ("quarterly", quarter, 4)]:
                metrics = investment_metrics(data[column], data.risk_free_rate, f)
                result.append({"strategy": strategy, "cost_bps": rate, "frequency": frequency, **metrics,
                               "quarterly_market_outperformance": (quarter[column] > quarter.market_return + 1e-12).mean(),
                               "precision_at_5": selections.precision_at_5.mean(),
                               "average_selected_future_excess_return": selections.average_selected_future_excess_return.mean(),
                               "average_quarterly_turnover": trades.one_way_turnover.mean() if strategy != "market" else np.nan,
                               "average_shortlist_overlap": selections.shortlist_overlap_count.mean(),
                               "initial_formation": "cash_start_2015", "market_cost_note": "benchmark uncharged" if strategy == "market" else ""})
    return pd.DataFrame(result)


def reconcile_baseline(outputs):
    old = pd.read_csv(ROOT / "results/baseline/monthly_portfolio_returns.csv", parse_dates=["date"])
    old = old.loc[old.date.between("2015-01-01", "2025-12-31")]
    old_turn = pd.read_csv(ROOT / "results/baseline/turnover.csv", parse_dates=["holding_start"])
    rows = []
    for strategy in ["momentum", "equal_weight", "market"]:
        continuous = old[old.strategy == strategy].sort_values("date")
        cash = outputs["monthly_portfolio_returns"].query("strategy == @strategy").sort_values("date")
        np.testing.assert_allclose(continuous.gross_return, cash.gross_return, rtol=0, atol=2e-12)
        prior_turnover = old_turn[(old_turn.strategy == strategy) & (old_turn.holding_start == "2015-01-01")].one_way_turnover.iloc[0]
        for rate in [0, 10, 25]:
            column = "gross_return" if rate == 0 else f"net_return_{rate}bps"
            old_wealth = float((1 + continuous[column]).prod())
            new_wealth = float((1 + cash[column]).prod())
            ratio = (1 - rate / 10000) / (1 - rate / 10000 * prior_turnover) if strategy != "market" else 1
            np.testing.assert_allclose(new_wealth, old_wealth * ratio, rtol=0, atol=2e-10)
            np.testing.assert_allclose(cash[column].iloc[1:], continuous[column].iloc[1:], rtol=0, atol=2e-12)
            rows.append({"strategy": strategy, "cost_bps": rate, "continuous_first_turnover": prior_turnover,
                         "cash_start_first_turnover": 1., "continuous_final_wealth_100": 100 * old_wealth,
                         "cash_start_final_wealth_100": 100 * new_wealth, "predicted_wealth_ratio": ratio,
                         "gross_matches": True, "only_first_month_cost_differs": True})
    return pd.DataFrame(rows)


def calibration_tables(prediction_tables):
    bins, summaries = [], []
    for partition, data in prediction_tables.items():
        for family, group in data.groupby("model_id"):
            group = group.copy()
            group["bin"] = np.minimum((group.predicted_probability * 10).astype(int), 9)
            ece = 0.
            for bucket, sample in group.groupby("bin"):
                mean_p, actual = sample.predicted_probability.mean(), sample[TARGET].mean()
                ece += len(sample) / len(group) * abs(mean_p - actual)
                bins.append({"partition": partition, "model_id": family, "bin": bucket, "bin_lower": bucket / 10,
                             "bin_upper": (bucket + 1) / 10, "count": len(sample), "mean_probability": mean_p,
                             "actual_fraction_positive": actual})
            p = group.predicted_probability.to_numpy()
            actual = group[TARGET].to_numpy()
            confidence = np.maximum(p, 1 - p).mean()
            accuracy = ((p >= .5) == actual).mean()
            summaries.append({"partition": partition, "model_id": family, "expected_calibration_error_10bins": ece,
                              "mean_probability": p.mean(), "actual_positive_rate": actual.mean(),
                              "mean_prediction_confidence": confidence, "accuracy": accuracy,
                              "confidence_minus_accuracy": confidence - accuracy})
    return pd.DataFrame(bins), pd.DataFrame(summaries)


def plot_results(experiments, prediction_tables, calibration, importance, comparison, outputs):
    charts = OUT / "charts"
    charts.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(charts / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
    best = experiments.sort_values(["top5_hits", "log_loss", "candidate_id"], ascending=[False, True, True]).groupby(["model_family", "feature_group"], as_index=False).head(1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for family in FAMILIES:
        data = best[best.model_family == family].sort_values("feature_group")
        axes[0].plot(data.feature_group, data.mean_quarterly_precision_at_5, marker="o", label=LABELS[family], color=COLORS[family])
        axes[1].plot(data.feature_group, data.log_loss, marker="o", label=LABELS[family], color=COLORS[family])
    axes[0].set(title="Best candidate per group · validation Precision@5", xlabel="Cumulative feature group", ylabel="Mean quarterly Precision@5")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set(title="Validation log loss · same candidates", xlabel="Cumulative feature group", ylabel="Log loss (lower is better)")
    for ax in axes: ax.legend()
    save(fig, "01_validation_ablation.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for (partition, data), ax in zip(prediction_tables.items(), axes):
        for family, group in data.groupby("model_id"):
            fpr, tpr, _ = roc_curve(group[TARGET], group.predicted_probability)
            ax.plot(fpr, tpr, label=LABELS[family], color=COLORS[family])
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set(title=partition.replace("_", " ").title() + " · pooled ROC", xlabel="False-positive rate", ylabel="True-positive rate")
        ax.legend()
    save(fig, "02_roc_curves.png")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for partition, ax in zip(prediction_tables, axes):
        for family in FAMILIES:
            group = calibration[(calibration.partition == partition) & (calibration.model_id == family)]
            ax.plot(group.mean_probability, group.actual_fraction_positive, marker="o", label=LABELS[family], color=COLORS[family])
        ax.plot([0, 1], [0, 1], "--", color="grey")
        ax.set(title=partition.replace("_", " ").title() + " · reliability", xlabel="Mean predicted probability", ylabel="Observed outperformance fraction", xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    save(fig, "03_probability_calibration.png")
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for kind, ax, title in [("logistic_numeric_coefficient", axes[0], "Numerical coefficients · per development SD"),
                            ("logistic_industry_coefficient", axes[1], "Largest industry effects · one-hot coefficients")]:
        group = importance[importance.kind == kind].copy()
        group = group.loc[group.importance.abs().nlargest(15).index].sort_values("importance")
        ax.barh(group.feature.str.replace("numeric__", "", regex=False).str.replace("industry__industry_", "", regex=False), group.importance, color=COLORS["logistic_regression"])
        ax.axvline(0, color="grey", linewidth=.7)
        ax.set(title=title, xlabel="Log-odds coefficient")
    save(fig, "04_logistic_coefficients.png")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for kind, ax, title in [("xgboost_raw_aggregated_gain", axes[0], "Frozen XGBoost · normalized gain"),
                            ("validation_permutation", axes[1], "Training-only XGBoost · validation permutation")]:
        group = importance[importance.kind == kind].sort_values("importance")
        ax.barh(group.feature, group.importance, color=COLORS["xgboost"])
        ax.set(title=title, xlabel="Aggregated gain share" if kind.endswith("gain") else "Mean increase in validation log loss")
    save(fig, "05_xgboost_importance.png")
    fig, ax = plt.subplots(figsize=(12, 4))
    for strategy, group in comparison.groupby("strategy"):
        ax.plot(group.holding_end, group.precision_at_5, label=LABELS[strategy], color=COLORS[strategy], alpha=.8)
    ax.set(title="Quarterly selected-industry hit rates · 2015–2025", xlabel="Holding quarter end", ylabel="Precision@5", ylim=(-.02, 1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(ncol=3)
    save(fig, "06_quarterly_precision.png")
    month = outputs["monthly_portfolio_returns"]
    for metric, filename, title, ylabel in [("wealth", "07_cumulative_wealth.png", "Gross portfolio wealth · common January 2015 cash start", "Wealth from $100"),
                                            ("drawdown", "08_drawdowns.png", "Monthly portfolio drawdowns · initial wealth included", "Drawdown")]:
        fig, ax = plt.subplots(figsize=(12, 5))
        for strategy in LABELS:
            returns = month[month.strategy == strategy].set_index("date").gross_return.sort_index()
            series = 100 * (1 + returns).cumprod() if metric == "wealth" else drawdown_series(returns)
            series = pd.concat([pd.Series([100. if metric == "wealth" else 0.], index=[pd.Timestamp("2014-12-31")]), series])
            ax.plot(series, label=LABELS[strategy], color=COLORS[strategy])
        ax.set(title=title, xlabel="Year", ylabel=ylabel)
        if metric == "drawdown": ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(ncol=2); save(fig, filename)
    fig, ax = plt.subplots(figsize=(12, 5))
    for strategy in ["momentum", *FAMILIES, "equal_weight"]:
        group = outputs["turnover"].query("strategy == @strategy")
        ax.plot(group.holding_start, group.one_way_turnover, label=LABELS[strategy], color=COLORS[strategy], alpha=.85)
    ax.set(title="One-way turnover · all active strategies initially funded from cash", xlabel="Rebalance date", ylabel="Fraction of portfolio wealth")
    ax.yaxis.set_major_formatter(PercentFormatter(1)); ax.legend(ncol=2)
    save(fig, "09_turnover.png")


def write_summary(performance, classification, ablation, selected_config, comparison, calibration, importance, reconciliation):
    preferred = selected_config["overall_preferred_candidate"]
    lines = ["# Task 4: opportunity classification and portfolio results\n",
             f"Overall preferred configuration, selected before historical evaluation: **{preferred}**.\n",
             "36 predefined candidates (12 Logistic Regression, 24 XGBoost). Training uses 11,613 monthly observations; selection uses 980 rows across 20 validation quarters. "
             "Winners are refitted on 14,455 eligible train+validation monthly rows and frozen for 2,156 rows across 44 historical evaluation quarters.\n",
             "## Best validation candidate in each feature group\n",
             "| Family | Group | Candidate | Precision@5 | Log loss |\n|---|---|---|---:|---:|"]
    for row in ablation.sort_values(["model_family", "feature_group"]).itertuples():
        lines.append(f"| {row.model_family} | {row.feature_group} | {row.candidate_id} | {row.mean_quarterly_precision_at_5:.2%} | {row.log_loss:.6f} |")
    lines.append("\nSelection maximizes quarterly top-five hits, then minimizes validation log loss; remaining exact ties sort by candidate identifier. All 36 results are retained.\n")
    for family in FAMILIES:
        chosen = selected_config["selected"][family]
        lines.append(f"- {family}: {chosen['candidate_id']}, group {chosen['feature_group']}; parameters: `{json.dumps(chosen['parameters'], sort_keys=True)}`.")
    lines.extend(["\n## Classification and ranking\n",
                  "| Partition | Model | Pooled AUC | Within-quarter AUC | Accuracy | Log loss | Brier | Precision@5 | Within-quarter Spearman |\n|---|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in classification.itertuples():
        lines.append(f"| {row.partition} | {row.model_id} | {row.roc_auc:.4f} | {row.mean_quarterly_roc_auc:.4f} | {row.accuracy:.2%} | {row.log_loss:.4f} | {row.brier_score:.4f} | {row.mean_quarterly_precision_at_5:.2%} | {row.mean_quarterly_spearman:.4f} |")
    lines.append("\nAccuracy, precision, recall and F1 use a fixed threshold of 0.5. Full metrics, TN/FP/FN/TP and undefined-quarter counts are in classification_metrics.csv. "
                 "Quarterly AUC excludes single-class quarters; quarterly Spearman excludes constant scores or outcomes. Their actual dates are retained as missing values in quarterly_classification_metrics.csv. "
                 "Pooled AUC includes between-date probability changes and is distinct from within-quarter ranking quality.\n")
    lines.extend(["## Monthly-frequency investment metrics\n",
                  "| Strategy | Cost bps | CAGR | Volatility | Sharpe | Sortino | Max drawdown | Final $100 |\n|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in performance.query("frequency == 'monthly'").itertuples():
        lines.append(f"| {LABELS[row.strategy]} | {row.cost_bps} | {row.cagr:.2%} | {row.annualized_volatility:.2%} | {row.sharpe_ratio:.3f} | {row.sortino_ratio:.3f} | {row.maximum_drawdown:.2%} | ${row.final_wealth_100:.2f} |")
    lines.extend(["\n## Research questions\n"])
    momentum_precision = comparison[comparison.strategy == "momentum"].precision_at_5.mean()
    gross = performance.query("frequency == 'monthly' and cost_bps == 0").set_index("strategy")
    for family in FAMILIES:
        metrics = classification[(classification.partition == "historical_evaluation") & (classification.model_id == family)].iloc[0]
        a = ablation[ablation.model_family == family].set_index("feature_group")
        lines.append(f"- {LABELS[family]} evaluation Precision@5 is {metrics.mean_quarterly_precision_at_5:.2%}, versus momentum {momentum_precision:.2%} "
                     f"(difference {(metrics.mean_quarterly_precision_at_5-momentum_precision)*100:+.2f} percentage points). "
                     f"Validation group A→B changes best Precision@5 by {(a.loc['B','mean_quarterly_precision_at_5']-a.loc['A','mean_quarterly_precision_at_5'])*100:+.2f} points; "
                     f"B→C changes it by {(a.loc['C','mean_quarterly_precision_at_5']-a.loc['B','mean_quarterly_precision_at_5'])*100:+.2f} points. "
                     "Each group has its own small prescribed parameter search, so this is a best-per-group comparison.")
        row = gross.loc[family]
        lines.append(f"- {LABELS[family]} gross CAGR {row.cagr:.2%}, volatility {row.annualized_volatility:.2%}, Sharpe {row.sharpe_ratio:.3f}, "
                     f"average quarterly turnover {row.average_quarterly_turnover:.2%}; momentum counterparts are {gross.loc['momentum','cagr']:.2%}, "
                     f"{gross.loc['momentum','annualized_volatility']:.2%}, {gross.loc['momentum','sharpe_ratio']:.3f} and {gross.loc['momentum','average_quarterly_turnover']:.2%}.")
    xgb, lr = gross.loc["xgboost"], gross.loc["logistic_regression"]
    lines.append(f"- XGBoost minus Logistic Regression: evaluation Precision@5 difference {(xgb.precision_at_5-lr.precision_at_5)*100:+.2f} points and gross CAGR difference {(xgb.cagr-lr.cagr)*100:+.2f} points. "
                 "Higher hit rates need not imply higher wealth: return magnitudes, timing and turnover also matter. These finite-sample differences are not significance claims.")
    for family in FAMILIES:
        cost = performance[(performance.strategy == family) & (performance.frequency == "monthly")].set_index("cost_bps")
        lines.append(f"- {LABELS[family]} CAGR at 0/10/25 bps: {cost.loc[0,'cagr']:.2%} / {cost.loc[10,'cagr']:.2%} / {cost.loc[25,'cagr']:.2%}.")
    lines.extend(["\n## Probability reliability\n"])
    for row in calibration.itertuples():
        description = "above" if row.confidence_minus_accuracy > 0 else "below"
        lines.append(f"- {row.partition}, {row.model_id}: mean probability {row.mean_probability:.3f}, observed positive fraction {row.actual_positive_rate:.3f}, "
                     f"10-bin ECE {row.expected_calibration_error_10bins:.4f}. Mean predicted-class confidence is {abs(row.confidence_minus_accuracy)*100:.2f} percentage points "
                     f"{description} empirical accuracy, indicating {'overconfidence' if row.confidence_minus_accuracy > 0 else 'underconfidence'} on this aggregate diagnostic.")
    lines.append("\nReliability is not uniform across probability bins. Counts are saved in calibration_bins.csv; sparse bins and clustered financial observations make these estimates uncertain. "
                 "No probability calibrator or optimized threshold was fitted.\n")
    lines.extend(["## Interpretation of features\n",
                  "Logistic numerical coefficients multiply standardized features (one development-sample SD); categorical effects are one-hot log-odds terms relative to the common intercept with all categories retained under L2. "
                  "Positive coefficients increase predicted log-odds and negative coefficients decrease them, conditional on the other inputs. They are not causal effects.\n",
                  "Shared market-context variables add the same logit offset to all industries at a date in an additive Logistic Regression model with fixed coefficients. "
                  "They cannot directly reorder those industries, although they change probability levels. Refitting a different feature group can change the other coefficients and thus rankings. "
                  "XGBoost may learn context-by-industry-feature interactions that alter relative rankings.\n"])
    for kind in ["logistic_numeric_coefficient", "logistic_industry_coefficient", "xgboost_raw_aggregated_gain", "validation_permutation"]:
        frame = importance[importance.kind == kind]
        frame = frame.loc[frame.importance.abs().nlargest(5).index]
        lines.append(f"- {kind}: " + "; ".join(f"{row.feature}={row.importance:.5f}" for row in frame.itertuples()) + ".")
    lines.append("\nXGBoost gain is normalized across encoded inputs; industry dummy gains are summed as a descriptive group contribution. "
                 "Validation permutation uses the training-only selected XGBoost, five repetitions, seed 42. Industry-varying features are shuffled within quarters; "
                 "shared context values are permuted across whole quarters. Its importance is log-loss increase (also records Precision@5 decline). "
                 "Correlated predictors and this small selection-used validation sample limit interpretation. No importance result changed features or models.\n")
    lines.extend(["## Portfolio accounting and cash-start reconciliation\n",
                  "All portfolios use the original backtest.run_backtest engine with additional decision-date allocations. Core buy_and_hold, one_way_turnover, apply_cost and investment_metrics functions are reused. "
                  "All four active strategies begin from cash in January 2015, initially incurring turnover=1; the market remains an uncharged published benchmark. "
                  "The selected stocks start at 20% each and drift for three months without monthly rebalancing.\n",
                  "Gross baseline returns exactly reconcile to Task 2. Subsequent costs also match; only the initial January 2015 cost differs from Task 2's continuous-history portfolios. "
                  "The terminal wealth ratio is (1−c)/(1−c*T_old_first). baseline_reconciliation.csv verifies this for all cost rates. "
                  "Momentum's previously reported 67.36% average turnover belongs to continuous-history accounting; cash-start turnover is shown above. "
                  "Prior files are not overwritten.\n",
                  "One-way turnover is half absolute changes in risky weights plus cash; fee=c*T is charged before first-month return, net=(1−fee)*(1+gross)−1. "
                  "Rates apply once to one-way turnover, not separately to both sides. This is an illustrative proportional-cost approximation. "
                  "Monthly volatility and Sharpe use sample standard deviations and sqrt(12); Sharpe uses matched RF excess returns. "
                  "Sortino uses the RMS of negative RF excess returns over all observations and sqrt(12). CAGR compounds wealth; maximum drawdown includes initial wealth. "
                  "Quarterly-frequency comparisons are also provided.\n",
                  "## Limitations\n",
                  "Only 20 validation quarters support selection among 36 candidates; small differences and multiple comparisons can overfit validation. "
                  "Monthly training targets overlap and industries share shocks, so rows are not independent. Fixed models do not retrain during evaluation. "
                  "2015–2025 was already inspected for baseline results and is historical evaluation, not a pristine holdout. "
                  "The revised French portfolios are research portfolios, not directly tradable ETFs; historical publication timestamps are unverified. "
                  "Training and validation labels through December 2014 are assumed usable before January 2015, under the same month-end availability assumption. "
                  "Transaction costs, capacity and timing are not empirical execution guarantees. No causal, significance or future-performance claim is made. "
                  "No risk model, macro data, optimizer, calibration, new predictor or periodic refitting was added.\n"])
    (OUT / "opportunity_summary.md").write_text("\n".join(lines))


def main():
    predictions = pd.read_csv(OUT / "evaluation_predictions.csv", parse_dates=["decision_date", "target_start_date", "target_end_date"])
    allocations = allocations_from_predictions(predictions)
    industries, factors = load_inputs()
    outputs = run_backtest(industries, factors, {"start": "2015-01", "end": "2025-12", "cost_bps": [0, 10, 25]}, additional_allocations=allocations)
    validation = verify_accounting(outputs["monthly_portfolio_returns"], outputs["quarterly_portfolio_returns"], outputs["portfolio_weights"])
    selected, comparison = selection_records(predictions, outputs)
    for (strategy, date), frame in selected.groupby(["strategy", "decision_date"]):
        actual = outputs["quarterly_portfolio_returns"].query("strategy == @strategy and decision_date == @date").gross_return.iloc[0]
        np.testing.assert_allclose(frame.realized_quarterly_return.mean(), actual, atol=2e-12, rtol=0)
    performance = portfolio_metrics(outputs, comparison)
    reconciliation = reconcile_baseline(outputs)
    for name in ["monthly_portfolio_returns", "quarterly_portfolio_returns", "portfolio_weights", "turnover"]:
        outputs[name].to_csv(OUT / f"{name}.csv", index=False, float_format="%.12f")
    for name, frame in [("quarterly_selections", selected), ("quarterly_selection_comparison", comparison),
                        ("portfolio_performance", performance), ("baseline_reconciliation", reconciliation)]:
        frame.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12f")
    frequencies = selected.groupby(["strategy", "industry"]).size().unstack(fill_value=0).reindex(columns=industries.columns, fill_value=0)
    frequencies.T.to_csv(OUT / "industry_selection_frequency.csv", index_label="industry")
    prediction_tables = {"validation": pd.read_csv(OUT / "validation_predictions.csv"), "historical_evaluation": predictions}
    bins, calibration = calibration_tables(prediction_tables)
    bins.to_csv(OUT / "calibration_bins.csv", index=False)
    calibration.to_csv(OUT / "calibration_summary.csv", index=False)
    experiments = pd.read_csv(OUT / "validation_experiments.csv")
    ablation = experiments.sort_values(["top5_hits", "log_loss", "candidate_id"], ascending=[False, True, True]).groupby(["model_family", "feature_group"], as_index=False).head(1)
    ablation.to_csv(OUT / "ablation_best_candidates.csv", index=False)
    importance = pd.read_csv(OUT / "feature_importance.csv")
    plot_results(experiments, prediction_tables, bins, importance, comparison, outputs)
    selected_config = json.loads((OUT / "selected_model_configs.json").read_text())
    classification = pd.read_csv(OUT / "classification_metrics.csv")
    write_summary(performance, classification, ablation, selected_config, comparison, calibration, importance, reconciliation)
    config = json.loads((OUT / "experiment_config.json").read_text())
    panel = pd.read_csv(ROOT / "data/processed/industry_ml_quarterly.csv", parse_dates=["decision_date"])
    examples = selected[selected.holding_end.isin(pd.to_datetime(config["worked_quarters"])) & selected.strategy.isin(FAMILIES)]
    examples = examples.merge(panel[["decision_date", *load_manifest()["opportunity_features"]]], on=["decision_date", "industry"], validate="many_to_one")
    examples.to_csv(OUT / "worked_prediction_examples.csv", index=False)
    write_json(OUT / "portfolio_validation.json", {**validation, "selected_returns_match_accounting": True,
                                                   "baseline_reconciled": True, "cash_start_for_all_active_strategies": True})
    print(performance.query("frequency == 'monthly'")[["strategy", "cost_bps", "cagr", "annualized_volatility", "sharpe_ratio", "precision_at_5", "average_quarterly_turnover"]].to_string(index=False))


if __name__ == "__main__":
    main()
