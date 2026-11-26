"""Build, audit and describe financial learning panels; do not fit any model."""

import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import seaborn as sns

from feature_engineering import (RAW_FEATURES, NUMERIC_FEATURES, OPPORTUNITY_FEATURES, RISK_FEATURES,
                                 GROUP_A, GROUP_B, GROUP_C, build_features)
from target_engineering import TARGET_COLUMNS, PARTITIONS, build_targets, mark_eligibility

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
OUTPUT = ROOT / "results/features"


def load_inputs():
    filenames = ["industry_returns_monthly", "industry_returns_daily", "market_factors_monthly", "market_factors_daily"]
    return [pd.read_csv(PROCESSED / f"{name}.csv", index_col="date", parse_dates=["date"]) for name in filenames]


def feature_dictionary():
    rows = [
        ("momentum_1m", "Recent movement/reversal", "r[t]", "industry_returns_monthly", "Decision month", "decimal return"),
        ("momentum_6m", "Medium-term persistence", "product(1+r[t-5:t])-1", "industry_returns_monthly", "6 calendar months including decision month", "decimal return"),
        ("momentum_12_1", "Longer momentum excluding latest month", "product(1+r[t-11:t-1])-1", "industry_returns_monthly", "11 returns; e.g. Jan-Nov for a December decision", "decimal return"),
        ("volatility_21d", "Short-term absolute risk", "std(r,ddof=1)*sqrt(252)", "industry_returns_daily", "Latest 21 trading observations", "annualized decimal volatility"),
        ("volatility_63d", "Medium-term absolute risk", "std(r,ddof=1)*sqrt(252)", "industry_returns_daily", "Latest 63 trading observations", "annualized decimal volatility"),
        ("volatility_252d", "Long-term absolute risk", "std(r,ddof=1)*sqrt(252)", "industry_returns_daily", "Latest 252 trading observations", "annualized decimal volatility"),
        ("volatility_ratio_21_252", "Recent versus long-term risk", "volatility_21d/volatility_252d", "industry_returns_daily", "Latest 21 and 252 trading observations", "unitless ratio"),
        ("drawdown_252d", "Historical downside distress", "min(W/running_max(1,W)-1)", "industry_returns_daily", "Latest 252 trading observations; initial wealth=1", "nonpositive decimal drawdown"),
        ("beta_252d", "Sensitivity to market excess returns", "sample_cov(industry-RF,market-RF)/sample_var(market-RF)", "industry_returns_daily;market_factors_daily", "252 complete aligned daily pairs through decision date", "unitless beta"),
        ("market_momentum_3m", "Broad-market direction", "product(1+market_return[t-2:t])-1", "market_factors_monthly", "Latest 3 calendar months including decision month", "decimal return"),
        ("market_volatility_63d", "Market uncertainty", "std(market_return,ddof=1)*sqrt(252)", "market_factors_daily", "Latest 63 trading observations", "annualized decimal volatility"),
        ("market_breadth_3m", "Breadth of positive participation", "count(complete industry 3m compounded return>0)/count(eligible industries)", "industry_returns_monthly", "Latest 3 calendar months including decision month", "fraction in [0,1]"),
        ("smb_3m", "Small versus large capitalization return spread", "sum(SMB[t-2:t])", "market_factors_monthly", "Latest 3 calendar months; summed, not compounded", "decimal spread sum"),
        ("hml_3m", "Value versus growth return spread", "sum(HML[t-2:t])", "market_factors_monthly", "Latest 3 calendar months; summed, not compounded", "decimal spread sum"),
        ("industry", "Original industry identity", "Unencoded source identifier", "industry_returns_monthly", "Not applicable", "unordered category"),
    ]
    result = pd.DataFrame(rows, columns=["feature", "financial_interpretation", "formula", "source_dataset", "historical_lookback", "unit"])
    result["model_membership"] = result.feature.map(lambda x: ";".join(name for name, values in [("opportunity", OPPORTUNITY_FEATURES), ("risk", RISK_FEATURES)] if x in values))
    result["missing_handling"] = "Require complete valid window; retain NaN; no imputation"
    result.loc[result.feature == "volatility_ratio_21_252", "missing_handling"] = "NaN for missing input or zero long-run volatility"
    result.loc[result.feature == "beta_252d", "missing_handling"] = "NaN for incomplete aligned pairs, zero/nonfinite market variance"
    result.loc[result.feature == "market_breadth_3m", "missing_handling"] = "Exclude incomplete industries; report eligible count; NaN if none"
    result.loc[result.feature == "industry", "missing_handling"] = "Require original identifier; categorical, never encoded in this task"
    return result


def build_manifest(panel):
    metadata = [column for column in panel if column not in RAW_FEATURES and column not in TARGET_COLUMNS and column != "decision_date"]
    return {"unique_raw_features": RAW_FEATURES, "unique_raw_feature_count": 15,
            "opportunity_features": OPPORTUNITY_FEATURES, "risk_features": RISK_FEATURES,
            "opportunity_feature_count": 13, "risk_feature_count": 8,
            "opportunity_ablation_groups": {"A": GROUP_A, "B": GROUP_B, "C": GROUP_C},
            "future_ablation_experiments": {"A": GROUP_A, "B": GROUP_A + GROUP_B, "C": GROUP_A + GROUP_B + GROUP_C},
            "identifiers": ["decision_date", "industry"], "categorical_features": ["industry"],
            "classification_target": "target_outperformance", "regression_target": "target_volatility_3m",
            "evaluation_metadata": ["future_industry_return_3m", "future_market_return_3m", "future_excess_return_3m", *metadata],
            "prohibited_model_inputs": [column for column in panel if column not in RAW_FEATURES],
            "partition_target_boundaries": PARTITIONS,
            "eligibility_rule": "Filter eligible_opportunity or eligible_risk, then select the corresponding explicit feature list and target. eligible_supervised is their intersection.",
            "industry_note": "industry is both an identifier and one categorical raw feature; no fitted encoder",
            "dates": "1990-01-31 through 2025-12-31 decisions; outcomes stop at 2025-12-31",
            "target_overlap": "Adjacent monthly targets overlap; same-date industries and adjacent months are not independent.",
            "quarterly_view": "is_quarter_end; retain excluded rows with eligibility flags"}


def validate_panel(panel, quarterly, industries, audit):
    assert len(OPPORTUNITY_FEATURES) == 13 and len(RISK_FEATURES) == 8
    assert set(OPPORTUNITY_FEATURES) | set(RISK_FEATURES) == set(RAW_FEATURES) and len(RAW_FEATURES) == 15
    assert set(GROUP_A + GROUP_B + GROUP_C) == set(OPPORTUNITY_FEATURES)
    assert not set(TARGET_COLUMNS).intersection(RAW_FEATURES)
    assert not panel.duplicated(["decision_date", "industry"]).any()
    assert set(panel.industry) == set(industries)
    assert panel.groupby("decision_date", observed=True).size().eq(len(industries)).all()
    assert panel.groupby("decision_date", observed=True).split.nunique().eq(1).all()
    assert quarterly.is_quarter_end.all()
    numeric = panel[NUMERIC_FEATURES + TARGET_COLUMNS].to_numpy(dtype=float, na_value=np.nan)
    assert not np.isinf(numeric).any()
    assert panel.market_breadth_3m.dropna().between(0, 1).all()
    assert panel.drawdown_252d.dropna().between(-1, 0).all()
    assert (panel.target_volatility_3m.dropna() >= 0).all()
    assert panel.target_outperformance.dropna().isin([0, 1]).all()
    assert (panel.target_start_date > panel.decision_date).all()
    assert (audit.daily_window_end <= audit.decision_date).all()
    after = panel.target_end_date > pd.Timestamp("2025-12-31")
    assert panel.loc[after, TARGET_COLUMNS].isna().all().all()
    for name, (start, end) in PARTITIONS.items():
        subset = panel.loc[panel.split == name]
        assert (subset.target_start_date >= pd.Timestamp(start)).all()
        assert (subset.target_end_date <= pd.Timestamp(end)).all()
    complete = panel.target_outperformance.notna()
    expected = panel.future_industry_return_3m > panel.future_market_return_3m
    assert (panel.loc[complete, "target_outperformance"].astype(int) == expected[complete].astype(int)).all()
    return {"unique_keys": True, "industry_identifiers_match": True, "exact_feature_lists": True,
            "no_infinities": True, "historical_daily_windows_end_by_decision": True,
            "future_windows_start_after_decision": True, "outcome_boundary_partitions_valid": True,
            "same_date_same_partition": True, "no_post_2025_outcomes": True,
            "quarterly_subset_is_quarter_end_only": True}


def partition_reports(panel, quarterly):
    splits, balances = [], []
    for frequency, data in [("monthly", panel), ("quarterly", quarterly)]:
        for split, frame in data.groupby("split", sort=False):
            splits.append({"frequency": frequency, "split": split, "rows": len(frame),
                           "decision_dates": frame.decision_date.nunique(), "industries": frame.industry.nunique(),
                           "first_decision": frame.decision_date.min(), "last_decision": frame.decision_date.max(),
                           "first_target_start": frame.target_start_date.min(), "last_target_end": frame.target_end_date.max(),
                           "eligible_opportunity": int(frame.eligible_opportunity.sum()), "eligible_risk": int(frame.eligible_risk.sum()),
                           "eligible_supervised": int(frame.eligible_supervised.sum()),
                           "missing_classification_targets": int(frame.target_outperformance.isna().sum()),
                           "missing_volatility_targets": int(frame.target_volatility_3m.isna().sum())})
            valid = frame.loc[frame.eligible_opportunity]
            if len(valid):
                balances.append({"frequency": frequency, "split": split, "observations": len(valid),
                                 "class_1": int(valid.target_outperformance.sum()),
                                 "class_0": int((valid.target_outperformance == 0).sum()),
                                 "outperformance_rate": float(valid.target_outperformance.mean())})
    return pd.DataFrame(splits), pd.DataFrame(balances)


def worked_examples(panel, monthly, daily, factors_daily):
    examples = []
    for date, industry in [("1990-01-31", "Banks"), ("2008-09-30", "Oil"), ("2019-12-31", "Softw")]:
        row = panel[(panel.decision_date == date) & (panel.industry == industry)].iloc[0]
        month = pd.Timestamp(date).to_period("M")
        start6 = (month - 5).start_time
        end11 = (month - 1).to_timestamp("M")
        history6 = monthly.loc[start6:date, industry]
        history11 = monthly.loc[(month - 11).start_time:end11, industry]
        future = monthly.loc[row.target_start_date:row.target_end_date, industry]
        future_daily = daily.loc[row.target_start_date:row.target_end_date, industry]
        hist_daily = daily.loc[:date, industry].tail(252)
        ref = factors_daily.reindex(hist_daily.index)
        x = hist_daily - ref.risk_free_rate
        y = ref.market_return - ref.risk_free_rate
        manual_beta = np.cov(x, y, ddof=1)[0, 1] / np.var(y, ddof=1)
        manual_values = {"momentum_6m": float(np.prod(1 + history6) - 1),
                         "momentum_12_1": float(np.prod(1 + history11) - 1), "beta_252d": float(manual_beta),
                         "future_industry_return_3m": float(np.prod(1 + future) - 1),
                         "target_volatility_3m": float(np.std(future_daily, ddof=1) * np.sqrt(252))}
        for key, value in manual_values.items():
            np.testing.assert_allclose(row[key], value, rtol=0, atol=1e-12)
        examples.append({"decision_date": date, "industry": industry, "split": row.split,
                         "six_month_raw_returns": {d.strftime("%Y-%m-%d"): float(v) for d, v in history6.items()},
                         "momentum_12_1_start": str(history11.index.min().date()), "momentum_12_1_end": str(history11.index.max().date()),
                         "daily_beta_start": str(hist_daily.index.min().date()), "daily_beta_end": str(hist_daily.index.max().date()),
                         "target_start": str(row.target_start_date.date()), "target_end": str(row.target_end_date.date()),
                         "future_daily_count": len(future_daily), "manual_checks": manual_values,
                         "features": {key: float(row[key]) for key in NUMERIC_FEATURES},
                         "targets": {key: float(row[key]) for key in TARGET_COLUMNS}})
    return examples


def baseline_comparison(quarterly):
    selected = pd.read_csv(ROOT / "results/baseline/quarterly_selections.csv", parse_dates=["decision_date", "holding_end"])
    subset = quarterly[(quarterly.split == "historical_evaluation") & quarterly.eligible_opportunity]
    baseline = selected[selected.holding_end.between("2015-01-01", "2025-12-31")]
    assert set(subset.decision_date.unique()) == set(baseline.decision_date.unique())
    joined = baseline.merge(subset, on=["decision_date", "industry"], validate="one_to_one")
    assert len(joined) == 220
    np.testing.assert_allclose(joined.realized_quarterly_return, joined.future_industry_return_3m, atol=2e-12, rtol=0)
    np.testing.assert_allclose(joined.market_quarterly_return, joined.future_market_return_3m, atol=2e-12, rtol=0)
    assert (joined.outperformed_market.astype(int) == joined.target_outperformance.astype(int)).all()
    rate = float(subset.target_outperformance.mean())
    precision = float(joined.target_outperformance.mean())
    return {"quarters": subset.decision_date.nunique(), "universe_observations": len(subset),
            "industry_count": subset.industry.nunique(), "unconditional_outperformance_rate": rate,
            "uniform_random_expected_hits_at_5": 5 * rate, "momentum_precision_at_5": precision,
            "momentum_selected_count": len(joined), "momentum_minus_unconditional": precision - rate,
            "target_definitions_reconciled": True,
            "interpretation": "Descriptive comparison, not a significance test. Uniform random selection has this expected hit rate; it is not the primary investment benchmark."}


def make_charts(training, correlation, balances, output):
    output.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(output / name, dpi=150, bbox_inches="tight")
        plt.close(fig)
    fig, axes = plt.subplots(4, 4, figsize=(16, 13))
    for column, ax in zip(NUMERIC_FEATURES, axes.flat):
        ax.hist(training[column].dropna(), bins=40, color="#2463a6", alpha=.85)
        ax.set(title=column, ylabel="Observations", xlabel="Raw value (decimal / ratio)")
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(NUMERIC_FEATURES):]:
        ax.set_visible(False)
    fig.suptitle("Raw numerical feature distributions · training outcomes only", y=1.01)
    save(fig, "01_feature_distributions.png")
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(correlation, vmin=-1, vmax=1, center=0, cmap="vlag", annot=True, fmt=".2f", annot_kws={"fontsize": 7}, ax=ax)
    ax.set_title("Feature correlations · training observations only")
    save(fig, "02_feature_correlation.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    counts = training.target_outperformance.value_counts().reindex([0, 1], fill_value=0)
    ax.bar(["Did not outperform (0)", "Outperformed (1)"], counts, color=["#888888", "#2463a6"])
    ax.set(title="Outperformance class balance · training", ylabel="Observations")
    save(fig, "03_class_balance.png")
    rates = training.groupby("industry", observed=True).target_outperformance.mean().sort_values()
    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(rates.index, rates.astype(float), color="#2463a6")
    ax.axvline(float(training.target_outperformance.mean()), linestyle="--", color="black", label="Training mean")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Outperformance rates by industry · training", xlabel="Fraction outperforming the market", ylabel="Industry")
    ax.legend()
    save(fig, "04_industry_outperformance.png")
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(training.target_volatility_3m.dropna(), bins=60, color="#35816b")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Future three-month realized volatility · training", xlabel="Annualized future volatility", ylabel="Observations")
    save(fig, "05_future_volatility.png")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(training.volatility_63d, training.target_volatility_3m, s=5, alpha=.15, color="#2463a6", rasterized=True)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set(title="Historical versus future volatility · training", xlabel="Historical 63-day annualized volatility", ylabel="Future 3-month annualized volatility")
    save(fig, "06_historical_future_volatility.png")
    fig, ax = plt.subplots(figsize=(12, 4))
    for industry in ["Banks", "Oil", "Softw"]:
        data = training[training.industry == industry]
        ax.plot(data.decision_date, data.beta_252d, label=industry)
    ax.set(title="Trailing 252-observation market beta · training decisions", xlabel="Decision date", ylabel="Beta")
    ax.legend()
    save(fig, "07_rolling_beta.png")
    dates = training.drop_duplicates("decision_date").sort_values("decision_date")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(dates.decision_date, dates.market_breadth_3m, color="#35816b")
    ax.set(title="Industries with positive trailing 3-month returns · training", xlabel="Decision date", ylabel="Eligible industry share", ylim=(0, 1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "08_market_breadth.png")


def write_summary(panel, quarterly, splits, high_pairs, balance, comparison, examples, output):
    training = panel[panel.split.eq("train") & panel.eligible_supervised]
    distribution = training.target_volatility_3m.describe(percentiles=[.05, .25, .5, .75, .95])
    text = ["# Task 3: financial features and supervised datasets\n",
            f"Monthly panel: {len(panel):,} observations, {panel.decision_date.nunique()} decision dates, {panel.industry.nunique()} industries. "
            f"Quarterly panel: {len(quarterly):,} observations. Both retain excluded rows with eligibility flags.\n",
            "Exactly 15 raw features: 14 numeric and the original categorical industry identifier. Opportunity uses 13; risk uses 8. No model or preprocessing estimator is fitted.\n",
            "## Chronological partitions\n",
            "| Frequency | Split | Decision dates | Rows | Eligible both models | First decision | Last decision |\n|---|---|---:|---:|---:|---|---|"]
    for row in splits.itertuples():
        text.append(f"| {row.frequency} | {row.split} | {row.decision_dates} | {row.rows} | {row.eligible_supervised} | {row.first_decision.date()} | {row.last_decision.date()} |")
    text.extend(["\nTarget periods must lie entirely in training (1990-01-01–2009-12-31), validation (2010-01-01–2014-12-31), or historical evaluation (2015-01-01–2025-12-31). "
                 "October/November 2009 and 2014 decisions are purged. December decisions move to the next partition. "
                 "The first requested decision is January 1990, so the first training target starts February 1990. "
                 "October–December 2025 decisions retain features but have no targets; no 2026 outcomes are used.\n",
                 "## Exact feature lists\n", "Opportunity: " + ", ".join(OPPORTUNITY_FEATURES) + ".\n",
                 "Risk: " + ", ".join(RISK_FEATURES) + ".\n",
                 "## Training-only correlation findings\n"])
    for row in high_pairs.itertuples():
        text.append(f"- {row.feature_a} / {row.feature_b}: Pearson r = {row.correlation:.4f}.")
    if high_pairs.empty:
        text.append("No numerical pair has absolute Pearson correlation above 0.85.")
    text.extend(["\nThese are flags, not feature-removal decisions. All specified predictors are retained. Shared market features repeat across industries; panel observations are dependent.\n",
                 "## Class balance\n", "| Frequency | Split | Observations | Class 1 rate |\n|---|---|---:|---:|"])
    for row in balance.itertuples():
        text.append(f"| {row.frequency} | {row.split} | {row.observations} | {row.outperformance_rate:.4%} |")
    text.extend([f"\nAcross the same {comparison['quarters']} complete 2015–2025 quarters, the unconditional universe rate is "
                 f"{comparison['unconditional_outperformance_rate']:.4%}, versus momentum Precision@5 of {comparison['momentum_precision_at_5']:.4%}. "
                 "The unconditional rate is the expected hit rate of uniform random selection; random selection is not the primary investment benchmark. "
                 "This is descriptive, not evidence of significance or a new strategy.\n",
                 "## Training future-volatility distribution\n"])
    text.extend(f"- {name}: {value:.6f}" for name, value in distribution.items())
    text.append("\nVolatility is an annualized decimal (0.25 means 25%). Windows use actual daily reference dates, not a fixed 63-day count.\n")
    text.extend(["## Missingness and coverage\n",
                 f"Numeric feature missing cells: {int(panel[NUMERIC_FEATURES].isna().sum().sum())}. "
                 f"Missing classification targets: {int(panel.target_outperformance.isna().sum())}; "
                 f"missing risk targets: {int(panel.target_volatility_3m.isna().sum())}. "
                 "Reasons and eligible industry/trading-day counts remain audit metadata, never predictors.\n",
                 "Historical daily windows use the union of source industry and factor dates; any missing entry remains NaN. "
                 "Beta needs 252 exact aligned pairs. No forward-fill or dropping invalid dates to extend a window. "
                 "Zero volatility denominators and zero market variance yield NaN. All observed source dates align in this snapshot.\n",
                 "Future volatility requires reference-calendar coverage through the target calendar endpoint, observations in all three months, "
                 "at least two dates, no extra industry dates outside that reference and valid industry returns on every reference date. "
                 "Reference availability after an endpoint can certify calendar completeness, but no post-end return value enters the target. "
                 "A missing reference trading day cannot be detected independently if absent from both files; no external exchange-calendar audit is claimed.\n",
                 "## Three worked historical checks\n"])
    for example in examples:
        v, t = example["features"], example["targets"]
        text.append(f"- {example['decision_date']} {example['industry']}: momentum_6m={v['momentum_6m']:.6f}, "
                    f"momentum_12_1={v['momentum_12_1']:.6f}, beta_252d={v['beta_252d']:.6f}; "
                    f"target {example['target_start']}–{example['target_end']} has {example['future_daily_count']} daily observations, "
                    f"industry return={t['future_industry_return_3m']:.6f}, market return={t['future_market_return_3m']:.6f}, "
                    f"class={int(t['target_outperformance'])}, future volatility={t['target_volatility_3m']:.6f}.")
    text.extend(["\nDetailed raw observations and independent recomputations are in worked_examples.json and the notebook.\n",
                 "## Usage and limitations\n",
                 "Read the panel with industry as an unordered category. Filter the appropriate eligibility flag and split, then select only the model's explicit feature list. "
                 "Do not use target returns, counts, eligibility flags, split or dates as predictors. No scaler, encoder, imputer or feature selector has been fitted. "
                 "The 12–1 convention is 11 returns from t−11 through t−1; SMB/HML are three-month sums of spreads.\n",
                 "Adjacent monthly target windows overlap. All industries share many shocks, so neither row-wise independence nor random splitting is appropriate. "
                 "Training charts and correlations use training rows only. Validation and historical evaluation are inspected only for coverage, integrity and requested descriptive reporting. "
                 "2015–2025 was already inspected in Task 2 and is historical evaluation, not an untouched holdout.\n",
                 "Kenneth French portfolios are research portfolios, not directly tradable ETFs. The source is a revised historical snapshot. "
                 "Month-end labels are assumed available at decisions, but historical publication timestamps are not established. "
                 "No training, feature selection, additional predictors, strategy changes or ML backtests are implemented.\n"])
    (output / "feature_summary.md").write_text("\n".join(text))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    monthly, daily, market_monthly, market_daily = inputs
    decisions = pd.period_range("1990-01", "2025-12", freq="M").to_timestamp("M")
    features, audit = build_features(*inputs, decisions)
    targets = build_targets(*inputs, decisions)
    panel = features.merge(targets, on=["decision_date", "industry"], validate="one_to_one")
    panel["industry"] = panel.industry.astype("category")
    panel = mark_eligibility(panel, OPPORTUNITY_FEATURES, RISK_FEATURES).sort_values(["decision_date", "industry"]).reset_index(drop=True)
    quarterly = panel.loc[panel.is_quarter_end].copy()
    checks = validate_panel(panel, quarterly, monthly.columns, audit)
    for name, data in [("industry_ml_panel", panel), ("industry_ml_quarterly", quarterly)]:
        data.to_csv(PROCESSED / f"{name}.csv", index=False, date_format="%Y-%m-%d", float_format="%.12f", na_rep="")
        persisted = pd.read_csv(PROCESSED / f"{name}.csv")
        np.testing.assert_allclose(persisted[NUMERIC_FEATURES + TARGET_COLUMNS].to_numpy(dtype=float),
                                   data[NUMERIC_FEATURES + TARGET_COLUMNS].to_numpy(dtype=float, na_value=np.nan),
                                   atol=6e-13, rtol=0, equal_nan=True)
    audit.to_csv(OUTPUT / "feature_window_audit.csv", index=False, date_format="%Y-%m-%d")
    manifest = build_manifest(panel)
    (OUTPUT / "feature_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    feature_dictionary().to_csv(OUTPUT / "feature_dictionary.csv", index=False)
    split_summary, class_balance = partition_reports(panel, quarterly)
    split_summary.to_csv(OUTPUT / "split_summary.csv", index=False, date_format="%Y-%m-%d")
    class_balance.to_csv(OUTPUT / "class_balance.csv", index=False)
    training = panel.loc[panel.split.eq("train") & panel.eligible_supervised]
    correlation = training[NUMERIC_FEATURES].corr(method="pearson")
    correlation.to_csv(OUTPUT / "feature_correlation.csv", index_label="feature")
    pairs = [{"feature_a": a, "feature_b": b, "correlation": correlation.loc[a, b]}
             for i, a in enumerate(NUMERIC_FEATURES) for b in NUMERIC_FEATURES[i + 1:] if abs(correlation.loc[a, b]) > .85]
    pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "correlation"])
    pairs.to_csv(OUTPUT / "high_correlation_pairs.csv", index=False)
    missing = pd.DataFrame({"full_panel_missing": panel[NUMERIC_FEATURES + TARGET_COLUMNS].isna().sum(),
                            "training_missing": panel.loc[panel.split.eq("train"), NUMERIC_FEATURES + TARGET_COLUMNS].isna().sum()})
    missing.to_csv(OUTPUT / "missing_values.csv", index_label="column")
    training[NUMERIC_FEATURES + ["target_volatility_3m"]].describe(percentiles=[.05, .25, .5, .75, .95]).T.to_csv(OUTPUT / "training_descriptive_statistics.csv")
    training.groupby("industry", observed=True).target_outperformance.agg(["count", "mean"]).to_csv(OUTPUT / "training_industry_outperformance.csv")
    examples = worked_examples(panel, monthly, daily, market_daily)
    (OUTPUT / "worked_examples.json").write_text(json.dumps(examples, indent=2, allow_nan=False) + "\n")
    comparison = baseline_comparison(quarterly)
    (OUTPUT / "baseline_class_balance_comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")
    report = {"monthly_shape": list(panel.shape), "quarterly_shape": list(quarterly.shape),
              "unique_industries": panel.industry.nunique(), "decision_dates": panel.decision_date.nunique(),
              "checks": checks, "csv_roundtrip_checked": True,
              "missing_numeric_features": panel[NUMERIC_FEATURES].isna().sum().astype(int).to_dict(),
              "target_status_counts": {name: panel[name].value_counts().to_dict() for name in ["opportunity_target_status", "risk_target_status"]},
              "target_daily_count_range": [int(panel.loc[panel.eligible_risk, "target_daily_expected_count"].min()), int(panel.loc[panel.eligible_risk, "target_daily_expected_count"].max())],
              "correlation_analysis_split": "train", "correlation_observations": len(training),
              "high_correlation_pairs": pairs.to_dict("records"),
              "source_sha256": {name: hashlib.sha256((PROCESSED / name).read_bytes()).hexdigest() for name in
                                ["industry_returns_monthly.csv", "industry_returns_daily.csv", "market_factors_monthly.csv", "market_factors_daily.csv"]}}
    (OUTPUT / "feature_validation_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    make_charts(training, correlation, class_balance, OUTPUT / "charts")
    write_summary(panel, quarterly, split_summary, pairs, class_balance, comparison, examples, OUTPUT)
    print("Panel dimensions:", panel.shape, quarterly.shape)
    print(split_summary[["frequency", "split", "rows", "eligible_supervised"]].to_string(index=False))
    print("Correlation flags:", pairs.to_dict("records"))
    print("Baseline comparison:", comparison)


if __name__ == "__main__":
    main()
