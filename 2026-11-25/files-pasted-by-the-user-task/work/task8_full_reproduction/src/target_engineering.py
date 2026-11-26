"""Three-month future outcomes and partitions defined by outcome dates."""

import numpy as np
import pandas as pd

from feature_engineering import prepare_frame, valid_total_returns, compound_window

PARTITIONS = {
    "train": ("1990-01-01", "2009-12-31"),
    "validation": ("2010-01-01", "2014-12-31"),
    "historical_evaluation": ("2015-01-01", "2025-12-31"),
}
TARGET_COLUMNS = ["future_industry_return_3m", "future_market_return_3m", "future_excess_return_3m",
                  "target_outperformance", "target_volatility_3m"]


def target_bounds(decision_date):
    month = pd.Timestamp(decision_date).to_period("M")
    return (month + 1).start_time.normalize(), (month + 3).to_timestamp("M")


def partition_for_window(start, end, cutoff="2025-12-31"):
    if end > pd.Timestamp(cutoff):
        return "excluded_after_cutoff"
    for name, (first, last) in PARTITIONS.items():
        if start >= pd.Timestamp(first) and end <= pd.Timestamp(last):
            return name
    return "purged_boundary"


def build_targets(monthly_industry, daily_industry, monthly_factors, daily_factors,
                  decision_dates, cutoff="2025-12-31"):
    monthly = valid_total_returns(prepare_frame(monthly_industry, monthly=True))
    daily = valid_total_returns(prepare_frame(daily_industry))
    market_monthly = prepare_frame(monthly_factors, monthly=True)
    reference = prepare_frame(daily_factors)
    panels = []
    for date in pd.DatetimeIndex(decision_dates):
        start, end = target_bounds(date)
        frame = pd.DataFrame(index=monthly.columns)
        for column in TARGET_COLUMNS:
            frame[column] = np.nan
        frame["target_start_date"], frame["target_end_date"] = start, end
        frame["split"] = partition_for_window(start, end, cutoff)
        frame["is_quarter_end"] = date.month in (3, 6, 9, 12)
        frame["target_daily_expected_count"] = 0
        frame["target_daily_valid_count"] = 0
        frame["opportunity_target_status"] = "after_cutoff"
        frame["risk_target_status"] = "after_cutoff"
        if end <= pd.Timestamp(cutoff):
            months = pd.period_range(start.to_period("M"), end.to_period("M"), freq="M")
            future_industry = compound_window(monthly.reindex(months))
            future_market = compound_window(valid_total_returns(market_monthly.reindex(months)[["market_return"]])).iloc[0]
            frame["future_industry_return_3m"] = future_industry
            frame["future_market_return_3m"] = future_market
            frame["future_excess_return_3m"] = future_industry - future_market
            complete = future_industry.notna() & np.isfinite(future_market)
            frame.loc[complete, "target_outperformance"] = (future_industry[complete] > future_market).astype(int)
            frame["opportunity_target_status"] = np.where(complete, "complete", "missing_future_monthly_returns")
            expected = reference.index[(reference.index >= start) & (reference.index <= end)]
            industry_dates = daily.index[(daily.index >= start) & (daily.index <= end)]
            aligned = daily.reindex(expected)
            valid_counts = aligned.notna().sum()
            frame["target_daily_expected_count"] = len(expected)
            frame["target_daily_valid_count"] = valid_counts
            # Reference coverage must reach the calendar endpoint (or later), not merely
            # contain a few early observations in its last month. No fixed 63-day assumption.
            full_reference = len(expected) >= 2 and reference.index.min() <= start and reference.index.max() >= end
            full_reference = full_reference and len(expected.to_period("M").unique()) == 3
            extra_industry_dates = industry_dates.difference(expected)
            if not full_reference:
                frame["risk_target_status"] = "incomplete_reference_calendar"
            elif len(extra_industry_dates):
                frame["risk_target_status"] = "industry_dates_absent_from_reference"
            else:
                valid = valid_counts == len(expected)
                frame.loc[valid, "target_volatility_3m"] = aligned.loc[:, valid].std(ddof=1, skipna=False) * np.sqrt(252)
                frame["risk_target_status"] = np.where(valid, "complete", "missing_required_daily_returns")
        frame.index.name = "industry"
        frame = frame.reset_index()
        frame.insert(0, "decision_date", date)
        panels.append(frame)
    result = pd.concat(panels, ignore_index=True)
    result["target_outperformance"] = result.target_outperformance.astype("Int64")
    return result


def mark_eligibility(panel, opportunity_features, risk_features):
    panel = panel.copy()
    temporal = panel.split.isin(PARTITIONS)
    opportunity_complete = panel[opportunity_features].notna().all(axis=1)
    risk_complete = panel[risk_features].notna().all(axis=1)
    panel["eligible_opportunity"] = temporal & opportunity_complete & panel.target_outperformance.notna()
    panel["eligible_risk"] = temporal & risk_complete & panel.target_volatility_3m.notna()
    panel["eligible_supervised"] = panel.eligible_opportunity & panel.eligible_risk
    reasons = []
    for row_index, row in panel.iterrows():
        reason = []
        if not temporal.loc[row_index]:
            reason.append(row.split)
        if not opportunity_complete.loc[row_index]:
            reason.append("incomplete_opportunity_features")
        if not risk_complete.loc[row_index]:
            reason.append("incomplete_risk_features")
        if pd.isna(row.target_outperformance):
            reason.append("missing_classification_target")
        if pd.isna(row.target_volatility_3m):
            reason.append("missing_volatility_target")
        reasons.append(";".join(reason) if reason else "eligible")
    panel["exclusion_reason"] = reasons
    return panel
