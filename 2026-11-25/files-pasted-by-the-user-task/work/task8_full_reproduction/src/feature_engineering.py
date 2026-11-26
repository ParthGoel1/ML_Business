"""The 15 specified raw predictors, using information through each decision date."""

import numpy as np
import pandas as pd

OPPORTUNITY_FEATURES = [
    "momentum_1m", "momentum_6m", "momentum_12_1", "volatility_63d",
    "volatility_ratio_21_252", "drawdown_252d", "beta_252d", "market_momentum_3m",
    "market_volatility_63d", "market_breadth_3m", "smb_3m", "hml_3m", "industry",
]
RISK_FEATURES = [
    "volatility_21d", "volatility_63d", "volatility_252d", "volatility_ratio_21_252",
    "drawdown_252d", "beta_252d", "market_volatility_63d", "industry",
]
GROUP_A = ["momentum_1m", "momentum_6m", "momentum_12_1", "industry"]
GROUP_B = ["volatility_63d", "volatility_ratio_21_252", "drawdown_252d", "beta_252d"]
GROUP_C = ["market_momentum_3m", "market_volatility_63d", "market_breadth_3m", "smb_3m", "hml_3m"]
RAW_FEATURES = [
    "momentum_1m", "momentum_6m", "momentum_12_1", "volatility_21d", "volatility_63d",
    "volatility_252d", "volatility_ratio_21_252", "drawdown_252d", "beta_252d",
    "market_momentum_3m", "market_volatility_63d", "market_breadth_3m", "smb_3m", "hml_3m", "industry",
]
NUMERIC_FEATURES = [name for name in RAW_FEATURES if name != "industry"]


def prepare_frame(frame, monthly=False):
    result = frame.copy()
    dates = pd.DatetimeIndex(result.index)
    if dates.isna().any() or result.columns.has_duplicates:
        raise ValueError("Invalid dates or duplicate identifiers")
    result.index = dates.to_period("M") if monthly else dates
    if result.index.has_duplicates:
        raise ValueError("Duplicate observation dates")
    return result.sort_index().replace([np.inf, -np.inf], np.nan)


def valid_total_returns(frame):
    return frame.where(np.isfinite(frame) & (frame >= -1))


def compound_window(frame):
    """Any missing observation invalidates the entire column's calendar window."""
    return (1 + frame).prod(axis=0, skipna=False) - 1


def annualized_volatility(frame, required):
    if len(frame) != required:
        return pd.Series(np.nan, index=frame.columns)
    return frame.std(axis=0, ddof=1, skipna=False) * np.sqrt(252)


def maximum_drawdown(frame, required=252):
    if len(frame) != required:
        return pd.Series(np.nan, index=frame.columns)
    returns = valid_total_returns(frame).to_numpy(dtype=float)
    wealth = np.vstack([np.ones(frame.shape[1]), np.cumprod(1 + returns, axis=0)])
    peaks = np.maximum.accumulate(wealth, axis=0)
    drawdowns = wealth / peaks - 1
    return pd.Series(np.min(drawdowns, axis=0), index=frame.columns)


def market_beta(industry, factors, required=252):
    """Require exact date alignment, finite pairs and a positive sample variance."""
    empty = pd.Series(np.nan, index=industry.columns)
    if len(industry) != required or not industry.index.equals(factors.index):
        return empty
    market_excess = factors.market_return - factors.risk_free_rate
    if not np.isfinite(market_excess).all():
        return empty
    variance = market_excess.var(ddof=1)
    if not np.isfinite(variance) or variance <= 0:
        return empty
    industry_excess = industry.sub(factors.risk_free_rate, axis=0)
    centered_industry = industry_excess - industry_excess.mean(axis=0)
    centered_market = market_excess - market_excess.mean()
    covariance = centered_industry.mul(centered_market, axis=0).sum(axis=0, skipna=False) / (required - 1)
    return covariance / variance


def build_features(monthly_industry, daily_industry, monthly_factors, daily_factors, decision_dates):
    monthly = valid_total_returns(prepare_frame(monthly_industry, monthly=True))
    daily = valid_total_returns(prepare_frame(daily_industry))
    market_monthly = prepare_frame(monthly_factors, monthly=True)
    market_daily = prepare_frame(daily_factors)
    if list(monthly.columns) != list(daily.columns):
        raise ValueError("Monthly/daily industry identifiers must match")
    # A calendar mismatch is retained as NaN, never hidden by an inner join/dropna.
    calendar = daily.index.union(market_daily.index).sort_values()
    daily = daily.reindex(calendar)
    market_daily = market_daily.reindex(calendar)
    panels, audits = [], []
    for date in pd.DatetimeIndex(decision_dates):
        month = date.to_period("M")
        if date != month.to_timestamp("M"):
            raise ValueError("Decision dates must be calendar month-end")
        history6 = monthly.reindex(pd.period_range(end=month, periods=6, freq="M"))
        history11 = monthly.reindex(pd.period_range(end=month - 1, periods=11, freq="M"))
        history3 = monthly.reindex(pd.period_range(end=month, periods=3, freq="M"))
        market3 = market_monthly.reindex(history3.index)
        historical_daily = daily.loc[:date].tail(252)
        historical_market = market_daily.loc[:date].tail(252)
        feature = pd.DataFrame(index=monthly.columns)
        feature["momentum_1m"] = monthly.reindex([month]).iloc[0]
        feature["momentum_6m"] = compound_window(history6)
        feature["momentum_12_1"] = compound_window(history11)
        for count in [21, 63, 252]:
            feature[f"volatility_{count}d"] = annualized_volatility(historical_daily.tail(count), count)
        feature["volatility_ratio_21_252"] = feature.volatility_21d / feature.volatility_252d.replace(0, np.nan)
        feature["drawdown_252d"] = maximum_drawdown(historical_daily)
        feature["beta_252d"] = market_beta(historical_daily, historical_market)
        feature["market_momentum_3m"] = compound_window(valid_total_returns(market3[["market_return"]])).iloc[0]
        feature["market_volatility_63d"] = annualized_volatility(valid_total_returns(historical_market[["market_return"]].tail(63)), 63).iloc[0]
        three_month_returns = compound_window(history3)
        eligible = three_month_returns.notna()
        count = int(eligible.sum())
        feature["market_breadth_3m"] = float((three_month_returns[eligible] > 0).sum() / count) if count else np.nan
        feature["smb_3m"] = market3.size_factor_return.sum(skipna=False)
        feature["hml_3m"] = market3.value_factor_return.sum(skipna=False)
        feature = feature.replace([np.inf, -np.inf], np.nan)
        feature.index.name = "industry"
        feature = feature.reset_index()
        feature.insert(0, "decision_date", date)
        feature["breadth_eligible_industries"] = count  # Audit metadata, never a predictor.
        panels.append(feature)
        audits.append({"decision_date": date, "daily_window_start": historical_daily.index.min() if len(historical_daily) else pd.NaT,
                       "daily_window_end": historical_daily.index.max() if len(historical_daily) else pd.NaT,
                       "daily_window_rows": len(historical_daily), "breadth_eligible_industries": count})
    panel = pd.concat(panels, ignore_index=True)
    panel["industry"] = panel.industry.astype("category")
    return panel, pd.DataFrame(audits)
