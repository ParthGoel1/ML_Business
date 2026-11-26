"""Traditional momentum selection using only decision-date information."""

import numpy as np
import pandas as pd


def compounded_return(returns):
    """Compound every supplied observation; never silently skip missing values."""
    values = np.asarray(returns, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Compounding requires a nonempty set of finite returns")
    if (values < -1).any():
        raise ValueError("A long-only total return cannot be below -100%")
    return float(np.prod(1 + values) - 1)


def monthly_index(frame):
    """Reject duplicate months and normalize period labels without filling returns."""
    result = frame.copy()
    result.index = pd.DatetimeIndex(result.index).to_period("M")
    if result.index.has_duplicates or result.columns.has_duplicates:
        raise ValueError("Duplicate months or column identifiers")
    return result.sort_index()


def momentum_at(returns, decision_date, lookback=6):
    """Exactly lookback calendar months ending at the decision month, inclusive."""
    if not isinstance(lookback, int) or lookback < 1:
        raise ValueError("lookback must be a positive integer")
    monthly = monthly_index(returns)
    decision = pd.Period(decision_date, freq="M")
    months = pd.period_range(end=decision, periods=lookback, freq="M")
    window = monthly.reindex(months)
    valid = np.isfinite(window) & (window >= -1)
    counts = valid.sum()
    eligible = counts == lookback
    scores = pd.Series(np.nan, index=monthly.columns, name="momentum")
    scores.loc[eligible] = (1 + window.loc[:, eligible]).prod(axis=0) - 1
    exclusions = pd.DataFrame({"industry": counts.index[~eligible],
                               "valid_lookback_months": counts.loc[~eligible].to_numpy(),
                               "required_months": lookback})
    exclusions["reason"] = "Insufficient finite calendar-month returns >= -100%"
    return scores, exclusions


def select_top_k(scores, k=5):
    """Descending momentum, then ascending identifier for deterministic ties."""
    if not isinstance(k, int) or k < 1:
        raise ValueError("k must be a positive integer")
    ranked = scores[np.isfinite(scores)].rename_axis("industry").reset_index(name="momentum")
    ranked = ranked.sort_values(["momentum", "industry"], ascending=[False, True], kind="stable")
    if len(ranked) < k:
        raise ValueError(f"Only {len(ranked)} eligible industries for K={k}; no substitute allocation")
    return ranked.head(k).reset_index(drop=True)


def equal_weights(identifiers):
    identifiers = list(identifiers)
    if not identifiers or len(set(identifiers)) != len(identifiers):
        raise ValueError("Need nonempty, unique holdings")
    return pd.Series(1 / len(identifiers), index=identifiers, dtype=float)
