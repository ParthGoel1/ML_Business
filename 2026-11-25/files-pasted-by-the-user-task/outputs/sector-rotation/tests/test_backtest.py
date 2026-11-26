"""Synthetic unit tests only; actual evaluation uses the delivered CSVs."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline_strategies import compounded_return, equal_weights, momentum_at, select_top_k
from backtest import apply_cost, buy_and_hold, one_way_turnover, run_backtest
from evaluation import drawdown_series, investment_metrics


def example_inputs():
    dates = pd.period_range("1989-07", "1990-09", freq="M").to_timestamp("M")
    industries = pd.DataFrame({name: np.full(len(dates), (i + 1) / 100)
                               for i, name in enumerate("ABCDEF")}, index=dates)
    factors = pd.DataFrame({"market_return": .02, "risk_free_rate": .001}, index=dates)
    return industries, factors


class BacktestTests(unittest.TestCase):
    def test_compounding_not_summing(self):
        self.assertAlmostEqual(compounded_return([.1, -.1]), -.01)
        self.assertNotAlmostEqual(compounded_return([.1, -.1]), 0)

    def test_compounding_rejects_missing(self):
        with self.assertRaises(ValueError):
            compounded_return([.1, np.nan])

    def test_momentum_uses_exact_six_months_through_decision(self):
        industries, _ = example_inputs()
        scores, _ = momentum_at(industries, "1989-12", 6)
        self.assertAlmostEqual(scores["A"], 1.01 ** 6 - 1)
        altered = industries.copy()
        altered.loc["1990":] = .8
        altered_scores, _ = momentum_at(altered, "1989-12", 6)
        pd.testing.assert_series_equal(scores, altered_scores)
        truncated, _ = momentum_at(industries.loc[:"1989-12"], "1989-12", 6)
        pd.testing.assert_series_equal(scores, truncated)

    def test_selection_has_no_lookahead(self):
        industries, factors = example_inputs()
        config = {"start": "1990-01", "end": "1990-06"}
        before = run_backtest(industries, factors, config)["quarterly_selections"]
        altered = industries.copy()
        altered.loc["1990-01-31", "A"] = 3.0
        after = run_backtest(altered, factors, config)["quarterly_selections"]
        first_before = before[before.decision_date == pd.Timestamp("1989-12-31")]
        first_after = after[after.decision_date == pd.Timestamp("1989-12-31")]
        pd.testing.assert_frame_equal(first_before[["industry", "momentum_score"]], first_after[["industry", "momentum_score"]])
        self.assertNotEqual(before[before.decision_date == pd.Timestamp("1990-03-31")].industry.tolist(),
                            after[after.decision_date == pd.Timestamp("1990-03-31")].industry.tolist())

    def test_top_five_selection(self):
        industries, _ = example_inputs()
        scores, _ = momentum_at(industries, "1989-12")
        self.assertEqual(select_top_k(scores, 5).industry.tolist(), ["F", "E", "D", "C", "B"])

    def test_ties_are_alphabetical(self):
        scores = pd.Series([.5] * 6, index=list("FEDCBA"))
        self.assertEqual(select_top_k(scores).industry.tolist(), list("ABCDE"))

    def test_incomplete_lookback_excluded_and_logged(self):
        industries, _ = example_inputs()
        industries.loc["1989-09-30", "F"] = np.nan
        scores, exclusions = momentum_at(industries, "1989-12")
        self.assertTrue(pd.isna(scores.F))
        self.assertEqual(exclusions.industry.tolist(), ["F"])
        self.assertEqual(exclusions.valid_lookback_months.iloc[0], 5)
        self.assertNotIn("F", select_top_k(scores).industry.tolist())

    def test_calendar_gaps_not_replaced_by_older_months(self):
        industries, _ = example_inputs()
        industries = industries.drop(pd.Timestamp("1989-09-30"))
        scores, exclusions = momentum_at(industries, "1989-12")
        self.assertTrue(scores.isna().all())
        self.assertEqual(len(exclusions), 6)
        with self.assertRaises(ValueError):
            select_top_k(scores)

    def test_weights_sum_to_one_and_drift(self):
        returns = pd.DataFrame({"A": [.1, 0, -.1], "B": [-.1, .2, 0]})
        result = buy_and_hold(returns, equal_weights(["A", "B"]))
        np.testing.assert_allclose(result["beginning_weights"].sum(axis=1), 1)
        np.testing.assert_allclose(result["ending_weights"].sum(axis=1), 1)
        self.assertAlmostEqual(result["ending_weights"].iloc[0].A, .55)
        self.assertAlmostEqual(result["beginning_weights"].iloc[1].A, .55)
        self.assertAlmostEqual(result["returns"].iloc[1], .09)
        self.assertNotAlmostEqual(result["returns"].iloc[1], .1)  # Monthly rebalancing would give .1.

    def test_monthly_quarterly_and_weighted_asset_consistency(self):
        returns = pd.DataFrame({"A": [.1, 0, -.1], "B": [-.1, .2, 0]})
        weights = equal_weights(["A", "B"])
        result = buy_and_hold(returns, weights)
        direct = .5 * ((1.1 * 1 * .9) - 1) + .5 * ((.9 * 1.2 * 1) - 1)
        self.assertAlmostEqual(direct, .035)
        self.assertAlmostEqual(result["quarterly_return"], direct)
        self.assertAlmostEqual(compounded_return(result["returns"]), direct)

    def test_turnover_from_drift_and_initial_cash(self):
        target = pd.Series({"A": .5, "B": .5})
        self.assertAlmostEqual(one_way_turnover(pd.Series(dtype=float), target), 1)
        self.assertAlmostEqual(one_way_turnover(pd.Series({"A": .7, "B": .3}), target), .2)
        self.assertAlmostEqual(one_way_turnover(target, target), 0)
        self.assertAlmostEqual(one_way_turnover(target, pd.Series({"C": .5, "D": .5})), 1)

    def test_transaction_cost_multiplicative_once_per_quarter(self):
        gross = pd.Series([.1, -.05, .02])
        net = apply_cost(gross, .4, 25)
        self.assertAlmostEqual(net.iloc[0], .999 * 1.1 - 1)
        np.testing.assert_allclose(net.iloc[1:], gross.iloc[1:])
        self.assertAlmostEqual(1 + compounded_return(net), .999 * (1 + compounded_return(gross)))

    def test_initial_cost_charged_and_benchmark_uncharged(self):
        industries, factors = example_inputs()
        outputs = run_backtest(industries, factors, {"start": "1990-01", "end": "1990-03"})
        trades = outputs["turnover"].set_index("strategy")
        self.assertAlmostEqual(trades.loc["momentum", "cost_fraction_10bps"], .001)
        self.assertAlmostEqual(trades.loc["market", "cost_fraction_25bps"], 0)
        month = outputs["monthly_portfolio_returns"]
        market = month[month.strategy == "market"]
        np.testing.assert_allclose(market.gross_return, market.net_return_25bps)

    def test_incomplete_holding_period_excluded(self):
        industries, factors = example_inputs()
        outputs = run_backtest(industries.loc[:"1990-05"], factors, {"start": "1990-01", "end": "1990-06"})
        self.assertEqual(outputs["quarterly_portfolio_returns"].holding_end.nunique(), 1)
        self.assertEqual(outputs["excluded_holding_periods"].quarter.tolist(), ["1990Q2"])
        self.assertEqual(outputs["monthly_portfolio_returns"].date.max(), pd.Timestamp("1990-03-31"))

    def test_missing_selected_holding_fails_not_hindsight_substitution(self):
        industries, factors = example_inputs()
        industries.loc["1990-02-28", "F"] = np.nan
        with self.assertRaisesRegex(ValueError, "realized holding returns"):
            run_backtest(industries, factors, {"start": "1990-01", "end": "1990-03"})

    def test_internal_calendar_gap_rejected(self):
        industries, factors = example_inputs()
        industries = industries.drop(pd.Timestamp("1990-04-30"))
        with self.assertRaisesRegex(ValueError, "Internal missing quarter"):
            run_backtest(industries, factors, {"start": "1990-01", "end": "1990-09"})

    def test_max_drawdown_includes_initial_wealth(self):
        drawdowns = drawdown_series(pd.Series([-.2, .1, -.25]))
        self.assertAlmostEqual(drawdowns.iloc[0], -.2)
        self.assertAlmostEqual(drawdowns.min(), -.34)

    def test_sharpe_uses_excess_std_and_sortino_all_observations(self):
        returns = pd.Series([.1, -.1, .05, .02])
        risk_free = pd.Series([.01, .02, .01, .005])
        excess = returns - risk_free
        metrics = investment_metrics(returns, risk_free, 4)
        self.assertAlmostEqual(metrics["sharpe_ratio"], excess.mean() / excess.std(ddof=1) * 2)
        downside = np.sqrt(np.mean(np.minimum(excess, 0) ** 2))
        self.assertAlmostEqual(metrics["sortino_ratio"], excess.mean() / downside * 2)

    def test_quarterly_risk_free_is_compounded(self):
        industries, factors = example_inputs()
        output = run_backtest(industries, factors, {"start": "1990-01", "end": "1990-03"})
        np.testing.assert_allclose(output["quarterly_portfolio_returns"].risk_free_rate, 1.001 ** 3 - 1)


if __name__ == "__main__":
    unittest.main()
