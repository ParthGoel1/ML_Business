"""Checks for the exploratory LR-versus-market diagnostic."""
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from market_benchmark_check import (ROOT, alpha_beta, bootstrap_differences, leave_one_year_out,
                                    load_returns, point_estimates, without_year)
from robustness_analysis import block_indices, bootstrap_statistics


def synthetic():
    dates = pd.date_range('2015-01-31', periods=132, freq='ME')
    rng = np.random.default_rng(0)
    return pd.Series(rng.normal(.01, .04, 132), dates), pd.Series(.001, dates)


class MarketBenchmarkTests(unittest.TestCase):
    def test_identical_series_have_no_difference(self):
        market, rf = synthetic()
        points, _ = point_estimates(market, market, rf)
        draws = bootstrap_differences(market, market, rf, 4, 50)
        for metric, value in points.items():
            expected = 1 if metric == 'beta' else 0
            self.assertAlmostEqual(value, expected)
            np.testing.assert_allclose(draws[metric], expected, atol=1e-12)

    def test_alpha_beta_recovers_known_line(self):
        market, rf = synthetic()
        strategy = rf + .002 + 1.5 * (market - rf)
        alpha, beta = alpha_beta(strategy.to_numpy(), market.to_numpy(), rf.to_numpy())
        self.assertAlmostEqual(alpha, .024)
        self.assertAlmostEqual(beta, 1.5)

    def test_year_exclusion(self):
        market, rf = synthetic()
        kept = without_year(market, 2022)
        self.assertEqual(len(kept), 120)
        self.assertNotIn(2022, set(kept.index.year))
        table = leave_one_year_out(market, market, rf)
        self.assertEqual(table.excluded_year.tolist(), ['none', *range(2015, 2026)])
        self.assertEqual(table.months.tolist(), [132] + [120] * 11)

    def test_points_match_frozen_performance(self):
        b, m = load_returns()
        frozen = pd.read_csv(ROOT / 'results/risk_aware/portfolio_performance.csv').set_index(['strategy', 'cost_bps'])
        for cost in [0, 25]:
            points, _ = point_estimates(b[f'net_return_{cost}bps'], m.gross_return, b.risk_free_rate)
            for metric in ['cagr', 'annualized_volatility', 'sharpe_ratio']:
                expected = frozen.loc[('B', cost), metric] - frozen.loc[('market', cost), metric]
                self.assertAlmostEqual(points[metric], expected, places=10)

    def test_same_draws_reproduce_task7_interval(self):
        """The shared method reproduces Task 7's saved B-A interval."""
        frame = pd.read_csv(ROOT / 'results/risk_aware/monthly_portfolio_returns.csv', parse_dates=['date']).sort_values('date')
        a, b = [frame[frame.strategy.eq(s)] for s in 'AB']
        reshape = lambda x: x.to_numpy().reshape(44, 3)
        idx = block_indices(44, 4)
        rf = reshape(b.risk_free_rate)
        diff = bootstrap_statistics(reshape(b.gross_return), rf, idx)['cagr'] - bootstrap_statistics(reshape(a.gross_return), rf, idx)['cagr']
        saved = pd.read_csv(ROOT / 'results/robustness/bootstrap_confidence_intervals.csv').query(
            "comparison=='B-A' and cost_bps==0 and block_quarters==4 and metric=='cagr'").iloc[0]
        np.testing.assert_allclose(np.quantile(diff, [.025, .975]), [saved.lower_95, saved.upper_95], atol=1e-9)

    def test_saved_outputs(self):
        folder = ROOT / 'results/diagnostic_market_benchmark'
        intervals = pd.read_csv(folder / 'bootstrap_intervals.csv')
        self.assertEqual(len(intervals), 2 * 3 * 6)
        self.assertTrue((intervals.lower_95 <= intervals.upper_95).all())
        self.assertEqual(len(pd.read_csv(folder / 'leave_one_year_out.csv')), 24)


if __name__ == '__main__':
    unittest.main()
