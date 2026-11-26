"""Synthetic checks of financial definitions and information timing."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from feature_engineering import (build_features, maximum_drawdown, market_beta, RAW_FEATURES,
                                 NUMERIC_FEATURES, OPPORTUNITY_FEATURES, RISK_FEATURES, GROUP_A, GROUP_B, GROUP_C)


def make_inputs(start="2018-01-01", end="2020-05-31"):
    months = pd.period_range(start, end, freq="M").to_timestamp("M")
    index = np.arange(len(months))
    monthly = pd.DataFrame({"A": .005 + .001 * index, "B": -.01 + .0005 * index, "C": np.zeros(len(index))}, index=months)
    factors_m = pd.DataFrame({"market_return": .004 + .0002 * index,
                              "size_factor_return": .001 * np.sin(index), "value_factor_return": .002 * np.cos(index)}, index=months)
    days = pd.bdate_range(start, end)
    index = np.arange(len(days))
    rf = .0001 + .00005 * np.sin(index / 3)
    excess = .01 * np.sin(index / 5) + .002 * np.cos(index / 11)
    factors_d = pd.DataFrame({"risk_free_rate": rf, "market_return": rf + excess}, index=days)
    daily = pd.DataFrame({"A": rf + 2 * excess + .001, "B": rf - .5 * excess, "C": .003 * np.sin(index / 7)}, index=days)
    return monthly, daily, factors_m, factors_d


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.inputs = make_inputs()
        self.date = pd.Timestamp("2019-12-31")
        self.panel, _ = build_features(*self.inputs, [self.date])
        self.row = self.panel.set_index("industry").loc["A"]

    def test_one_month_and_six_month_compounding(self):
        monthly = self.inputs[0]
        self.assertAlmostEqual(self.row.momentum_1m, monthly.loc[self.date, "A"])
        expected = np.prod(1 + monthly.loc["2019-07":"2019-12", "A"]) - 1
        self.assertAlmostEqual(self.row.momentum_6m, expected)
        self.assertNotAlmostEqual(expected, monthly.loc["2019-07":"2019-12", "A"].sum())

    def test_12_1_contains_january_through_november(self):
        monthly = self.inputs[0]
        expected = np.prod(1 + monthly.loc["2019-01":"2019-11", "A"]) - 1
        self.assertAlmostEqual(self.row.momentum_12_1, expected)
        modified = monthly.copy()
        modified.loc[self.date, "A"] = .8
        result, _ = build_features(modified, *self.inputs[1:], [self.date])
        self.assertAlmostEqual(result.set_index("industry").loc["A", "momentum_12_1"], expected)

    def test_all_volatility_windows_and_ratio(self):
        daily = self.inputs[1].loc[:self.date, "A"]
        for count in (21, 63, 252):
            with self.subTest(count=count):
                expected = np.std(daily.tail(count), ddof=1) * np.sqrt(252)
                self.assertAlmostEqual(self.row[f"volatility_{count}d"], expected)
        self.assertAlmostEqual(self.row.volatility_ratio_21_252, daily.tail(21).std(ddof=1) / daily.tail(252).std(ddof=1))

    def test_drawdown_includes_initial_wealth(self):
        result = maximum_drawdown(pd.DataFrame({"A": [-.2, .1, -.25]}), required=3)
        self.assertAlmostEqual(result.A, -.34)
        self.assertAlmostEqual(maximum_drawdown(pd.DataFrame({"A": [-.2]}), required=1).A, -.2)

    def test_beta_uses_aligned_daily_excess_returns(self):
        self.assertAlmostEqual(self.row.beta_252d, 2)
        self.assertAlmostEqual(self.panel.set_index("industry").loc["B", "beta_252d"], -.5)
        daily = self.inputs[1].loc[:self.date].tail(252)
        factors = self.inputs[3].reindex(daily.index)
        shifted = factors.copy()
        shifted.index = shifted.index + pd.Timedelta(days=1)
        self.assertTrue(market_beta(daily, shifted).isna().all())

    def test_market_momentum_volatility_and_factor_sums(self):
        factors = self.inputs[2].loc["2019-10":"2019-12"]
        self.assertAlmostEqual(self.row.market_momentum_3m, np.prod(1 + factors.market_return) - 1)
        daily = self.inputs[3].loc[:self.date, "market_return"].tail(63)
        self.assertAlmostEqual(self.row.market_volatility_63d, np.std(daily, ddof=1) * np.sqrt(252))
        self.assertAlmostEqual(self.row.smb_3m, factors.size_factor_return.sum())
        self.assertAlmostEqual(self.row.hml_3m, factors.value_factor_return.sum())

    def test_breadth_eligible_denominator_and_zero_return(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        monthly.loc["2019-10":"2019-12", "A"] = .1
        monthly.loc["2019-10-31", "B"] = np.nan
        monthly.loc["2019-10":"2019-12", "C"] = 0
        panel, _ = build_features(monthly, daily, fm, fd, [self.date])
        self.assertTrue(panel.market_breadth_3m.eq(.5).all())
        self.assertTrue(panel.breadth_eligible_industries.eq(2).all())

    def test_missing_calendar_month_is_not_replaced_by_older_history(self):
        monthly, daily, fm, fd = self.inputs
        monthly = monthly.drop(pd.Timestamp("2019-09-30"))
        panel, _ = build_features(monthly, daily, fm, fd, [self.date])
        self.assertTrue(panel.momentum_6m.isna().all())
        self.assertTrue(panel.momentum_12_1.isna().all())

    def test_zero_denominators_yield_nan(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        daily["A"] = 0
        fd["market_return"] = fd.risk_free_rate
        panel, _ = build_features(monthly, daily, fm, fd, [self.date])
        self.assertTrue(pd.isna(panel.set_index("industry").loc["A", "volatility_ratio_21_252"]))
        self.assertTrue(panel.beta_252d.isna().all())
        self.assertFalse(np.isinf(panel[NUMERIC_FEATURES]).any().any())

    def test_invalid_observation_does_not_extend_window(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        daily.loc[self.date, "A"] = np.inf
        panel, _ = build_features(monthly, daily, fm, fd, [self.date])
        row = panel.set_index("industry").loc["A"]
        self.assertTrue(pd.isna(row.volatility_21d))
        self.assertTrue(pd.isna(row.beta_252d))
        self.assertTrue(pd.isna(row.drawdown_252d))

    def test_missing_daily_factor_date_is_not_silently_dropped(self):
        monthly, daily, fm, fd = self.inputs
        fd = fd.drop(self.date)
        panel, _ = build_features(monthly, daily, fm, fd, [self.date])
        self.assertTrue(panel.beta_252d.isna().all())
        self.assertTrue(panel.market_volatility_63d.isna().all())

    def test_future_industry_perturbation_does_not_change_features(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        monthly.loc[monthly.index > self.date] = .9
        daily.loc[daily.index > self.date] = -.9
        actual, audit = build_features(monthly, daily, fm, fd, [self.date])
        pd.testing.assert_frame_equal(self.panel, actual)
        self.assertLessEqual(audit.daily_window_end.iloc[0], self.date)

    def test_future_market_perturbation_does_not_change_features(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        fm.loc[fm.index > self.date] = .9
        fd.loc[fd.index > self.date] = .8
        actual, _ = build_features(monthly, daily, fm, fd, [self.date])
        pd.testing.assert_frame_equal(self.panel, actual)

    def test_truncating_all_future_data_gives_identical_features(self):
        truncated = [frame.loc[:self.date] for frame in self.inputs]
        actual, _ = build_features(*truncated, [self.date])
        pd.testing.assert_frame_equal(self.panel, actual)

    def test_feature_counts_groups_and_categorical_identifier(self):
        self.assertEqual(len(OPPORTUNITY_FEATURES), 13)
        self.assertEqual(len(RISK_FEATURES), 8)
        self.assertEqual(len(set(OPPORTUNITY_FEATURES) | set(RISK_FEATURES)), 15)
        self.assertEqual(set(GROUP_A + GROUP_B + GROUP_C), set(OPPORTUNITY_FEATURES))
        self.assertEqual(str(self.panel.industry.dtype), "category")
        self.assertFalse(set(RAW_FEATURES) & {"decision_date", "split", "target_outperformance", "target_volatility_3m"})

    def test_duplicate_source_dates_rejected(self):
        monthly, daily, fm, fd = self.inputs
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            build_features(pd.concat([monthly, monthly.iloc[:1]]), daily, fm, fd, [self.date])

    def test_unique_panel_pairs_and_consistent_industries(self):
        panel, _ = build_features(*self.inputs, pd.to_datetime(["2019-11-30", "2019-12-31"]))
        self.assertFalse(panel.duplicated(["decision_date", "industry"]).any())
        self.assertEqual(set(panel.industry), set(self.inputs[0].columns))
        for col in ["market_momentum_3m", "market_breadth_3m", "smb_3m", "hml_3m"]:
            self.assertTrue(panel.groupby("decision_date")[col].nunique().eq(1).all())


if __name__ == "__main__":
    unittest.main()
