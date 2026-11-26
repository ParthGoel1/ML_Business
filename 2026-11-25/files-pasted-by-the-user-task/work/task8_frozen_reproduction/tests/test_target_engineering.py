"""Synthetic outcome-window, coverage, partition and manifest checks."""

from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_feature_engineering import make_inputs
from feature_engineering import build_features, OPPORTUNITY_FEATURES, RISK_FEATURES
from target_engineering import build_targets, target_bounds, partition_for_window, mark_eligibility, PARTITIONS, TARGET_COLUMNS
from build_ml_dataset import build_manifest


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.inputs = make_inputs()
        self.date = pd.Timestamp("2019-12-31")

    def test_future_compounded_returns_and_labels(self):
        targets = build_targets(*self.inputs, [self.date]).set_index("industry")
        industry = self.inputs[0].loc["2020-01":"2020-03"]
        market = self.inputs[2].loc["2020-01":"2020-03", "market_return"]
        for name in industry:
            expected = np.prod(1 + industry[name]) - 1
            expected_market = np.prod(1 + market) - 1
            self.assertAlmostEqual(targets.loc[name, "future_industry_return_3m"], expected)
            self.assertAlmostEqual(targets.loc[name, "future_market_return_3m"], expected_market)
            self.assertAlmostEqual(targets.loc[name, "future_excess_return_3m"], expected - expected_market)
            self.assertEqual(targets.loc[name, "target_outperformance"], int(expected > expected_market))

    def test_ties_are_zero_and_missing_outcomes_are_not_zero(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        monthly.loc["2020-01":"2020-03", "A"] = fm.loc["2020-01":"2020-03", "market_return"]
        monthly.loc["2020-02-29", "B"] = np.nan
        targets = build_targets(monthly, daily, fm, fd, [self.date]).set_index("industry")
        self.assertEqual(targets.loc["A", "target_outperformance"], 0)
        self.assertTrue(pd.isna(targets.loc["B", "target_outperformance"]))
        self.assertEqual(str(targets.target_outperformance.dtype), "Int64")

    def test_missing_market_outcome_preserves_missing_labels(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        fm.loc["2020-02-29", "market_return"] = np.nan
        targets = build_targets(monthly, daily, fm, fd, [self.date])
        self.assertTrue(targets.target_outperformance.isna().all())

    def test_volatility_uses_actual_future_reference_dates(self):
        targets = build_targets(*self.inputs, [self.date]).set_index("industry")
        future = self.inputs[1].loc["2020-01-01":"2020-03-31", "A"]
        self.assertNotEqual(len(future), 63)
        self.assertEqual(targets.loc["A", "target_daily_expected_count"], len(future))
        self.assertAlmostEqual(targets.loc["A", "target_volatility_3m"], np.std(future, ddof=1) * np.sqrt(252))

    def test_missing_required_daily_date_rejects_risk_target(self):
        monthly, daily, fm, fd = self.inputs
        daily = daily.drop(pd.Timestamp("2020-02-03"))
        targets = build_targets(monthly, daily, fm, fd, [self.date])
        self.assertTrue(targets.target_volatility_3m.isna().all())
        self.assertTrue(targets.risk_target_status.eq("missing_required_daily_returns").all())

    def test_missing_daily_value_invalidates_only_that_industry(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        daily.loc["2020-02-03", "A"] = np.nan
        targets = build_targets(monthly, daily, fm, fd, [self.date]).set_index("industry")
        self.assertTrue(pd.isna(targets.loc["A", "target_volatility_3m"]))
        self.assertFalse(pd.isna(targets.loc["B", "target_volatility_3m"]))

    def test_incomplete_last_reference_month_is_rejected(self):
        monthly, daily, fm, fd = self.inputs
        targets = build_targets(monthly, daily, fm, fd.loc[:"2020-03-10"], [self.date])
        self.assertTrue(targets.target_volatility_3m.isna().all())
        self.assertTrue(targets.risk_target_status.eq("incomplete_reference_calendar").all())

    def test_extra_industry_dates_not_in_reference_reject_risk_target(self):
        monthly, daily, fm, fd = self.inputs
        fd = fd.drop(pd.Timestamp("2020-02-03"))
        targets = build_targets(monthly, daily, fm, fd, [self.date])
        self.assertTrue(targets.target_volatility_3m.isna().all())
        self.assertTrue(targets.risk_target_status.eq("industry_dates_absent_from_reference").all())

    def test_incomplete_future_monthly_window_rejected(self):
        monthly, daily, fm, fd = self.inputs
        targets = build_targets(monthly.loc[:"2020-02"], daily, fm, fd, [self.date])
        self.assertTrue(targets.target_outperformance.isna().all())

    def test_decision_month_not_in_future_target(self):
        monthly, daily, fm, fd = [frame.copy() for frame in self.inputs]
        before = build_targets(monthly, daily, fm, fd, [self.date])
        monthly.loc[self.date] = .8
        daily.loc[daily.index <= self.date] = .9
        after = build_targets(monthly, daily, fm, fd, [self.date])
        pd.testing.assert_frame_equal(before, after)
        self.assertTrue((before.target_start_date > before.decision_date).all())

    def test_split_assignment_uses_outcomes_and_purges_crossings(self):
        cases = {"2009-09-30": "train", "2009-10-31": "purged_boundary", "2009-11-30": "purged_boundary",
                 "2009-12-31": "validation", "2014-09-30": "validation", "2014-10-31": "purged_boundary",
                 "2014-11-30": "purged_boundary", "2014-12-31": "historical_evaluation",
                 "2025-09-30": "historical_evaluation", "2025-10-31": "excluded_after_cutoff"}
        for date, expected in cases.items():
            with self.subTest(date=date):
                self.assertEqual(partition_for_window(*target_bounds(date)), expected)

    def test_all_industries_same_split_and_no_boundary_crossing(self):
        dates = pd.period_range("1990-01", "2025-12", freq="M").to_timestamp("M")
        for date in dates:
            start, end = target_bounds(date)
            split = partition_for_window(start, end)
            if split in PARTITIONS:
                first, last = PARTITIONS[split]
                self.assertGreaterEqual(start, pd.Timestamp(first))
                self.assertLessEqual(end, pd.Timestamp(last))
        targets = build_targets(*self.inputs, pd.to_datetime(["2009-11-30", "2009-12-31"]))
        self.assertTrue(targets.groupby("decision_date").split.nunique().eq(1).all())
        self.assertEqual(target_bounds("1990-01-31")[0], pd.Timestamp("1990-02-01"))

    def test_no_2026_values_enter_targets(self):
        inputs = make_inputs("2024-01-01", "2026-05-31")
        dates = pd.to_datetime(["2025-09-30", "2025-10-31", "2025-11-30", "2025-12-31"])
        before = build_targets(*inputs, dates)
        altered = [frame.copy() for frame in inputs]
        for frame in altered:
            frame.loc[frame.index > "2025-12-31"] = .99
        after = build_targets(*altered, dates)
        pd.testing.assert_frame_equal(before, after)
        late = before[before.decision_date > "2025-09-30"]
        self.assertTrue(late[TARGET_COLUMNS].isna().all().all())

    def test_eligibility_and_manifest_prohibit_targets_and_metadata(self):
        features, _ = build_features(*self.inputs, [self.date])
        targets = build_targets(*self.inputs, [self.date])
        panel = features.merge(targets, on=["decision_date", "industry"], validate="one_to_one")
        panel = mark_eligibility(panel, OPPORTUNITY_FEATURES, RISK_FEATURES)
        self.assertTrue(panel.eligible_supervised.all())
        panel.loc[0, "target_volatility_3m"] = np.nan
        panel = mark_eligibility(panel, OPPORTUNITY_FEATURES, RISK_FEATURES)
        self.assertTrue(panel.eligible_opportunity.iloc[0])
        self.assertFalse(panel.eligible_risk.iloc[0])
        manifest = build_manifest(panel)
        self.assertFalse(set(manifest["prohibited_model_inputs"]) & set(OPPORTUNITY_FEATURES + RISK_FEATURES))
        self.assertTrue(set(TARGET_COLUMNS).issubset(manifest["prohibited_model_inputs"]))
        self.assertTrue(set(["split", "decision_date", "target_end_date", "eligible_supervised"]).issubset(manifest["prohibited_model_inputs"]))

    def test_quarter_end_subset(self):
        dates = pd.period_range("2019-01", "2019-12", freq="M").to_timestamp("M")
        targets = build_targets(*self.inputs, dates)
        quarters = targets[targets.is_quarter_end]
        self.assertEqual(set(quarters.decision_date.dt.month), {3, 6, 9, 12})
        self.assertEqual(len(quarters), 4 * 3)


if __name__ == "__main__":
    unittest.main()
