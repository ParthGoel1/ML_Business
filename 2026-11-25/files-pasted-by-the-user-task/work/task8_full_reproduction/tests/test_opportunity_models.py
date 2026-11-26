"""Synthetic tests for model contracts, chronology, ranking and shared accounting."""

from pathlib import Path
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train_opportunity_models import (TARGET, load_manifest, filter_partition, model_matrix,
    fit_pipeline, predict_matrix, predict_panel, rank_predictions, classification_metrics,
    predefined_experiment, select_winners)
from opportunity_backtest import allocations_from_predictions
from backtest import run_backtest, apply_cost, one_way_turnover
from evaluation import verify_accounting


def synthetic_panel(split="train"):
    """Two complete synthetic quarters with every industry and both outcomes."""
    years = {"train": 2000, "validation": 2011, "historical_evaluation": 2016}
    rng = np.random.default_rng(123)
    manifest = load_manifest()
    rows = []
    for date in pd.to_datetime([f"{years[split]}-03-31", f"{years[split]}-06-30"]):
        for i in range(49):
            row = {feature: float(rng.normal()) for feature in manifest["opportunity_features"] if feature != "industry"}
            row.update(industry=f"I{i:02d}", decision_date=date, split=split, eligible_opportunity=True,
                       target_start_date=date + pd.Timedelta(days=1), target_end_date=date + pd.offsets.MonthEnd(3),
                       target_outperformance=i % 2, future_industry_return_3m=.02 * (i % 2),
                       future_market_return_3m=.01, future_excess_return_3m=.02 * (i % 2) - .01)
            rows.append(row)
    return pd.DataFrame(rows)


class OpportunityModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_manifest()
        cls.features = cls.manifest["future_ablation_experiments"]["B"]
        cls.train = synthetic_panel()
        cls.parameters = {"C": .01, "l1_ratio": 0, "max_iter": 5000, "random_state": 42}
        cls.model = fit_pipeline("logistic_regression", cls.features, cls.parameters,
                                 cls.train, cls.manifest, ["train"])

    def test_manifest_and_prescribed_grid(self):
        config = predefined_experiment(self.manifest)
        self.assertEqual(len(config["candidates"]), 36)
        for candidate in config["candidates"]:
            self.assertEqual(candidate["features"], self.manifest["future_ablation_experiments"][candidate["feature_group"]])
            self.assertFalse(set(candidate["features"]) & set(self.manifest["prohibited_model_inputs"]))
        self.assertEqual([len(self.manifest["future_ablation_experiments"][g]) for g in "ABC"], [4, 8, 13])

    def test_every_prohibited_column_rejected_as_predictor(self):
        for name in self.manifest["prohibited_model_inputs"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                model_matrix(self.train, self.features + [name], self.manifest)

    def test_prediction_rejects_extra_and_reordered_columns(self):
        X = model_matrix(self.train, self.features, self.manifest)
        for altered in [X.assign(target_outperformance=0), X[X.columns[::-1]]]:
            with self.assertRaises(ValueError):
                predict_matrix(self.model, altered)

    def test_invalid_and_duplicate_features_rejected(self):
        with self.assertRaises(ValueError):
            model_matrix(self.train, self.features + [self.features[0]], self.manifest)
        for value in [np.nan, np.inf]:
            altered = self.train.copy()
            altered.loc[0, "momentum_1m"] = value
            with self.assertRaises(ValueError):
                model_matrix(altered, self.features, self.manifest)

    def test_partition_filter_and_ineligible_rows(self):
        combined = pd.concat([self.train, synthetic_panel("validation"), synthetic_panel("historical_evaluation")])
        selected = filter_partition(combined, ["train", "validation"])
        self.assertEqual(len(selected), 196)
        self.assertEqual(set(selected.split), {"train", "validation"})
        altered = self.train.copy()
        altered.loc[0, "eligible_opportunity"] = False
        self.assertEqual(len(filter_partition(altered, ["train"])), 97)

    def test_cross_boundary_and_2026_targets_rejected(self):
        for split, end in [("train", "2010-01-31"), ("validation", "2015-01-31"), ("historical_evaluation", "2026-01-31")]:
            altered = synthetic_panel(split)
            altered.loc[0, "target_end_date"] = pd.Timestamp(end)
            with self.assertRaisesRegex(ValueError, "boundary"):
                filter_partition(altered, [split])

    def test_missing_labels_and_duplicate_keys_rejected(self):
        altered = self.train.copy()
        altered[TARGET] = altered[TARGET].astype("Int64")
        altered.loc[0, TARGET] = pd.NA
        for frame in [altered, pd.concat([self.train, self.train.iloc[:1]])]:
            with self.assertRaises(ValueError):
                filter_partition(frame, ["train"])

    def test_evaluation_cannot_fit_preprocessing_or_classifier(self):
        evaluation = synthetic_panel("historical_evaluation")
        for allowed in [["train"], ["train", "validation"], ["historical_evaluation"]]:
            with self.assertRaises(ValueError):
                fit_pipeline("logistic_regression", self.features, self.parameters, evaluation, self.manifest, allowed)

    def test_scaler_fits_only_permitted_rows_and_predict_is_read_only(self):
        scaler = self.model.named_steps["preprocess"].named_transformers_["numeric"]
        numeric = [f for f in self.features if f != "industry"]
        np.testing.assert_allclose(scaler.mean_, self.train[numeric].mean())
        mean_before = scaler.mean_.copy()
        evaluation = synthetic_panel("historical_evaluation")
        evaluation[numeric] += 1000
        predict_panel(self.model, evaluation, self.manifest, "lr")
        np.testing.assert_array_equal(scaler.mean_, mean_before)
        self.assertEqual(self.model.fit_audit_["splits"], ["train"])
        self.assertEqual(len(self.model.named_steps["preprocess"].named_transformers_["industry"].categories_[0]), 49)

    def test_final_refit_uses_train_and_validation(self):
        combined = pd.concat([self.train, synthetic_panel("validation")])
        model = fit_pipeline("logistic_regression", self.features, self.parameters, combined,
                             self.manifest, ["train", "validation"])
        self.assertEqual(model.fit_audit_["rows"], 196)
        self.assertEqual(model.fit_audit_["splits"], ["train", "validation"])
        numeric = [f for f in self.features if f != "industry"]
        np.testing.assert_allclose(model.named_steps["preprocess"].named_transformers_["numeric"].mean_, combined[numeric].mean())

    def test_predictions_are_bounded_and_have_49_and_five(self):
        result = predict_panel(self.model, synthetic_panel("historical_evaluation"), self.manifest, "lr")
        self.assertTrue(np.isfinite(result.predicted_probability).all())
        self.assertTrue(result.predicted_probability.between(0, 1).all())
        self.assertTrue(result.groupby("decision_date").size().eq(49).all())
        self.assertTrue(result[result.selected].groupby("decision_date").industry.nunique().eq(5).all())
        allocations = allocations_from_predictions(result, expected_quarters=2)
        for weights in allocations["lr"].values():
            np.testing.assert_array_equal(weights, [.2] * 5)

    def test_tie_breaking_is_identifier_ascending(self):
        shuffled = self.train.sample(frac=1, random_state=9)
        ranks = rank_predictions(shuffled, np.full(len(shuffled), .5))
        for _, rows in ranks[ranks.selected].groupby("decision_date"):
            self.assertEqual(rows.industry.tolist(), [f"I{i:02d}" for i in range(5)])

    def test_incomplete_universe_and_duplicate_predictions_rejected(self):
        for frame in [self.train.iloc[1:], pd.concat([self.train, self.train.iloc[:1]])]:
            with self.assertRaises(ValueError):
                rank_predictions(frame, np.full(len(frame), .5))

    def test_precision_at_five_known_answers_and_undefined_statistics(self):
        keys = self.train.copy()
        ranks = rank_predictions(keys, np.full(len(keys), .5))
        # I00..I04 contain two positive labels per quarter.
        ranks = ranks.merge(keys[["decision_date", "industry", TARGET, "future_excess_return_3m"]], on=["decision_date", "industry"])
        metrics, quarters = classification_metrics(ranks)
        self.assertAlmostEqual(metrics["mean_quarterly_precision_at_5"], .4)
        self.assertEqual(metrics["top5_hits"], 4)
        self.assertEqual(metrics["undefined_quarterly_spearman"], 2)
        ranks.loc[ranks.decision_date == ranks.decision_date.min(), TARGET] = 0
        metrics, quarters = classification_metrics(ranks)
        self.assertEqual(metrics["undefined_quarterly_auc"], 1)
        self.assertTrue(pd.isna(quarters.roc_auc.iloc[0]))

    def test_future_outcome_perturbations_cannot_change_predictions_or_rankings(self):
        frame = synthetic_panel("historical_evaluation")
        before = predict_panel(self.model, frame, self.manifest, "lr")
        altered = frame.copy()
        altered[TARGET] = 1 - altered[TARGET]
        for name in ["future_industry_return_3m", "future_market_return_3m", "future_excess_return_3m"]:
            altered[name] = np.arange(len(altered)) * 10.
        after = predict_panel(self.model, altered, self.manifest, "lr")
        columns = ["decision_date", "industry", "predicted_probability", "predicted_rank", "selected"]
        pd.testing.assert_frame_equal(before[columns], after[columns])

    def test_serialization_preserves_both_model_predictions(self):
        xgb = fit_pipeline("xgboost", self.features,
                           {"n_estimators": 5, "max_depth": 2, "random_state": 42, "n_jobs": 1,
                            "objective": "binary:logistic", "eval_metric": "logloss"},
                           self.train, self.manifest, ["train"])
        X = model_matrix(self.train, self.features, self.manifest)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pipeline.joblib"
            for model in [self.model, xgb]:
                joblib.dump(model, path)
                np.testing.assert_array_equal(predict_matrix(model, X), predict_matrix(joblib.load(path), X))
        self.assertEqual(xgb.named_steps["preprocess"].transformers_[0][1].__class__.__name__, "FunctionTransformer")

    def test_model_selection_precision_then_logloss(self):
        frame = pd.DataFrame([
            {"candidate_id": "lr_a", "model_family": "logistic_regression", "top5_hits": 60, "log_loss": .7},
            {"candidate_id": "lr_b", "model_family": "logistic_regression", "top5_hits": 60, "log_loss": .6},
            {"candidate_id": "xgb_a", "model_family": "xgboost", "top5_hits": 59, "log_loss": .5}])
        winners, preferred = select_winners(frame)
        self.assertEqual(winners, {"logistic_regression": "lr_b", "xgboost": "xgb_a"})
        self.assertEqual(preferred, "lr_b")

    def test_shared_logistic_context_changes_levels_not_relative_ranking(self):
        # Fixed additive logits: a common context offset cancels in all pairwise differences.
        logits = np.array([-1., .3, .5, -.4, 2., 1.])
        probabilities = lambda values: 1 / (1 + np.exp(-values))
        np.testing.assert_array_equal(np.argsort(-probabilities(logits)), np.argsort(-probabilities(logits + .7)))
        self.assertFalse(np.allclose(probabilities(logits), probabilities(logits + .7)))

    def test_additional_allocations_reuse_accounting_and_costs(self):
        dates = pd.period_range("1989-07", "1990-06", freq="M").to_timestamp("M")
        industries = pd.DataFrame({name: np.full(len(dates), .01 * (i + 1)) for i, name in enumerate("ABCDEF")}, index=dates)
        factors = pd.DataFrame({"market_return": .02, "risk_free_rate": .001}, index=dates)
        config = {"start": "1990-01", "end": "1990-06", "cost_bps": [0, 10, 25]}
        allocations = {pd.Timestamp("1989-12-31"): pd.Series(.2, index=list("ABCDE")),
                       pd.Timestamp("1990-03-31"): pd.Series(.2, index=list("BCDEF"))}
        baseline = run_backtest(industries, factors, config)
        added = run_backtest(industries, factors, config, additional_allocations={"ml": allocations})
        for name in ["monthly_portfolio_returns", "quarterly_portfolio_returns", "turnover", "portfolio_weights"]:
            pd.testing.assert_frame_equal(baseline[name].reset_index(drop=True),
                                          added[name].query("strategy != 'ml'").reset_index(drop=True))
        verify_accounting(added["monthly_portfolio_returns"], added["quarterly_portfolio_returns"], added["portfolio_weights"])
        month = added["monthly_portfolio_returns"].query("strategy == 'ml'")
        expected = np.mean([(1 + i / 100) ** 3 - 1 for i in range(1, 6)])
        self.assertAlmostEqual((1 + month.gross_return.iloc[:3]).prod() - 1, expected)
        self.assertAlmostEqual(month.net_return_25bps.iloc[0], .9975 * (1 + month.gross_return.iloc[0]) - 1)
        np.testing.assert_allclose(month.net_return_25bps.iloc[1:3], month.gross_return.iloc[1:3])
        first_turn = added["turnover"].query("strategy == 'ml'").one_way_turnover.iloc[0]
        self.assertEqual(first_turn, 1)
        self.assertEqual(one_way_turnover(pd.Series(dtype=float), allocations[pd.Timestamp("1989-12-31")]), 1)

    def test_additional_allocations_cannot_replace_or_skip(self):
        dates = pd.period_range("1989-07", "1990-03", freq="M").to_timestamp("M")
        industries = pd.DataFrame(.01, index=dates, columns=list("ABCDEF"))
        factors = pd.DataFrame({"market_return": .02, "risk_free_rate": .001}, index=dates)
        for allocations in [{"momentum": {}}, {"ml": {}}]:
            with self.assertRaises(ValueError):
                run_backtest(industries, factors, {"start": "1990-01", "end": "1990-03"}, allocations)


if __name__ == "__main__":
    unittest.main()
