"""Predeclared opportunity experiments, validation selection, then frozen evaluation."""

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import itertools
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, log_loss,
                             brier_score_loss, confusion_matrix)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/opportunity"
MANIFEST_PATH = ROOT / "results/features/feature_manifest.json"
TARGET = "target_outperformance"
FAMILIES = ["logistic_regression", "xgboost"]
CONTEXT_FEATURES = ["market_momentum_3m", "market_volatility_63d", "market_breadth_3m", "smb_3m", "hml_3m"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    def safe(value):
        if isinstance(value, dict):
            return {key: safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [safe(item) for item in value]
        if isinstance(value, float) and not np.isfinite(value):
            return str(value)
        return value
    Path(path).write_text(json.dumps(safe(data), indent=2, allow_nan=False) + "\n")


def load_manifest():
    manifest = json.loads(MANIFEST_PATH.read_text())
    groups = manifest["future_ablation_experiments"]
    if [len(groups[g]) for g in "ABC"] != [4, 8, 13] or set(groups["C"]) != set(manifest["opportunity_features"]):
        raise ValueError("Unexpected opportunity feature contract")
    return manifest


def load_panel(quarterly=False):
    filename = "industry_ml_quarterly.csv" if quarterly else "industry_ml_panel.csv"
    return pd.read_csv(ROOT / "data/processed" / filename,
                       parse_dates=["decision_date", "target_start_date", "target_end_date"],
                       dtype={"industry": "str", TARGET: "Int64"})


def filter_partition(panel, splits):
    """Membership uses target periods, not decision years."""
    allowed = {"train": ("1990-01-01", "2009-12-31"), "validation": ("2010-01-01", "2014-12-31"),
               "historical_evaluation": ("2015-01-01", "2025-12-31")}
    if not set(splits).issubset(allowed):
        raise ValueError("Unknown partition")
    selected = panel.loc[panel.eligible_opportunity & panel.split.isin(splits)].copy()
    for name in splits:
        rows = selected.loc[selected.split == name]
        first, last = allowed[name]
        if not ((rows.target_start_date >= first) & (rows.target_end_date <= last)).all():
            raise ValueError("Target crosses partition boundary")
    if selected[TARGET].isna().any() or selected.duplicated(["decision_date", "industry"]).any():
        raise ValueError("Missing label or duplicate panel key")
    return selected.sort_values(["decision_date", "industry"]).reset_index(drop=True)


def model_matrix(frame, features, manifest):
    if len(features) != len(set(features)) or not set(features).issubset(manifest["opportunity_features"]):
        raise ValueError("Feature list violates opportunity manifest")
    if set(features) & set(manifest["prohibited_model_inputs"]):
        raise ValueError("Prohibited model input")
    result = frame.loc[:, features].copy()
    numeric = [feature for feature in features if feature != "industry"]
    if result.isna().any().any() or not np.isfinite(result[numeric]).all().all():
        raise ValueError("Incomplete or invalid model input")
    result["industry"] = result.industry.astype(str)
    return result


def make_pipeline(family, features, parameters):
    numeric = [name for name in features if name != "industry"]
    numeric_transform = StandardScaler() if family == "logistic_regression" else "passthrough"
    transform = ColumnTransformer([
        ("numeric", numeric_transform, numeric),
        ("industry", OneHotEncoder(handle_unknown="ignore", sparse_output=False, drop=None), ["industry"]),
    ], remainder="drop", sparse_threshold=0)
    if family == "logistic_regression":
        # sklearn 1.9 expresses pure L2 using l1_ratio=0; penalty is deprecated.
        model = LogisticRegression(**parameters)
    elif family == "xgboost":
        model = XGBClassifier(**parameters)
    else:
        raise ValueError("Unknown model family")
    pipeline = Pipeline([("preprocess", transform), ("classifier", model)])
    pipeline.opportunity_features_ = list(features)
    return pipeline


def fit_pipeline(family, features, parameters, development, manifest, permitted_splits):
    if not set(permitted_splits).issubset({"train", "validation"}):
        raise ValueError("Historical evaluation data cannot be used for fitting")
    if development.empty or not development.split.isin(permitted_splits).all():
        raise ValueError("Fit rows are outside permitted development partitions")
    checked = filter_partition(development, permitted_splits)
    if len(checked) != len(development):
        raise ValueError("Ineligible development rows")
    X = model_matrix(checked, features, manifest)
    model = make_pipeline(family, features, parameters)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(X, checked[TARGET].astype(int))
    model.fit_audit_ = {"rows": len(checked), "splits": sorted(checked.split.unique().tolist()),
                        "last_target_date": str(checked.target_end_date.max().date()),
                        "first_decision_date": str(checked.decision_date.min().date()),
                        "last_decision_date": str(checked.decision_date.max().date()),
                        "feature_order": features,
                        "fit_data_sha256": hashlib.sha256(checked[["decision_date", *features, TARGET]].to_csv(index=False).encode()).hexdigest()}
    return model


def predict_matrix(model, X):
    """Reject extra columns before the pipeline sees them."""
    if list(X.columns) != model.opportunity_features_:
        raise ValueError("Prediction columns/order differ from model's feature contract")
    p = model.predict_proba(X)[:, 1]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid probabilities")
    return p


def rank_predictions(keys, probabilities, universe_size=49, k=5):
    ranked = keys[["decision_date", "industry"]].copy()
    ranked["predicted_probability"] = probabilities
    if ranked.duplicated(["decision_date", "industry"]).any():
        raise ValueError("Duplicate prediction keys")
    counts = ranked.groupby("decision_date").size()
    if not counts.eq(universe_size).all() or universe_size < k:
        raise ValueError("Every quarter needs the full universe")
    if not np.isfinite(ranked.predicted_probability).all() or not ranked.predicted_probability.between(0, 1).all():
        raise ValueError("Invalid probabilities")
    ranked = ranked.sort_values(["decision_date", "predicted_probability", "industry"], ascending=[True, False, True], kind="stable")
    ranked["predicted_rank"] = ranked.groupby("decision_date").cumcount() + 1
    ranked["selected"] = ranked.predicted_rank <= k
    return ranked.reset_index(drop=True)


def predict_panel(model, frame, manifest, model_id, universe_size=49):
    X = model_matrix(frame, model.opportunity_features_, manifest)
    probabilities = predict_matrix(model, X)
    ranked = rank_predictions(frame, probabilities, universe_size=universe_size)
    # Outcomes are attached only after prediction and ranking are finished.
    metadata = frame[["decision_date", "industry", TARGET, "future_excess_return_3m",
                      "future_industry_return_3m", "future_market_return_3m", "target_start_date", "target_end_date"]]
    predictions = ranked.merge(metadata, on=["decision_date", "industry"], validate="one_to_one")
    predictions.insert(2, "model_id", model_id)
    return predictions


def classification_metrics(predictions):
    y = predictions[TARGET].astype(int)
    p = predictions.predicted_probability.to_numpy(dtype=float)
    labels = (p >= .5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    quarterly = []
    for date, group in predictions.groupby("decision_date", sort=True):
        actual = group[TARGET].astype(int)
        auc = roc_auc_score(actual, group.predicted_probability) if actual.nunique() == 2 else np.nan
        defined_rank = group.predicted_probability.nunique() > 1 and group.future_excess_return_3m.nunique() > 1
        rho = float(spearmanr(group.predicted_probability, group.future_excess_return_3m).statistic) if defined_rank else np.nan
        chosen = group.loc[group.selected]
        if len(chosen) != 5:
            raise ValueError("Precision@5 requires exactly five selected observations")
        quarterly.append({"decision_date": date, "precision_at_5": float(chosen[TARGET].mean()),
                          "selected_hits": int(chosen[TARGET].sum()), "roc_auc": auc, "spearman": rho})
    quarters = pd.DataFrame(quarterly)
    metrics = {"observations": len(y), "quarters": len(quarters),
               "roc_auc": float(roc_auc_score(y, p)) if y.nunique() == 2 else np.nan,
               "accuracy": accuracy_score(y, labels), "balanced_accuracy": balanced_accuracy_score(y, labels),
               "precision": precision_score(y, labels, zero_division=0), "recall": recall_score(y, labels, zero_division=0),
               "f1": f1_score(y, labels, zero_division=0), "log_loss": log_loss(y, p, labels=[0, 1]),
               "brier_score": brier_score_loss(y, p), "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
               "mean_quarterly_precision_at_5": float(quarters.precision_at_5.mean()),
               "top5_hits": int(quarters.selected_hits.sum()), "mean_quarterly_roc_auc": float(quarters.roc_auc.mean()),
               "mean_quarterly_spearman": float(quarters.spearman.mean()),
               "undefined_quarterly_auc": int(quarters.roc_auc.isna().sum()),
               "undefined_quarterly_spearman": int(quarters.spearman.isna().sum())}
    return metrics, quarters


def predefined_experiment(manifest):
    candidates = []
    for group, features in manifest["future_ablation_experiments"].items():
        for C in [.01, .1, 1., 10.]:
            params = {"C": C, "l1_ratio": 0., "solver": "lbfgs", "max_iter": 5000,
                      "tol": 1e-6, "random_state": 42, "class_weight": None, "fit_intercept": True}
            candidates.append({"candidate_id": f"lr_{group}_C{C:g}", "model_family": "logistic_regression",
                               "feature_group": group, "features": features, "parameters": params})
        for depth, count, rate in itertools.product([2, 3], [100, 200], [.03, .05]):
            params = {"objective": "binary:logistic", "eval_metric": "logloss", "random_state": 42,
                      "max_depth": depth, "n_estimators": count, "learning_rate": rate,
                      "min_child_weight": 10, "subsample": .8, "colsample_bytree": .8, "reg_lambda": 5.,
                      "reg_alpha": 0., "gamma": 0., "scale_pos_weight": 1., "tree_method": "hist",
                      "device": "cpu", "n_jobs": 1, "max_bin": 256, "importance_type": "gain", "verbosity": 0}
            candidates.append({"candidate_id": f"xgb_{group}_d{depth}_n{count}_lr{rate}", "model_family": "xgboost",
                               "feature_group": group, "features": features, "parameters": params})
    return {"recorded_before_training_utc": utc_now(), "random_state": 42, "candidates": candidates,
            "candidate_count": len(candidates), "feature_manifest_sha256": sha256(MANIFEST_PATH),
            "input_sha256": {name: sha256(ROOT / "data/processed" / name) for name in
                             ["industry_ml_panel.csv", "industry_ml_quarterly.csv", "industry_returns_monthly.csv", "market_factors_monthly.csv"]},
            "package_versions": {name: importlib.metadata.version(name) for name in ["scikit-learn", "xgboost", "pandas", "numpy", "scipy", "joblib"]},
            "selection": "Maximize total top-5 hits over 20 quarters (equivalent to mean Precision@5); minimize validation log loss; finally ascending candidate_id for exact residual ties.",
            "preprocessing": {"logistic": "StandardScaler numeric; pure L2 (l1_ratio=0 in sklearn 1.9)", "xgboost": "numeric passthrough",
                              "industry": "OneHotEncoder(drop=None, handle_unknown=ignore, sparse_output=False); fitted only on permitted development rows"},
            "validation": "980 quarterly rows; monthly train only for candidate fitting",
            "final_fit": "14455 eligible monthly train+validation rows; freeze for all 44 evaluation quarters",
            "threshold": .5, "k": 5, "cost_bps": [0, 10, 25], "calibration_bins": 10,
            "permutation": {"repeats": 5, "random_state": 42, "model": "training-only validation-selected XGBoost",
                            "scheme": "Industry-varying raw features shuffled within each quarter; shared context values shuffled across whole quarters; no refitting",
                            "metrics": ["log_loss increase", "Precision@5 decrease"]},
            "worked_quarters": ["2015-03-31", "2020-03-31", "2025-12-31"]}


def select_winners(experiments):
    ordered = experiments.sort_values(["top5_hits", "log_loss", "candidate_id"], ascending=[False, True, True])
    return {family: ordered.loc[ordered.model_family == family, "candidate_id"].iloc[0] for family in FAMILIES}, ordered.candidate_id.iloc[0]


def permutation_importance(model, validation, manifest, repeats=5):
    features = model.opportunity_features_
    X = model_matrix(validation, features, manifest)
    base = predict_panel(model, validation, manifest, "xgboost")
    baseline, _ = classification_metrics(base)
    rng = np.random.default_rng(42)
    rows = []
    date_indices = list(validation.groupby("decision_date", sort=True).groups.values())
    for feature in features:
        losses, ranks = [], []
        for repeat in range(repeats):
            shuffled = X.copy()
            if feature in CONTEXT_FEATURES:
                values = np.array([X.loc[idx[0], feature] for idx in date_indices])
                replacement = rng.permutation(values)
                for idx, value in zip(date_indices, replacement):
                    shuffled.loc[idx, feature] = value
            else:
                for idx in date_indices:
                    shuffled.loc[idx, feature] = rng.permutation(X.loc[idx, feature].to_numpy())
            p = predict_matrix(model, shuffled)
            ranks_frame = rank_predictions(validation, p).merge(validation[["decision_date", "industry", TARGET, "future_excess_return_3m"]], on=["decision_date", "industry"])
            metrics, _ = classification_metrics(ranks_frame)
            losses.append(metrics["log_loss"] - baseline["log_loss"])
            ranks.append(baseline["mean_quarterly_precision_at_5"] - metrics["mean_quarterly_precision_at_5"])
        rows.append({"model_id": "xgboost", "stage": "train_only_validation", "feature": feature,
                     "kind": "validation_permutation", "importance": float(np.mean(losses)),
                     "std": float(np.std(losses, ddof=1)), "precision_at_5_decrease": float(np.mean(ranks)),
                     "repeats": repeats})
    return rows


def model_importance(model, family):
    transform = model.named_steps["preprocess"]
    names = transform.get_feature_names_out()
    classifier = model.named_steps["classifier"]
    values = classifier.coef_[0] if family == "logistic_regression" else classifier.feature_importances_
    rows = []
    for name, value in zip(names, values):
        is_industry = name.startswith("industry__")
        raw = "industry" if is_industry else name.removeprefix("numeric__")
        rows.append({"model_id": family, "stage": "final_train_validation", "feature": name, "raw_feature": raw,
                     "kind": "logistic_industry_coefficient" if is_industry and family == "logistic_regression" else
                             "logistic_numeric_coefficient" if family == "logistic_regression" else "xgboost_encoded_gain",
                     "importance": float(value)})
    if family == "logistic_regression":
        rows.append({"model_id": family, "stage": "final_train_validation", "feature": "intercept", "kind": "intercept", "importance": float(classifier.intercept_[0])})
    else:
        for name in model.opportunity_features_:
            total = sum(row["importance"] for row in rows if row["raw_feature"] == name)
            rows.append({"model_id": family, "stage": "final_train_validation", "feature": name, "raw_feature": name,
                         "kind": "xgboost_raw_aggregated_gain", "importance": total})
    return rows


def train_and_select():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "models").mkdir(exist_ok=True)
    manifest = load_manifest()
    config = predefined_experiment(manifest)
    write_json(OUT / "experiment_config.json", config)  # Before any fitting.
    monthly, quarterly = load_panel(), load_panel(quarterly=True)
    train = filter_partition(monthly, ["train"])
    validation = filter_partition(quarterly, ["validation"])
    assert len(train) == 11613 and len(validation) == 980
    rows, fitted, predictions = [], {}, {}
    for candidate in config["candidates"]:
        cid, family = candidate["candidate_id"], candidate["model_family"]
        model = fit_pipeline(family, candidate["features"], candidate["parameters"], train, manifest, ["train"])
        pred = predict_panel(model, validation, manifest, cid)
        metrics, _ = classification_metrics(pred)
        rows.append({"candidate_id": cid, "model_family": family, "feature_group": candidate["feature_group"],
                     "raw_feature_count": len(candidate["features"]), "parameters": json.dumps(candidate["parameters"], sort_keys=True), **metrics})
        fitted[cid], predictions[cid] = model, pred
        pd.DataFrame(rows).to_csv(OUT / "validation_experiments.csv", index=False)
        print(f"{cid}: validation P@5={metrics['mean_quarterly_precision_at_5']:.3f}, log loss={metrics['log_loss']:.6f}", flush=True)
    experiments = pd.DataFrame(rows)
    winners, preferred = select_winners(experiments)
    lookup = {c["candidate_id"]: c for c in config["candidates"]}
    selected = {"selected_before_evaluation_utc": utc_now(), "experiment_config_sha256": sha256(OUT / "experiment_config.json"),
                "selection_rule": config["selection"], "selected": {family: lookup[cid] for family, cid in winners.items()},
                "overall_preferred_candidate": preferred, "overall_preferred_family": lookup[preferred]["model_family"]}
    write_json(OUT / "selected_model_configs.json", selected)  # Lock before evaluation/refit.
    final_training = filter_partition(monthly, ["train", "validation"])
    assert len(final_training) == 14455
    importances = permutation_importance(fitted[winners["xgboost"]], validation, manifest)
    validation_predictions, metrics_rows, quarter_rows, model_audits = [], [], [], {}
    for family, cid in winners.items():
        candidate = lookup[cid]
        pred = predictions[cid].copy()
        pred["model_id"] = family
        validation_predictions.append(pred)
        metrics, per_quarter = classification_metrics(pred)
        metrics_rows.append({"partition": "validation", "model_id": family, "candidate_id": cid, "fit_stage": "train_only", **metrics})
        quarter_rows.append(per_quarter.assign(partition="validation", model_id=family))
        joblib.dump(fitted[cid], OUT / "models" / f"{family}_train_only.joblib")
        final = fit_pipeline(family, candidate["features"], candidate["parameters"], final_training, manifest, ["train", "validation"])
        destination = OUT / "models" / f"{family}.joblib"
        joblib.dump(final, destination)
        reloaded = joblib.load(destination)
        X = model_matrix(validation, candidate["features"], manifest)
        np.testing.assert_array_equal(predict_matrix(final, X), predict_matrix(reloaded, X))
        model_audits[family] = {**final.fit_audit_, "sha256": sha256(destination), "reload_predictions_identical": True,
                               "validation_fit": fitted[cid].fit_audit_,
                               "resolved_classifier_parameters": final.named_steps["classifier"].get_params()}
        importances.extend(model_importance(final, family))
    pd.concat(validation_predictions).to_csv(OUT / "validation_predictions.csv", index=False)
    pd.DataFrame(metrics_rows).to_csv(OUT / "classification_metrics.csv", index=False)
    pd.concat(quarter_rows).to_csv(OUT / "quarterly_classification_metrics.csv", index=False)
    pd.DataFrame(importances).to_csv(OUT / "feature_importance.csv", index=False)
    write_json(OUT / "model_provenance.json", {"frozen_utc": utc_now(), "models": model_audits,
                                               "selected_configs_sha256": sha256(OUT / "selected_model_configs.json")})
    print("Locked selection:", winners, "Overall preferred:", preferred, flush=True)


def evaluate_frozen():
    manifest = load_manifest()
    selected = json.loads((OUT / "selected_model_configs.json").read_text())
    provenance = json.loads((OUT / "model_provenance.json").read_text())
    config = json.loads((OUT / "experiment_config.json").read_text())
    assert provenance["selected_configs_sha256"] == sha256(OUT / "selected_model_configs.json")
    assert selected["experiment_config_sha256"] == sha256(OUT / "experiment_config.json")
    for name, expected in config["input_sha256"].items():
        assert sha256(ROOT / "data/processed" / name) == expected
    evaluation = filter_partition(load_panel(quarterly=True), ["historical_evaluation"])
    assert len(evaluation) == 2156 and evaluation.decision_date.nunique() == 44
    predictions, metrics_rows, quarter_rows = [], [], []
    for family in FAMILIES:
        path = OUT / "models" / f"{family}.joblib"
        assert sha256(path) == provenance["models"][family]["sha256"]
        model = joblib.load(path)
        pred = predict_panel(model, evaluation, manifest, family)
        predictions.append(pred)
        metrics, per_quarter = classification_metrics(pred)
        metrics_rows.append({"partition": "historical_evaluation", "model_id": family,
                             "candidate_id": selected["selected"][family]["candidate_id"], "fit_stage": "frozen_train_validation", **metrics})
        quarter_rows.append(per_quarter.assign(partition="historical_evaluation", model_id=family))
        print(family, metrics, flush=True)
    pd.concat(predictions).to_csv(OUT / "evaluation_predictions.csv", index=False)
    prior = pd.read_csv(OUT / "classification_metrics.csv").query("partition == 'validation'")
    pd.concat([prior, pd.DataFrame(metrics_rows)]).to_csv(OUT / "classification_metrics.csv", index=False)
    prior_quarters = pd.read_csv(OUT / "quarterly_classification_metrics.csv").query("partition == 'validation'")
    pd.concat([prior_quarters, *quarter_rows]).to_csv(OUT / "quarterly_classification_metrics.csv", index=False)
    write_json(OUT / "evaluation_audit.json", {"evaluated_utc": utc_now(), "selection_was_locked": True,
                                                "model_checksums_match": True, "rows_per_model": len(evaluation),
                                                "quarters": 44, "industry_predictions_per_quarter": 49,
                                                "selected_per_quarter": 5, "preferred_unchanged": selected["overall_preferred_candidate"]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "evaluate"], default="train")
    args = parser.parse_args()
    train_and_select() if args.stage == "train" else evaluate_frozen()
