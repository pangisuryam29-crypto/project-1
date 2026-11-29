"""Tune, evaluate, and persist classical phishing classifiers."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.model_comparison import save_model_comparison
from ml.model_evaluation import (
    evaluate_model,
    phishing_roc_auc_scorer,
    save_evaluation_artifacts,
)
from ml.url_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "classical"
logger = logging.getLogger(__name__)

MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "linear_svm": "Support Vector Machine (linear)",
}


def _read_model_data(
    processed_dir: Path,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, np.ndarray]:
    train_path = processed_dir / "phiusiil_url_features_train.csv"
    test_path = processed_dir / "phiusiil_url_features_test.csv"
    train_groups_path = processed_dir / "phiusiil_url_features_train_groups.csv"
    test_groups_path = processed_dir / "phiusiil_url_features_test_groups.csv"
    config_path = processed_dir / "phiusiil_url_features_preprocessing.json"
    required_paths = (
        train_path,
        test_path,
        train_groups_path,
        test_groups_path,
        config_path,
    )
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "URL-only training data is incomplete. Run "
            "`python -m ml.url_features --dataset phiusiil` first. Missing: "
            + ", ".join(missing)
        )

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ValueError("Training data has an unsupported feature schema version.")
    if config.get("feature_columns") != list(FEATURE_NAMES):
        raise ValueError("Training metadata feature columns do not match the extractor.")

    expected_columns = [*FEATURE_NAMES, "label"]
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    if train.columns.tolist() != expected_columns or test.columns.tolist() != expected_columns:
        raise ValueError("Train/test CSV columns do not match the URL feature schema.")
    train_groups = pd.read_csv(train_groups_path)
    test_groups = pd.read_csv(test_groups_path)
    if (
        train_groups.columns.tolist() != ["group_id"]
        or test_groups.columns.tolist() != ["group_id"]
    ):
        raise ValueError("Group sidecars must contain exactly one group_id column.")
    if len(train) != len(train_groups) or len(test) != len(test_groups):
        raise ValueError("Group sidecar rows do not align with the data partitions.")
    train_group_ids = train_groups["group_id"].astype(str)
    test_group_ids = test_groups["group_id"].astype(str)
    if set(train_group_ids).intersection(test_group_ids):
        raise ValueError("Train/test partitions share a domain group.")
    if len(train) != int(config["train_records"]) or len(test) != int(
        config["test_records"]
    ):
        raise ValueError("Train/test CSV row counts do not match preprocessing metadata.")

    for split_name, dataset in (("train", train), ("test", test)):
        if dataset["label"].isna().any() or set(dataset["label"].unique()) != {0, 1}:
            raise ValueError(f"{split_name} data must contain both labels 0 and 1.")
        values = dataset.loc[:, list(FEATURE_NAMES)].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError(f"{split_name} features contain missing or infinite values.")

    return (
        train.loc[:, list(FEATURE_NAMES)],
        train["label"].astype("int8"),
        test.loc[:, list(FEATURE_NAMES)],
        test["label"].astype("int8"),
        train_group_ids.to_numpy(),
    )


def _model_searches(random_state: int) -> list[tuple[str, Any, dict[str, list[Any]]]]:
    return [
        (
            "logistic_regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1500, random_state=random_state),
                    ),
                ]
            ),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
        (
            "decision_tree",
            DecisionTreeClassifier(random_state=random_state),
            {
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 5],
            },
        ),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=-1,
            ),
            {
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 5],
            },
        ),
        (
            "linear_svm",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LinearSVC(
                            max_iter=10000,
                            random_state=random_state,
                            dual="auto",
                        ),
                    ),
                ]
            ),
            {"classifier__C": [0.1, 1.0, 10.0]},
        ),
    ]


def train_all_models(
    processed_dir: Path = DEFAULT_PROCESSED_DIR,
    model_dir: Path = DEFAULT_MODEL_DIR,
    random_state: int = 42,
    cv_splits: int = 3,
) -> dict[str, Any]:
    """Tune four models on grouped training folds and evaluate on one fixed test set."""
    if cv_splits < 2:
        raise ValueError("cv_splits must be at least 2.")
    processed_dir = Path(processed_dir)
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (
        x_train,
        y_train,
        x_test,
        y_test,
        train_groups,
    ) = _read_model_data(processed_dir)
    if len(np.unique(train_groups)) < cv_splits:
        raise ValueError(
            f"Need at least {cv_splits} distinct training groups for grouped CV."
        )

    splitter = StratifiedGroupKFold(
        n_splits=cv_splits,
        shuffle=True,
        random_state=random_state,
    )
    cv_partitions = list(splitter.split(x_train, y_train, groups=train_groups))
    for fold_number, (fit_indices, validation_indices) in enumerate(
        cv_partitions,
        start=1,
    ):
        fit_groups = set(train_groups[fit_indices])
        validation_groups = set(train_groups[validation_indices])
        if fit_groups.intersection(validation_groups):
            raise ValueError(f"Domain leakage detected in CV fold {fold_number}.")
        if set(y_train.iloc[validation_indices].unique()) != {0, 1}:
            raise ValueError(
                f"CV fold {fold_number} does not contain both target classes."
            )

    results: list[dict[str, Any]] = []
    estimators: dict[str, Any] = {}
    for model_key, estimator, parameter_grid in _model_searches(random_state):
        logger.info("Tuning %s using %d grouped CV folds", MODEL_NAMES[model_key], cv_splits)
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring=phishing_roc_auc_scorer,
            cv=cv_partitions,
            n_jobs=1,
            refit=True,
            error_score="raise",
            return_train_score=False,
        )
        search.fit(x_train, y_train)
        best_estimator = search.best_estimator_
        model_path = model_dir / f"{model_key}.joblib"
        metadata_path = model_dir / f"{model_key}.json"
        joblib.dump(best_estimator, model_path, compress=3)

        cv_std = float(search.cv_results_["std_test_score"][search.best_index_])
        evaluation = evaluate_model(
            model_key=model_key,
            model_name=MODEL_NAMES[model_key],
            estimator=best_estimator,
            features=x_test,
            labels=y_test,
            cv_roc_auc_mean=float(search.best_score_),
            cv_roc_auc_std=cv_std,
        )
        evaluation["best_parameters"] = search.best_params_
        evaluation["model_file"] = model_path.name
        metadata = {
            "model_key": model_key,
            "model_name": MODEL_NAMES[model_key],
            "model_file": model_path.name,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "label_mapping": {"0": "phishing", "1": "legitimate"},
            "positive_class": 0,
            "best_parameters": search.best_params_,
            "cv_roc_auc_mean": float(search.best_score_),
            "cv_roc_auc_std": cv_std,
            "cv_strategy": f"StratifiedGroupKFold(n_splits={cv_splits})",
            "random_state": random_state,
            "training_records": int(len(x_train)),
            "test_records": int(len(x_test)),
            "training_group_count": int(len(np.unique(train_groups))),
            "test_metrics": {
                key: value
                for key, value in evaluation.items()
                if key.startswith("test_")
                or key == "confusion_matrix"
            },
        }
        metadata_path.write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        results.append(evaluation)
        estimators[model_key] = best_estimator
        logger.info(
            "%s: CV ROC-AUC=%.4f (+/- %.4f), test ROC-AUC=%.4f",
            MODEL_NAMES[model_key],
            search.best_score_,
            cv_std,
            evaluation["test_roc_auc_phishing"],
        )

    evaluation_paths = save_evaluation_artifacts(
        evaluations=results,
        test_features=x_test,
        test_labels=y_test,
        estimators=estimators,
        output_dir=model_dir,
    )
    comparison = save_model_comparison(results, model_dir)
    run_metadata = {
        "dataset": "phiusiil",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "random_state": random_state,
        "cv_splits": cv_splits,
        "cv_strategy": "StratifiedGroupKFold",
        "selection_criterion": comparison["selection_criterion"],
        "selected_model_key": comparison["selected_model_key"],
        "training_records": int(len(x_train)),
        "test_records": int(len(x_test)),
        "positive_class": "phishing (label 0)",
        "metrics_file": evaluation_paths["metrics_json"].name,
        "comparison_report": comparison["comparison_report"].name,
    }
    (model_dir / "training_run.json").write_text(
        json.dumps(run_metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return {
        "models": results,
        "selected_model_key": comparison["selected_model_key"],
        "selected_model_name": comparison["selected_model_name"],
        "model_dir": model_dir,
        "comparison_report": comparison["comparison_report"],
        **evaluation_paths,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=DEFAULT_PROCESSED_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--cv-splits", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    result = train_all_models(
        processed_dir=args.processed_dir,
        model_dir=args.model_dir,
        random_state=args.random_state,
        cv_splits=args.cv_splits,
    )
    print(
        f"Selected model: {result['selected_model_name']} "
        f"({result['selected_model_key']}); "
        f"comparison report: {result['comparison_report']}"
    )


if __name__ == "__main__":
    main()
