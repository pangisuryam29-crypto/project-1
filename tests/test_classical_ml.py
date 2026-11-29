import numpy as np
import pandas as pd
import pytest

from ml.classical_predict import (
    ModelCompatibilityError,
    validate_model_compatibility,
)
from ml.model_comparison import save_model_comparison, select_best_model
from ml.model_evaluation import evaluate_model, phishing_roc_auc_scorer
from ml.url_features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION


class _StaticProbabilityClassifier:
    classes_ = np.array([0, 1])
    n_features_in_ = len(FEATURE_NAMES)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.array([0, 1, 0, 1])

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        return np.array(
            [
                [0.9, 0.1],
                [0.1, 0.9],
                [0.8, 0.2],
                [0.2, 0.8],
            ]
        )


class _StaticDecisionClassifier:
    classes_ = np.array([0, 1])

    def decision_function(self, features: pd.DataFrame) -> np.ndarray:
        return np.array([-2.0, 2.0, -1.0, 1.0])


def _features() -> pd.DataFrame:
    return pd.DataFrame(
        np.zeros((4, len(FEATURE_NAMES))),
        columns=FEATURE_NAMES,
    )


def test_evaluation_metrics_use_phishing_as_the_positive_class() -> None:
    estimator = _StaticProbabilityClassifier()
    features = _features()
    labels = pd.Series([0, 1, 0, 1])

    result = evaluate_model(
        "test",
        "Test model",
        estimator,
        features,
        labels,
        cv_roc_auc_mean=0.8,
        cv_roc_auc_std=0.02,
    )

    assert result["test_precision_phishing"] == 1.0
    assert result["test_recall_phishing"] == 1.0
    assert result["test_f1_phishing"] == 1.0
    assert result["test_roc_auc_phishing"] == 1.0
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]


def test_svm_decision_score_direction_is_converted_to_phishing_positive() -> None:
    labels = pd.Series([0, 1, 0, 1])

    score = phishing_roc_auc_scorer(_StaticDecisionClassifier(), _features(), labels)

    assert score == 1.0


def test_model_selection_uses_training_cv_auc_not_test_metrics(
    tmp_path,
) -> None:
    results = [
        {
            "model_key": "lower_cv",
            "model_name": "Lower CV",
            "cv_roc_auc_mean": 0.80,
            "cv_roc_auc_std": 0.01,
            "test_accuracy": 1.0,
            "test_precision_phishing": 1.0,
            "test_recall_phishing": 1.0,
            "test_f1_phishing": 1.0,
            "test_roc_auc_phishing": 1.0,
        },
        {
            "model_key": "higher_cv",
            "model_name": "Higher CV",
            "cv_roc_auc_mean": 0.90,
            "cv_roc_auc_std": 0.02,
            "test_accuracy": 0.5,
            "test_precision_phishing": 0.5,
            "test_recall_phishing": 0.5,
            "test_f1_phishing": 0.5,
            "test_roc_auc_phishing": 0.5,
        },
    ]

    assert select_best_model(results)["model_key"] == "higher_cv"
    saved = save_model_comparison(results, tmp_path)
    assert saved["selected_model_key"] == "higher_cv"
    assert saved["held_out_test_metrics_used_for_selection"] is False
    assert saved["comparison_report"].is_file()


def test_model_loader_schema_validation_rejects_mismatches() -> None:
    estimator = _StaticProbabilityClassifier()
    metadata = {
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "feature_names": list(FEATURE_NAMES),
        "label_mapping": {"0": "phishing", "1": "legitimate"},
    }

    validate_model_compatibility(estimator, metadata)

    metadata["feature_names"] = list(reversed(FEATURE_NAMES))
    with pytest.raises(ModelCompatibilityError, match="columns or their order"):
        validate_model_compatibility(estimator, metadata)
