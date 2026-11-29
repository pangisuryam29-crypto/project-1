"""Evaluation metrics and plots for binary phishing classifiers."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from ml.url_features import FEATURE_NAMES

PHISHING_LABEL = 0
LEGITIMATE_LABEL = 1


def _phishing_scores(estimator: Any, features: Any) -> np.ndarray:
    classes = list(estimator.classes_)
    if PHISHING_LABEL not in classes or LEGITIMATE_LABEL not in classes:
        raise ValueError("Classifier must be trained on both labels 0 and 1.")

    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(features)
        return np.asarray(probabilities)[:, classes.index(PHISHING_LABEL)]

    if hasattr(estimator, "decision_function"):
        decision = np.asarray(estimator.decision_function(features))
        if decision.ndim != 1:
            raise ValueError("Only binary classifier decision scores are supported.")
        # Binary decision scores are positive for classes_[1].
        return -decision if classes[1] == LEGITIMATE_LABEL else decision

    raise TypeError("Classifier must provide predict_proba or decision_function.")


def phishing_roc_auc_scorer(estimator: Any, features: Any, labels: Any) -> float:
    """Grid-search scorer with phishing (label 0) treated as the positive class."""
    truth = (np.asarray(labels) == PHISHING_LABEL).astype("int8")
    return float(roc_auc_score(truth, _phishing_scores(estimator, features)))


def evaluate_model(
    model_key: str,
    model_name: str,
    estimator: Any,
    features: Any,
    labels: Any,
    cv_roc_auc_mean: float,
    cv_roc_auc_std: float,
) -> dict[str, Any]:
    """Calculate held-out test metrics, treating phishing as the positive class."""
    truth = np.asarray(labels, dtype="int8")
    predictions = np.asarray(estimator.predict(features), dtype="int8")
    phishing_truth = (truth == PHISHING_LABEL).astype("int8")
    phishing_scores = _phishing_scores(estimator, features)
    matrix = confusion_matrix(
        truth,
        predictions,
        labels=[PHISHING_LABEL, LEGITIMATE_LABEL],
    )
    return {
        "model_key": model_key,
        "model_name": model_name,
        "cv_roc_auc_mean": float(cv_roc_auc_mean),
        "cv_roc_auc_std": float(cv_roc_auc_std),
        "test_accuracy": float(accuracy_score(truth, predictions)),
        "test_precision_phishing": float(
            precision_score(truth, predictions, pos_label=PHISHING_LABEL, zero_division=0)
        ),
        "test_recall_phishing": float(
            recall_score(truth, predictions, pos_label=PHISHING_LABEL, zero_division=0)
        ),
        "test_f1_phishing": float(
            f1_score(truth, predictions, pos_label=PHISHING_LABEL, zero_division=0)
        ),
        "test_roc_auc_phishing": float(
            roc_auc_score(phishing_truth, phishing_scores)
        ),
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def save_evaluation_artifacts(
    evaluations: list[dict[str, Any]],
    test_features: Any,
    test_labels: Any,
    estimators: dict[str, Any],
    output_dir: Path,
) -> dict[str, Path]:
    """Write metric tables and test-set ROC/confusion-matrix plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_json = output_dir / "model_metrics.json"
    metrics_csv = output_dir / "model_metrics.csv"
    confusion_plot = output_dir / "confusion_matrices.png"
    roc_plot = output_dir / "roc_curves.png"

    metrics_json.write_text(
        json.dumps(evaluations, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = [
        "model_key",
        "model_name",
        "cv_roc_auc_mean",
        "cv_roc_auc_std",
        "test_accuracy",
        "test_precision_phishing",
        "test_recall_phishing",
        "test_f1_phishing",
        "test_roc_auc_phishing",
    ]
    with metrics_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: result[column] for column in columns}
            for result in evaluations
        )

    figure, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, result in zip(axes.flat, evaluations):
        matrix = np.asarray(result["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(result["model_name"])
        axis.set_xticks([0, 1], ["Phishing", "Legitimate"])
        axis.set_yticks([0, 1], ["Phishing", "Legitimate"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(
                    column,
                    row,
                    str(matrix[row, column]),
                    ha="center",
                    va="center",
                    color="black",
                )
    figure.suptitle("Test-set confusion matrices (phishing = positive class)")
    figure.tight_layout()
    figure.savefig(confusion_plot, dpi=150)
    plt.close(figure)

    positive_labels = (np.asarray(test_labels) == PHISHING_LABEL).astype("int8")
    figure, axis = plt.subplots(figsize=(8, 7))
    for result in evaluations:
        estimator = estimators[result["model_key"]]
        scores = _phishing_scores(estimator, test_features)
        false_positive_rate, true_positive_rate, _ = roc_curve(
            positive_labels,
            scores,
        )
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=(
                f"{result['model_name']} "
                f"(AUC={result['test_roc_auc_phishing']:.3f})"
            ),
        )
    axis.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Test-set ROC curves (phishing = positive class)",
    )
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(roc_plot, dpi=150)
    plt.close(figure)

    return {
        "metrics_json": metrics_json,
        "metrics_csv": metrics_csv,
        "confusion_plot": confusion_plot,
        "roc_plot": roc_plot,
    }
