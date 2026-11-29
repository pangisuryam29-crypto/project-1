"""Metrics and comparison artifacts for the quantum and classical baselines."""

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
)

def evaluate_predictions(
    model_name: str,
    labels: Any,
    predictions: Any,
    phishing_scores: Any,
    fit_seconds: float,
    predict_seconds: float,
) -> dict[str, Any]:
    """Measure binary metrics with phishing label 0 as the positive class."""
    truth = np.asarray(labels, dtype="int8")
    predicted = np.asarray(predictions, dtype="int8")
    scores = np.asarray(phishing_scores, dtype="float64")
    if truth.ndim != 1 or predicted.shape != truth.shape or scores.shape != truth.shape:
        raise ValueError("Labels, predictions, and scores must be matching vectors.")
    if set(np.unique(truth)) != {0, 1}:
        raise ValueError("Evaluation labels must contain phishing=0 and legitimate=1.")
    phishing_truth = (truth == 0).astype("int8")
    phishing_predictions = (predicted == 0).astype("int8")
    return {
        "model_name": model_name,
        "test_records": int(len(truth)),
        "test_accuracy": float(accuracy_score(truth, predicted)),
        "test_precision_phishing": float(
            precision_score(phishing_truth, phishing_predictions, zero_division=0)
        ),
        "test_recall_phishing": float(
            recall_score(phishing_truth, phishing_predictions, zero_division=0)
        ),
        "test_f1_phishing": float(
            f1_score(phishing_truth, phishing_predictions, zero_division=0)
        ),
        "test_roc_auc_phishing": float(roc_auc_score(phishing_truth, scores)),
        "confusion_matrix": confusion_matrix(
            truth,
            predicted,
            labels=[0, 1],
        ).astype(int).tolist(),
        "fit_seconds": float(fit_seconds),
        "predict_seconds": float(predict_seconds),
    }


def save_quantum_evaluation(
    results: list[dict[str, Any]],
    output_dir: Path,
    metadata: dict[str, Any],
) -> dict[str, Path]:
    """Save reproducible run metadata, comparison metrics, and confusion plots."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "quantum_comparison.json"
    csv_path = output_dir / "quantum_comparison.csv"
    report_path = output_dir / "quantum_comparison.md"
    plot_path = output_dir / "quantum_confusion_matrices.png"

    json_path.write_text(
        json.dumps({"run": metadata, "models": results}, indent=2),
        encoding="utf-8",
    )
    columns = [
        "model_name",
        "test_records",
        "test_accuracy",
        "test_precision_phishing",
        "test_recall_phishing",
        "test_f1_phishing",
        "test_roc_auc_phishing",
        "fit_seconds",
        "predict_seconds",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows({column: result[column] for column in columns} for result in results)

    figure, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    axes_array = np.atleast_1d(axes)
    for axis, result in zip(axes_array, results):
        matrix = np.asarray(result["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues")
        axis.set_title(result["model_name"])
        axis.set_xticks([0, 1], ["Phishing", "Legitimate"])
        axis.set_yticks([0, 1], ["Phishing", "Legitimate"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("Actual")
        for row in range(2):
            for column in range(2):
                axis.text(column, row, str(matrix[row, column]), ha="center", va="center")
    figure.suptitle("Small domain-disjoint test sample (phishing = positive)")
    figure.tight_layout()
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    report_lines = [
        "# Small quantum-kernel experiment",
        "",
        f"- **Dataset:** {metadata['dataset']}",
        f"- **Feature schema:** {metadata['feature_schema_version']}",
        f"- **Selected features:** {', '.join(metadata['feature_names'])}",
        f"- **Training/test sample sizes:** {metadata['training_records']} / "
        f"{metadata['test_records']}",
        f"- **Qiskit / Qiskit ML:** {metadata['versions']['qiskit']} / "
        f"{metadata['versions']['qiskit-machine-learning']}",
        f"- **Local simulator:** {metadata['simulator']}",
        f"- **Kernel setup:** {metadata['feature_map']}; "
        f"{metadata['shots']} shots; seed {metadata['random_state']}",
        "- **Positive class:** phishing (label 0)",
        "",
        "| Model | Accuracy | Phishing precision | Phishing recall | Phishing F1 | Phishing ROC-AUC | Fit seconds | Predict seconds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in results:
        report_lines.append(
            "| {model_name} | {test_accuracy:.4f} | "
            "{test_precision_phishing:.4f} | {test_recall_phishing:.4f} | "
            "{test_f1_phishing:.4f} | {test_roc_auc_phishing:.4f} | "
            "{fit_seconds:.3f} | {predict_seconds:.3f} |".format(**result)
        )
    report_lines.extend(
        [
            "",
            "This deliberately small sample is for reproducible API and method "
            "comparison, not a statistically conclusive benchmark. Both models "
            "use the same domain-disjoint source split, selected features, and "
            "sampled rows. The kernel cost grows quadratically with training "
            "sample count; results do not demonstrate quantum advantage.",
            "",
        ]
    )
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    return {
        "json": json_path,
        "csv": csv_path,
        "report": report_path,
        "confusion_plot": plot_path,
    }
