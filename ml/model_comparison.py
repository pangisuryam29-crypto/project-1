"""Compare tuned classifiers and select using training-only CV performance."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def select_best_model(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Select by mean training-CV phishing ROC-AUC; test metrics are not consulted."""
    if not evaluations:
        raise ValueError("At least one evaluated model is required for comparison.")
    return sorted(
        evaluations,
        key=lambda item: (
            -float(item["cv_roc_auc_mean"]),
            str(item["model_key"]),
        ),
    )[0]


def save_model_comparison(
    evaluations: list[dict[str, Any]],
    output_dir: Path,
) -> dict[str, Any]:
    """Persist comparison table, selection metadata, and a CV-score plot."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best = select_best_model(evaluations)
    ordered = sorted(
        evaluations,
        key=lambda item: (
            -float(item["cv_roc_auc_mean"]),
            str(item["model_key"]),
        ),
    )
    comparison_csv = output_dir / "model_comparison.csv"
    comparison_json = output_dir / "model_comparison.json"
    comparison_plot = output_dir / "model_comparison.png"
    comparison_report = output_dir / "model_comparison.md"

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
    with comparison_csv.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(
            {column: result[column] for column in columns}
            for result in ordered
        )

    selection = {
        "selected_model_key": best["model_key"],
        "selected_model_name": best["model_name"],
        "selection_criterion": "highest mean 3-fold training CV ROC-AUC for phishing",
        "held_out_test_metrics_used_for_selection": False,
        "feature_schema_version": "url-only-v1",
    }
    comparison_json.write_text(
        json.dumps(
            {"selection": selection, "models": ordered},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    comparison_report.write_text(
        "\n".join(
            [
                "# Classical model comparison",
                "",
                f"- **Selected model:** {best['model_name']} (`{best['model_key']}`)",
                f"- **Selection criterion:** {selection['selection_criterion']}",
                "- **Held-out test metrics used for selection:** No",
                "- **Positive class:** phishing (label 0)",
                "",
                "| Model | CV ROC-AUC (mean ± std) | Test accuracy | Test precision (phishing) | Test recall (phishing) | Test F1 (phishing) | Test ROC-AUC (phishing) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
                *[
                    "| {model_name} | {cv_roc_auc_mean:.4f} ± {cv_roc_auc_std:.4f} | "
                    "{test_accuracy:.4f} | {test_precision_phishing:.4f} | "
                    "{test_recall_phishing:.4f} | {test_f1_phishing:.4f} | "
                    "{test_roc_auc_phishing:.4f} |".format(**result)
                    for result in ordered
                ],
                "",
                "The test metrics are reported for comparison only. The selected "
                "model is chosen solely using grouped cross-validation on training "
                "data; the held-out test partition is not used for model selection.",
                "",
            ]
        ),
        encoding="utf-8",
    )

    figure, axis = plt.subplots(figsize=(9, 5))
    names = [result["model_name"] for result in ordered]
    means = [float(result["cv_roc_auc_mean"]) for result in ordered]
    deviations = [float(result["cv_roc_auc_std"]) for result in ordered]
    bars = axis.bar(names, means, yerr=deviations, capsize=4, color="#4c78a8")
    bars[0].set_color("#f2a541")
    axis.set_ylim(0, 1)
    axis.set_ylabel("Mean training CV ROC-AUC (phishing)")
    axis.set_title("Classifier selection (test set not used)")
    axis.tick_params(axis="x", rotation=15)
    figure.tight_layout()
    figure.savefig(comparison_plot, dpi=150)
    plt.close(figure)

    return {
        **selection,
        "comparison_csv": comparison_csv,
        "comparison_json": comparison_json,
        "comparison_report": comparison_report,
        "comparison_plot": comparison_plot,
    }
