"""Privacy-aware PDF report generation from persisted scan and evaluation data."""

from __future__ import annotations

import html
import io
import math
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from backend.app.database.models import ScanRecord

PROJECT_TITLE = (
    "Quantum-Assisted Phishing Website Detection Using Machine Learning"
)


def redact_url_for_report(submitted_url: str) -> str:
    """Keep the origin while omitting credentials, path, query, and fragment."""
    try:
        parsed = urlsplit(submitted_url)
        hostname = parsed.hostname
        if not parsed.scheme or not hostname:
            return "[URL redacted]"
        safe_hostname = (
            f"[{hostname}]"
            if ":" in hostname
            else hostname.encode("idna").decode("ascii")
        )
        port = parsed.port
    except (UnicodeError, ValueError):
        return "[URL redacted]"

    if port is not None:
        safe_hostname = f"{safe_hostname}:{port}"
    return f"{parsed.scheme}://{safe_hostname}/[path, query, and fragment omitted]"


def build_scan_report_pdf(
    scans: list[ScanRecord],
    evaluation: dict[str, Any] | None,
) -> bytes:
    """Create a PDF containing only saved scans and available evaluation metrics."""
    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=PROJECT_TITLE,
        author="Local phishing detection application",
    )
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontName="Helvetica-Bold",
            fontSize=15,
            leading=19,
            textColor=colors.HexColor("#12263a"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#12263a"),
            spaceBefore=8,
            spaceAfter=5,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportBody",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8,
            leading=11,
            spaceAfter=3,
        )
    )
    styles.add(
        ParagraphStyle(
            name="ReportSmall",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=7,
            leading=9,
        )
    )

    story: list[Any] = [
        Paragraph(PROJECT_TITLE, styles["ReportTitle"]),
        Paragraph(
            f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
            styles["ReportSmall"],
        ),
        Paragraph(
            "Report data comes from saved SQLite scans and saved model evaluations. "
            "URL credentials, paths, query strings, and fragments are omitted.",
            styles["ReportBody"],
        ),
        Spacer(1, 5),
        Paragraph("Saved model evaluation", styles["ReportHeading"]),
    ]
    _append_evaluation(story, evaluation, styles)

    for index, scan in enumerate(scans):
        if index:
            story.append(PageBreak())
        _append_scan(story, scan, styles)

    document.build(story)
    return buffer.getvalue()


def _append_scan(story: list[Any], scan: ScanRecord, styles: Any) -> None:
    result = scan.result
    risk = result.get("risk_indicator") or {}
    story.append(Paragraph(f"Scan #{scan.scan_id}", styles["ReportHeading"]))
    story.append(
        _table(
            [
                [
                    _cell("Timestamp", styles),
                    _cell(result.get("scan_timestamp", scan.created_at), styles),
                ],
                [
                    _cell("URL origin", styles),
                    _cell(
                        redact_url_for_report(
                            str(result.get("submitted_url", ""))
                        ),
                        styles,
                    ),
                ],
                [
                    _cell("Classification", styles),
                    _cell(result.get("classification", "unavailable"), styles),
                ],
                [
                    _cell("Rule-based risk", styles),
                    _cell(
                        f"{risk.get('category', 'unavailable')} "
                        f"({risk.get('score', 'unavailable')}/{risk.get('maximum', 100)})",
                        styles,
                    ),
                ],
            ],
            [34 * mm, 140 * mm],
        )
    )

    story.append(Paragraph("Model results", styles["ReportHeading"]))
    model_rows = [[
        _cell("Model", styles, header=True),
        _cell("Result", styles, header=True),
        _cell("Version", styles, header=True),
        _cell("Confidence status", styles, header=True),
    ]]
    for label, key in (
        ("Classical ML", "classical_ml_result"),
        ("Quantum ML", "quantum_ml_result"),
    ):
        model = result.get(key) or {}
        model_rows.append(
            [
                _cell(label, styles),
                _cell(model.get("classification") or "unavailable", styles),
                _cell(model.get("model_version") or "unavailable", styles),
                _cell(model.get("confidence_status") or "unavailable", styles),
            ]
        )
    story.append(
        _table(model_rows, [32 * mm, 30 * mm, 66 * mm, 46 * mm], header=True)
    )

    features = result.get("relevant_url_features") or {}
    story.append(Paragraph("Extracted URL features", styles["ReportHeading"]))
    feature_rows = [[
        _cell("Feature", styles, header=True),
        _cell("Value", styles, header=True),
    ]]
    feature_rows.extend(
        [_cell(name.replace("_", " "), styles), _cell(value, styles)]
        for name, value in sorted(features.items())
    )
    story.append(_table(feature_rows, [87 * mm, 87 * mm], header=True))

    explanation = result.get("explanation") or {}
    story.append(Paragraph("Feature explanation", styles["ReportHeading"]))
    story.append(_cell(explanation.get("summary") or "No explanation saved.", styles))
    for evidence in explanation.get("evidence") or []:
        story.append(_cell(f"- {evidence}", styles))
    limitations = explanation.get("limitations")
    if limitations:
        story.append(_cell(f"Limitations: {limitations}", styles))

    importances = explanation.get("classical_global_feature_importance") or []
    if importances:
        story.append(_cell("Global classical feature importance:", styles))
        for item in importances:
            story.append(
                _cell(
                    f"- {item.get('feature', 'unknown')}: "
                    f"{_format_metric(item.get('importance'))}",
                    styles,
                )
            )

    triggered_rules = risk.get("rules_triggered") or []
    if triggered_rules:
        story.append(Paragraph("Risk rules triggered", styles["ReportHeading"]))
        for rule in triggered_rules:
            story.append(
                _cell(
                    f"- {rule.get('description', rule.get('rule', 'Unknown rule'))} "
                    f"(+{rule.get('points', 0)})",
                    styles,
                )
            )


def _append_evaluation(
    story: list[Any],
    evaluation: dict[str, Any] | None,
    styles: Any,
) -> None:
    if evaluation is None:
        story.append(
            _cell(
                "No saved evaluation files were available; no evaluation metrics are included.",
                styles,
            )
        )
        return

    classical = evaluation.get("classical") or {}
    selection = classical.get("selection") or {}
    selected_name = selection.get("selected_model_name")
    criterion = selection.get("selection_criterion")
    if selected_name:
        story.append(_cell(f"Selected classical model: {selected_name}", styles))
    if criterion:
        story.append(_cell(f"Selection criterion: {criterion}", styles))

    models = list(classical.get("models") or [])
    quantum = evaluation.get("quantum") or {}
    models.extend(quantum.get("models") or [])
    rows = [[
        _cell("Model", styles, header=True),
        _cell("Accuracy", styles, header=True),
        _cell("Precision", styles, header=True),
        _cell("Recall", styles, header=True),
        _cell("F1", styles, header=True),
        _cell("ROC-AUC", styles, header=True),
    ]]
    for model in models:
        rows.append(
            [
                _cell(
                    model.get("model_name", model.get("model_key", "Unknown")),
                    styles,
                ),
                _cell(_format_metric(model.get("test_accuracy")), styles),
                _cell(_format_metric(model.get("test_precision_phishing")), styles),
                _cell(_format_metric(model.get("test_recall_phishing")), styles),
                _cell(_format_metric(model.get("test_f1_phishing")), styles),
                _cell(_format_metric(model.get("test_roc_auc_phishing")), styles),
            ]
        )
    if len(rows) == 1:
        story.append(_cell("No saved evaluation metrics were available.", styles))
        return
    story.append(
        _table(
            rows,
            [48 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm, 25 * mm],
            header=True,
        )
    )
    if quantum.get("available") is False:
        reason = quantum.get("reason", "unavailable")
        story.append(_cell(f"Quantum evaluation unavailable: {reason}.", styles))


def _table(
    rows: list[list[Any]],
    column_widths: list[float],
    header: bool = False,
) -> Table:
    table = Table(rows, colWidths=column_widths, repeatRows=1 if header else 0)
    commands: list[tuple[Any, ...]] = [
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]
    if header:
        commands.extend(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ]
        )
    table.setStyle(TableStyle(commands))
    return table


def _cell(value: Any, styles: Any, header: bool = False) -> Paragraph:
    text = _pdf_text(value)
    return Paragraph(
        html.escape(text, quote=True),
        styles["ReportSmall"] if header else styles["ReportBody"],
    )


def _pdf_text(value: Any) -> str:
    text = "".join(
        character
        for character in str(value)
        if ord(character) >= 32 or character in "\t\n\r"
    )
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _format_metric(value: Any) -> str:
    if isinstance(value, bool):
        return "unavailable"
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "unavailable"
    return f"{numeric:.4f}" if math.isfinite(numeric) else "unavailable"
