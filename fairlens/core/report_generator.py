from __future__ import annotations

from datetime import datetime
from io import BytesIO
import math
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont


def _pdf_safe_text(value: Any) -> str:
    """Normalize punctuation unsupported by the embedded Vera font."""
    text = str(value)
    return text.replace("—", "-").replace("–", "-").replace("−", "-")


def _display_value(value: Any) -> str:
    if value is None:
        return "Not available"
    if isinstance(value, (float, np.floating)) and not math.isfinite(float(value)):
        return "Undefined (insufficient data or zero denominator)"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.4f}"
    return str(value)


def _make_table(rows: list[list[Any]], widths: list[int]) -> Table:
    escaped_rows = [
        [escape(str(value)) for value in row]
        for row in rows
    ]
    table = Table(escaped_rows, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2B6CB0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "FAIRLENS-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "FAIRLENS"),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EDF2F7")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return table


def _fairness_rows(fairness: dict[str, Any]) -> list[list[str]]:
    metric_names = [
        ("Disparate Impact Ratio", "disparate_impact_ratio"),
        ("Demographic Parity Difference", "demographic_parity_difference"),
        ("Equal Opportunity Difference", "equal_opportunity_difference"),
        ("Equalized Odds Difference", "equalized_odds_difference"),
        ("Statistical Parity Ratio", "statistical_parity_ratio"),
    ]
    return [["Fairness metric", "Value"]] + [
        [label, _display_value(fairness.get(key))]
        for label, key in metric_names
    ]


def _selection_chart(
    baseline_fairness: dict[str, Any],
    mitigation_results: list[dict[str, Any]],
) -> BytesIO | None:
    group_rates = baseline_fairness.get("group_rates", {})
    groups = list(group_rates)
    if not groups:
        return None

    labels = ["Baseline"] + [
        item.get("name", item.get("method", "Mitigation"))
        for item in mitigation_results
    ]
    x = np.arange(len(groups))
    width = 0.8 / len(labels)
    figure, axis = plt.subplots(figsize=(8, 3.8))
    for model_index, label in enumerate(labels):
        if model_index == 0:
            rates = [
                group_rates[group].get("selection_rate", np.nan)
                for group in groups
            ]
        else:
            result = mitigation_results[model_index - 1].get("fairness", {})
            result_rates = result.get("group_rates", {})
            rates = [
                result_rates.get(group, {}).get("selection_rate", np.nan)
                for group in groups
            ]
        axis.bar(x + (model_index - (len(labels) - 1) / 2) * width, rates, width, label=label)

    axis.set_xticks(x, groups)
    axis.set_ylim(0, 1)
    axis.set_ylabel("Selection rate")
    axis.set_title("Observed held-out selection rates by protected group")
    axis.legend(fontsize="small")
    figure.tight_layout()
    image = BytesIO()
    figure.savefig(image, format="png", dpi=150)
    plt.close(figure)
    image.seek(0)
    return image


def generate_pdf_report(report_data: dict, output_path: str | Path) -> str:
    """Generate an audit report from the supplied dataset and experiment results."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if "FAIRLENS" not in pdfmetrics.getRegisteredFontNames():
        font_dir = Path(reportlab.__file__).parent / "fonts"
        pdfmetrics.registerFont(TTFont("FAIRLENS", str(font_dir / "Vera.ttf")))
        pdfmetrics.registerFont(TTFont("FAIRLENS-Bold", str(font_dir / "VeraBd.ttf")))

    doc = SimpleDocTemplate(
        str(path),
        pagesize=letter,
        rightMargin=42,
        leftMargin=42,
        topMargin=42,
        bottomMargin=42,
    )
    styles = getSampleStyleSheet()
    for style_name in ("Title", "Heading1", "Heading2", "Heading3", "BodyText", "Normal"):
        styles[style_name].fontName = "FAIRLENS"
    styles["Title"].fontName = "FAIRLENS-Bold"
    for style_name in ("Heading1", "Heading2", "Heading3"):
        styles[style_name].fontName = "FAIRLENS-Bold"
    story: list[Any] = [
        Paragraph(escape(_pdf_safe_text(report_data.get("project_name", "FAIRLENS Audit"))), styles["Title"]),
        Paragraph(
            f"Generated: {escape(datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
            styles["BodyText"],
        ),
        Spacer(1, 12),
    ]

    dataset_kind = report_data.get("dataset_kind", "Not recorded")
    if dataset_kind == "uploaded":
        dataset_kind = "Uploaded CSV"
    elif dataset_kind == "synthetic":
        dataset_kind = "Synthetic demonstration data"
    elif dataset_kind == "uploaded-adult":
        dataset_kind = "Adult Income CSV"
    dataset_info = [
        ["Audit detail", "Value"],
        ["Dataset", report_data.get("dataset_name", "Not recorded")],
        ["Dataset type", dataset_kind],
        ["Rows / columns", f"{report_data.get('row_count', 'N/A')} / {report_data.get('column_count', 'N/A')}"],
        ["Rows excluded (missing target)", str(report_data.get("excluded_target_rows", 0))],
        ["Excluded target percentage", _display_value(report_data.get("excluded_target_percentage", 0.0)) + "%"],
        ["Rows excluded (missing protected attribute)", str(report_data.get("excluded_protected_rows", 0))],
        ["Total eligible rows", str(report_data.get("row_count", 0) - report_data.get("total_excluded_rows", 0))],
        ["Target", report_data.get("target_column", "N/A")],
        ["Positive outcome", report_data.get("positive_label", "N/A")],
        ["Protected attribute", report_data.get("protected_column", "N/A")],
        ["Privileged group", report_data.get("privileged_group", "N/A")],
        ["Unprivileged group", report_data.get("unprivileged_group", "N/A")],
        ["Baseline model", report_data.get("model_name", "N/A")],
        ["Random seed", str(report_data.get("random_seed", "N/A"))],
        ["Test split", f"{100.0 * float(report_data.get('test_size', 0.0)):.1f}% held out"],
        ["Feature columns", ", ".join(map(str, report_data.get("feature_columns", []))) or "N/A"],
        ["Preprocessing", escape(str(report_data.get("preprocessing_config", "Training-fitted pipeline")))],
    ]
    story.extend([_make_table(dataset_info, [205, 275]), Spacer(1, 14)])

    story.append(Paragraph("Baseline performance", styles["Heading2"]))
    baseline = report_data.get("baseline", {})
    performance_keys = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("ROC-AUC", "roc_auc"),
    ]
    story.append(
        _make_table(
            [["Metric", "Value"]]
            + [[label, _display_value(baseline.get(key))] for label, key in performance_keys],
            [240, 240],
        )
    )
    story.append(Spacer(1, 12))

    baseline_fairness = report_data.get("baseline_fairness", report_data.get("fairness", {}))
    story.append(Paragraph("Baseline fairness audit", styles["Heading2"]))
    story.append(_make_table(_fairness_rows(baseline_fairness), [240, 240]))
    baseline_verdict = report_data.get("baseline_verdict", {})
    story.append(Paragraph(f"Verdict: {escape(str(baseline_verdict.get('status', 'Not evaluated')))}", styles["BodyText"]))
    for reason in baseline_verdict.get("reasons", []):
        story.append(Paragraph(f"- {escape(str(reason))}", styles["BodyText"]))
    story.append(Spacer(1, 12))

    group_rates = baseline_fairness.get("group_rates", {})
    if group_rates:
        rate_rows = [["Group", "Samples", "Positives", "Negatives", "Selection", "TPR", "FPR", "Accuracy"]]
        for group, rates in group_rates.items():
            rate_rows.append(
                [
                    str(group),
                    _display_value(rates.get("group_size")),
                    _display_value(rates.get("positive_support")),
                    _display_value(rates.get("negative_support")),
                    _display_value(rates.get("selection_rate")),
                    _display_value(rates.get("true_positive_rate")),
                    _display_value(rates.get("false_positive_rate")),
                    _display_value(rates.get("accuracy")),
                ]
            )
        story.append(Paragraph("Baseline group-level results", styles["Heading2"]))
        story.append(_make_table(rate_rows, [74, 48, 48, 48, 55, 55, 55, 55]))
        story.append(Spacer(1, 12))

    undefined_reasons = baseline_fairness.get("undefined_reasons", {})
    if undefined_reasons:
        story.append(Paragraph("Undefined metric explanations", styles["Heading2"]))
        for metric, reason in undefined_reasons.items():
            story.append(
                Paragraph(
                    f"{escape(str(metric))}: {escape(str(reason))}",
                    styles["BodyText"],
                )
            )
        story.append(Spacer(1, 10))

    mitigation_results = report_data.get("mitigation_results", [])
    for mitigation in mitigation_results:
        story.append(PageBreak())
        name = mitigation.get("name", mitigation.get("method", "Mitigation"))
        story.append(Paragraph(f"Mitigation results: {escape(str(name))}", styles["Heading1"]))
        story.append(Paragraph(escape(str(mitigation.get("explanation", ""))), styles["BodyText"]))
        story.append(Spacer(1, 10))

        model_metrics = mitigation.get("metrics", {})
        mitigation_performance = [["Metric", "Baseline", "Mitigated"]]
        for label, key in performance_keys:
            mitigation_performance.append(
                [
                    label,
                    _display_value(baseline.get(key)),
                    _display_value(model_metrics.get(key)),
                ]
            )
        story.append(Paragraph("Predictive performance comparison", styles["Heading2"]))
        story.append(_make_table(mitigation_performance, [170, 155, 155]))
        story.append(Spacer(1, 10))

        fairness = mitigation.get("fairness", {})
        fairness_comparison = [["Fairness metric", "Baseline", "Mitigated"]]
        for row in _fairness_rows(baseline_fairness)[1:]:
            metric_label = row[0]
            key = {
                "Disparate Impact Ratio": "disparate_impact_ratio",
                "Demographic Parity Difference": "demographic_parity_difference",
                "Equal Opportunity Difference": "equal_opportunity_difference",
                "Equalized Odds Difference": "equalized_odds_difference",
                "Statistical Parity Ratio": "statistical_parity_ratio",
            }[metric_label]
            fairness_comparison.append(
                [
                    metric_label,
                    _display_value(baseline_fairness.get(key)),
                    _display_value(fairness.get(key)),
                ]
            )
        story.append(Paragraph("Fairness comparison", styles["Heading2"]))
        story.append(_make_table(fairness_comparison, [190, 145, 145]))
        verdict = mitigation.get("verdict", {})
        story.append(Paragraph(f"Mitigated verdict: {escape(str(verdict.get('status', 'Not evaluated')))}", styles["BodyText"]))
        for reason in verdict.get("reasons", []):
            story.append(Paragraph(f"- {escape(str(reason))}", styles["BodyText"]))

        mitigation_undefined = fairness.get("undefined_reasons", {})
        if mitigation_undefined:
            story.append(Paragraph("Undefined metric explanations", styles["Heading3"]))
            for metric, reason in mitigation_undefined.items():
                story.append(
                    Paragraph(
                        f"{escape(str(metric))}: {escape(str(reason))}",
                        styles["BodyText"],
                    )
                )

        if fairness.get("group_rates"):
            group_rows = [["Group", "Selection", "TPR", "FPR", "Accuracy"]]
            for group, rates in fairness["group_rates"].items():
                group_rows.append(
                    [
                        str(group),
                        _display_value(rates.get("selection_rate")),
                        _display_value(rates.get("true_positive_rate")),
                        _display_value(rates.get("false_positive_rate")),
                        _display_value(rates.get("accuracy")),
                    ]
                )
            story.append(Spacer(1, 10))
            story.append(Paragraph("Mitigated group-level results", styles["Heading2"]))
            story.append(_make_table(group_rows, [120, 90, 90, 90, 90]))

    chart = _selection_chart(baseline_fairness, mitigation_results)
    if chart is not None:
        story.append(PageBreak())
        story.append(Paragraph("Selection-rate visualization", styles["Heading1"]))
        story.append(
            Paragraph(
                "The chart shows observed held-out selection rates. It does not imply a causal or guaranteed fairness improvement.",
                styles["BodyText"],
            )
        )
        story.append(Spacer(1, 10))
        story.append(Image(chart, width=500, height=235))

    story.append(Spacer(1, 12))
    story.append(Paragraph("Methodology", styles["Heading2"]))
    story.append(
        Paragraph(
            escape(
                str(
                    report_data.get(
                        "methodology",
                        "The baseline and mitigation evaluations use the same held-out split. "
                        "Reweighing computes weights from training rows; threshold optimization "
                        "fits its postprocessor using training rows and protected attributes.",
                    )
                )
            ),
            styles["BodyText"],
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Limitations", styles["Heading2"]))
    story.append(
        Paragraph(
            escape(
                str(
                    report_data.get(
                        "limitations",
                        "Fairness metrics are dataset- and context-dependent. Undefined rates indicate "
                        "insufficient support or a zero denominator. Thresholds are heuristics, not "
                        "universal legal standards. This audit does not establish causality or prove "
                        "that a model is unbiased.",
                    )
                )
            ),
            styles["BodyText"],
        )
    )

    doc.build(story)
    return str(path)
