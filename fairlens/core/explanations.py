from __future__ import annotations

from typing import Any


def generate_audit_explanation(baseline_metrics: dict[str, Any], mitigated_metrics: dict[str, Any] | None = None, thresholds: dict[str, float] | None = None) -> list[str]:
    """Return deterministic, data-driven explanation paragraphs for the audit."""
    thresholds = thresholds or {}
    explanations: list[str] = []

    dir_ratio = baseline_metrics.get("disparate_impact_ratio")
    if dir_ratio is not None:
        threshold = thresholds.get("disparate_impact_ratio", 0.8)
        if dir_ratio < threshold:
            explanations.append(
                f"The disparate impact ratio is {dir_ratio:.3f}, below the heuristic threshold of {threshold:.2f}. "
                "This indicates that the unprivileged group receives fewer positive outcomes relative to the privileged group."
            )
        else:
            explanations.append(
                f"The disparate impact ratio is {dir_ratio:.3f}, which is at or above the heuristic threshold of {threshold:.2f}. "
                "The model is closer to parity on this metric, though fairness still depends on the broader context and the selected protected attribute."
            )

    dpd = baseline_metrics.get("demographic_parity_difference")
    if dpd is not None:
        threshold = thresholds.get("demographic_parity_difference", 0.10)
        direction = "less" if dpd <= threshold else "greater"
        explanations.append(
            f"The demographic parity difference is {dpd:.3f}, which is {direction} than the configured threshold of {threshold:.2f}. "
            "This means the share of positive predictions differs across protected groups."
        )

    if mitigated_metrics is not None:
        improvement = baseline_metrics.get("demographic_parity_difference", 0.0) - mitigated_metrics.get("demographic_parity_difference", 0.0)
        if improvement > 0:
            explanations.append(
                f"The mitigation reduces the demographic parity gap by {improvement:.3f}. This improvement comes with a trade-off that should be evaluated against accuracy and recall."
            )
        else:
            explanations.append(
                "The mitigation did not improve the demographic parity gap in this run. It may still be useful if another fairness metric improved, but the result should not be interpreted as a universal fairness gain."
            )

    explanations.append(
        "Accuracy and fairness are related but distinct: a model can be highly accurate yet remain unfair if it systematically favors one group over another."
    )
    return explanations
