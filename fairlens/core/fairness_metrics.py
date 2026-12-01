from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_group_rates(y_true: pd.Series, y_pred: pd.Series, protected: pd.Series, privileged_group: str, unprivileged_group: str) -> dict[str, Any]:
    """Compute selection, TPR, and FPR by demographic group."""
    if not (len(y_true) == len(y_pred) == len(protected)):
        raise ValueError("True labels, predictions, and protected groups must have equal lengths.")
    if not (y_true.index.equals(y_pred.index) and y_true.index.equals(protected.index)):
        raise ValueError("True labels, predictions, and protected groups must have matching indexes.")

    groups = [privileged_group, unprivileged_group]
    records: dict[str, dict[str, Any]] = {}
    for group in groups:
        mask = protected.astype(str) == group
        group_true = y_true[mask].to_numpy()
        group_pred = y_pred[mask].to_numpy()

        positive_mask = group_true == 1
        negative_mask = group_true == 0
        selection_rate = float(np.mean(group_pred == 1)) if len(group_pred) else np.nan
        tpr = float(np.mean(group_pred[positive_mask] == 1)) if positive_mask.any() else np.nan
        fpr = float(np.mean(group_pred[negative_mask] == 1)) if negative_mask.any() else np.nan
        accuracy = float(np.mean(group_true == group_pred)) if len(group_pred) else np.nan

        records[group] = {
            "selection_rate": selection_rate,
            "true_positive_rate": tpr,
            "false_positive_rate": fpr,
            "accuracy": accuracy,
            "group_size": int(mask.sum()),
            "positive_support": int(positive_mask.sum()),
            "negative_support": int(negative_mask.sum()),
        }
    return records


def calculate_fairness_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    protected: pd.Series,
    privileged_group: str,
    unprivileged_group: str,
) -> dict[str, Any]:
    """Compute fairness metrics for the selected protected attribute and label distribution."""
    group_rates = compute_group_rates(y_true, y_pred, protected, privileged_group, unprivileged_group)

    priv_selection = group_rates[privileged_group]["selection_rate"]
    unpriv_selection = group_rates[unprivileged_group]["selection_rate"]
    priv_tpr = group_rates[privileged_group]["true_positive_rate"]
    unpriv_tpr = group_rates[unprivileged_group]["true_positive_rate"]
    priv_fpr = group_rates[privileged_group]["false_positive_rate"]
    unpriv_fpr = group_rates[unprivileged_group]["false_positive_rate"]

    demographic_parity_difference = (
        float(abs(unpriv_selection - priv_selection))
        if np.isfinite(unpriv_selection) and np.isfinite(priv_selection)
        else np.nan
    )
    disparate_impact_ratio = (
        float(unpriv_selection / priv_selection)
        if np.isfinite(priv_selection) and priv_selection > 0 and np.isfinite(unpriv_selection)
        else np.nan
    )
    equal_opportunity_difference = (
        float(abs(unpriv_tpr - priv_tpr))
        if np.isfinite(unpriv_tpr) and np.isfinite(priv_tpr)
        else np.nan
    )
    equalized_odds_difference = (
        float(max(abs(unpriv_tpr - priv_tpr), abs(unpriv_fpr - priv_fpr)))
        if all(np.isfinite(value) for value in (unpriv_tpr, priv_tpr, unpriv_fpr, priv_fpr))
        else np.nan
    )
    statistical_parity_ratio = disparate_impact_ratio

    undefined_reasons = {}
    if not np.isfinite(disparate_impact_ratio):
        if priv_selection == 0 and unpriv_selection == 0:
            reason = "Undefined because both groups have zero selection rates, so the denominator is zero."
        elif priv_selection == 0:
            reason = "Undefined because the privileged group selection rate is zero, so the denominator is zero."
        else:
            reason = "Undefined because a group selection rate is unavailable."
        undefined_reasons["disparate_impact_ratio"] = reason
    for group in (privileged_group, unprivileged_group):
        rates = group_rates[group]
        if not np.isfinite(rates["true_positive_rate"]):
            undefined_reasons[f"{group}.true_positive_rate"] = (
                "Undefined because the group has no positive target examples."
            )
        if not np.isfinite(rates["false_positive_rate"]):
            undefined_reasons[f"{group}.false_positive_rate"] = (
                "Undefined because the group has no negative target examples."
            )
    if not np.isfinite(equal_opportunity_difference):
        undefined_reasons["equal_opportunity_difference"] = (
            "Undefined because at least one group has no positive target examples."
        )
    if not np.isfinite(equalized_odds_difference):
        undefined_reasons["equalized_odds_difference"] = (
            "Undefined because at least one group lacks positive or negative target examples."
        )

    return {
        "group_rates": group_rates,
        "demographic_parity_difference": float(demographic_parity_difference),
        "disparate_impact_ratio": float(disparate_impact_ratio),
        "equal_opportunity_difference": float(equal_opportunity_difference),
        "equalized_odds_difference": float(equalized_odds_difference),
        "statistical_parity_ratio": float(statistical_parity_ratio),
        "selection_rates": {
            "privileged": float(priv_selection),
            "unprivileged": float(unpriv_selection),
        },
        "true_positive_rates": {
            "privileged": float(priv_tpr),
            "unprivileged": float(unpriv_tpr),
        },
        "false_positive_rates": {
            "privileged": float(priv_fpr),
            "unprivileged": float(unpriv_fpr),
        },
        "undefined_reasons": undefined_reasons,
    }


def fairness_status(metrics: dict[str, Any], thresholds: dict[str, float]) -> dict[str, Any]:
    """Evaluate every configured fairness criterion and explain the verdict."""
    criteria = {
        "disparate_impact_ratio": {
            "direction": "minimum",
            "threshold": thresholds.get("disparate_impact_ratio", 0.80),
        },
        "statistical_parity_ratio": {
            "direction": "minimum",
            "threshold": thresholds.get("statistical_parity_ratio", 0.80),
        },
        "demographic_parity_difference": {
            "direction": "maximum",
            "threshold": thresholds.get("demographic_parity_difference", 0.10),
        },
        "equal_opportunity_difference": {
            "direction": "maximum",
            "threshold": thresholds.get("equal_opportunity_difference", 0.10),
        },
        "equalized_odds_difference": {
            "direction": "maximum",
            "threshold": thresholds.get("equalized_odds_difference", 0.10),
        },
    }

    undefined_metrics = []
    failed_metrics = []
    reasons = []
    group_rates = metrics.get("group_rates", {})
    empty_groups = [
        group for group, rates in group_rates.items()
        if rates.get("group_size", 0) == 0
    ]
    insufficient_groups = [
        group for group, rates in group_rates.items()
        if rates.get("group_size", 0) > 0
        and (rates.get("positive_support", 0) == 0 or rates.get("negative_support", 0) == 0)
    ]

    for metric, criterion in criteria.items():
        value = metrics.get(metric, np.nan)
        if value is None or not np.isfinite(value):
            undefined_metrics.append(metric)
            reasons.append(
                f"{metric.replace('_', ' ').title()} is undefined and cannot be checked."
            )
            continue
        threshold = criterion["threshold"]
        passed = value >= threshold if criterion["direction"] == "minimum" else value <= threshold
        if not passed:
            failed_metrics.append(metric)
            comparator = "at least" if criterion["direction"] == "minimum" else "at most"
            reasons.append(
                f"{metric.replace('_', ' ').title()}={value:.3f} fails the configured "
                f"threshold (must be {comparator} {threshold:.3f})."
            )

    if empty_groups or insufficient_groups:
        status = "INSUFFICIENT DATA"
        if empty_groups:
            reasons.append(f"No held-out samples for protected group(s): {', '.join(empty_groups)}.")
        if insufficient_groups:
            reasons.append(
                "Missing positive or negative target examples for protected group(s): "
                f"{', '.join(insufficient_groups)}."
            )
    elif failed_metrics:
        status = "FAIL"
    elif undefined_metrics:
        status = "NEEDS REVIEW"
    else:
        status = "PASS"
        reasons.append("All configured fairness criteria satisfy their thresholds.")

    return {
        "status": status,
        "reasons": reasons,
        "failed_metrics": failed_metrics,
        "undefined_metrics": undefined_metrics,
        "criteria": criteria,
    }
