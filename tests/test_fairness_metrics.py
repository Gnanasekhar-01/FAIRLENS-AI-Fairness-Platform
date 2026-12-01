import pandas as pd
import numpy as np
import pytest

from fairlens.core.fairness_metrics import (
    calculate_fairness_metrics,
    compute_group_rates,
    fairness_status,
)


def test_calculate_fairness_metrics_for_simple_data():
    y_true = pd.Series([1, 1, 0, 0, 1, 0, 1, 0])
    y_pred = pd.Series([1, 1, 0, 0, 1, 0, 0, 1])
    protected = pd.Series(["Male", "Male", "Male", "Male", "Female", "Female", "Female", "Female"])

    metrics = calculate_fairness_metrics(y_true, y_pred, protected, "Male", "Female")

    assert "demographic_parity_difference" in metrics
    assert "disparate_impact_ratio" in metrics
    assert "equal_opportunity_difference" in metrics
    assert metrics["selection_rates"]["privileged"] >= 0
    assert metrics["selection_rates"]["unprivileged"] >= 0


THRESHOLDS = {
    "disparate_impact_ratio": 0.8,
    "demographic_parity_difference": 0.1,
    "equal_opportunity_difference": 0.1,
    "equalized_odds_difference": 0.1,
}


def _fairness_with_selection_rates(privileged_rate, unprivileged_rate):
    y_true = pd.Series([1, 1, 1, 1])
    groups = pd.Series(["Privileged", "Privileged", "Unprivileged", "Unprivileged"])
    predictions = pd.Series(
        [
            int(i < privileged_rate * 2)
            for i in range(2)
        ]
        + [
            int(i < unprivileged_rate * 2)
            for i in range(2)
        ]
    )
    return calculate_fairness_metrics(
        y_true,
        predictions,
        groups,
        "Privileged",
        "Unprivileged",
    )


@pytest.mark.parametrize(
    ("privileged_rate", "unprivileged_rate", "expected"),
    [
        (0.0, 0.0, np.nan),
        (0.0, 0.5, np.nan),
        (0.5, 0.0, 0.0),
        (0.5, 1.0, 2.0),
    ],
)
def test_disparate_impact_zero_rate_cases(privileged_rate, unprivileged_rate, expected):
    metrics = _fairness_with_selection_rates(privileged_rate, unprivileged_rate)

    if np.isnan(expected):
        assert np.isnan(metrics["disparate_impact_ratio"])
        assert "disparate_impact_ratio" in metrics["undefined_reasons"]
    else:
        assert metrics["disparate_impact_ratio"] == pytest.approx(expected)


def test_group_rates_return_nan_for_absent_positive_or_negative_classes():
    cases = [
        # Group B has no positive labels.
        ([1, 0, 0, 0], ["A", "A", "B", "B"], "B", "true_positive_rate"),
        # Group B has no negative labels.
        ([1, 0, 1, 1], ["A", "A", "B", "B"], "B", "false_positive_rate"),
        # A group with only positives has undefined FPR.
        ([1, 1, 0, 0], ["A", "A", "B", "B"], "A", "false_positive_rate"),
        # A group with only negatives has undefined TPR.
        ([1, 1, 0, 0], ["A", "A", "B", "B"], "B", "true_positive_rate"),
    ]
    for labels, group_values, group, metric in cases:
        y_true = pd.Series(labels)
        y_pred = pd.Series([1, 0, 1, 0])
        protected = pd.Series(group_values)

        rates = compute_group_rates(y_true, y_pred, protected, "A", "B")

        assert np.isnan(rates[group][metric])


def test_equalized_odds_is_undefined_when_any_group_class_is_absent():
    y_true = pd.Series([1, 0, 1, 1])
    y_pred = pd.Series([1, 0, 1, 0])
    protected = pd.Series(["A", "A", "B", "B"])

    metrics = calculate_fairness_metrics(y_true, y_pred, protected, "A", "B")

    assert np.isnan(metrics["equalized_odds_difference"])
    assert np.isfinite(metrics["equal_opportunity_difference"])
    assert "equalized_odds_difference" in metrics["undefined_reasons"]


def _fully_supported_metrics():
    y_true = pd.Series([1, 0, 1, 0, 1, 0, 1, 0])
    y_pred = pd.Series([1, 0, 1, 0, 1, 0, 1, 0])
    protected = pd.Series(["A"] * 4 + ["B"] * 4)
    return calculate_fairness_metrics(y_true, y_pred, protected, "A", "B")


def test_fairness_status_passes_only_when_all_criteria_pass():
    verdict = fairness_status(_fully_supported_metrics(), THRESHOLDS)

    assert verdict["status"] == "PASS"
    assert verdict["failed_metrics"] == []


def test_equalized_odds_threshold_is_included_in_fairness_verdict():
    metrics = _fully_supported_metrics()
    metrics["equalized_odds_difference"] = 0.25

    verdict = fairness_status(metrics, THRESHOLDS)

    assert verdict["status"] == "FAIL"
    assert verdict["failed_metrics"] == ["equalized_odds_difference"]
    assert any("Equalized Odds Difference" in reason for reason in verdict["reasons"])


def test_fairness_status_reports_multiple_failed_criteria():
    metrics = _fully_supported_metrics()
    metrics["disparate_impact_ratio"] = 0.3
    metrics["demographic_parity_difference"] = 0.5

    verdict = fairness_status(metrics, THRESHOLDS)

    assert verdict["status"] == "FAIL"
    assert verdict["failed_metrics"] == [
        "disparate_impact_ratio",
        "demographic_parity_difference",
    ]


def test_fairness_status_needs_review_when_required_metric_is_undefined():
    metrics = _fully_supported_metrics()
    metrics["disparate_impact_ratio"] = np.nan

    verdict = fairness_status(metrics, THRESHOLDS)

    assert verdict["status"] == "NEEDS REVIEW"
    assert "disparate_impact_ratio" in verdict["undefined_metrics"]
    assert verdict["reasons"]


def test_fairness_status_reports_insufficient_group_support():
    y_true = pd.Series([1, 1, 1, 1])
    y_pred = pd.Series([1, 1, 1, 1])
    protected = pd.Series(["A", "A", "B", "B"])
    metrics = calculate_fairness_metrics(y_true, y_pred, protected, "A", "B")

    verdict = fairness_status(metrics, THRESHOLDS)

    assert verdict["status"] == "INSUFFICIENT DATA"
    assert any("Missing positive or negative target examples" in reason for reason in verdict["reasons"])
