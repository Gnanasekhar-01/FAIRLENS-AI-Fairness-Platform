import numpy as np
import pandas as pd
import pytest

from fairlens.core.bias_mitigation import (
    THRESHOLD_FAIRNESS_CONSTRAINTS,
    calculate_reweighing_weights,
    threshold_optimization,
)
from fairlens.core.evaluation import evaluate_predictions
from fairlens.core.fairness_metrics import calculate_fairness_metrics
from fairlens.core.model_training import build_pipeline, fit_prepared_model
from fairlens.core.preprocessing import prepare_dataset
from fairlens.data.dataset_loader import generate_synthetic_dataset


def _prepared_data(n=600):
    df = generate_synthetic_dataset(n, random_state=11)
    prepared = prepare_dataset(
        df,
        target_column="income_high",
        protected_column="sex",
        positive_label=1,
        privileged_group="Male",
        unprivileged_group="Female",
        feature_columns=[
            "age",
            "education_level",
            "hours_per_week",
            "occupation",
            "marital_status",
        ],
        test_size=0.25,
        random_state=23,
    )
    return df, prepared


def test_reweighing_calculates_group_outcome_weights():
    y = pd.Series([1, 1, 0, 0, 1, 0])
    protected = pd.Series(["A", "A", "A", "B", "B", "B"])

    weights = calculate_reweighing_weights(y, protected)

    assert weights.index.equals(y.index)
    assert (weights > 0).all()
    assert weights.loc[0] == pytest.approx((3 * 3) / (6 * 2))
    assert weights.loc[4] == pytest.approx((3 * 3) / (6 * 1))


@pytest.mark.parametrize(
    ("y", "protected", "message"),
    [
        ([1, 1], ["A", "B"], "both binary target outcomes"),
        ([0, 1], ["A", "A"], "at least two protected groups"),
        ([0, None], ["A", "B"], "must not contain missing values"),
    ],
)
def test_reweighing_rejects_insufficient_training_data(y, protected, message):
    with pytest.raises(ValueError, match=message):
        calculate_reweighing_weights(pd.Series(y), pd.Series(protected))


@pytest.mark.parametrize(
    "model_name",
    ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"],
)
def test_all_supported_classifiers_fit_with_reweighing_weights(model_name):
    _, prepared = _prepared_data(n=360)
    weights = calculate_reweighing_weights(
        prepared["y_train"], prepared["protected_train"]
    )

    fitted = fit_prepared_model(
        prepared,
        model_name,
        random_state=23,
        sample_weight=weights,
    )

    assert len(fitted["y_pred"]) == len(prepared["y_test"])
    assert fitted["y_score"] is not None
    assert len(fitted["y_score"]) == len(prepared["y_test"])


def test_threshold_optimizer_uses_fairlearn_and_same_held_out_rows():
    _, prepared = _prepared_data()
    result = threshold_optimization(
        estimator=build_pipeline(prepared, "logistic_regression", random_state=23),
        X_train=prepared["X_train"],
        y_train=prepared["y_train"],
        X_test=prepared["X_test"],
        protected_train=prepared["protected_train"],
        protected_test=prepared["protected_test"],
        privileged_group="Male",
        unprivileged_group="Female",
        fairness_constraint="demographic_parity",
        random_state=23,
        grid_size=50,
    )

    assert result["fairness_constraint"] == "demographic_parity"
    assert result["optimizer"].constraints == "demographic_parity"
    assert len(result["predictions"]) == len(prepared["y_test"])
    assert len(result["scores"]) == len(prepared["y_test"])
    assert set(np.unique(result["predictions"])).issubset({0, 1})


def test_threshold_optimizer_supports_configured_fairness_constraints():
    assert "equalized_odds" in THRESHOLD_FAIRNESS_CONSTRAINTS
    _, prepared = _prepared_data()

    result = threshold_optimization(
        estimator=build_pipeline(prepared, "decision_tree", random_state=23),
        X_train=prepared["X_train"],
        y_train=prepared["y_train"],
        X_test=prepared["X_test"],
        protected_train=prepared["protected_train"],
        protected_test=prepared["protected_test"],
        privileged_group="Male",
        unprivileged_group="Female",
        fairness_constraint="equalized_odds",
        random_state=23,
        grid_size=50,
    )

    assert result["fairness_constraint"] == "equalized_odds"
    assert len(result["predictions"]) == len(prepared["y_test"])


def test_threshold_optimizer_rejects_unsupported_constraint():
    _, prepared = _prepared_data(n=100)

    with pytest.raises(ValueError, match="Unsupported fairness constraint"):
        threshold_optimization(
            estimator=build_pipeline(prepared, "logistic_regression"),
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
            X_test=prepared["X_test"],
            protected_train=prepared["protected_train"],
            protected_test=prepared["protected_test"],
            privileged_group="Male",
            unprivileged_group="Female",
            fairness_constraint="made_up_constraint",
        )


def test_threshold_optimizer_rejects_group_missing_test_observations():
    _, prepared = _prepared_data(n=100)
    protected_test = prepared["protected_test"].copy()
    protected_test[:] = "Male"

    with pytest.raises(ValueError, match="absent from the held-out test set"):
        threshold_optimization(
            estimator=build_pipeline(prepared, "logistic_regression"),
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
            X_test=prepared["X_test"],
            protected_train=prepared["protected_train"],
            protected_test=protected_test,
            privileged_group="Male",
            unprivileged_group="Female",
        )


def test_threshold_optimizer_rejects_singleton_training_group():
    _, prepared = _prepared_data(n=100)
    protected_train = prepared["protected_train"].copy()
    protected_train.iloc[0] = "Rare"

    with pytest.raises(ValueError, match="at least 2 training samples for each group"):
        threshold_optimization(
            estimator=build_pipeline(prepared, "logistic_regression"),
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
            X_test=prepared["X_test"],
            protected_train=protected_train,
            protected_test=prepared["protected_test"],
            privileged_group="Male",
            unprivileged_group="Female",
        )


def test_threshold_optimizer_rejects_missing_class_for_equalized_odds():
    _, prepared = _prepared_data(n=100)
    protected_train = prepared["protected_train"].copy()
    y_train = prepared["y_train"].copy()
    female_idx = protected_train[protected_train == "Female"].index
    y_train.loc[female_idx] = 1

    with pytest.raises(ValueError, match="needs both target outcomes"):
        threshold_optimization(
            estimator=build_pipeline(prepared, "logistic_regression"),
            X_train=prepared["X_train"],
            y_train=y_train,
            X_test=prepared["X_test"],
            protected_train=protected_train,
            protected_test=prepared["protected_test"],
            privileged_group="Male",
            unprivileged_group="Female",
            fairness_constraint="equalized_odds",
        )


def test_mitigation_preserves_baseline_and_test_split():
    from app import build_mitigation_state, compute_baseline_state

    df = generate_synthetic_dataset(500, random_state=18)
    original_df = df.copy(deep=True)
    config = {
        "target_column": "income_high",
        "protected_column": "sex",
        "positive_label": 1,
        "privileged_group": "Male",
        "unprivileged_group": "Female",
        "model_name": "logistic_regression",
        "test_size": 0.25,
        "random_state": 31,
    }
    baseline = compute_baseline_state(df, config)
    baseline_prediction = baseline["result"]["y_pred"].copy()
    baseline_metric_values = baseline["metrics"].copy()
    test_index = baseline["prepared"]["X_test"].index.copy()

    mitigation_scenarios = [
        ("reweighing", None),
        ("threshold_optimization", "demographic_parity"),
        ("threshold_optimization", "equalized_odds"),
    ]
    for method, fairness_constraint in mitigation_scenarios:
        mitigation_config = config.copy()
        if fairness_constraint:
            mitigation_config["fairness_constraint"] = fairness_constraint
        mitigated = build_mitigation_state(df, mitigation_config, baseline, method)

        assert baseline["prepared"]["X_test"].index.equals(test_index)
        assert np.array_equal(baseline["result"]["y_pred"], baseline_prediction)
        assert baseline["metrics"] == baseline_metric_values
        assert mitigated["y_pred"].index.equals(test_index)
        assert len(mitigated["y_pred"]) == len(test_index)
        assert "roc_auc" in mitigated["metrics"]
        assert "equalized_odds_difference" in mitigated["fairness"]
        assert mitigated["metrics"] == evaluate_predictions(
            baseline["prepared"]["y_test"].to_numpy(),
            mitigated["y_pred"].to_numpy(),
            mitigated["y_score"],
        )
        assert mitigated["fairness"] == calculate_fairness_metrics(
            baseline["prepared"]["y_test"],
            mitigated["y_pred"],
            baseline["prepared"]["protected_test"],
            "Male",
            "Female",
        )
        pd.testing.assert_frame_equal(df, original_df)
