from __future__ import annotations

from typing import Any, Literal, cast

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.base import clone


THRESHOLD_FAIRNESS_CONSTRAINTS = {
    "demographic_parity": "Match selection rates across groups.",
    "equalized_odds": "Match true-positive and false-positive rates across groups.",
}


def calculate_reweighing_weights(y: pd.Series, protected: pd.Series) -> pd.Series:
    """Calculate Kamiran-Calders reweighing weights for observed group/outcome pairs."""
    if len(y) != len(protected):
        raise ValueError("Target and protected attribute must have the same number of rows.")
    if not y.index.equals(protected.index):
        raise ValueError("Target and protected attribute must have matching row indexes.")
    if y.empty:
        raise ValueError("Cannot calculate reweighing weights for an empty training set.")
    if y.isna().any() or protected.isna().any():
        raise ValueError("Target and protected attribute must not contain missing values.")

    y_values = y.astype(int)
    if set(y_values.unique()) != {0, 1}:
        raise ValueError("Reweighing requires both binary target outcomes (0 and 1) in the training set.")

    protected_values = protected.astype(str)
    if protected_values.nunique() < 2:
        raise ValueError("Reweighing requires at least two protected groups in the training set.")

    population = len(y_values)
    group_counts = protected_values.value_counts()
    outcome_counts = y_values.value_counts()
    joint_counts = pd.crosstab(protected_values, y_values)

    weights = []
    for group, outcome in zip(protected_values, y_values):
        joint_count = int(cast(int, joint_counts.loc[group, outcome]))
        weight = (group_counts[group] * outcome_counts[outcome]) / (population * joint_count)
        weights.append(float(weight))

    return pd.Series(weights, index=y.index, name="sample_weight")


def reweigh_samples(
    df: pd.DataFrame,
    target_column: str,
    protected_column: str,
    privileged_group: str,
    unprivileged_group: str,
) -> pd.Series:
    """Calculate reweighing weights from a dataset containing training rows only."""
    missing_columns = {target_column, protected_column}.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}.")

    groups = df[protected_column].astype(str)
    for group in (privileged_group, unprivileged_group):
        if group not in set(groups):
            raise ValueError(f"Protected group '{group}' is absent from the training data.")

    return calculate_reweighing_weights(df[target_column], groups)


def threshold_optimization(
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    protected_train: pd.Series,
    protected_test: pd.Series,
    privileged_group: str,
    unprivileged_group: str,
    fairness_constraint: str = "demographic_parity",
    random_state: int = 42,
    grid_size: int = 100,
) -> dict[str, Any]:
    """Fit Fairlearn's group-specific threshold postprocessor on training data only."""
    if fairness_constraint not in THRESHOLD_FAIRNESS_CONSTRAINTS:
        supported = ", ".join(THRESHOLD_FAIRNESS_CONSTRAINTS)
        raise ValueError(
            f"Unsupported fairness constraint '{fairness_constraint}'. Supported constraints: {supported}."
        )
    if len(X_train) != len(y_train) or len(X_train) != len(protected_train):
        raise ValueError("Training features, target, and protected attribute must have equal lengths.")
    if len(X_test) != len(protected_test):
        raise ValueError("Test features and protected attribute must have equal lengths.")
    if len(X_train) == 0 or len(X_test) == 0:
        raise ValueError("Threshold optimization requires non-empty training and test sets.")

    train_groups = protected_train.astype(str)
    test_groups = protected_test.astype(str)
    if not y_train.index.equals(protected_train.index):
        raise ValueError("Training target and protected attribute must have matching row indexes.")
    if set(pd.Series(y_train).astype(int).unique()) != {0, 1}:
        raise ValueError("Threshold optimization requires both binary target outcomes in the training set.")
    train_group_counts = train_groups.value_counts()
    insufficient_groups = train_group_counts[train_group_counts < 2].index.tolist()
    if insufficient_groups:
        raise ValueError(
            "Threshold optimization needs at least 2 training samples for each group; "
            f"insufficient groups: {', '.join(insufficient_groups)}."
        )
    unseen_test_groups = set(test_groups.unique()).difference(train_groups.unique())
    if unseen_test_groups:
        raise ValueError(
            "The held-out set contains protected groups absent from training: "
            f"{', '.join(sorted(unseen_test_groups))}."
        )
    for group in (privileged_group, unprivileged_group):
        if group not in train_group_counts:
            raise ValueError(f"Protected group '{group}' is absent from the training set.")
        if not (test_groups == group).any():
            raise ValueError(f"Protected group '{group}' is absent from the held-out test set.")

    class_sensitive_constraints = {"equalized_odds"}
    if fairness_constraint in class_sensitive_constraints:
        binary_y = pd.Series(y_train, index=y_train.index)
        for group in train_groups.unique():
            group_outcomes = set(binary_y[train_groups == group].astype(int).unique())
            if group_outcomes != {0, 1}:
                raise ValueError(
                    f"Constraint '{fairness_constraint}' needs both target outcomes in "
                    f"protected group '{group}' in the training set."
                )

    optimizer = ThresholdOptimizer(
        estimator=clone(estimator),
        constraints=cast(
            Literal[
                "demographic_parity",
                "equalized_odds",
            ],
            fairness_constraint,
        ),
        objective="balanced_accuracy_score",
        grid_size=grid_size,
        prefit=False,
        predict_method="predict_proba",
    )
    try:
        optimizer.fit(X_train, y_train, sensitive_features=train_groups)
        predictions = optimizer.predict(
            X_test,
            sensitive_features=test_groups,
            random_state=random_state,
        )
    except (ValueError, KeyError) as error:
        raise ValueError(f"Threshold optimization could not be fitted: {error}") from error

    fitted_estimator = optimizer.estimator_
    if not hasattr(fitted_estimator, "predict_proba"):
        raise ValueError("Threshold optimization requires a model that supports predict_proba.")
    scores = fitted_estimator.predict_proba(X_test)[:, 1]

    return {
        "optimizer": optimizer,
        "predictions": np.asarray(predictions, dtype=int),
        "scores": np.asarray(scores, dtype=float),
        "fairness_constraint": fairness_constraint,
        "objective": "balanced_accuracy_score",
    }


def explain_mitigation(method: str, fairness_constraint: str | None = None) -> str:
    """Describe mitigation mechanics and the expected trade-offs."""
    if method == "reweighing":
        return (
            "Reweighing changes the contribution of training examples using protected-group and "
            "outcome frequencies, then fits a separate weighted model. It does not edit the data, "
            "baseline model, or test labels. It can change accuracy, precision, and recall, and does "
            "not guarantee that any fairness metric will improve."
        )
    if method == "threshold_optimization":
        constraint_description = THRESHOLD_FAIRNESS_CONSTRAINTS.get(
            fairness_constraint or "demographic_parity",
            "the selected fairness criterion",
        )
        return (
            "Threshold optimization keeps a separately fitted baseline estimator's scores and "
            "post-processes them with group-specific thresholds learned on the training data. "
            f"The selected constraint is {fairness_constraint or 'demographic_parity'}: "
            f"{constraint_description} This differs from reweighing because it does not retrain "
            "with sample weights. It may change accuracy and error rates, and does not guarantee "
            "improved fairness on held-out data."
        )
    raise ValueError(f"Unknown mitigation method: {method}")
