from __future__ import annotations

from typing import Any, Iterable

import pandas as pd


def validate_dataframe(df: pd.DataFrame, target_column: str | None = None, protected_column: str | None = None) -> None:
    """Raise ValueError for invalid dataset configuration."""
    if df is None or df.empty:
        raise ValueError("The dataset is empty. Please upload a valid CSV file or use the sample dataset.")

    if target_column and target_column not in df.columns:
        raise ValueError(f"Target variable '{target_column}' is not present in the dataset.")

    if protected_column and protected_column not in df.columns:
        raise ValueError(f"Protected attribute '{protected_column}' is not present in the dataset.")

    if target_column and df[target_column].isna().all():
        raise ValueError(
            f"Target variable '{target_column}' has no known outcomes; "
            "no rows can be used for training or evaluation."
        )

    if protected_column and df[protected_column].isna().all():
        raise ValueError(f"Protected attribute '{protected_column}' contains only missing values.")


def infer_feature_columns(df: pd.DataFrame, target_column: str, protected_column: str) -> list[str]:
    """Exclude target and protected columns, then sort feature columns by data type."""
    excluded = {target_column, protected_column}
    features = [column for column in df.columns if column not in excluded]
    if not features:
        raise ValueError("No feature columns remain after excluding the target and protected attribute.")
    return features


def ensure_binary_target(series: pd.Series, positive_label: str | int | None = None) -> pd.Series:
    """Convert target values to a binary integer code while preserving the outcome mapping."""
    if series.empty:
        raise ValueError("Target series is empty.")

    non_null = series.dropna()
    unique_values = list(pd.unique(non_null))
    if len(unique_values) < 2:
        raise ValueError("The target variable must contain at least two distinct values for binary classification.")
    if len(unique_values) > 2:
        raise ValueError("The target variable must be binary; multiclass targets are not supported in this fairness dashboard.")

    if positive_label is None:
        positive_label = unique_values[1]

    if positive_label not in unique_values:
        raise ValueError(f"Positive outcome '{positive_label}' is not present in the target values.")

    binary = series.copy()
    binary = binary.map({positive_label: 1, next(value for value in unique_values if value != positive_label): 0})
    return binary.astype(int)


def identify_privileged_group(series: pd.Series, privileged_group: str | None = None) -> str:
    """Select the privileged group as a requested value or as the most frequent group."""
    values = series.dropna().astype(str)
    if values.empty:
        raise ValueError("Protected attribute cannot be empty.")

    if privileged_group is not None:
        if privileged_group not in values.unique():
            raise ValueError(f"Privileged group '{privileged_group}' is not present in the protected attribute.")
        return str(privileged_group)

    counts = values.value_counts()
    return str(counts.index[0])


def ensure_protected_groups(series: pd.Series, privileged_group: str | None, unprivileged_group: str | None) -> tuple[str, str]:
    """Validate and return a privileged and unprivileged group for fairness analysis."""
    unique_groups = list(pd.unique(series.dropna().astype(str)))
    if len(unique_groups) < 2:
        raise ValueError("The protected attribute must include at least two groups for fairness evaluation.")

    if privileged_group is None:
        privileged_group = unique_groups[0]
    if unprivileged_group is None:
        unprivileged_group = next(group for group in unique_groups if group != privileged_group)

    if privileged_group not in unique_groups:
        raise ValueError(f"Privileged group '{privileged_group}' is not present in the protected attribute.")
    if unprivileged_group not in unique_groups:
        raise ValueError(f"Unprivileged group '{unprivileged_group}' is not present in the protected attribute.")

    return str(privileged_group), str(unprivileged_group)
