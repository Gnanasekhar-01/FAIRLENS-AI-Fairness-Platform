from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fairlens.utils.validation import ensure_binary_target, ensure_protected_groups, infer_feature_columns, validate_dataframe


def prepare_dataset(
    df: pd.DataFrame,
    target_column: str,
    protected_column: str,
    positive_label: str | int | None = None,
    privileged_group: str | None = None,
    unprivileged_group: str | None = None,
    feature_columns: list[str] | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Validate, split, and preprocess a dataset for fairness analysis."""
    validate_dataframe(df, target_column=target_column, protected_column=protected_column)

    if feature_columns is None:
        feature_columns = infer_feature_columns(df, target_column, protected_column)

    original_row_count = len(df)
    missing_target_rows = int(df[target_column].isna().sum())
    known_target_df = df.loc[df[target_column].notna()].copy()
    missing_protected_rows = int(known_target_df[protected_column].isna().sum())
    eligible_df = known_target_df.loc[known_target_df[protected_column].notna()].copy()
    if eligible_df.empty:
        raise ValueError(
            f"Target variable '{target_column}' has no known outcomes; no rows can be used for training or evaluation."
        )

    protected_values = eligible_df[protected_column].dropna().astype(str)
    privileged, unprivileged = ensure_protected_groups(protected_values, privileged_group, unprivileged_group)

    target_series = ensure_binary_target(eligible_df[target_column], positive_label=positive_label)
    eligible_df["__target_binary__"] = target_series
    eligible_df["__protected_group__"] = eligible_df[protected_column].astype(str)

    numeric_features = [col for col in feature_columns if pd.api.types.is_numeric_dtype(eligible_df[col])]
    categorical_features = [col for col in feature_columns if col not in numeric_features]

    preprocessor_steps = []
    if numeric_features:
        preprocessor_steps.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )
    if categorical_features:
        preprocessor_steps.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    if not preprocessor_steps:
        raise ValueError("Unable to find any usable feature columns for model training.")

    preprocessor = ColumnTransformer(transformers=preprocessor_steps, remainder="drop")

    X = eligible_df[feature_columns]
    y = eligible_df["__target_binary__"]
    protected = eligible_df["__protected_group__"].rename(protected_column)

    stratify = y if y.nunique() == 2 and len(y) >= 20 else None
    X_train, X_test, y_train, y_test, protected_train, protected_test = train_test_split(
        X,
        y,
        protected,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "protected_train": protected_train,
        "protected_test": protected_test,
        "preprocessor": preprocessor,
        "feature_columns": feature_columns,
        "privileged_group": privileged,
        "unprivileged_group": unprivileged,
        "positive_label": 1,
        "target_column": target_column,
        "protected_column": protected_column,
        "original_row_count": original_row_count,
        "eligible_row_count": int(len(eligible_df)),
        "excluded_target_rows": missing_target_rows,
        "excluded_target_percentage": (
            100.0 * missing_target_rows / original_row_count if original_row_count else 0.0
        ),
        "excluded_protected_rows": missing_protected_rows,
        "excluded_protected_percentage": (
            100.0 * missing_protected_rows / original_row_count if original_row_count else 0.0
        ),
        "total_excluded_rows": original_row_count - len(eligible_df),
    }
