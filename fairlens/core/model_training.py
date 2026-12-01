from __future__ import annotations

import inspect
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from fairlens.config import MODEL_OPTIONS
from fairlens.core.preprocessing import prepare_dataset


def get_model(model_name: str, random_state: int = 42) -> Any:
    """Return a scikit-learn classifier for the requested model name."""
    model_name_clean = model_name.lower().replace(" ", "_")
    if model_name_clean == "logistic_regression":
        return LogisticRegression(max_iter=500, random_state=random_state)
    if model_name_clean == "decision_tree":
        return DecisionTreeClassifier(random_state=random_state, max_depth=6)
    if model_name_clean == "random_forest":
        return RandomForestClassifier(random_state=random_state, n_estimators=300, max_depth=8)
    if model_name_clean == "gradient_boosting":
        return GradientBoostingClassifier(random_state=random_state)
    raise ValueError(f"Unsupported model: {model_name}")


def build_pipeline(prepared: dict[str, Any], model_name: str, random_state: int = 42) -> Pipeline:
    """Create an independent estimator pipeline using the prepared feature transformer."""
    preprocessor = clone(prepared["preprocessor"])
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("model", get_model(model_name, random_state=random_state)),
        ]
    )


def fit_prepared_model(
    prepared: dict[str, Any],
    model_name: str,
    random_state: int = 42,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """Fit and evaluate a fresh model on an existing prepared train/test split."""
    pipeline = build_pipeline(prepared, model_name, random_state)
    fit_parameters: dict[str, Any] = {}
    if sample_weight is not None:
        model_fit = inspect.signature(pipeline.named_steps["model"].fit)
        if "sample_weight" not in model_fit.parameters:
            raise ValueError(
                f"The selected model '{model_name}' does not support sample_weight."
            )
        if isinstance(sample_weight, pd.Series):
            weights = sample_weight.reindex(prepared["y_train"].index).to_numpy()
        else:
            weights = np.asarray(sample_weight)
        if len(weights) != len(prepared["y_train"]):
            raise ValueError("Sample weights must match the prepared training-set length.")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Sample weights must be finite and non-negative.")
        fit_parameters["model__sample_weight"] = weights

    pipeline.fit(prepared["X_train"], prepared["y_train"], **fit_parameters)
    y_pred = pipeline.predict(prepared["X_test"])
    y_score = None
    if hasattr(pipeline, "predict_proba"):
        y_score = pipeline.predict_proba(prepared["X_test"])[:, 1]

    return {"pipeline": pipeline, "y_pred": y_pred, "y_score": y_score}


def train_model(
    df: pd.DataFrame,
    target_column: str,
    protected_column: str,
    feature_columns: list[str] | None = None,
    model_name: str = "logistic_regression",
    positive_label: str | int | None = None,
    privileged_group: str | None = None,
    unprivileged_group: str | None = None,
    test_size: float = 0.25,
    random_state: int = 42,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> dict[str, Any]:
    """Train a model using the configured data, preprocessing, and optional sample weights."""
    prepared = prepare_dataset(
        df,
        target_column=target_column,
        protected_column=protected_column,
        positive_label=positive_label,
        privileged_group=privileged_group,
        unprivileged_group=unprivileged_group,
        feature_columns=feature_columns,
        test_size=test_size,
        random_state=random_state,
    )

    fitted = fit_prepared_model(
        prepared,
        model_name,
        random_state=random_state,
        sample_weight=sample_weight,
    )

    result = {
        **fitted,
        "model_name": MODEL_OPTIONS.get(model_name.lower().replace(" ", "_"), model_name),
        "prepared": prepared,
    }
    return result
