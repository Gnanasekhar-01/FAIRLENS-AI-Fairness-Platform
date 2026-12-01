from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from fairlens.config import DEFAULT_THRESHOLDS, ORIGINAL_TITLE, PROJECT_NAME
from fairlens.core.bias_mitigation import (
    THRESHOLD_FAIRNESS_CONSTRAINTS,
    calculate_reweighing_weights,
    explain_mitigation,
    threshold_optimization,
)
from fairlens.core.evaluation import evaluate_predictions
from fairlens.core.experiment_manager import (
    COMPARISON_METRICS,
    COMPARISON_TABLE_METRICS,
    EXPERIMENT_SLOTS,
    build_consolidated_comparison,
    build_experiment_records,
    experiment_records_dataframe,
    load_experiment_records,
    save_experiment_records,
)
from fairlens.core.explanations import generate_audit_explanation
from fairlens.core.fairness_metrics import calculate_fairness_metrics, fairness_status
from fairlens.core.model_training import build_pipeline, fit_prepared_model, train_model
from fairlens.core.report_generator import generate_pdf_report
from fairlens.core.statistical_tests import two_proportion_z_test
from fairlens.data.dataset_loader import generate_synthetic_dataset, load_dataset
from fairlens.utils.validation import infer_feature_columns
from fairlens.utils.exports import flatten_fairness_metrics
from fairlens.utils.visualizations import (
    plot_group_distribution,
    plot_metric_comparison,
    plot_mitigation_group_rates,
    plot_selection_rates,
    plot_tradeoff_chart,
)


st.set_page_config(page_title="FAIRLENS", page_icon="⚖️", layout="wide")


def initialize_session_state() -> None:
    default_state = {
        "dataset": None,
        "baseline_result": None,
        "mitigated_result": None,
        "selected_page": "Overview",
        "history_path": Path.cwd() / "audit_history.json",
        "dataset_fingerprint": None,
        "dataset_name": None,
        "dataset_kind": None,
        "mitigation_results": {},
        "experiment_db_path": Path.cwd() / "experiment_results.sqlite3",
    }
    for key, value in default_state.items():
        st.session_state.setdefault(key, value)


def ensure_dataset() -> pd.DataFrame:
    if st.session_state.dataset is None:
        st.session_state.dataset = generate_synthetic_dataset(n=1800, random_state=42)
        st.session_state.dataset_fingerprint = fingerprint_dataset(st.session_state.dataset)
        st.session_state.dataset_name = "Synthetic demonstration dataset"
        st.session_state.dataset_kind = "synthetic"
    return st.session_state.dataset


def fingerprint_dataset(df: pd.DataFrame) -> str:
    """Return a stable fingerprint for detecting uploaded dataset changes."""
    digest = hashlib.sha256()
    digest.update("|".join(map(str, df.columns)).encode("utf-8"))
    digest.update("|".join(map(str, df.dtypes)).encode("utf-8"))
    digest.update(
        np.asarray(pd.util.hash_pandas_object(df, index=True), dtype=np.uint64).tobytes()
    )
    return digest.hexdigest()


def invalidate_audit_results() -> None:
    """Discard results that no longer correspond to the current dataset or settings."""
    st.session_state.baseline_result = None
    st.session_state.mitigated_result = None
    st.session_state.mitigation_results = {}


def update_dataset_config(config: dict) -> bool:
    """Save current configuration and invalidate results if its values changed."""
    previous_config = st.session_state.get("dataset_config")
    changed = previous_config is not None and previous_config != config
    if changed:
        invalidate_audit_results()
    st.session_state.dataset_config = config
    return changed


def resolve_positive_label(series: pd.Series, selected_label: str | int) -> Any:
    """Resolve the UI's text selection to the target column's original value type."""
    for label in pd.unique(series.dropna()):
        if str(label) == str(selected_label):
            return label
    raise ValueError(f"Positive outcome '{selected_label}' is not present in the target column.")


def save_audit_history(record: dict) -> None:
    history_path = st.session_state.history_path
    history = []
    if history_path.exists():
        try:
            history = json.loads(history_path.read_text(encoding="utf-8"))
        except Exception:
            history = []
    history.append(record)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def load_audit_history() -> list[dict]:
    history_path = st.session_state.history_path
    if not history_path.exists():
        return []
    try:
        return json.loads(history_path.read_text(encoding="utf-8"))
    except Exception:
        return []


def dataset_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = pd.DataFrame(
        {
            "metric": ["Rows", "Columns", "Missing values", "Duplicate rows"],
            "value": [len(df), len(df.columns), int(df.isna().sum().sum()), int(df.duplicated().sum())],
        }
    )
    return summary


def to_dataframe_from_metrics(metrics: dict) -> pd.DataFrame:
    rows = []
    for key, value in metrics.items():
        rows.append({"metric": key, "value": value})
    return pd.DataFrame(rows)


def format_metric_value(value: Any, precision: int = 3) -> str:
    """Format undefined numeric values explicitly for the dashboard."""
    if value is None or pd.isna(value):
        return "N/A"
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):.{precision}f}"
    return str(value)


def flatten_model_audit(result: dict) -> dict[str, Any]:
    """Combine predictive and fairness metrics for comparison visualizations."""
    return {**result["metrics"], **{
        key: value
        for key, value in result["fairness"].items()
        if not isinstance(value, dict)
    }}


def build_comparison_table(baseline: dict, mitigated: dict) -> pd.DataFrame:
    """Build baseline/mitigated rows from calculated metric values."""
    baseline_values = flatten_model_audit(baseline)
    mitigated_values = flatten_model_audit(mitigated)
    metric_names = [
        ("Accuracy", "accuracy"),
        ("Precision", "precision"),
        ("Recall", "recall"),
        ("F1-score", "f1"),
        ("ROC-AUC", "roc_auc"),
        ("Disparate Impact", "disparate_impact_ratio"),
        ("Demographic Parity Difference", "demographic_parity_difference"),
        ("Equal Opportunity Difference", "equal_opportunity_difference"),
        ("Equalized Odds Difference", "equalized_odds_difference"),
    ]
    rows = []
    for label, key in metric_names:
        before = baseline_values.get(key)
        after = mitigated_values.get(key)
        rows.append(
            {
                "metric": label,
                "baseline": before,
                "mitigated": after,
                "change": after - before if before is not None and after is not None else None,
            }
        )
    return pd.DataFrame(rows)


def compute_baseline_state(df: pd.DataFrame, config: dict) -> dict:
    target = config["target_column"]
    protected = config["protected_column"]
    feature_columns = infer_feature_columns(df, target, protected)

    result = train_model(
        df=df,
        target_column=target,
        protected_column=protected,
        feature_columns=feature_columns,
        model_name=config.get("model_name", "logistic_regression"),
        positive_label=config.get("positive_label"),
        privileged_group=config.get("privileged_group"),
        unprivileged_group=config.get("unprivileged_group"),
        test_size=float(config.get("test_size", 0.25)),
        random_state=int(config.get("random_state", 42)),
    )
    prepared = result["prepared"]

    y_true = prepared["y_test"].copy()
    y_pred = pd.Series(result["y_pred"], index=y_true.index)
    protected_test = prepared["protected_test"].copy()
    metrics = evaluate_predictions(y_true.to_numpy(), y_pred.to_numpy(), result["y_score"])
    fairness = calculate_fairness_metrics(y_true, y_pred, protected_test, prepared["privileged_group"], prepared["unprivileged_group"])
    z_test = two_proportion_z_test(y_true, y_pred, protected_test, prepared["privileged_group"], prepared["unprivileged_group"])

    summary = {
        "dataset": df,
        "dataset_fingerprint": fingerprint_dataset(df),
        "dataset_name": st.session_state.get("dataset_name", "Dataset"),
        "dataset_kind": st.session_state.get("dataset_kind", "uploaded"),
        "result": result,
        "prepared": prepared,
        "metrics": metrics,
        "fairness": fairness,
        "verdict": fairness_status(fairness, DEFAULT_THRESHOLDS),
        "z_test": z_test,
        "config": config.copy(),
        "experiment_run_id": str(uuid4()),
    }
    return summary


def build_mitigation_state(df: pd.DataFrame, config: dict, baseline_summary: dict, method: str) -> dict:
    if fingerprint_dataset(df) != baseline_summary["dataset_fingerprint"]:
        raise ValueError("The dataset changed after baseline training. Train a new baseline before mitigation.")
    for key, value in baseline_summary["config"].items():
        if config.get(key) != value:
            raise ValueError(
                f"Configuration field '{key}' differs from baseline training. Train a new baseline first."
            )

    prepared = baseline_summary["prepared"]
    y_true = prepared["y_test"].copy()
    protected_test = prepared["protected_test"].copy()
    random_state = int(config.get("random_state", 42))

    if method == "reweighing":
        weights = calculate_reweighing_weights(
            prepared["y_train"],
            prepared["protected_train"],
        )
        fitted = fit_prepared_model(
            prepared,
            config["model_name"],
            random_state=random_state,
            sample_weight=weights,
        )
        y_pred = pd.Series(fitted["y_pred"], index=y_true.index)
        y_score = fitted["y_score"]
        model = fitted["pipeline"]
        extra = {"sample_weights": weights, "pipeline": model}
    elif method == "threshold_optimization":
        threshold_result = threshold_optimization(
            estimator=build_pipeline(prepared, config["model_name"], random_state),
            X_train=prepared["X_train"],
            y_train=prepared["y_train"],
            X_test=prepared["X_test"],
            protected_train=prepared["protected_train"],
            protected_test=protected_test,
            privileged_group=prepared["privileged_group"],
            unprivileged_group=prepared["unprivileged_group"],
            fairness_constraint=config.get("fairness_constraint", "demographic_parity"),
            random_state=random_state,
        )
        y_pred = pd.Series(threshold_result["predictions"], index=y_true.index)
        y_score = threshold_result["scores"]
        extra = {"optimizer": threshold_result["optimizer"]}
    else:
        raise ValueError(f"Unsupported mitigation method: {method}")

    metrics = evaluate_predictions(y_true.to_numpy(), y_pred.to_numpy(), y_score)
    fairness = calculate_fairness_metrics(y_true, y_pred, protected_test, prepared["privileged_group"], prepared["unprivileged_group"])
    return {
        "method": method,
        "y_pred": y_pred,
        "y_score": y_score,
        "metrics": metrics,
        "fairness": fairness,
        "config": config.copy(),
        **extra,
    }


def render_overview() -> None:
    st.title("Overview")
    st.subheader(PROJECT_NAME)
    st.caption(ORIGINAL_TITLE)
    st.write(
        "This platform audits binary classification models for fairness issues across demographic groups. It supports real CSV uploads and synthetic fallback data when no dataset is provided."
    )
    st.markdown(
        """
        - Upload or inspect a dataset
        - Train a baseline classifier
        - Measure fairness and statistical significance
        - Apply reweighing or threshold targeting
        - Download a PDF audit report and CSV exports
        """
    )
    if st.session_state.baseline_result is not None:
        metrics = st.session_state.baseline_result["metrics"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        col2.metric("Precision", f"{metrics['precision']:.3f}")
        col3.metric("Recall", f"{metrics['recall']:.3f}")
        col4.metric("F1", f"{metrics['f1']:.3f}")


def render_dataset_explorer() -> None:
    st.title("Dataset Explorer")
    adult_col, synthetic_col = st.columns(2)
    if adult_col.button("Load cleaned Adult Income dataset"):
        df = load_dataset(sample_name="adult")
        fingerprint = fingerprint_dataset(df)
        invalidate_audit_results()
        st.session_state.dataset = df
        st.session_state.dataset_fingerprint = fingerprint
        st.session_state.dataset_name = "adult_income_cleaned.csv"
        st.session_state.dataset_kind = "uploaded-adult"
    elif synthetic_col.button("Load synthetic demonstration dataset"):
        df = generate_synthetic_dataset(n=1800, random_state=42)
        fingerprint = fingerprint_dataset(df)
        invalidate_audit_results()
        st.session_state.dataset = df
        st.session_state.dataset_fingerprint = fingerprint
        st.session_state.dataset_name = "Synthetic demonstration dataset"
        st.session_state.dataset_kind = "synthetic"

    upload = st.file_uploader("Upload a CSV dataset", type=["csv"])
    if upload is not None:
        df = pd.read_csv(upload)
        fingerprint = fingerprint_dataset(df)
        if (
            st.session_state.dataset_fingerprint is not None
            and (
                fingerprint != st.session_state.dataset_fingerprint
                or upload.name != st.session_state.get("dataset_name")
                or st.session_state.get("dataset_kind") != "uploaded"
            )
        ):
            invalidate_audit_results()
        st.session_state.dataset = df
        st.session_state.dataset_fingerprint = fingerprint
        st.session_state.dataset_name = upload.name
        st.session_state.dataset_kind = "uploaded"
    else:
        df = st.session_state.dataset if st.session_state.dataset is not None else ensure_dataset()

    st.subheader("Dataset preview")
    st.dataframe(df.head(10), use_container_width=True)
    summary = dataset_summary(df)
    st.dataframe(summary, hide_index=True, use_container_width=True)

    st.subheader("Column overview")
    column_df = pd.DataFrame({"column": df.columns, "dtype": df.dtypes.astype(str).values})
    st.dataframe(column_df, use_container_width=True)

    missing = df.isna().sum().reset_index()
    missing.columns = ["column", "missing_values"]
    st.bar_chart(missing.set_index("column"), use_container_width=True)

    current_config = st.session_state.get("dataset_config", {})
    columns = list(df.columns)
    target_default = current_config.get("target_column", columns[-1])
    target_index = columns.index(target_default) if target_default in columns else len(columns) - 1
    target_col = st.selectbox("Target variable", columns, index=target_index)
    missing_target_count = int(df[target_col].isna().sum())
    if missing_target_count:
        missing_pct = 100.0 * missing_target_count / len(df)
        st.warning(
            f"{missing_target_count} rows ({missing_pct:.2f}%) have no target label. "
            "They will be excluded from model training and evaluation, not assigned an imputed outcome."
        )
    protected_options = [column for column in columns if column != target_col]
    protected_default = current_config.get(
        "protected_column",
        "sex" if "sex" in protected_options else protected_options[0],
    )
    protected_index = protected_options.index(protected_default) if protected_default in protected_options else 0
    protected_col = st.selectbox("Protected attribute", protected_options, index=protected_index)
    missing_protected_count = int(df[protected_col].isna().sum())
    if missing_protected_count:
        missing_pct = 100.0 * missing_protected_count / len(df)
        st.warning(
            f"{missing_protected_count} rows ({missing_pct:.2f}%) have no protected-attribute value. "
            "They will be excluded because they cannot be assigned consistently to an audited group."
        )
    target_values = list(df[target_col].dropna().unique())
    if len(target_values) != 2:
        st.error("Choose a binary target variable before configuring a fairness audit.")
        return
    positive_default = current_config.get("positive_label", target_values[-1])
    positive_label = st.selectbox(
        "Positive outcome label",
        [str(value) for value in target_values],
        index=next(
            (i for i, value in enumerate(target_values) if str(value) == str(positive_default)),
            1,
        ),
    )
    group_options = sorted(df[protected_col].dropna().astype(str).unique().tolist())
    if len(group_options) < 2:
        st.error("Choose a protected attribute containing at least two groups.")
        return
    privilege_default = current_config.get("privileged_group", group_options[0])
    privilege_index = group_options.index(privilege_default) if privilege_default in group_options else 0
    privilege_value = st.selectbox("Privileged group", group_options, index=privilege_index)
    unprivilege_options = [group for group in group_options if group != privilege_value]
    unprivilege_default = current_config.get("unprivileged_group", unprivilege_options[0])
    unprivilege_index = unprivilege_options.index(unprivilege_default) if unprivilege_default in unprivilege_options else 0
    unprivilege_value = st.selectbox("Unprivileged group", unprivilege_options, index=unprivilege_index)

    update_dataset_config({
        "target_column": target_col,
        "protected_column": protected_col,
        "positive_label": resolve_positive_label(df[target_col], positive_label),
        "privileged_group": privilege_value,
        "unprivileged_group": unprivilege_value,
        "test_size": float(current_config.get("test_size", 0.25)),
        "random_state": int(current_config.get("random_state", 42)),
        "model_name": current_config.get("model_name", "logistic_regression"),
    })


def render_model_training() -> None:
    st.title("Model Training")
    df = ensure_dataset()
    cfg = st.session_state.get("dataset_config") or {
        "target_column": "income_high",
        "protected_column": "sex",
        "positive_label": "1",
        "privileged_group": "Male",
        "unprivileged_group": "Female",
        "test_size": 0.25,
        "random_state": 42,
        "model_name": "logistic_regression",
    }
    columns = list(df.columns)
    target_default = cfg["target_column"]
    target_index = columns.index(target_default) if target_default in columns else len(columns) - 1
    target_column = st.selectbox("Target column", columns, index=target_index)
    protected_options = [column for column in columns if column != target_column]
    protected_column = st.selectbox("Protected attribute", protected_options, index=protected_options.index(cfg["protected_column"]) if cfg["protected_column"] in protected_options else 0)
    target_values = list(df[target_column].dropna().unique())
    if len(target_values) != 2:
        st.error("The selected target must contain exactly two outcome values.")
        return
    positive_options = [str(value) for value in target_values]
    positive_default = str(cfg.get("positive_label", positive_options[-1]))
    positive_label = st.selectbox(
        "Positive outcome",
        positive_options,
        index=positive_options.index(positive_default) if positive_default in positive_options else len(positive_options) - 1,
    )
    group_options = sorted(df[protected_column].dropna().astype(str).unique().tolist())
    if len(group_options) < 2:
        st.error("The selected protected attribute must contain at least two groups.")
        return
    privileged_default = cfg.get("privileged_group", group_options[0])
    privileged_group = st.selectbox("Privileged group", group_options, index=group_options.index(privileged_default) if privileged_default in group_options else 0)
    unprivileged_options = [group for group in group_options if group != privileged_group]
    unprivileged_default = cfg.get("unprivileged_group", unprivileged_options[0])
    unprivileged_group = st.selectbox("Unprivileged group", unprivileged_options, index=unprivileged_options.index(unprivileged_default) if unprivileged_default in unprivileged_options else 0)
    model_options = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting"]
    model_default = cfg.get("model_name", model_options[0])
    model_name = st.selectbox("Model", model_options, index=model_options.index(model_default) if model_default in model_options else 0)
    test_size = st.slider("Test size", 0.10, 0.40, float(cfg.get("test_size", 0.25)), step=0.05)
    random_state = st.number_input("Random seed", min_value=1, max_value=1000, value=int(cfg.get("random_state", 42)))

    cfg = {
        "target_column": target_column,
        "protected_column": protected_column,
        "positive_label": resolve_positive_label(df[target_column], positive_label),
        "privileged_group": privileged_group,
        "unprivileged_group": unprivileged_group,
        "model_name": model_name,
        "test_size": test_size,
        "random_state": random_state,
    }
    config_changed = update_dataset_config(cfg)
    if config_changed:
        st.info("Configuration changed. Previous audit results were cleared; train a new baseline.")

    if st.button("Train baseline model"):
        with st.spinner("Training and evaluating the model..."):
            baseline_summary = compute_baseline_state(df, cfg)
            st.session_state.baseline_result = baseline_summary
            st.session_state.mitigated_result = None
            st.session_state.mitigation_results = {}
            save_audit_history({
                "recorded_at": pd.Timestamp.now(tz="UTC").isoformat(),
                "experiment_type": "baseline",
                "dataset_name": baseline_summary["dataset_name"],
                "dataset_kind": baseline_summary["dataset_kind"],
                "protected_attribute": cfg["protected_column"],
                "privileged_group": baseline_summary["prepared"]["privileged_group"],
                "unprivileged_group": baseline_summary["prepared"]["unprivileged_group"],
                "model_name": baseline_summary["result"]["model_name"],
                "random_seed": cfg["random_state"],
                "dataset_fingerprint": baseline_summary["dataset_fingerprint"],
                "audit_verdict": baseline_summary["verdict"],
                "fairness_metrics": baseline_summary["fairness"],
                "performance_metrics": {
                    key: value
                    for key, value in baseline_summary["metrics"].items()
                    if key != "confusion_matrix"
                },
            })
            st.success("Model training complete.")
            excluded_rows = baseline_summary["prepared"]["excluded_target_rows"]
            if excluded_rows:
                st.warning(
                    f"Excluded {excluded_rows} rows ({baseline_summary['prepared']['excluded_target_percentage']:.2f}%) "
                    "because their target label was missing."
                )
            scalar_metrics = {
                key: value
                for key, value in baseline_summary["metrics"].items()
                if key != "confusion_matrix"
            }
            st.dataframe(
                pd.DataFrame(scalar_metrics.items(), columns=["metric", "value"])
            )

    if st.session_state.baseline_result is not None:
        metrics = st.session_state.baseline_result["metrics"]
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy", f"{metrics['accuracy']:.3f}")
        col2.metric("Precision", f"{metrics['precision']:.3f}")
        col3.metric("Recall", f"{metrics['recall']:.3f}")
        col4.metric("F1", f"{metrics['f1']:.3f}")

        cm = np.array(metrics["confusion_matrix"])
        st.write("Confusion matrix")
        st.dataframe(cm, use_container_width=True)


def render_fairness_audit() -> None:
    st.title("Fairness Audit")
    if st.session_state.baseline_result is None:
        st.warning("Train a model before reviewing fairness metrics.")
        return

    baseline = st.session_state.baseline_result
    fairness = baseline["fairness"]
    z_test = baseline["z_test"]

    st.subheader("KPI cards")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Accuracy", format_metric_value(baseline["metrics"]["accuracy"]))
    c2.metric("Disparate Impact", format_metric_value(fairness["disparate_impact_ratio"]))
    c3.metric("Demographic Parity Difference", format_metric_value(fairness["demographic_parity_difference"]))
    c4.metric("Equal Opportunity Difference", format_metric_value(fairness["equal_opportunity_difference"]))

    verdict = fairness_status(fairness, DEFAULT_THRESHOLDS)
    st.subheader(f"Overall fairness verdict: {verdict['status']}")
    for reason in verdict["reasons"]:
        st.write(f"- {reason}")
    if verdict["status"] == "INSUFFICIENT DATA":
        st.warning(
            "At least one selected group lacks test samples or positive/negative outcomes; "
            "group error-rate comparisons are not fully evaluable."
        )

    st.subheader("Audit results")
    metric_df = pd.DataFrame(
        [
            {"metric": "Demographic Parity Difference", "value": fairness["demographic_parity_difference"]},
            {"metric": "Disparate Impact Ratio", "value": fairness["disparate_impact_ratio"]},
            {"metric": "Equal Opportunity Difference", "value": fairness["equal_opportunity_difference"]},
            {"metric": "Equalized Odds Difference", "value": fairness["equalized_odds_difference"]},
            {"metric": "Statistical Parity Ratio", "value": fairness["statistical_parity_ratio"]},
        ]
    )
    st.dataframe(metric_df, use_container_width=True)

    st.subheader("Group-level rates")
    st.dataframe(pd.DataFrame.from_dict(fairness["group_rates"], orient="index"), use_container_width=True)
    if fairness["undefined_reasons"]:
        st.warning(
            "Some group rates are undefined. NaN values are not zero rates and are excluded from a PASS verdict."
        )
        for reason in fairness["undefined_reasons"].values():
            st.write(f"- {reason}")

    st.subheader("Statistical significance")
    if z_test["p_value"] is not None:
        st.write(f"p-value: {z_test['p_value']:.4f}")
        st.write(f"z-score: {z_test['z_score']:.4f}")
        significance = "significant" if z_test["p_value"] < 0.05 else "not statistically significant"
        st.write(f"The selection-rate difference is {significance} at the 0.05 level.")
    else:
        st.write(z_test["message"])

    st.subheader("Interpretation")
    explanation_lines = generate_audit_explanation(fairness, thresholds=DEFAULT_THRESHOLDS)
    for line in explanation_lines:
        st.write(line)

    st.subheader("Protected-group distribution")
    protected_column = baseline["prepared"]["protected_column"]
    protected_test = baseline["prepared"]["protected_test"]
    fig_dist = plot_group_distribution(
        protected_test.to_frame(name=protected_column),
        protected_column,
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.subheader("Selection-rate comparison")
    fig_rates = plot_selection_rates(fairness, baseline["prepared"]["privileged_group"], baseline["prepared"]["unprivileged_group"])
    st.plotly_chart(fig_rates, use_container_width=True)


def render_bias_mitigation() -> None:
    st.title("Bias Mitigation")
    if st.session_state.baseline_result is None:
        st.warning("Train a model before applying mitigation.")
        return

    baseline = st.session_state.baseline_result
    df = ensure_dataset()
    cfg = st.session_state.get("dataset_config")
    if cfg is None:
        st.error("Configure the dataset and train a baseline model before applying mitigation.")
        return
    method = st.selectbox(
        "Mitigation strategy",
        ["reweighing", "threshold_optimization"],
        format_func=lambda value: (
            "Reweighing (training-time sample weights)"
            if value == "reweighing"
            else "Threshold optimization (post-processing)"
        ),
    )
    fairness_constraint = None
    if method == "reweighing":
        st.info(explain_mitigation(method))
    else:
        constraint_options = list(THRESHOLD_FAIRNESS_CONSTRAINTS)
        fairness_constraint = st.selectbox(
            "Fairness constraint",
            constraint_options,
            format_func=lambda value: f"{value}: {THRESHOLD_FAIRNESS_CONSTRAINTS[value]}",
        )
        st.info(explain_mitigation(method, fairness_constraint))

    mitigation_key = (
        method
        if fairness_constraint is None
        else f"{method}:{fairness_constraint}"
    )
    if st.button("Apply mitigation"):
        with st.spinner("Applying mitigation and recalculating fairness metrics..."):
            mitigation_config = cfg.copy()
            if fairness_constraint is not None:
                mitigation_config["fairness_constraint"] = fairness_constraint
            try:
                mitigation_summary = build_mitigation_state(
                    df,
                    mitigation_config,
                    baseline,
                    method,
                )
            except ValueError as error:
                st.error(str(error))
            else:
                mitigation_summary["key"] = mitigation_key
                mitigation_summary["verdict"] = fairness_status(
                    mitigation_summary["fairness"],
                    DEFAULT_THRESHOLDS,
                )
                st.session_state.mitigation_results[mitigation_key] = mitigation_summary
                st.session_state.mitigated_result = mitigation_summary
                save_audit_history({
                    "recorded_at": pd.Timestamp.now(tz="UTC").isoformat(),
                    "experiment_type": mitigation_key,
                    "dataset_name": baseline["dataset_name"],
                    "dataset_kind": baseline["dataset_kind"],
                    "protected_attribute": cfg["protected_column"],
                    "privileged_group": baseline["prepared"]["privileged_group"],
                    "unprivileged_group": baseline["prepared"]["unprivileged_group"],
                    "model_name": baseline["result"]["model_name"],
                    "random_seed": cfg["random_state"],
                    "fairness_constraint": fairness_constraint,
                    "dataset_fingerprint": baseline["dataset_fingerprint"],
                    "audit_verdict": mitigation_summary["verdict"],
                    "fairness_metrics": mitigation_summary["fairness"],
                    "performance_metrics": {
                        key: value
                        for key, value in mitigation_summary["metrics"].items()
                        if key != "confusion_matrix"
                    },
                })
                st.success("Mitigation complete. Baseline results remain unchanged.")

    mitigated = st.session_state.mitigation_results.get(mitigation_key)
    if mitigated is not None:
        st.session_state.mitigated_result = mitigated
    if mitigated is None:
        if st.session_state.mitigation_results:
            st.info("This mitigation configuration has not been run yet.")
        return

    st.subheader(f"Results: {mitigated['method'].replace('_', ' ').title()}")
    st.dataframe(build_comparison_table(baseline, mitigated), use_container_width=True)
    baseline_values = flatten_model_audit(baseline)
    mitigated_values = flatten_model_audit(mitigated)
    st.plotly_chart(
        plot_metric_comparison(baseline_values, mitigated_values),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_mitigation_group_rates(baseline["fairness"], mitigated["fairness"]),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_tradeoff_chart(baseline_values, mitigated_values),
        use_container_width=True,
    )

    dpd_change = (
        mitigated["fairness"]["demographic_parity_difference"]
        - baseline["fairness"]["demographic_parity_difference"]
    )
    accuracy_change = mitigated["metrics"]["accuracy"] - baseline["metrics"]["accuracy"]
    if dpd_change < 0:
        st.write(f"The observed demographic parity difference decreased by {-dpd_change:.3f}.")
    elif dpd_change > 0:
        st.write(f"The observed demographic parity difference increased by {dpd_change:.3f}.")
    else:
        st.write("The observed demographic parity difference did not change.")
    st.write(f"Observed accuracy change: {accuracy_change:+.3f}.")
    st.caption(
        "These are held-out results, not guaranteed improvements. Interpret the fairness and performance metrics together."
    )
    st.write(f"Mitigated fairness verdict: {mitigated['verdict']['status']}")
    for reason in mitigated["verdict"]["reasons"]:
        st.write(f"- {reason}")


def render_model_comparison() -> None:
    st.title("Model Comparison")
    if st.session_state.baseline_result is None:
        st.warning("Train a baseline model to compare it against a mitigation strategy.")
        return

    baseline = st.session_state.baseline_result
    mitigated = st.session_state.get("mitigated_result")
    if mitigated is None:
        st.info("Apply a mitigation strategy to populate the before/after comparison views.")
        return

    baseline_values = flatten_model_audit(baseline)
    mitigated_values = flatten_model_audit(mitigated)
    st.dataframe(build_comparison_table(baseline, mitigated), use_container_width=True)
    st.plotly_chart(
        plot_metric_comparison(baseline_values, mitigated_values),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_mitigation_group_rates(baseline["fairness"], mitigated["fairness"]),
        use_container_width=True,
    )
    st.plotly_chart(
        plot_tradeoff_chart(baseline_values, mitigated_values),
        use_container_width=True,
    )


def render_audit_report() -> None:
    st.title("Audit Report")
    if st.session_state.baseline_result is None:
        st.warning("Train a baseline model before generating a report.")
        return

    baseline = st.session_state.baseline_result
    mitigation_results = list(st.session_state.get("mitigation_results", {}).values())
    prepared = baseline["prepared"]
    config = baseline["config"]
    report_data = {
        "project_name": PROJECT_NAME,
        "dataset_name": baseline["dataset_name"],
        "dataset_kind": baseline["dataset_kind"],
        "row_count": prepared["original_row_count"],
        "column_count": int(baseline["dataset"].shape[1]),
        "excluded_target_rows": prepared["excluded_target_rows"],
        "excluded_target_percentage": prepared["excluded_target_percentage"],
        "excluded_protected_rows": prepared["excluded_protected_rows"],
        "excluded_protected_percentage": prepared["excluded_protected_percentage"],
        "total_excluded_rows": prepared["total_excluded_rows"],
        "target_column": config["target_column"],
        "positive_label": config["positive_label"],
        "protected_column": config["protected_column"],
        "model_name": baseline["result"]["model_name"],
        "random_seed": config["random_state"],
        "test_size": config["test_size"],
        "feature_columns": prepared["feature_columns"],
        "preprocessing_config": {
            "numeric_imputation": "median",
            "numeric_scaling": "standard",
            "categorical_imputation": "most_frequent",
            "categorical_encoding": "one_hot",
            "one_hot_handle_unknown": "ignore",
            "fit_scope": "training split",
        },
        "privileged_group": prepared["privileged_group"],
        "unprivileged_group": prepared["unprivileged_group"],
        "baseline": baseline["metrics"],
        "baseline_fairness": baseline["fairness"],
        "baseline_verdict": baseline["verdict"],
        "mitigation_results": [
            {
                **result,
                "name": result["key"],
                "explanation": explain_mitigation(
                    result["method"],
                    result.get("config", {}).get("fairness_constraint"),
                ),
            }
            for result in mitigation_results
        ],
        "methodology": (
            "Rows without known target labels are excluded. Numeric and categorical feature "
            "imputation is fitted within each training pipeline. Rows without protected-group "
            "values are also excluded. The baseline and each mitigation "
            "use the same held-out split. Reweighing weights are calculated from the training split; "
            "Fairlearn threshold optimization uses training labels and protected attributes only."
        ),
    }

    output_path = Path.cwd() / "reports" / "fairlens_audit_report.pdf"
    if st.button("Generate PDF report"):
        path = generate_pdf_report(report_data, output_path)
        st.success(f"Report generated at {path}")
        with open(path, "rb") as report_file:
            st.download_button("Download PDF", report_file, file_name="fairlens_audit_report.pdf", mime="application/pdf")

    fairness_frames = []
    baseline_fairness_df = flatten_fairness_metrics(baseline["fairness"])
    baseline_fairness_df.insert(0, "experiment", "Baseline")
    fairness_frames.append(baseline_fairness_df)
    for result in mitigation_results:
        result_df = flatten_fairness_metrics(result["fairness"])
        result_df.insert(0, "experiment", result["key"])
        fairness_frames.append(result_df)
    fairness_df = pd.concat(fairness_frames, ignore_index=True)
    fairness_csv = fairness_df.to_csv(index=False, na_rep="NaN").encode("utf-8")
    st.download_button("Download fairness metrics CSV", fairness_csv, file_name="fairness_metrics.csv", mime="text/csv")

    comparison_frames = []
    if not mitigation_results:
        baseline_only = build_comparison_table(baseline, baseline)
        baseline_only["mitigated"] = np.nan
        baseline_only["change"] = np.nan
        baseline_only.insert(0, "experiment", "Baseline")
        comparison_frames.append(
            baseline_only
        )
    for result in mitigation_results:
        experiment_df = build_comparison_table(baseline, result)
        experiment_df.insert(0, "experiment", result["key"])
        comparison_frames.append(experiment_df)
    comparison_df = pd.concat(comparison_frames, ignore_index=True)
    st.download_button(
        "Download comparison CSV",
        comparison_df.to_csv(index=False, na_rep="NaN").encode("utf-8"),
        file_name="comparison_results.csv",
        mime="text/csv",
    )

    predictions_df = pd.DataFrame(
        {
            "actual": prepared["y_test"].to_numpy(),
            "baseline_prediction": baseline["result"]["y_pred"],
        },
        index=prepared["y_test"].index,
    )
    for result in mitigation_results:
        predictions_df[result["key"]] = result["y_pred"].reindex(prepared["y_test"].index)
    predictions_df = predictions_df.reset_index(names="row_index")
    st.download_button("Download mitigated predictions CSV", predictions_df.to_csv(index=False).encode("utf-8"), file_name="mitigated_predictions.csv", mime="text/csv")

    config_json = json.dumps(
        {
            "audit_configuration": config,
            "executed_mitigations": [
                {
                    "key": result["key"],
                    "method": result["method"],
                    "configuration": result.get("config", {}),
                }
                for result in mitigation_results
            ],
        },
        indent=2,
        default=str,
    )
    st.download_button("Download audit config JSON", config_json, file_name="audit_config.json", mime="application/json")


def render_audit_history() -> None:
    st.title("Audit History")
    history = load_audit_history()
    if not history:
        st.info("No local audit history is available yet.")
        return

    hist_df = pd.DataFrame(history)
    st.dataframe(hist_df, use_container_width=True)


def _render_experiment_metric_chart(
    comparison: pd.DataFrame,
    metric_key: str,
    metric_label: str,
) -> None:
    table_metric_label = next(
        label
        for key, label, _ in COMPARISON_TABLE_METRICS
        if key == metric_key
    )
    long_rows = []
    for _, row in comparison.iterrows():
        capture_label = (
            f"{row['dataset_name']} · seed {row['random_seed']} · "
            f"{str(row['capture_id'])[:8]}"
        )
        for experiment_type, experiment_label in EXPERIMENT_SLOTS.items():
            value = row.get(f"{experiment_label} {table_metric_label}")
            if isinstance(value, str) and value == "Not recorded":
                status = "Not recorded"
            elif isinstance(value, str) and value == "Not available":
                status = "Not available"
            elif (
                value is None
                or isinstance(value, str)
                and value == "Undefined"
                or not isinstance(value, str)
                and pd.isna(value)
            ):
                status = "Undefined"
            else:
                status = "Measured"
            long_rows.append(
                {
                    "comparison": capture_label,
                    "experiment": experiment_label,
                    "value": pd.to_numeric(value, errors="coerce"),
                    "status": status,
                    "verdict": row.get(f"{experiment_label} Verdict", "Not recorded"),
                    "dataset": row["dataset_name"],
                    "protected_attribute": row["protected_attribute"],
                    "random_seed": row["random_seed"],
                    "experiment_type": experiment_type,
                }
            )

    chart_data = pd.DataFrame(long_rows)
    if chart_data.empty or chart_data["value"].notna().sum() == 0:
        st.info(f"No measured {metric_label.lower()} values are available to chart.")
        return
    missing_count = int(chart_data["status"].eq("Undefined").sum())
    not_recorded_count = int(chart_data["status"].eq("Not recorded").sum())
    unavailable_count = int(chart_data["status"].eq("Not available").sum())
    if missing_count or not_recorded_count or unavailable_count:
        st.warning(
            f"{missing_count} recorded values are undefined; "
            f"{unavailable_count} values are not available; "
            f"{not_recorded_count} experiment slots have not been recorded. "
            "Neither is plotted as a measured value."
        )
    figure = px.bar(
        chart_data,
        x="comparison",
        y="value",
        color="experiment",
        barmode="group",
        hover_data=[
            "dataset",
            "protected_attribute",
            "random_seed",
            "verdict",
            "status",
        ],
        labels={"comparison": "Recorded experiment set", "value": metric_label},
        title=f"{metric_label} across recorded experiments",
    )
    st.plotly_chart(figure, use_container_width=True)


def render_experimental_results_manager() -> None:
    st.title("Experimental Results Manager")
    st.write(
        "This page compares saved, measured experiment results. Records are append-only; "
        "recording a run again creates a separate snapshot and never replaces an earlier one."
    )
    baseline = st.session_state.get("baseline_result")
    mitigation_results = list(
        st.session_state.get("mitigation_results", {}).values()
    )
    if baseline is None:
        st.info(
            "No experiment is currently loaded in this session. Use Model Training to "
            "train a baseline, then Bias Mitigation to run the desired methods. Return here "
            "to record those actual results."
        )
    else:
        st.caption(
            f"Current session: {baseline['dataset_name']} · "
            f"{baseline['config']['protected_column']} · "
            f"{baseline['result']['model_name']} · seed "
            f"{baseline['config'].get('random_state', 42)} · "
            f"{1 + len(mitigation_results)} completed result(s)"
        )
    if st.button("Record current baseline and completed mitigations", disabled=baseline is None):
        new_records = build_experiment_records(baseline, mitigation_results)
        saved = save_experiment_records(
            new_records,
            st.session_state.experiment_db_path,
        )
        st.success(
            f"Added {saved} immutable experiment record(s) to the local results store."
        )

    records = load_experiment_records(st.session_state.experiment_db_path)
    if not records:
        st.warning(
            "No historical experiment records are available in this local store. "
            "No results are estimated or filled in."
        )

    sex_comparison = build_consolidated_comparison(records, "sex")
    race_comparison = build_consolidated_comparison(records, "race")
    for attribute, comparison in (
        ("Sex", sex_comparison),
        ("Race", race_comparison),
    ):
        st.subheader(f"{attribute}-based experiments")
        if comparison.empty:
            st.info(
                f"No {attribute.lower()}-based experiment records are saved. "
                "The table is intentionally empty until those experiments are run and recorded."
            )
        else:
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            chart_tabs = st.tabs([label for _, label in COMPARISON_METRICS])
            for tab, (metric_key, metric_label) in zip(chart_tabs, COMPARISON_METRICS):
                with tab:
                    _render_experiment_metric_chart(
                        comparison,
                        metric_key,
                        metric_label,
                    )

    consolidated_exports = [
        comparison
        for comparison in (sex_comparison, race_comparison)
        if not comparison.empty
    ]
    consolidated_export = (
        pd.concat(consolidated_exports, ignore_index=True)
        if consolidated_exports
        else pd.DataFrame()
    )
    st.download_button(
        "Download consolidated comparison CSV",
        consolidated_export.to_csv(index=False, na_rep="NaN").encode("utf-8"),
        file_name="fairlens_experiment_results.csv",
        mime="text/csv",
        disabled=not records,
    )
    st.download_button(
        "Download full experiment records CSV",
        experiment_records_dataframe(records).to_csv(
            index=False,
            na_rep="NaN",
        ).encode("utf-8"),
        file_name="fairlens_experiment_records.csv",
        mime="text/csv",
        disabled=not records,
    )
    if records:
        with st.expander("Record details and reproducibility configuration"):
            detail_columns = [
                "created_at",
                "dataset_name",
                "dataset_kind",
                "protected_attribute",
                "privileged_group",
                "unprivileged_group",
                "model_name",
                "random_seed",
                "experiment_type",
                "fairness_constraint",
                "audit_verdict",
                "dataset_config",
                "model_config",
                "preprocessing_config",
                "undefined_metric_reasons",
            ]
            detail_rows = []
            for record in records:
                detail_rows.append(
                    {
                        **record,
                        "audit_verdict": record["audit_verdict"].get("status"),
                        "undefined_metric_reasons": json.dumps(
                            record["fairness_metrics"].get("undefined_reasons", {}),
                            default=str,
                        ),
                        "dataset_config": json.dumps(record["dataset_config"], default=str),
                        "model_config": json.dumps(record["model_config"], default=str),
                        "preprocessing_config": json.dumps(
                            record["preprocessing_config"], default=str
                        ),
                    }
                )
            st.dataframe(
                pd.DataFrame(detail_rows)[detail_columns],
                use_container_width=True,
                hide_index=True,
            )

    with st.expander("How to rerun missing experiments"):
        st.markdown(
            "1. In **Dataset Explorer**, load the dataset used for the experiment. "
            "The active dataset must contain the selected protected column (for example, "
            "`sex` or `race`).\n"
            "2. In **Model Training**, select the protected attribute, groups, model, "
            "test split, and random seed, then train the baseline.\n"
            "3. In **Bias Mitigation**, run Reweighing and Threshold Optimization once "
            "for each supported constraint.\n"
            "4. Return here and record the completed session results. Each click creates "
            "new records; previously saved records remain unchanged."
        )


def render_about() -> None:
    st.title("About Project")
    st.write(ORIGINAL_TITLE)
    st.write(
        "This application was built as a complete fairness auditing platform. It is intended for educational and research use, and it focuses on the practical aspects of auditing, documenting, and mitigating group disparities in real ML systems."
    )
    st.write("The app does not claim that passing a fairness metric proves bias has been eliminated. It instead reports actual results and highlights trade-offs and limitations.")


def main() -> None:
    initialize_session_state()
    st.sidebar.title("Navigation")
    page = st.sidebar.radio("Select a page", ["Overview", "Dataset Explorer", "Model Training", "Fairness Audit", "Bias Mitigation", "Model Comparison", "Experimental Results Manager", "Audit Report", "Audit History", "About Project"])

    if page == "Overview":
        render_overview()
    elif page == "Dataset Explorer":
        render_dataset_explorer()
    elif page == "Model Training":
        render_model_training()
    elif page == "Fairness Audit":
        render_fairness_audit()
    elif page == "Bias Mitigation":
        render_bias_mitigation()
    elif page == "Model Comparison":
        render_model_comparison()
    elif page == "Experimental Results Manager":
        render_experimental_results_manager()
    elif page == "Audit Report":
        render_audit_report()
    elif page == "Audit History":
        render_audit_history()
    else:
        render_about()


if __name__ == "__main__":
    main()
