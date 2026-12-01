from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd


EXPERIMENT_SLOTS = {
    "baseline": "Baseline",
    "reweighing": "Reweighing",
    "threshold_optimization:demographic_parity": (
        "Threshold Optimization (Demographic Parity)"
    ),
    "threshold_optimization:equalized_odds": (
        "Threshold Optimization (Equalized Odds)"
    ),
}

COMPARISON_METRICS = (
    ("accuracy", "Accuracy"),
    ("disparate_impact_ratio", "Disparate Impact Ratio"),
    ("demographic_parity_difference", "Demographic Parity Difference"),
    ("equal_opportunity_difference", "Equal Opportunity Difference"),
    ("equalized_odds_difference", "Equalized Odds Difference"),
)

COMPARISON_TABLE_METRICS = (
    ("accuracy", "Accuracy", "performance"),
    ("precision", "Precision", "performance"),
    ("recall", "Recall", "performance"),
    ("f1", "F1", "performance"),
    ("roc_auc", "ROC-AUC", "performance"),
    ("disparate_impact_ratio", "Disparate Impact Ratio", "fairness"),
    ("demographic_parity_difference", "Demographic Parity Difference", "fairness"),
    ("equal_opportunity_difference", "Equal Opportunity Difference", "fairness"),
    ("equalized_odds_difference", "Equalized Odds Difference", "fairness"),
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiment_records (
    record_id TEXT PRIMARY KEY,
    capture_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_kind TEXT NOT NULL,
    dataset_fingerprint TEXT NOT NULL,
    protected_attribute TEXT NOT NULL,
    privileged_group TEXT NOT NULL,
    unprivileged_group TEXT NOT NULL,
    model_name TEXT NOT NULL,
    random_seed INTEGER NOT NULL,
    experiment_type TEXT NOT NULL,
    mitigation_technique TEXT NOT NULL,
    fairness_constraint TEXT,
    dataset_config_json TEXT NOT NULL,
    model_config_json TEXT NOT NULL,
    preprocessing_config_json TEXT NOT NULL,
    performance_metrics_json TEXT NOT NULL,
    fairness_metrics_json TEXT NOT NULL,
    audit_verdict_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS experiment_records_protected_created
    ON experiment_records(protected_attribute, created_at);
CREATE INDEX IF NOT EXISTS experiment_records_capture
    ON experiment_records(capture_id);
"""


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(nested) for nested in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _json_dumps(value: Any) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, allow_nan=False)


def _scalar_performance(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key != "confusion_matrix"
    }


def build_experiment_records(
    baseline: dict[str, Any],
    mitigation_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Create append-only experiment snapshots from results actually held in memory."""
    mitigation_results = mitigation_results or []
    prepared = baseline["prepared"]
    config = baseline["config"]
    result = baseline["result"]
    model = result.get("pipeline")
    estimator = model.named_steps["model"] if model is not None else None
    model_parameters = (
        estimator.get_params(deep=False) if estimator is not None else {}
    )
    run_id = str(baseline.get("experiment_run_id") or uuid4())
    capture_id = str(uuid4())
    created_at = datetime.now(timezone.utc).isoformat()

    dataset_config = {
        **config,
        "feature_columns": list(prepared["feature_columns"]),
        "dataset_fingerprint": baseline["dataset_fingerprint"],
        "row_count": int(prepared["original_row_count"]),
        "eligible_row_count": int(prepared["eligible_row_count"]),
        "excluded_target_rows": int(prepared["excluded_target_rows"]),
        "excluded_protected_rows": int(prepared["excluded_protected_rows"]),
        "total_excluded_rows": int(prepared["total_excluded_rows"]),
    }
    preprocessing_config = {
        "numeric_imputation": "median",
        "numeric_scaling": "standard",
        "categorical_imputation": "most_frequent",
        "categorical_encoding": "one_hot",
        "one_hot_handle_unknown": "ignore",
        "fit_scope": "training split",
    }

    experiments = [
        {
            "experiment_type": "baseline",
            "method": "baseline",
            "constraint": None,
            "metrics": baseline["metrics"],
            "fairness": baseline["fairness"],
            "verdict": baseline["verdict"],
        }
    ]
    for mitigation in mitigation_results:
        method = mitigation["method"]
        constraint = mitigation.get("config", {}).get("fairness_constraint")
        experiment_type = (
            f"{method}:{constraint}" if constraint is not None else method
        )
        experiments.append(
            {
                "experiment_type": experiment_type,
                "method": method,
                "constraint": constraint,
                "metrics": mitigation["metrics"],
                "fairness": mitigation["fairness"],
                "verdict": mitigation["verdict"],
            }
        )

    dataset_name = str(baseline.get("dataset_name", "Dataset"))
    dataset_kind = str(baseline.get("dataset_kind", "uploaded"))
    model_name = str(result.get("model_name", config.get("model_name", "unknown")))
    random_seed = int(config.get("random_state", 42))
    records = []
    for experiment in experiments:
        records.append(
            {
                "record_id": str(uuid4()),
                "capture_id": capture_id,
                "run_id": run_id,
                "created_at": created_at,
                "dataset_name": dataset_name,
                "dataset_kind": dataset_kind,
                "dataset_fingerprint": baseline["dataset_fingerprint"],
                "protected_attribute": str(config["protected_column"]),
                "privileged_group": str(prepared["privileged_group"]),
                "unprivileged_group": str(prepared["unprivileged_group"]),
                "model_name": model_name,
                "random_seed": random_seed,
                "experiment_type": experiment["experiment_type"],
                "mitigation_technique": experiment["method"],
                "fairness_constraint": experiment["constraint"],
                "dataset_config": dataset_config,
                "model_config": {
                    "model_name": config.get("model_name"),
                    "random_state": random_seed,
                    "parameters": model_parameters,
                },
                "preprocessing_config": preprocessing_config,
                "performance_metrics": _scalar_performance(experiment["metrics"]),
                "fairness_metrics": experiment["fairness"],
                "audit_verdict": experiment["verdict"],
            }
        )
    return records


def save_experiment_records(
    records: list[dict[str, Any]],
    db_path: str | Path | None = None,
) -> int:
    """Append experiment records to the local SQLite store; existing rows are immutable."""
    if not records:
        return 0
    path = Path(db_path) if db_path is not None else Path.cwd() / "experiment_results.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = (
        "record_id",
        "capture_id",
        "run_id",
        "created_at",
        "dataset_name",
        "dataset_kind",
        "dataset_fingerprint",
        "protected_attribute",
        "privileged_group",
        "unprivileged_group",
        "model_name",
        "random_seed",
        "experiment_type",
        "mitigation_technique",
        "fairness_constraint",
        "dataset_config_json",
        "model_config_json",
        "preprocessing_config_json",
        "performance_metrics_json",
        "fairness_metrics_json",
        "audit_verdict_json",
    )
    placeholders = ", ".join("?" for _ in columns)
    insert_sql = (
        f"INSERT INTO experiment_records ({', '.join(columns)}) "
        f"VALUES ({placeholders})"
    )
    with sqlite3.connect(path) as connection:
        connection.executescript(_SCHEMA)
        values = []
        for record in records:
            values.append(
                (
                    record["record_id"],
                    record["capture_id"],
                    record["run_id"],
                    record["created_at"],
                    record["dataset_name"],
                    record["dataset_kind"],
                    record["dataset_fingerprint"],
                    record["protected_attribute"],
                    record["privileged_group"],
                    record["unprivileged_group"],
                    record["model_name"],
                    int(record["random_seed"]),
                    record["experiment_type"],
                    record["mitigation_technique"],
                    record.get("fairness_constraint"),
                    _json_dumps(record["dataset_config"]),
                    _json_dumps(record["model_config"]),
                    _json_dumps(record["preprocessing_config"]),
                    _json_dumps(record["performance_metrics"]),
                    _json_dumps(record["fairness_metrics"]),
                    _json_dumps(record["audit_verdict"]),
                )
            )
        connection.executemany(insert_sql, values)
    return len(records)


def load_experiment_records(
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load saved experiment records in creation order."""
    path = Path(db_path) if db_path is not None else Path.cwd() / "experiment_results.sqlite3"
    if not path.exists():
        return []
    json_fields = {
        "dataset_config_json": "dataset_config",
        "model_config_json": "model_config",
        "preprocessing_config_json": "preprocessing_config",
        "performance_metrics_json": "performance_metrics",
        "fairness_metrics_json": "fairness_metrics",
        "audit_verdict_json": "audit_verdict",
    }
    with sqlite3.connect(path) as connection:
        connection.row_factory = sqlite3.Row
        connection.executescript(_SCHEMA)
        rows = connection.execute(
            "SELECT * FROM experiment_records ORDER BY created_at, rowid"
        ).fetchall()
    records = []
    for row in rows:
        record = dict(row)
        for json_field, output_field in json_fields.items():
            record[output_field] = json.loads(record.pop(json_field))
        records.append(record)
    return records


def build_consolidated_comparison(
    records: list[dict[str, Any]],
    protected_attribute: str,
) -> pd.DataFrame:
    """Pivot stored runs into baseline and mitigation columns without merging runs."""
    filtered = [
        record
        for record in records
        if record["protected_attribute"].casefold()
        == protected_attribute.casefold()
    ]
    if not filtered:
        return pd.DataFrame()

    by_capture: dict[str, list[dict[str, Any]]] = {}
    for record in filtered:
        by_capture.setdefault(record["capture_id"], []).append(record)

    rows = []
    for capture_id, capture_records in by_capture.items():
        baseline = next(
            (item for item in capture_records if item["experiment_type"] == "baseline"),
            capture_records[0],
        )
        row: dict[str, Any] = {
            "capture_id": capture_id,
            "run_id": baseline["run_id"],
            "recorded_at": baseline["created_at"],
            "dataset_name": baseline["dataset_name"],
            "protected_attribute": baseline["protected_attribute"],
            "privileged_group": baseline["privileged_group"],
            "unprivileged_group": baseline["unprivileged_group"],
            "model_name": baseline["model_name"],
            "random_seed": baseline["random_seed"],
            "dataset_configuration": _json_dumps(baseline["dataset_config"]),
            "model_configuration": _json_dumps(baseline["model_config"]),
            "preprocessing_configuration": _json_dumps(
                baseline["preprocessing_config"]
            ),
        }
        for slot, label in EXPERIMENT_SLOTS.items():
            record = next(
                (item for item in capture_records if item["experiment_type"] == slot),
                None,
            )
            for metric_key, metric_label, metric_family in COMPARISON_TABLE_METRICS:
                column_name = f"{label} {metric_label}"
                if record is None:
                    value = "Not recorded"
                else:
                    metrics = (
                        record["performance_metrics"]
                        if metric_family == "performance"
                        else record["fairness_metrics"]
                    )
                    value = metrics.get(metric_key, "Not available")
                    if value is None:
                        value = "Undefined"
                row[column_name] = value
            verdict_column = f"{label} Verdict"
            row[verdict_column] = (
                record["audit_verdict"].get("status", "Not available")
                if record is not None
                else "Not recorded"
            )
            constraint_column = f"{label} Fairness Constraint"
            row[constraint_column] = (
                record.get("fairness_constraint") or "Not applicable"
                if record is not None
                else "Not recorded"
            )
        rows.append(row)
    return pd.DataFrame(rows)


def experiment_records_dataframe(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Return one CSV row per immutable experiment record, including reproducibility config."""
    columns = [
        "record_id",
        "capture_id",
        "run_id",
        "created_at",
        "dataset_name",
        "dataset_kind",
        "dataset_fingerprint",
        "protected_attribute",
        "privileged_group",
        "unprivileged_group",
        "model_name",
        "random_seed",
        "experiment_type",
        "mitigation_technique",
        "fairness_constraint",
        "dataset_config",
        "model_config",
        "preprocessing_config",
        "performance_metrics",
        "fairness_metrics",
        "audit_verdict",
    ]
    rows = []
    for record in records:
        row = {key: record.get(key) for key in columns}
        for key in (
            "dataset_config",
            "model_config",
            "preprocessing_config",
            "performance_metrics",
            "fairness_metrics",
            "audit_verdict",
        ):
            row[key] = _json_dumps(row[key])
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)
