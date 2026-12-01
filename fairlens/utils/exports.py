from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def flatten_fairness_metrics(metrics: dict[str, Any]) -> pd.DataFrame:
    """Flatten scalar and nested fairness metrics into a CSV-friendly row table."""
    rows: list[dict[str, Any]] = []

    def add_value(metric_name: str, value: Any, group: str = "") -> None:
        if isinstance(value, dict):
            for key, nested_value in value.items():
                if isinstance(nested_value, dict):
                    add_value(f"{metric_name}.{key}" if metric_name else str(key), nested_value, group)
                else:
                    add_value(
                        f"{metric_name}.{key}" if metric_name else str(key),
                        nested_value,
                        group,
                    )
            return

        if isinstance(value, (float, np.floating)) and np.isnan(value):
            normalized_value: Any = np.nan
        elif isinstance(value, (np.integer, np.floating)):
            normalized_value = value.item()
        else:
            normalized_value = value
        rows.append({"metric": metric_name, "group": group, "value": normalized_value})

    for metric_name, value in metrics.items():
        if metric_name == "group_rates" and isinstance(value, dict):
            for group_name, group_values in value.items():
                add_value("group_rate", group_values, str(group_name))
        elif metric_name == "undefined_reasons" and isinstance(value, dict):
            for metric, reason in value.items():
                rows.append(
                    {
                        "metric": f"undefined_reason.{metric}",
                        "group": "",
                        "value": reason,
                    }
                )
        else:
            add_value(str(metric_name), value)

    return pd.DataFrame(rows, columns=["metric", "group", "value"])
