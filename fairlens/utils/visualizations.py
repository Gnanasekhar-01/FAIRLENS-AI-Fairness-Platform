from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


def plot_group_distribution(data: pd.Series | pd.DataFrame, protected_column: str) -> go.Figure:
    """Create a protected-group count chart from a Series or named DataFrame column."""
    if isinstance(data, pd.Series):
        protected_values = data
    elif isinstance(data, pd.DataFrame):
        if protected_column not in data.columns:
            raise ValueError(
                f"Protected attribute column '{protected_column}' is unavailable. "
                f"Available columns: {', '.join(map(str, data.columns)) or '(none)'}."
            )
        protected_values = data[protected_column]
    else:
        raise TypeError("Protected-group distribution requires a pandas Series or DataFrame.")

    if protected_values.empty:
        raise ValueError(f"No values are available for protected attribute '{protected_column}'.")

    categories = protected_values.astype("string").fillna("Missing")
    categories = categories.mask(categories.str.strip().eq(""), "Missing")
    counts = (
        categories.value_counts(dropna=False)
        .sort_index()
        .rename_axis(protected_column)
        .reset_index(name="count")
    )
    if counts.empty:
        raise ValueError(f"No values are available for protected attribute '{protected_column}'.")

    fig = px.bar(
        counts,
        x=protected_column,
        y="count",
        title=f"Protected-group distribution ({protected_column})",
    )
    return fig


def plot_selection_rates(metrics: dict[str, Any], privileged_group: str, unprivileged_group: str) -> go.Figure:
    """Plot selection rates for each group."""
    rates = pd.DataFrame(
        {
            "group": [privileged_group, unprivileged_group],
            "selection_rate": [metrics["selection_rates"]["privileged"], metrics["selection_rates"]["unprivileged"]],
        }
    )
    fig = px.bar(rates, x="group", y="selection_rate", color="group", title="Selection rate comparison")
    fig.update_yaxes(range=[0, 1])
    return fig


def plot_metric_comparison(baseline: dict[str, Any], mitigated: dict[str, Any]) -> go.Figure:
    """Compare baseline and mitigated predictive-performance and fairness metrics."""
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "demographic_parity_difference",
        "disparate_impact_ratio",
        "equal_opportunity_difference",
        "equalized_odds_difference",
    ]
    records = []
    for metric in metric_names:
        baseline_value = baseline.get(metric)
        mitigated_value = mitigated.get(metric)
        if baseline_value is not None or mitigated_value is not None:
            records.append(
                {
                    "metric": metric.replace("_", " ").title(),
                    "baseline": baseline_value,
                    "mitigated": mitigated_value,
                }
            )
    df = pd.DataFrame(records)
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Baseline", x=df["metric"], y=df["baseline"]))
    fig.add_trace(go.Bar(name="Mitigated", x=df["metric"], y=df["mitigated"]))
    fig.update_layout(title="Baseline vs mitigated model comparison", barmode="group")
    return fig


def plot_mitigation_group_rates(
    baseline_fairness: dict[str, Any],
    mitigated_fairness: dict[str, Any],
) -> go.Figure:
    """Compare actual baseline and mitigated selection rates for each audited group."""
    baseline_groups = baseline_fairness["group_rates"]
    mitigated_groups = mitigated_fairness["group_rates"]
    group_names = list(baseline_groups)
    if set(group_names) != set(mitigated_groups):
        raise ValueError("Baseline and mitigated fairness results use different protected-group labels.")

    records = []
    for group in group_names:
        records.extend(
            [
                {
                    "group": group,
                    "model": "Baseline",
                    "selection_rate": baseline_groups[group]["selection_rate"],
                },
                {
                    "group": group,
                    "model": "Mitigated",
                    "selection_rate": mitigated_groups[group]["selection_rate"],
                },
            ]
        )
    fig = px.bar(
        pd.DataFrame(records),
        x="group",
        y="selection_rate",
        color="model",
        barmode="group",
        title="Baseline vs mitigated group selection rates",
    )
    fig.update_yaxes(range=[0, 1])
    return fig


def plot_tradeoff_chart(baseline: dict[str, Any], mitigated: dict[str, Any]) -> go.Figure:
    """Show the fairness-accuracy trade-off as a scatter plot."""
    x = [baseline.get("accuracy", float("nan")), mitigated.get("accuracy", float("nan"))]
    y = [
        baseline.get("demographic_parity_difference", float("nan")),
        mitigated.get("demographic_parity_difference", float("nan")),
    ]
    labels = ["Baseline", "Mitigated"]
    fig = go.Figure(data=[go.Scatter(x=x, y=y, mode="markers+text", text=labels, textposition="top center")])
    fig.update_layout(title="Accuracy vs fairness trade-off", xaxis_title="Accuracy", yaxis_title="Demographic parity difference")
    return fig
