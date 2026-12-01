import numpy as np
import pandas as pd

from fairlens.utils.exports import flatten_fairness_metrics


def test_flatten_fairness_metrics_supports_scalars_and_nested_group_data():
    fairness = {
        "disparate_impact_ratio": np.nan,
        "demographic_parity_difference": 0.12,
        "group_rates": {
            "Male": {
                "selection_rate": 0.7,
                "true_positive_rate": 0.8,
                "group_size": 10,
            },
            "Female": {
                "selection_rate": 0.5,
                "true_positive_rate": np.nan,
                "group_size": 8,
            },
        },
        "selection_rates": {"privileged": 0.7, "unprivileged": 0.5},
        "undefined_reasons": {
            "disparate_impact_ratio": "Undefined because denominator is zero."
        },
    }

    frame = flatten_fairness_metrics(fairness)

    assert set(frame.columns) == {"metric", "group", "value"}
    assert frame.loc[frame["metric"] == "demographic_parity_difference", "value"].item() == 0.12
    assert pd.isna(
        frame.loc[frame["metric"] == "disparate_impact_ratio", "value"].item()
    )
    male_selection = frame[
        (frame["group"] == "Male")
        & (frame["metric"] == "group_rate.selection_rate")
    ]["value"].item()
    assert male_selection == 0.7
    female_tpr = frame[
        (frame["group"] == "Female")
        & (frame["metric"] == "group_rate.true_positive_rate")
    ]["value"].item()
    assert pd.isna(female_tpr)
    assert (
        frame["metric"] == "undefined_reason.disparate_impact_ratio"
    ).any()


def test_flatten_fairness_metrics_returns_csv_serializable_rows():
    frame = flatten_fairness_metrics(
        {
            "equalized_odds_difference": np.nan,
            "group_rates": {"A": {"false_positive_rate": np.nan}},
        }
    )

    csv_text = frame.to_csv(index=False)

    assert "equalized_odds_difference" in csv_text
    assert "group_rate.false_positive_rate" in csv_text
