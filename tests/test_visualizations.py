import pandas as pd
import pytest

from fairlens.utils.visualizations import (
    plot_group_distribution,
    plot_mitigation_group_rates,
)


@pytest.mark.parametrize("protected_column,groups", [
    ("sex", ["Female", "Male"]),
    ("race", ["Group A", "Group B"]),
])
@pytest.mark.parametrize("input_type", ["series", "dataframe"])
def test_plot_group_distribution_supports_series_and_dataframe(
    protected_column, groups, input_type
):
    protected_values = pd.Series(
        [groups[0], groups[1], groups[0]],
        name=protected_column,
    )
    data = (
        protected_values
        if input_type == "series"
        else protected_values.to_frame(name=protected_column)
    )

    figure = plot_group_distribution(data, protected_column)

    assert list(figure.data[0].x) == groups
    assert list(figure.data[0].y) == [2, 1]


def test_plot_group_distribution_labels_missing_values():
    protected = pd.Series(["Female", None, ""])

    figure = plot_group_distribution(protected, "sex")

    assert list(figure.data[0].x) == ["Female", "Missing"]
    assert list(figure.data[0].y) == [1, 2]


def test_plot_group_distribution_reports_missing_dataframe_column():
    with pytest.raises(ValueError, match="Protected attribute column 'sex' is unavailable"):
        plot_group_distribution(pd.DataFrame({"race": ["Group A"]}), "sex")


def test_plot_group_distribution_reports_empty_values():
    with pytest.raises(ValueError, match="No values are available"):
        plot_group_distribution(pd.Series(dtype="object"), "sex")


def test_mitigation_group_rate_chart_uses_calculated_group_labels_and_rates():
    baseline = {
        "group_rates": {
            "Male": {"selection_rate": 0.7},
            "Female": {"selection_rate": 0.4},
        }
    }
    mitigated = {
        "group_rates": {
            "Male": {"selection_rate": 0.6},
            "Female": {"selection_rate": 0.5},
        }
    }

    figure = plot_mitigation_group_rates(baseline, mitigated)

    assert list(figure.data[0].x) == ["Male", "Female"]
    assert list(figure.data[0].y) == [0.7, 0.4]
    assert list(figure.data[1].x) == ["Male", "Female"]
    assert list(figure.data[1].y) == [0.6, 0.5]
