import pandas as pd

from fairlens.core.statistical_tests import two_proportion_z_test


def test_two_proportion_z_test_returns_insufficient_for_small_groups():
    y_true = pd.Series([1] * 8)
    y_pred = pd.Series([1, 0, 1, 0, 1, 0, 1, 0])
    protected = pd.Series(["A"] * 4 + ["B"] * 4)

    result = two_proportion_z_test(y_true, y_pred, protected, "A", "B")

    assert result["result"] == "insufficient_samples"
    assert result["p_value"] is None


def test_two_proportion_z_test_returns_insufficient_for_sparse_expected_counts():
    y_true = pd.Series([1] * 100)
    y_pred = pd.Series([1] + [0] * 99)
    protected = pd.Series(["A"] * 50 + ["B"] * 50)

    result = two_proportion_z_test(y_true, y_pred, protected, "A", "B")

    assert result["result"] == "insufficient_samples"
    assert result["p_value"] is None
    assert "Expected successes or failures" in result["message"]
