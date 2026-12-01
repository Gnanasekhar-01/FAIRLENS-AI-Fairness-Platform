import pandas as pd

from fairlens.data.dataset_loader import generate_synthetic_dataset
from fairlens.core.preprocessing import prepare_dataset


def test_prepare_dataset_creates_train_test_splits():
    df = generate_synthetic_dataset(800, random_state=4)
    prepared = prepare_dataset(
        df,
        target_column="income_high",
        protected_column="sex",
        positive_label=1,
        privileged_group="Male",
        unprivileged_group="Female",
        feature_columns=["age", "education_level", "hours_per_week", "occupation", "marital_status"],
        test_size=0.2,
        random_state=7,
    )

    assert prepared["X_train"].shape[0] > 0
    assert prepared["X_test"].shape[0] > 0
    assert prepared["y_train"].nunique() == 2
    assert prepared["privileged_group"] == "Male"
    assert prepared["unprivileged_group"] == "Female"
    assert prepared["protected_train"].name == "sex"
    assert prepared["protected_test"].name == "sex"


def test_missing_targets_are_excluded_without_fabricated_labels():
    df = generate_synthetic_dataset(100, random_state=9)
    original_target = df["income_high"].copy()
    missing_indices = df.index[[2, 9, 25, 88]]
    df.loc[missing_indices, "income_high"] = pd.NA

    prepared = prepare_dataset(
        df,
        target_column="income_high",
        protected_column="sex",
        positive_label=1,
        privileged_group="Male",
        unprivileged_group="Female",
        feature_columns=["age", "education_level", "hours_per_week", "occupation"],
        test_size=0.2,
        random_state=5,
    )

    used_indices = prepared["X_train"].index.union(prepared["X_test"].index)
    expected_indices = df.index[df["income_high"].notna()]
    assert set(used_indices) == set(expected_indices)
    assert not set(used_indices).intersection(missing_indices)
    assert prepared["eligible_row_count"] == 96
    assert prepared["excluded_target_rows"] == 4
    assert prepared["excluded_target_percentage"] == 4.0
    assert prepared["original_row_count"] == 100
    assert prepared["y_train"].isin([0, 1]).all()
    assert prepared["y_test"].isin([0, 1]).all()
    pd.testing.assert_series_equal(
        df.loc[used_indices, "income_high"].astype(int),
        original_target.loc[used_indices],
        check_names=False,
    )


def test_preprocessing_rejects_dataset_without_known_targets():
    df = generate_synthetic_dataset(20, random_state=9)
    df["income_high"] = pd.NA

    try:
        prepare_dataset(
            df,
            target_column="income_high",
            protected_column="sex",
            feature_columns=["age"],
        )
    except ValueError as error:
        assert "no known outcomes" in str(error)
    else:
        raise AssertionError("Expected missing target rows to be rejected when none are eligible.")


def test_missing_protected_rows_are_excluded_from_all_split_outputs():
    df = generate_synthetic_dataset(80, random_state=10)
    missing_protected_indices = df.index[[4, 17]]
    df.loc[missing_protected_indices, "sex"] = None

    prepared = prepare_dataset(
        df,
        target_column="income_high",
        protected_column="sex",
        positive_label=1,
        privileged_group="Male",
        unprivileged_group="Female",
        feature_columns=["age", "hours_per_week"],
        test_size=0.25,
        random_state=6,
    )

    used_indices = set(prepared["X_train"].index).union(prepared["X_test"].index)
    assert not used_indices.intersection(missing_protected_indices)
    assert prepared["excluded_protected_rows"] == 2
    assert prepared["total_excluded_rows"] == 2
    assert prepared["eligible_row_count"] == 78
