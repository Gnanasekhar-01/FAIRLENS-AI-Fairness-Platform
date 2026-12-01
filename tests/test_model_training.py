import pandas as pd

from fairlens.data.dataset_loader import load_dataset

from fairlens.data.dataset_loader import generate_synthetic_dataset
from fairlens.core.model_training import train_model


def test_train_model_returns_predictions():
    df = generate_synthetic_dataset(700, random_state=11)
    result = train_model(
        df,
        target_column="income_high",
        protected_column="sex",
        feature_columns=["age", "education_level", "hours_per_week", "occupation", "marital_status"],
        model_name="logistic_regression",
        positive_label=1,
        privileged_group="Male",
        unprivileged_group="Female",
        test_size=0.2,
        random_state=3,
    )

    assert result["pipeline"] is not None
    assert len(result["y_pred"]) > 0
    assert result["y_score"] is not None
    assert result["prepared"]["protected_test"].name == "sex"


def test_load_dataset_loads_real_cleaned_adult_income_csv():
    adult = load_dataset(sample_name="adult")

    assert len(adult) == 48842
    assert "sex" in adult.columns
    assert "race" in adult.columns
    assert "income" in adult.columns
    assert adult["income"].dropna().nunique() == 2


def test_adult_sex_and_race_baselines_produce_actual_predictions():
    adult = load_dataset(sample_name="adult")

    assert set(adult["race"].dropna().astype(str)) >= {
        "White",
        "Black",
    }
    assert set(adult["sex"].dropna().astype(str)) >= {"Male", "Female"}

    for protected_attribute in ("sex", "race"):
        result = train_model(
            adult,
            target_column="income",
            protected_column=protected_attribute,
            feature_columns=[
                column
                for column in adult.columns
                if column not in {"income", protected_attribute}
            ],
            model_name="logistic_regression",
            positive_label=">50K",
            privileged_group=("Male" if protected_attribute == "sex" else "White"),
            unprivileged_group=("Female" if protected_attribute == "sex" else "Black"),
            test_size=0.25,
            random_state=42,
        )

        assert len(result["y_pred"]) > 0
        assert len(set(result["y_pred"].tolist())) <= 2
        assert result["prepared"]["protected_test"].notna().all()
