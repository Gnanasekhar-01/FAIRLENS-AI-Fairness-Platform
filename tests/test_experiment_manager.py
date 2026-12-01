import numpy as np

from fairlens.core.experiment_manager import (
    EXPERIMENT_SLOTS,
    build_consolidated_comparison,
    build_experiment_records,
    experiment_records_dataframe,
    load_experiment_records,
    save_experiment_records,
)


def _session_results(protected_attribute="sex"):
    baseline = {
        "experiment_run_id": "run-123",
        "dataset_name": "uploaded.csv",
        "dataset_kind": "uploaded",
        "dataset_fingerprint": "dataset-hash",
        "config": {
            "target_column": "outcome",
            "protected_column": protected_attribute,
            "positive_label": 1,
            "privileged_group": "A",
            "unprivileged_group": "B",
            "model_name": "logistic_regression",
            "test_size": 0.25,
            "random_state": 17,
        },
        "prepared": {
            "feature_columns": ["feature"],
            "original_row_count": 100,
            "eligible_row_count": 98,
            "excluded_target_rows": 1,
            "excluded_protected_rows": 1,
            "total_excluded_rows": 2,
            "privileged_group": "A",
            "unprivileged_group": "B",
        },
        "result": {
            "model_name": "Logistic Regression",
            "pipeline": None,
        },
        "metrics": {
            "accuracy": 0.81,
            "precision": 0.79,
            "recall": 0.83,
            "f1": 0.80,
            "roc_auc": np.nan,
            "confusion_matrix": [[20, 5], [4, 21]],
        },
        "fairness": {
            "disparate_impact_ratio": np.nan,
            "demographic_parity_difference": 0.13,
            "equal_opportunity_difference": np.nan,
            "equalized_odds_difference": np.nan,
            "undefined_reasons": {
                "equal_opportunity_difference": "Insufficient positive support."
            },
            "group_rates": {"A": {"selection_rate": 0.5}, "B": {"selection_rate": 0.0}},
        },
        "verdict": {
            "status": "INSUFFICIENT DATA",
            "reasons": ["Insufficient positive support."],
        },
    }
    mitigations = [
        {
            "method": "reweighing",
            "config": {},
            "metrics": {"accuracy": 0.80, "precision": 0.78, "recall": 0.82, "f1": 0.80},
            "fairness": {
                "disparate_impact_ratio": 0.92,
                "demographic_parity_difference": 0.06,
                "equal_opportunity_difference": 0.03,
                "equalized_odds_difference": 0.08,
                "group_rates": {},
            },
            "verdict": {"status": "PASS", "reasons": []},
        },
        {
            "method": "threshold_optimization",
            "config": {"fairness_constraint": "demographic_parity"},
            "metrics": {"accuracy": 0.78},
            "fairness": {
                "disparate_impact_ratio": 0.95,
                "demographic_parity_difference": 0.04,
                "equal_opportunity_difference": 0.09,
                "equalized_odds_difference": 0.11,
            },
            "verdict": {"status": "FAIL", "reasons": ["Equalized odds failed."]},
        },
        {
            "method": "threshold_optimization",
            "config": {"fairness_constraint": "equalized_odds"},
            "metrics": {"accuracy": 0.77},
            "fairness": {
                "disparate_impact_ratio": 0.90,
                "demographic_parity_difference": 0.08,
                "equal_opportunity_difference": 0.02,
                "equalized_odds_difference": 0.07,
            },
            "verdict": {"status": "PASS", "reasons": []},
        },
    ]
    return baseline, mitigations


def test_experiment_records_are_reproducible_append_only_and_grouped(tmp_path):
    baseline, mitigations = _session_results()
    first_batch = build_experiment_records(baseline, mitigations)
    second_batch = build_experiment_records(baseline, mitigations)
    database = tmp_path / "experiments.sqlite3"

    assert [record["experiment_type"] for record in first_batch] == list(
        EXPERIMENT_SLOTS
    )
    assert all(record["run_id"] == "run-123" for record in first_batch)
    assert len({record["capture_id"] for record in first_batch}) == 1
    assert len({record["record_id"] for record in first_batch}) == 4
    assert first_batch[0]["random_seed"] == 17
    assert first_batch[0]["dataset_config"]["dataset_fingerprint"] == "dataset-hash"
    assert first_batch[0]["model_config"]["random_state"] == 17
    assert first_batch[0]["preprocessing_config"]["numeric_imputation"] == "median"
    assert "confusion_matrix" not in first_batch[0]["performance_metrics"]

    assert save_experiment_records(first_batch, database) == 4
    assert save_experiment_records(second_batch, database) == 4
    loaded = load_experiment_records(database)

    assert len(loaded) == 8
    assert len({record["record_id"] for record in loaded}) == 8
    assert len({record["capture_id"] for record in loaded}) == 2
    assert loaded[0]["performance_metrics"]["roc_auc"] is None
    assert loaded[0]["fairness_metrics"]["disparate_impact_ratio"] is None
    assert loaded[0]["audit_verdict"]["status"] == "INSUFFICIENT DATA"

    comparison = build_consolidated_comparison(loaded, "sex")
    assert len(comparison) == 2
    assert comparison["Baseline Accuracy"].tolist() == [0.81, 0.81]
    assert set(comparison["Baseline Disparate Impact Ratio"]) == {"Undefined"}
    assert set(comparison["Baseline Verdict"]) == {"INSUFFICIENT DATA"}
    assert set(comparison["Threshold Optimization (Demographic Parity) Accuracy"]) == {
        0.78
    }
    assert "Threshold Optimization (Equalized Odds) Accuracy" in comparison
    assert build_consolidated_comparison(loaded, "race").empty

    csv_frame = experiment_records_dataframe(loaded)
    assert len(csv_frame) == 8
    assert "dataset_config" in csv_frame
    assert "preprocessing_config" in csv_frame
    assert "fairness_constraint" in csv_frame


def test_comparison_does_not_create_results_when_history_is_empty(tmp_path):
    assert load_experiment_records(tmp_path / "missing.sqlite3") == []
    assert build_consolidated_comparison([], "sex").empty


def test_race_results_are_separated_and_unrun_variants_stay_unrecorded(tmp_path):
    baseline, _ = _session_results("race")
    records = build_experiment_records(baseline)
    comparison = build_consolidated_comparison(records, "race")

    assert len(comparison) == 1
    assert comparison.loc[0, "protected_attribute"] == "race"
    assert comparison.loc[0, "Baseline Precision"] == 0.79
    assert comparison.loc[0, "Reweighing Accuracy"] == "Not recorded"
    assert (
        comparison.loc[
            0,
            "Threshold Optimization (Equalized Odds) Verdict",
        ]
        == "Not recorded"
    )
    assert build_consolidated_comparison(records, "sex").empty
