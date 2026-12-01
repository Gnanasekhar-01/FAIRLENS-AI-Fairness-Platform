from pathlib import Path

from fairlens.core.report_generator import generate_pdf_report


def test_generate_pdf_report_creates_file(tmp_path):
    output = tmp_path / "audit_report.pdf"
    report_data = {
        "project_name": "FAIRLENS Audit",
        "dataset_name": "sample_dataset",
        "target_column": "income_high",
        "protected_column": "sex",
        "model_name": "logistic_regression",
        "privileged_group": "Male",
        "unprivileged_group": "Female",
        "baseline": {"accuracy": 0.82, "precision": 0.8, "recall": 0.77, "f1": 0.78},
        "baseline_fairness": {
            "demographic_parity_difference": 0.12,
            "disparate_impact_ratio": 0.85,
            "equal_opportunity_difference": 0.09,
            "equalized_odds_difference": 0.15,
            "group_rates": {
                "Male": {
                    "selection_rate": 0.7,
                    "true_positive_rate": 0.8,
                    "false_positive_rate": 0.2,
                    "accuracy": 0.8,
                    "group_size": 10,
                    "positive_support": 5,
                    "negative_support": 5,
                },
                "Female": {
                    "selection_rate": 0.5,
                    "true_positive_rate": 0.7,
                    "false_positive_rate": 0.3,
                    "accuracy": 0.7,
                    "group_size": 10,
                    "positive_support": 5,
                    "negative_support": 5,
                },
            },
        },
        "dataset_kind": "uploaded",
        "row_count": 120,
        "column_count": 6,
        "excluded_target_rows": 3,
        "excluded_target_percentage": 2.5,
        "excluded_protected_rows": 1,
        "total_excluded_rows": 4,
        "baseline_verdict": {"status": "FAIL", "reasons": ["Equalized odds failed."]},
        "mitigation_results": [
            {
                "key": "threshold_optimization:demographic_parity",
                "method": "threshold_optimization",
                "name": "threshold_optimization:demographic_parity",
                "metrics": {
                    "accuracy": 0.80,
                    "precision": 0.78,
                    "recall": 0.75,
                    "f1": 0.76,
                    "roc_auc": 0.81,
                },
                "fairness": {
                    "demographic_parity_difference": 0.08,
                    "disparate_impact_ratio": 0.91,
                    "equal_opportunity_difference": 0.07,
                    "equalized_odds_difference": 0.11,
                    "statistical_parity_ratio": 0.91,
                    "group_rates": {
                        "Male": {
                            "selection_rate": 0.65,
                            "true_positive_rate": 0.78,
                            "false_positive_rate": 0.18,
                            "accuracy": 0.82,
                            "group_size": 10,
                            "positive_support": 5,
                            "negative_support": 5,
                        },
                        "Female": {
                            "selection_rate": 0.57,
                            "true_positive_rate": 0.71,
                            "false_positive_rate": 0.25,
                            "accuracy": 0.75,
                            "group_size": 10,
                            "positive_support": 5,
                            "negative_support": 5,
                        },
                    },
                },
                "verdict": {"status": "PASS", "reasons": ["Configured criteria passed."]},
                "explanation": "Threshold optimization description.",
            }
        ],
    }

    path = generate_pdf_report(report_data, output)
    assert Path(path).exists()
    assert Path(path).suffix == ".pdf"
    assert Path(path).stat().st_size > 1000
    assert Path(path).read_bytes().startswith(b"%PDF")
