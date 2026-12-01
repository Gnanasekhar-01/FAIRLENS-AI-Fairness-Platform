PROJECT_NAME = "FAIRLENS — AI Fairness Auditing & Debiasing Platform"
ORIGINAL_TITLE = "Bias Detection and Mitigation in Machine Learning Models for Fair Decision Making"

DEFAULT_THRESHOLDS = {
    "demographic_parity_difference": 0.10,
    "disparate_impact_ratio": 0.80,
    "equal_opportunity_difference": 0.10,
    "equalized_odds_difference": 0.10,
    "statistical_parity_ratio": 0.80,
}

MODEL_OPTIONS = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
}

DATASET_SAMPLES = {
    "synthetic": "Synthetic sample dataset",
    "adult": "Adult Census Income sample",
}
