# FAIRLENS — AI Fairness Auditing & Debiasing Platform

## Project Title
Bias Detection and Mitigation in Machine Learning Models for Fair Decision Making

## Abstract
FAIRLENS is a lightweight Streamlit application for auditing fairness in binary classification models. It lets users upload a CSV dataset, configure a target variable and protected attribute, train a baseline classifier, evaluate fairness metrics, apply mitigation strategies, and generate a downloadable PDF audit report. The system is designed to support real-world datasets and explain actual model behavior without fabricating results.

## Problem Statement
Machine learning models can produce unfair outcomes when protected groups are under- or over-selected. Fairness evaluation is not only a model-quality question but also a governance and risk issue. A responsible ML pipeline should surface these disparities clearly and explain how mitigation strategies affect model performance.

## Objectives
- Upload and inspect a CSV dataset
- Configure target and protected attributes
- Train baseline models for binary classification
- Compute fairness metrics and statistical tests
- Apply mitigation techniques such as reweighing and threshold optimization
- Compare baseline and mitigated models
- Generate PDF and CSV audit outputs
- Store local audit history without persisting uploaded data

## Features
- Dataset preview and validation
- Automatic feature detection for numeric and categorical columns
- Model training for logistic regression, decision tree, random forest, and gradient boosting
- Fairness metrics: demographic parity difference, disparate impact ratio, equal opportunity difference, equalized odds difference, and group-wise rates
- Statistical significance checks for group differences
- Bias mitigation with reweighing and threshold optimization
- Downloadable audit report and comparison export
- Local audit history for previous runs
- Append-only experimental results manager with sex/race comparison tables and reproducibility metadata

## Technology Stack
- Python 3.11+
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Fairlearn
- SciPy
- Plotly
- Matplotlib
- Seaborn
- ReportLab
- Pytest

## Architecture
The project is organized into a modular layout:

- `app.py`: Streamlit application entry point
- `fairlens/data/`: dataset loading and sample-generation logic
- `fairlens/core/`: preprocessing, evaluation, fairness calculations, mitigation, and reporting
- `fairlens/utils/`: validation, visualization, and helper functions
- `tests/`: automated pytest suite

## Installation
Create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Windows
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Application
```bash
streamlit run app.py
```

## Dataset Format
The app expects a CSV file with:
- a binary target column
- a protected attribute column (for example gender, race, or age group)
- other predictor columns

The dataset should contain no missing target values. Missing values in predictors are handled during preprocessing.
Rows with missing target labels are excluded from training and evaluation and are reported in the audit summary; target values are never imputed. Rows missing the selected protected attribute are also excluded from the group audit so they are not silently assigned to an artificial category.

## Fairness Metric Explanations
Fairness metrics compare positive outcome rates or error rates across protected groups.

- Demographic Parity Difference measures differences in selection rates between groups.
- Disparate Impact Ratio compares the unprivileged selection rate to the privileged selection rate.
- Equal Opportunity Difference compares true positive rates across groups.
- Equalized Odds Difference compares both true positive and false positive rates across groups.
- If a group has no positive or negative examples, the corresponding TPR/FPR and dependent metrics are reported as undefined rather than zero.
- The overall verdict checks the configured disparate-impact ratio, statistical parity ratio, demographic parity difference, equal opportunity difference, and equalized odds difference criteria. Undefined required metrics produce `NEEDS REVIEW`; missing group/class support produces `INSUFFICIENT DATA`.

Thresholds are configurable and should be treated as heuristic reference points rather than universal legal standards.

## Mitigation Methodology
Both mitigation techniques preserve the trained baseline result and evaluate predictions on the same held-out split:

- **Reweighing** calculates training-sample weights from protected-group and target-outcome frequencies, then fits a separate model using those weights. Validation/test data are not used to calculate the weights.
- **Threshold optimization** fits Fairlearn's `ThresholdOptimizer` as a post-processing step. It learns group-specific thresholds from training predictions and offers demographic parity and equalized odds constraints.

The comparison reports observed accuracy, precision, recall, F1-score, ROC-AUC when available, disparate impact, demographic parity difference, equal opportunity difference, and equalized odds difference. Mitigation is not guaranteed to improve fairness or predictive performance; all displayed changes are calculated from held-out predictions.

## Experimental Results Manager
The Experimental Results Manager stores each explicitly recorded baseline or mitigation result in a local `experiment_results.sqlite3` database in the application working directory. Records include the dataset fingerprint and configuration, protected-group comparison, model parameters, preprocessing settings, random seed, predictive and fairness metrics, verdict, and undefined metric reasons. Uploaded dataset contents are not copied into the database.

Select **Record current baseline and completed mitigations** to append the results currently present in the session. Repeating the action creates a new snapshot; it never replaces previous records. Comparison tables and charts only use saved measured results. Missing sex- or race-based experiments are shown as not recorded; run them from Model Training and Bias Mitigation, then record them in the manager. The consolidated comparison CSV presents each saved run side by side, while the full-record CSV includes the individual experiment records and reproducibility configuration.

## Screenshots
Screenshots can be added once the app is run locally and a browser preview is captured.

## Limitations
- Some fairness metrics require representative subgroup samples.
- No model can prove fairness from a single dataset or metric alone.
- Mitigation may improve fairness while reducing accuracy or recall depending on the data.

## Future Scope
- Add more advanced fairness-constrained models
- Add richer role-based access and audit logging
- Extend to multi-class classification and regression fairness
- Integrate an optional LLM explanation layer with privacy safeguards

## License
This project is intended for educational and research use.
