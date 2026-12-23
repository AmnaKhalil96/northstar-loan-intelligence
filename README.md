# Northstar — Loan Intelligence

Northstar is a machine learning project exploring loan approval prediction with a tuned Decision Tree classifier. It includes an interactive Streamlit dashboard for inspecting the project findings and trying predictions with the saved model pipeline.

The project is educational and experimental. Its synthetic dataset and results are not evidence of real-world lending performance.

## Table of Contents

- [Project Overview](#project-overview)
- [Dashboard Preview](#dashboard-preview)
- [Key Features](#key-features)
- [Dataset](#dataset)
- [Machine Learning Workflow](#machine-learning-workflow)
- [Model Performance](#model-performance)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation and Local Setup](#installation-and-local-setup)
- [Model Artifact](#model-artifact)
- [Important Limitations](#important-limitations)
- [Future Improvements](#future-improvements)
- [Author](#author)

## Project Overview

The project studies binary loan approval classification and presents the work in a multi-page Streamlit dashboard. Users can enter 13 applicant features and receive the saved pipeline’s predicted class along with approval and rejection class probabilities.

The dashboard also presents the project’s evaluation, feature importance, confusion matrix, and four-model feature ablation comparison. It does not train a model when the application runs.

## Dashboard Preview

No dashboard screenshots are currently included in the repository. Add screenshots to the project’s `assets/` directory, then replace the placeholders below with relative Markdown image links.

<!-- TODO: Add the Overview page screenshot here. -->

<!-- TODO: Add the Loan Prediction page screenshot here. -->

<!-- TODO: Add an Insights or Model Comparison page screenshot here. -->

## Key Features

- Data cleaning and exploratory analysis documented in the Jupyter notebook.
- Decision Tree classifier development and GridSearchCV hyperparameter tuning.
- Four tuned model configurations compared through feature ablation experiments.
- Feature importance and confusion matrix views for the selected Model A.
- Interactive prediction form using the original 13 input features.
- Saved scikit-learn pipeline containing preprocessing and the fitted classifier.

## Dataset

The project uses the [Loan Approval Classification Dataset by Ta-wei Lo](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data).

- Original dataset: 45,000 rows and 14 columns.
- Cleaned dataset: 44,993 rows and 14 columns, including the binary target.
- Input schema: 13 original features and the `loan_status` target.
- Target encoding: `1` = Approved; `0` = Rejected.
- Dataset type: synthetic.

The dataset’s patterns should not be treated as verified real-world lending outcomes.

## Machine Learning Workflow

1. Load and clean the source data. Seven records with invalid age values were removed.
2. Explore feature distributions and relationships through EDA.
3. Split the cleaned data into training and test sets using an 80/20 stratified split and `random_state=42`.
4. One-hot encode categorical features with `OneHotEncoder`; pass numerical features through without scaling.
5. Tune Decision Tree hyperparameters with `GridSearchCV` and 5-fold cross-validation, using F1 as the tuning metric.
6. Run feature ablation experiments for four independently tuned model configurations.
7. Evaluate and compare the models, then save the selected preprocessing and classifier pipeline.

The Streamlit application loads the existing pipeline artifact. It does not retrain the classifier.

## Model Performance

Model A uses all 13 input features and was selected as the strongest overall benchmark in these experiments.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A - All Features | 0.9113 | 0.8173 | 0.7740 | 0.7951 | 0.9403 | 0.8019 |
| B - Without Defaults | 0.9018 | 0.8843 | 0.6420 | 0.7439 | 0.9100 | 0.7511 |
| C - Without Defaults & Interest Rate | 0.8709 | 0.8014 | 0.5570 | 0.6572 | 0.8387 | 0.6542 |
| D - Without Interest Rate | 0.8813 | 0.7566 | 0.6870 | 0.7201 | 0.9189 | 0.7272 |

Model A’s reported results are **91.13% accuracy**, **81.73% precision**, **77.40% recall**, **79.51% F1-score**, **94.03% ROC-AUC**, and **80.19% cross-validation F1**. Model A leads on overall benchmark metrics in this comparison. Model B has the highest precision at 0.8843.

## Tech Stack

- Python 3.12 (recommended)
- Pandas
- NumPy
- scikit-learn 1.6.1
- Joblib
- Streamlit 1.69.0
- Plotly

## Project Structure

```text
.
├── app.py
├── loan_approval_decision_tree.ipynb
├── loan_approval_decision_tree_pipeline.joblib
├── requirements.txt
├── README.md
├── assets/
│   └── custom.css
└── utils/
    ├── __init__.py
    ├── model_loader.py
    ├── prediction.py
    └── visualizations.py
```

The local `.venv` and Python `__pycache__` folders are environment/generated files and are not part of the project source tree shown above.

## Installation and Local Setup

### 1. Clone the repository

`<https://github.com/AmnaKhalil96/northstar-loan-intelligence>`

```bash
git clone <https://github.com/AmnaKhalil96/northstar-loan-intelligence>
cd loan_approval_decision_tree-ML
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

**macOS/Linux:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the dashboard

```bash
streamlit run app.py
```

Keep `loan_approval_decision_tree_pipeline.joblib` in the project root beside `app.py`.

## Model Artifact

`loan_approval_decision_tree_pipeline.joblib` is the saved scikit-learn Pipeline used by the dashboard. It contains the fitted preprocessing and Decision Tree classifier. The application passes a DataFrame with the original feature names directly to the pipeline; categorical encoding is handled by the saved preprocessing step.

The artifact is loaded once per Streamlit process using `st.cache_resource`. No model training occurs during app startup or prediction.

## Important Limitations

- The dataset is synthetic and is not representative of verified real-world lending outcomes.
- Previous loan defaults has a perfect association with rejection in this dataset, which may indicate a synthetic target shortcut.
- The dataset documentation does not establish when loan interest rates are assigned. Potential target leakage needs further investigation.
- Feature importance describes model reliance and does not imply causation.
- The same test set was reused in the model comparison experiments, so comparisons are exploratory and may reflect selection bias.
- Model probabilities are not necessarily calibrated real-world probabilities.
- The model has not been validated on independent real-world lending data.
- This project is educational and experimental, not a real lending or financial decision system.

## Future Improvements

- Validate the approach on independent external data where appropriate and permitted.
- Evaluate and apply probability calibration.
- Assess fairness and potential bias across relevant groups.
- Improve monitoring, deployment, and model lifecycle practices if the project is extended.

## Author

**Amna Khalil** · [AmnaKhalil96](https://github.com/AmnaKhalil96)
