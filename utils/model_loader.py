"""Load and validate the project's saved prediction pipeline."""

from pathlib import Path

import joblib
import streamlit as st


FEATURES = [
    "person_age",
    "person_gender",
    "person_education",
    "person_income",
    "person_emp_exp",
    "person_home_ownership",
    "loan_amnt",
    "loan_intent",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
    "previous_loan_defaults_on_file",
]


@st.cache_resource(show_spinner="Loading the trained Decision Tree pipeline…")
def load_model(model_path: str):
    """Load the original fitted artifact once per Streamlit process."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    model = joblib.load(path)
    model_features = getattr(model, "feature_names_in_", None)
    if model_features is not None and list(model_features) != FEATURES:
        raise ValueError(
            "The saved pipeline feature names do not match the expected 13-column schema."
        )
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The saved artifact does not expose predict().")
    if not callable(getattr(model, "predict_proba", None)):
        raise TypeError("The saved artifact does not expose predict_proba().")
    return model
