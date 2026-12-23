"""Raw-input validation and prediction helpers."""

import pandas as pd

from utils.model_loader import FEATURES

VALID_CATEGORIES = {
    "person_gender": {"female", "male"},
    "person_education": {"High School", "Associate", "Bachelor", "Master", "Doctorate"},
    "person_home_ownership": {"RENT", "MORTGAGE", "OWN", "OTHER"},
    "loan_intent": {"EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"},
    "previous_loan_defaults_on_file": {"Yes", "No"},
}

NUMERIC_BOUNDS = {
    "person_age": (20, 94),
    "person_income": (8000, 2448661),
    "person_emp_exp": (0, 76),
    "loan_amnt": (500, 35000),
    "loan_int_rate": (5.42, 20.0),
    "loan_percent_income": (0.0, 0.66),
    "cb_person_cred_hist_length": (2, 30),
    "credit_score": (390, 784),
}


def make_input_frame(values: dict) -> pd.DataFrame:
    """Build a single raw row using the original model feature names and order."""
    frame = pd.DataFrame([{name: values[name] for name in FEATURES}], columns=FEATURES)
    if frame.isna().any().any():
        raise ValueError("Please provide a value for every application field.")
    for feature, categories in VALID_CATEGORIES.items():
        if frame.at[0, feature] not in categories:
            raise ValueError(f"Unsupported category for {feature}.")
    for feature, (minimum, maximum) in NUMERIC_BOUNDS.items():
        value = frame.at[0, feature]
        if not pd.api.types.is_number(value) or not minimum <= value <= maximum:
            raise ValueError(f"{feature} must be between {minimum} and {maximum}.")
    return frame


def predict_application(model, values: dict) -> dict:
    frame = make_input_frame(values)
    prediction = int(model.predict(frame)[0])
    classes = list(model.classes_)
    probabilities = model.predict_proba(frame)[0]
    probability_by_class = {int(label): float(prob) for label, prob in zip(classes, probabilities)}
    if prediction not in (0, 1) or 0 not in probability_by_class or 1 not in probability_by_class:
        raise ValueError("The saved model did not return the expected binary class labels 0 and 1.")
    return {
        "prediction": prediction,
        "rejected_probability": probability_by_class[0],
        "approved_probability": probability_by_class[1],
        "input": frame,
    }
