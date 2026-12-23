"""Loan Approval Intelligence — an educational prediction dashboard."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.model_loader import FEATURES, load_model
from utils.prediction import predict_application
from utils.visualizations import comparison_chart, confusion_matrix_chart, importance_chart


ROOT = Path(__file__).resolve().parent
CSS_PATH = ROOT / "assets" / "custom.css"
MODEL_PATH = ROOT / "loan_approval_decision_tree_pipeline.joblib"

st.set_page_config(
    page_title="Loan Approval Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_styles():
    st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def card(label: str, value: str, icon: str, detail: str = ""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-top"><span>{label}</span>'
        f'<span class="metric-icon">{icon}</span></div><div class="metric-value">{value}</div>'
        f'<div class="metric-detail">{detail}</div></div>',
        unsafe_allow_html=True,
    )


def section_heading(eyebrow: str, title: str, description: str = ""):
    st.markdown(
        f'<div class="section-heading"><div class="eyebrow">{eyebrow}</div>'
        f'<h2>{title}</h2><p>{description}</p></div>',
        unsafe_allow_html=True,
    )


def navigate(page: str):
    st.session_state.active_page = page
    st.query_params["page"] = page


def render_nav():
    pages = ["Overview", "Loan Prediction", "Model Insights", "Model Comparison", "About the Project"]
    active = st.session_state.get("active_page", "Overview")
    with st.container(key="top_nav"):
        cols = st.columns([1.45, 1.05, 1.35, 1.45, 1.45, 1.5])
        with cols[0]:
            st.markdown('<div class="brand-lockup"><div class="brand-mark">◈</div><div><strong>Northstar</strong><span>LOAN INTELLIGENCE</span></div></div>', unsafe_allow_html=True)
        for idx, page in enumerate(pages, start=1):
            with cols[idx]:
                st.button(page, key=f"nav_{page}", on_click=navigate, args=(page,), type="primary" if active == page else "secondary", width="stretch")


def render_overview():
    with st.container(key="hero_panel"):
        left, right = st.columns([1.1, 0.9], gap="small")
        with left:
            st.markdown(
                '<div class="hero-copy"><div class="eyebrow light">DECISION SUPPORT · MODEL A</div>'
                '<h1>Loan Approval<br>Intelligence</h1>'
                '<p class="hero-lead">Explore data-driven loan approval predictions powered by Machine Learning.</p>'
                '<p class="hero-sub">A trained Decision Tree classification pipeline turns applicant information into an experimental model estimate, with the research and limitations in view.</p></div>',
                unsafe_allow_html=True,
            )
            with st.container(key="hero_cta"):
                st.button("Start Loan Assessment", key="cta_start_assessment", on_click=navigate, args=("Loan Prediction",), type="primary")
        with right:
            st.markdown(
                '<div class="hero-aside"><div class="orbit orbit-one"></div><div class="orbit orbit-two"></div>'
                '<div class="hero-emblem"><span>◈</span><small>MODEL A<br>DECISION TREE</small></div>'
                '<div class="hero-caption">A clearer view of<br>the decision process</div></div>',
                unsafe_allow_html=True,
            )
    cols = st.columns(6, gap="small")
    items = [
        ("Dataset records", "44,993", "▤", "Cleaned applications"),
        ("Input features", "13", "⌘", "Original fields"),
        ("Selected model", "Decision Tree", "◈", "Model A · all features"),
        ("Test accuracy", "91.13%", "↗", "Held-out test split"),
        ("F1 score", "79.51%", "◎", "Approved class"),
        ("ROC-AUC", "0.9403", "⌁", "Held-out test split"),
    ]
    for col, item in zip(cols, items):
        with col:
            card(*item)
    st.markdown('<div class="content-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        section_heading("THE PROJECT", "A research project, made explorable", "The dashboard brings the notebook’s final pipeline, evaluation and feature analysis into one practical interface.")
        st.markdown('<div class="body-card"><p>The model was trained on a cleaned synthetic dataset of 44,993 applications. Applicants can explore how the saved Decision Tree classifies a sample record, while the insights pages explain how it performed and which fields it relied on.</p><div class="inline-note"><span class="note-dot"></span><span>Educational and experimental use only. This is not a lending decision system.</span></div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="workflow-card"><div class="workflow-title"><span class="eyebrow">FROM DATA TO ESTIMATE</span><span class="workflow-index">01 — 04</span></div>'
                    '<div class="mini-step"><span class="step-num">01</span><div><b>Prepare</b><small>Clean and explore the synthetic records</small></div></div>'
                    '<div class="mini-step"><span class="step-num">02</span><div><b>Transform</b><small>Pipeline encodes categories and carries numeric fields</small></div></div>'
                    '<div class="mini-step"><span class="step-num">03</span><div><b>Classify</b><small>Tuned Decision Tree estimates the binary class</small></div></div>'
                    '<div class="mini-step"><span class="step-num">04</span><div><b>Evaluate</b><small>Test metrics and feature ablations frame results</small></div></div></div>', unsafe_allow_html=True)
    st.markdown('<div class="footer-note">Synthetic data · 13 original input fields · one saved preprocessing and classification pipeline</div>', unsafe_allow_html=True)


def reset_form():
    for key in [f"field_{feature}" for feature in FEATURES]:
        st.session_state.pop(key, None)
    st.session_state.pop("last_prediction", None)


def clear_prediction():
    """Hide a result as soon as the applicant edits any input."""
    st.session_state.pop("last_prediction", None)


def render_prediction(model):
    section_heading("INTERACTIVE ASSESSMENT", "Loan prediction", "Enter a sample applicant profile to see the saved pipeline’s output. All fields are passed as raw values to the original model.")
    left, right = st.columns(2, gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="form-section-title"><span class="form-icon">01</span><div><h3>Personal information</h3><p>Applicant profile and income</p></div></div>', unsafe_allow_html=True)
            age = st.number_input("Age", min_value=20, max_value=94, value=30, step=1, help="Cleaned dataset range: 20 to 94 years.", key="field_person_age", on_change=clear_prediction)
            gender = st.selectbox("Gender", ["female", "male"], help="Categories present in the dataset.", key="field_person_gender", on_change=clear_prediction)
            education = st.selectbox("Education", ["High School", "Associate", "Bachelor", "Master", "Doctorate"], key="field_person_education", on_change=clear_prediction)
            experience = st.number_input("Employment experience (years)", min_value=0, max_value=76, value=5, step=1, help="Dataset maximum: 76 years.", key="field_person_emp_exp", on_change=clear_prediction)
            income = st.number_input("Annual income ($)", min_value=8000, max_value=2448661, value=67000, step=1000, help="Dataset observed range: $8,000 to $2,448,661.", key="field_person_income", on_change=clear_prediction)
        with st.container(border=True):
            st.markdown('<div class="form-section-title"><span class="form-icon">03</span><div><h3>Credit information</h3><p>Credit profile and prior history</p></div></div>', unsafe_allow_html=True)
            history = st.number_input("Credit history length (years)", min_value=2, max_value=30, value=7, step=1, key="field_cb_person_cred_hist_length", on_change=clear_prediction)
            score = st.number_input("Credit score", min_value=390, max_value=784, value=640, step=1, key="field_credit_score", on_change=clear_prediction)
            defaults = st.selectbox("Previous loan defaults", ["No", "Yes"], help="In this synthetic dataset, this field has a perfect association with rejection.", key="field_previous_loan_defaults_on_file", on_change=clear_prediction)
    with right:
        with st.container(border=True):
            st.markdown('<div class="form-section-title"><span class="form-icon">02</span><div><h3>Financial information</h3><p>Housing, purpose and loan terms</p></div></div>', unsafe_allow_html=True)
            home = st.selectbox("Home ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"], key="field_person_home_ownership", on_change=clear_prediction)
            amount = st.number_input("Loan amount ($)", min_value=500, max_value=35000, value=10000, step=500, key="field_loan_amnt", on_change=clear_prediction)
            intent = st.selectbox("Loan intent", ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"], key="field_loan_intent", on_change=clear_prediction)
            rate = st.number_input("Loan interest rate (%)", min_value=5.42, max_value=20.0, value=11.01, step=0.01, format="%.2f", help="Dataset observed range: 5.42% to 20.00%.", key="field_loan_int_rate", on_change=clear_prediction)
            ratio = st.number_input("Loan as share of income", min_value=0.0, max_value=0.66, value=0.12, step=0.01, format="%.2f", help="Loan-to-income ratio; use a decimal between 0.00 and 0.66.", key="field_loan_percent_income", on_change=clear_prediction)
        st.markdown('<div class="form-tip"><span>i</span><p>Ranges follow the cleaned dataset’s observed minimum and maximum values. They are input guards, not lending eligibility rules.</p></div>', unsafe_allow_html=True)
    submit_col, reset_col = st.columns([1, 0.36])
    with submit_col:
        submitted = st.button("Predict loan status  →", type="primary", width="stretch")
    with reset_col:
        st.button("Reset form", on_click=reset_form, width="stretch")
    if submitted:
        values = {
            "person_age": float(age), "person_gender": gender, "person_education": education,
            "person_income": float(income), "person_emp_exp": int(experience),
            "person_home_ownership": home, "loan_amnt": float(amount), "loan_intent": intent,
            "loan_int_rate": float(rate), "loan_percent_income": float(ratio),
            "cb_person_cred_hist_length": float(history), "credit_score": int(score),
            "previous_loan_defaults_on_file": defaults,
        }
        try:
            result = predict_application(model, values)
            st.session_state.last_prediction = result
        except Exception as exc:
            st.error(f"Prediction could not be completed: {exc}")

    result = st.session_state.get("last_prediction")
    if result:
        approved = result["prediction"] == 1
        status = "Approved" if approved else "Rejected"
        probability = result["approved_probability"]
        tone = "approved" if approved else "rejected"
        st.markdown(f'<div class="result-card {tone}"><div class="result-heading"><div><div class="eyebrow">MODEL ESTIMATE</div><h2>Predicted Status: {status}</h2><p>{"The saved pipeline classified this profile as class 1." if approved else "The saved pipeline classified this profile as class 0."}</p></div><div class="result-symbol">{"✓" if approved else "–"}</div></div><div class="probability-grid"><div><span>Approval probability</span><b>{probability:.1%}</b></div><div><span>Rejection probability</span><b>{result["rejected_probability"]:.1%}</b></div></div><div class="prob-bars"><div class="prob-bar-row approval"><div><span>Approved</span><b>{probability:.1%}</b></div><div class="prob-track"><span style="width:{probability * 100:.2f}%"></span></div></div><div class="prob-bar-row rejection"><div><span>Rejected</span><b>{result["rejected_probability"]:.1%}</b></div><div class="prob-track"><span style="width:{result["rejected_probability"] * 100:.2f}%"></span></div></div></div><div class="result-disclaimer">This is an experimental machine learning prediction, not an actual bank approval decision or a guarantee of loan acceptance. Model probabilities are not necessarily calibrated real-world probabilities.</div></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown(f'<div class="result-card {tone}"><div class="result-heading"><div><div class="eyebrow">MODEL ESTIMATE</div><h2>Predicted Status: {status}</h2><p>{"The saved pipeline classified this profile as class 1." if approved else "The saved pipeline classified this profile as class 0."}</p></div><div class="result-symbol">{"✓" if approved else "–"}</div></div><div class="probability-grid"><div><span>Approval probability</span><b>{probability:.1%}</b></div><div><span>Rejection probability</span><b>{result["rejected_probability"]:.1%}</b></div></div><div class="prob-bars"><div class="prob-bar-row approval"><div><span>Approved</span><b>{probability:.1%}</b></div><div class="prob-track"><span style="width:{probability * 100:.2f}%"></span></div></div><div class="prob-bar-row rejection"><div><span>Rejected</span><b>{result["rejected_probability"]:.1%}</b></div><div class="prob-track"><span style="width:{result["rejected_probability"] * 100:.2f}%"></span></div></div></div><div class="result-disclaimer">This is an experimental machine learning prediction, not an actual bank approval decision or a guarantee of loan acceptance. Model probabilities are not necessarily calibrated real-world probabilities.</div></div>', unsafe_allow_html=True)


def render_insights():
    section_heading("MODEL A · ALL FEATURES", "What the model learned", "Test-set findings from the notebook’s selected tuned Decision Tree classifier.")
    features = ["Previous loan defaults", "Loan interest rate", "Loan / income", "Personal income", "Home ownership", "Loan intent", "Credit score", "Loan amount"]
    importance = [0.4554, 0.1408, 0.1329, 0.1012, 0.0644, 0.0383, 0.0260, 0.0128]
    left, right = st.columns([1.15, 0.85], gap="large")
    with left:
        with st.container(border=True):
            st.markdown('<div class="chart-card-head"><div><span class="eyebrow">FEATURE IMPORTANCE</span><h3>Top original features</h3></div><span class="chart-tag">Model A</span></div>', unsafe_allow_html=True)
            st.plotly_chart(importance_chart(features, importance), width="stretch", config={"displayModeBar": False})
    with right:
        with st.container(border=True):
            st.markdown('<div class="chart-card-head"><div><span class="eyebrow">HELD-OUT TEST SET</span><h3>Evaluation metrics</h3></div><span class="chart-tag">20% split</span></div>', unsafe_allow_html=True)
            for label, value in [("Accuracy", "91.13%"), ("Precision", "81.73%"), ("Recall", "77.40%"), ("F1 score", "79.51%"), ("ROC-AUC", "0.9403")]:
                st.markdown(f'<div class="metric-row"><span>{label}</span><b>{value}</b></div>', unsafe_allow_html=True)
    c1, c2 = st.columns([0.9, 1.1], gap="large")
    with c1:
        with st.container(border=True):
            st.markdown('<div class="chart-card-head"><div><span class="eyebrow">CLASSIFICATION DETAIL</span><h3>Confusion matrix</h3></div></div>', unsafe_allow_html=True)
            st.plotly_chart(confusion_matrix_chart([[6653, 346], [452, 1548]]), width="stretch", config={"displayModeBar": False})
            st.markdown('<div class="matrix-key"><span><i class="key-good"></i>Correct classifications</span><span><i class="key-miss"></i>Incorrect classifications</span></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="insight-card"><span class="eyebrow">READING THE RESULT</span><h3>Defaults lead the ranking</h3><p>Previous loan defaults was the most important feature in Model A. Interest rate, loan-to-income ratio and personal income also contributed meaningfully to the tree’s splits.</p><p>These importance values describe how much the fitted model relied on features in this dataset. They do not show that a feature causes an outcome.</p><div class="insight-callout">The dataset shows a perfect association between a prior default and rejection. Treat the strong score and this feature’s influence with caution.</div></div>', unsafe_allow_html=True)


def render_comparison():
    section_heading("FEATURE ABLATION EXPERIMENTS", "Four tuned Decision Trees", "Each model was independently tuned. Scores below reproduce the notebook’s reported test and cross-validation results.")
    df = pd.DataFrame({
        "Model": ["Model A · All features", "Model B · Without defaults", "Model C · Without defaults & rate", "Model D · Without rate"],
        "Accuracy": [0.9113, 0.9018, 0.8709, 0.8813],
        "Precision": [0.8173, 0.8843, 0.8014, 0.7566],
        "Recall": [0.7740, 0.6420, 0.5570, 0.6870],
        "F1": [0.7951, 0.7439, 0.6572, 0.7201],
        "ROC-AUC": [0.9403, 0.9100, 0.8387, 0.9189],
        "CV F1": [0.8019, 0.7511, 0.6542, 0.7272],
    })
    cols = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV F1"]
    styled = df.style.format({column: "{:.4f}" for column in cols}).highlight_max(subset=cols, axis=0, props="background-color: #DCEFEB; color: #142B3B; font-weight: 700;")
    with st.container(border=True):
        st.markdown('<div class="chart-card-head"><div><span class="eyebrow">BENCHMARK SUMMARY</span><h3>Reported model metrics</h3></div><span class="chart-tag">Best per metric highlighted</span></div>', unsafe_allow_html=True)
        st.dataframe(styled, hide_index=True, width="stretch")
    st.markdown('<div class="content-gap"></div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown('<div class="chart-card-head"><div><span class="eyebrow">SIDE-BY-SIDE</span><h3>Metric profile</h3></div></div>', unsafe_allow_html=True)
        st.plotly_chart(comparison_chart(df["Model"].tolist(), cols, df[cols].values.tolist()), width="stretch", config={"displayModeBar": False})
    a, b = st.columns(2, gap="large")
    with a:
        st.markdown('<div class="comparison-note"><span class="badge-teal">OVERALL BENCHMARK</span><h3>Model A leads the overall comparison</h3><p>Model A has the strongest accuracy, recall, F1, ROC-AUC and cross-validation F1 in these experiments. It was selected as the best-performing benchmark.</p></div>', unsafe_allow_html=True)
    with b:
        st.markdown('<div class="comparison-note"><span class="badge-neutral">PRECISION LEADER</span><h3>Model B has the highest precision</h3><p>Removing previous defaults reduces recall and F1, but Model B reaches 0.8843 precision—the highest among the four tuned models.</p></div>', unsafe_allow_html=True)


def render_about():
    section_heading("PROJECT NOTES", "About the project", "An educational classification study with its evidence and limitations presented together.")
    left, right = st.columns([1.05, 0.95], gap="large")
    with left:
        st.markdown('<div class="body-card about-card"><span class="eyebrow">OBJECTIVE</span><h3>Predicting loan approval status</h3><p>The project explores binary loan approval prediction using Decision Tree classification. The final saved artifact contains the fitted preprocessing and tuned Model A classifier, and accepts the original raw feature names.</p><div class="dataset-stats"><div><span>Cleaned records</span><b>44,993</b></div><div><span>Original features</span><b>13</b></div><div><span>Target classes</span><b>2</b></div></div><div class="class-legend"><span><b class="class-one">1</b> Approved</span><span><b class="class-zero">0</b> Rejected</span></div></div>', unsafe_allow_html=True)
        st.markdown('<div class="workflow-list-card"><span class="eyebrow">MACHINE LEARNING WORKFLOW</span><div class="workflow-list">' + ''.join(f'<div><span>{i:02d}</span>{label}</div>' for i, label in enumerate(["Data Loading", "Data Cleaning", "Exploratory Data Analysis", "Feature Preprocessing", "Train-Test Split", "Decision Tree Training", "Hyperparameter Tuning", "Feature Ablation Experiments", "Model Evaluation", "Final Model Selection"], 1)) + '</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="limits-card"><span class="eyebrow">IMPORTANT LIMITATIONS</span><h3>Read before interpreting a prediction</h3>'
                    '<div class="limit-item"><span>01</span><p>The dataset is synthetic and may not reflect real lending conditions.</p></div>'
                    '<div class="limit-item"><span>02</span><p>Previous loan defaults has a perfect association with rejection in this dataset, suggesting a possible target-generation shortcut.</p></div>'
                    '<div class="limit-item"><span>03</span><p>The documentation does not establish when interest rates are assigned. Potential target leakage needs further investigation.</p></div>'
                    '<div class="limit-item"><span>04</span><p>Performance has not been validated on independent real-world lending data.</p></div>'
                    '<div class="limit-item"><span>05</span><p>Feature importance measures model reliance; it does not establish causation.</p></div>'
                    '<div class="limit-item"><span>06</span><p>Repeated experiments on a shared test set may introduce selection bias.</p></div>'
                    '<div class="limit-warning">Educational and experimental ML project. Not a validated lending decision system.</div></div>', unsafe_allow_html=True)


try:
    inject_styles()
    if "active_page" not in st.session_state:
        st.session_state.active_page = st.query_params.get("page", "Overview")
    if st.session_state.active_page not in ["Overview", "Loan Prediction", "Model Insights", "Model Comparison", "About the Project"]:
        st.session_state.active_page = "Overview"
    render_nav()
    st.markdown('<div class="top-rule"></div>', unsafe_allow_html=True)
    page = st.session_state.active_page
    if page == "Overview":
        render_overview()
    elif page == "Loan Prediction":
        try:
            model = load_model(str(MODEL_PATH))
            render_prediction(model)
        except Exception as exc:
            st.error("The trained model could not be loaded. Check that the original pipeline artifact is present and compatible.")
            st.exception(exc)
    elif page == "Model Insights":
        render_insights()
    elif page == "Model Comparison":
        render_comparison()
    else:
        render_about()
    st.markdown('<div class="app-footer"><span>Northstar · Loan Approval Intelligence</span><span>MODEL ESTIMATES ARE EXPERIMENTAL</span></div>', unsafe_allow_html=True)
except Exception as exc:
    st.error("The dashboard encountered an issue while rendering.")
    st.exception(exc)
