"""
GENML801 - Group 6 - Customer Churn Prediction (SVM)
Streamlit app that loads the saved SVM model and the scaler (joblib)
and predicts whether a telecom customer will leave (churn) or stay.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------
# 1. Load the saved model and scaler (same folder as app.py)
# ---------------------------------------------------------------
BASE_DIR = Path(__file__).parent


@st.cache_resource
def load_files():
    model = joblib.load(BASE_DIR / "group6_svm_model.joblib")
    scaler = joblib.load(BASE_DIR / "group6_scaler.joblib")
    return model, scaler


model, scaler = load_files()

# ---------------------------------------------------------------
# 2. Features in the EXACT same order and with the EXACT same names
#    as X in the notebook (note the double spaces in 3 names)
# ---------------------------------------------------------------
FEATURES = [
    "Call  Failure",
    "Complains",
    "Subscription  Length",
    "Charge  Amount",
    "Seconds of Use",
    "Frequency of use",
    "Frequency of SMS",
    "Distinct Called Numbers",
    "Age Group",
    "Tariff Plan",
    "Status",
    "Age",
    "Customer Value",
]

# ---------------------------------------------------------------
# 3. Page
# ---------------------------------------------------------------
st.set_page_config(page_title="Customer Churn Prediction", page_icon="📞")
st.title("📞 Customer Churn Prediction")
st.write(
    "**GENML801 – Group 6** | Model: Support Vector Machine (SVM)  \n"
    "Enter the details of a telecom customer. The model predicts if the "
    "customer will **leave the company (churn)** or **stay**."
)
st.divider()

# ---------------------------------------------------------------
# 4. One input for each feature (ranges come from the dataset)
# ---------------------------------------------------------------
col1, col2 = st.columns(2)

with col1:
    call_failure = st.number_input(
        "Call Failure (number of failed calls)", min_value=0, max_value=36, value=8, step=1
    )
    complains = st.selectbox(
        "Complains (did the customer complain?)",
        options=[0, 1],
        format_func=lambda v: "No (0)" if v == 0 else "Yes (1)",
    )
    subscription_length = st.number_input(
        "Subscription Length (months)", min_value=3, max_value=47, value=38, step=1
    )
    charge_amount = st.number_input(
        "Charge Amount (0 = lowest, 10 = highest)", min_value=0, max_value=10, value=0, step=1
    )
    seconds_of_use = st.number_input(
        "Seconds of Use (total)", min_value=0, max_value=17090, value=4370, step=10
    )
    frequency_of_use = st.number_input(
        "Frequency of use (total number of calls)", min_value=0, max_value=255, value=71, step=1
    )
    frequency_of_sms = st.number_input(
        "Frequency of SMS (total number of SMS)", min_value=0, max_value=522, value=5, step=1
    )

with col2:
    distinct_called_numbers = st.number_input(
        "Distinct Called Numbers", min_value=0, max_value=97, value=17, step=1
    )
    age_group = st.selectbox(
        "Age Group (1 = youngest, 5 = oldest)", options=[1, 2, 3, 4, 5], index=2
    )
    tariff_plan = st.selectbox(
        "Tariff Plan",
        options=[1, 2],
        format_func=lambda v: "Plan 1 (pay as you go)" if v == 1 else "Plan 2 (contractual)",
    )
    status = st.selectbox(
        "Status",
        options=[1, 2],
        format_func=lambda v: "1 (active)" if v == 1 else "2 (not active)",
    )
    age = st.number_input("Age (years)", min_value=15, max_value=55, value=30, step=1)
    customer_value = st.number_input(
        "Customer Value (calculated value of the customer)",
        min_value=0.0,
        max_value=2165.28,
        value=197.64,
        step=1.0,
    )

# ---------------------------------------------------------------
# 5. Predict
# ---------------------------------------------------------------
if st.button("Predict", type="primary"):
    # a) one row, same column order and names as in the notebook
    row = pd.DataFrame(
        [[
            call_failure, complains, subscription_length, charge_amount,
            seconds_of_use, frequency_of_use, frequency_of_sms,
            distinct_called_numbers, age_group, tariff_plan, status,
            age, customer_value,
        ]],
        columns=FEATURES,
    )

    # b) same scaler as in the notebook (no encoding needed: all columns are numbers)
    row_scaled = scaler.transform(row)

    # c) prediction
    prediction = int(model.predict(row_scaled)[0])

    # d) SVM decision score: > 0 means "churn", < 0 means "stay".
    #    We turn it into a 0-100 % risk score with a sigmoid, only to explain it simply.
    score = float(model.decision_function(row_scaled)[0])
    risk = 1 / (1 + np.exp(-score))
    risk_percent = risk * 100

    st.divider()
    st.subheader("Result")
    if prediction == 1:
        st.error("⚠️ This customer is **likely to LEAVE** (churn).")
        st.write(
            "Suggested action: the retention team should contact this customer "
            "(a call, an offer, or solving a complaint)."
        )
    else:
        st.success("✅ This customer is **likely to STAY**.")
        st.write("No urgent retention action is needed.")

    st.metric("Churn risk score", f"{risk_percent:.1f} %")
    st.progress(min(max(risk, 0.0), 1.0))
    st.caption(
        "The SVM gives a decision score (raw value: "
        f"{score:.3f}). A score above 0 means 'will leave', below 0 means 'will stay'. "
        "The % above is a simple conversion of this score to help reading it; "
        "it is not a calibrated probability."
    )

    with st.expander("Show the values sent to the model"):
        st.dataframe(row)

st.divider()
st.caption(
    "Model trained on the Iranian Churn Dataset (UCI). "
    "Test-set results of the SVM: accuracy 93.3 %, precision 93.2 %, recall 61.8 %."
)
