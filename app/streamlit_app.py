"""Churn risk demo (Streamlit).   streamlit run streamlit_app.py"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
RULES = json.load(open(BASE_DIR / "input_rules.json", encoding="utf-8"))
pipeline = joblib.load(BASE_DIR / "churn_pipeline.joblib")

st.set_page_config(page_title="PageLeaf Churn Risk Demo", page_icon="📚", layout="centered")
st.title("PageLeaf Churn Risk Predictor (Demo)")
st.caption("⚠️ Practice model built on fictional data. For educational demonstration only — not for real business decisions.")

NUMERIC_FIELDS = [
    ("monthly_fee_inr", "Monthly Fee (INR)", "249"),
    ("tenure_months", "Tenure (Months)", "6"),
    ("books_read_last_30d", "Books Read (Last 30 Days)", "3"),
    ("avg_session_min", "Average Session (Minutes)", "18.5"),
    ("support_tickets_90d", "Support Tickets (Last 90 Days)", "1"),
    ("app_rating", "App Rating (1.0 to 5.0)", "3.5"),
    ("days_since_last_login", "Days Since Last Login", "7"),
]

CATEGORICAL_FIELDS = [
    ("region", "Region"),
    ("plan", "Subscription Plan"),
    ("autopay", "Autopay Enabled"),
    ("discount_used", "Discount Used"),
]


def validate_inputs(raw_num, cat_vals):
    errors = []
    cleaned = {}

    for col, label, _ in NUMERIC_FIELDS:
        val_str = raw_num[col].strip()
        lo, hi = RULES["numeric_ranges_seen_in_data"][col]
        if val_str == "":
            errors.append(f"**{label}** cannot be empty. Enter a number between `{lo}` and `{hi}`.")
            continue
        try:
            num = float(val_str)
        except ValueError:
            errors.append(f"**{label}** must be a valid number (got `{val_str}`).")
            continue
        if num < 0:
            errors.append(f"**{label}** cannot be negative (`{num}`). Allowed range: `{lo}` to `{hi}`.")
        elif num < lo or num > hi:
            errors.append(f"**{label}** (`{num}`) is outside the expected range (`{lo}` to `{hi}`).")
        else:
            cleaned[col] = num

    for col, label in CATEGORICAL_FIELDS:
        val = cat_vals[col]
        allowed = RULES["allowed_values"][col]
        if val not in allowed:
            errors.append(f"**{label}** must be one of {allowed}.")
        else:
            cleaned[col] = val

    return cleaned, errors


def get_top_reasons(row_dict):
    reasons = []
    if row_dict["app_rating"] <= 2.5:
        reasons.append(f"Low app rating ({row_dict['app_rating']}/5.0) strongly increases churn risk.")
    elif row_dict["app_rating"] >= 4.0:
        reasons.append(f"Strong app rating ({row_dict['app_rating']}/5.0) helps retain the customer.")

    if row_dict["books_read_last_30d"] <= 1:
        reasons.append(f"Low recent reading activity ({int(row_dict['books_read_last_30d'])} books in 30 days) signals disengagement.")
    elif row_dict["books_read_last_30d"] >= 4:
        reasons.append(f"High recent engagement ({int(row_dict['books_read_last_30d'])} books read in 30 days) lowers churn risk.")

    if row_dict["days_since_last_login"] >= 14:
        reasons.append(f"Long inactivity gap ({int(row_dict['days_since_last_login'])} days since last login) raises churn risk.")
    elif row_dict["days_since_last_login"] <= 4:
        reasons.append(f"Recent login activity ({int(row_dict['days_since_last_login'])} days ago) indicates active habit.")

    if row_dict["autopay"] == "no":
        reasons.append("Autopay is turned off (`no`), adding manual renewal friction.")
    else:
        reasons.append("Autopay is enabled (`yes`), reducing accidental drop-off.")

    if row_dict["plan"] == "Basic":
        reasons.append("`Basic` plan subscribers historically show higher churn than `Premium` subscribers.")
    elif row_dict["plan"] == "Premium":
        reasons.append("`Premium` plan tier is associated with stronger retention.")

    if row_dict["support_tickets_90d"] >= 2:
        reasons.append(f"Multiple recent support tickets ({int(row_dict['support_tickets_90d'])} in 90 days) indicate friction.")

    return reasons[:4]


with st.form("customer_form"):
    st.subheader("Enter Customer Details")
    col1, col2 = st.columns(2)

    cat_inputs = {}
    for idx, (col, label) in enumerate(CATEGORICAL_FIELDS):
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            cat_inputs[col] = st.selectbox(label, RULES["allowed_values"][col])

    num_inputs = {}
    for idx, (col, label, default_val) in enumerate(NUMERIC_FIELDS):
        lo, hi = RULES["numeric_ranges_seen_in_data"][col]
        target_col = col1 if idx % 2 == 0 else col2
        with target_col:
            num_inputs[col] = st.text_input(
                f"{label} [{lo} – {hi}]",
                value=default_val,
            )

    submitted = st.form_submit_button("Predict Churn Risk", use_container_width=True)

if submitted:
    cleaned_data, validation_errors = validate_inputs(num_inputs, cat_inputs)

    if validation_errors:
        st.error("Please fix the following input validation errors:")
        for err in validation_errors:
            st.markdown(f"- {err}")
    else:
        row_df = pd.DataFrame([cleaned_data])
        risk_prob = float(pipeline.predict_proba(row_df)[0, 1])
        risk_pct = risk_prob * 100

        if risk_prob >= 0.60:
            band = "High Risk"
            st.error(f"### Predicted Churn Risk: {risk_pct:.1f}% ({band})")
        elif risk_prob >= 0.35:
            band = "Medium Risk"
            st.warning(f"### Predicted Churn Risk: {risk_pct:.1f}% ({band})")
        else:
            band = "Low Risk"
            st.success(f"### Predicted Churn Risk: {risk_pct:.1f}% ({band})")

        st.progress(min(max(risk_prob, 0.0), 1.0))

        st.subheader("Main Reasons Behind This Prediction")
        for reason in get_top_reasons(cleaned_data):
            st.markdown(f"- {reason}")