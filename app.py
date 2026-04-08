import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="AI Bias Audit Dashboard", layout="wide")

# ---------- HEADER ----------
st.title("Algorithmic Bias Detection and Mitigation Dashboard")
st.markdown("#### Government Loan Approval System — Fairness Audit using Explainable AI")

st.markdown(
"""
This dashboard demonstrates how **algorithmic bias** can influence automated decisions.
We simulate a government loan approval dataset and show how removing a biased feature
improves fairness across demographic groups.
"""
)

# ---------- SIDEBAR ----------
st.sidebar.header("Controls")
generate = st.sidebar.button("Generate Biased Dataset")
mitigate = st.sidebar.button("Mitigate Bias")

# ---------- DATA GENERATION ----------
if generate:
    n = 50000
    location = np.random.choice(["Urban", "Rural"], n, p=[0.5, 0.5])
    income = np.random.randint(10000, 100000, n)

    data = pd.DataFrame({
        "income": income,
        "location": location
    })

    # Biased rule
    data["loan_approved"] = np.where(
        (data["income"] > 50000) & (data["location"] == "Urban"),
        "Yes", "No"
    )

    st.session_state.data = data
    st.success("Biased dataset generated successfully!")

# ---------- BEFORE MITIGATION ----------
if "data" in st.session_state:
    st.subheader("Dataset Sample (Before Mitigation)")
    st.dataframe(st.session_state.data.head(15), use_container_width=True)

    st.subheader("Bias BEFORE Mitigation")
    before = st.session_state.data.groupby(["location", "loan_approved"]).size().unstack()
    st.bar_chart(before)

# ---------- MITIGATION ----------
if mitigate and "data" in st.session_state:
    data = st.session_state.data.copy()

    # Fair rule (remove location dependency)
    data["loan_approved"] = np.where(data["income"] > 50000, "Yes", "No")

    st.session_state.fixed = data
    st.success("Bias mitigated using fair decision rule!")

# ---------- AFTER MITIGATION ----------
if "fixed" in st.session_state:
    st.subheader("Dataset Sample (After Mitigation)")
    st.dataframe(st.session_state.fixed.head(15), use_container_width=True)

    st.subheader("Bias AFTER Mitigation")
    after = st.session_state.fixed.groupby(["location", "loan_approved"]).size().unstack()
    st.bar_chart(after)

# ---------- INTERACTIVE TEST CASE ----------
st.markdown("---")
st.header("Test Individual Case")

st.write("Enter a person's details to observe how bias affects decisions.")

col1, col2 = st.columns(2)

with col1:
    user_income = st.number_input("Enter Income", min_value=10000, max_value=100000, value=60000)

with col2:
    user_location = st.selectbox("Select Location", ["Urban", "Rural"])

if st.button("Check Decision"):

    # BEFORE mitigation (biased)
    if user_income > 50000 and user_location == "Urban":
        before_decision = "Approved"
    else:
        before_decision = "Rejected"

    # AFTER mitigation (fair)
    if user_income > 50000:
        after_decision = "Approved"
    else:
        after_decision = "Rejected"

    st.subheader("Decision Comparison")
    st.write(f"**Before Mitigation (Biased Model):** {before_decision}")
    st.write(f"**After Mitigation (Fair Model):** {after_decision}")

    if before_decision != after_decision:
        st.success("This case was unfairly treated before mitigation and is corrected now!")
    else:
        st.info("This case is unaffected by bias.")

# ---------- FOOTER ----------
st.markdown("---")
st.caption("Built with Streamlit | Demonstration of Bias Detection & Fairness Improvement in AI Systems")