import streamlit as st
import pickle
import pandas as pd

# Load model and scaler
model = pickle.load(open("models/model.pkl", "rb"))
scaler = pickle.load(open("models/scaler.pkl", "rb"))

# Title
st.title("Customer Churn Prediction using Machine Learning")
st.write("Enter Customer Details Below:")

# Inputs
tenure = st.number_input("Tenure (months)", 0, 72)
MonthlyCharges = st.number_input("Monthly Charges", 0.0, 200.0)
TotalCharges = st.number_input("Total Charges", 0.0, 10000.0)

Contract = st.selectbox(
    "Contract",
    ["Month-to-month", "One year", "Two year"]
)

PaymentMethod = st.selectbox(
    "Payment Method",
    [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]
)

OnlineSecurity = st.selectbox(
    "Online Security",
    ["No", "Yes", "No internet service"]
)

TechSupport = st.selectbox(
    "Tech Support",
    ["No", "Yes", "No internet service"]
)

# Manual Encoding (Fast & Reliable)

contract_map = {
    "Month-to-month": 0,
    "One year": 1,
    "Two year": 2
}

payment_map = {
    "Electronic check": 0,
    "Mailed check": 1,
    "Bank transfer (automatic)": 2,
    "Credit card (automatic)": 3
}

security_map = {
    "No": 0,
    "Yes": 1,
    "No internet service": 2
}

support_map = {
    "No": 0,
    "Yes": 1,
    "No internet service": 2
}

# Create input dataframe
input_df = pd.DataFrame({
    "TotalCharges": [TotalCharges],
    "MonthlyCharges": [MonthlyCharges],
    "tenure": [tenure],
    "Contract": [contract_map[Contract]],
    "PaymentMethod": [payment_map[PaymentMethod]],
    "OnlineSecurity": [security_map[OnlineSecurity]],
    "TechSupport": [support_map[TechSupport]]
})

# Scale input
scaled_data = scaler.transform(input_df)

# Prediction
if st.button("Predict Churn"):

    prediction = model.predict(scaled_data)

    if prediction[0] == 1:
        st.error("This customer is likely to CHURN.")
    else:
        st.success("This customer is likely to STAY.")