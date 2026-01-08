import streamlit as st
import joblib
import numpy as np

st.title("Medical Insurance Cost Prediction")

model = joblib.load("rf_model.pkl")

age = st.number_input("Age", min_value=1, max_value=100)
bmi = st.number_input("BMI", min_value=10.0, max_value=50.0)
children = st.number_input("Children", min_value=0, max_value=10)
sex = st.selectbox("Sex", ["Male", "Female"])
smoker = st.selectbox("Smoker", ["Yes", "No"])
region = st.selectbox("Region", ["Northwest", "Northeast", "Southwest", "Southeast"])

sex = 1 if sex == "Male" else 0
smoker = 1 if smoker == "Yes" else 0
region_encoded = [0, 0, 0, 0]
region_map = {
    "Northwest": 0,
    "Northeast": 1,
    "Southwest": 2,
    "Southeast": 3
}
region_encoded[region_map[region]] = 1

input_data = np.array([[age, bmi, children, sex, smoker] + region_encoded])

if st.button("Predict"):
    prediction = model.predict(input_data)
    st.success(f"Predicted Insurance Cost: ${prediction[0]:,.2f}")
