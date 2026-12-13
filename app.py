
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)

st.title("Predictive Maintenance System")
st.write(
    "Enter engine sensor readings to predict "
    "the engine condition."
)

# Load the committed model
MODEL_PATH = (
    Path(__file__).parent
    / "artifacts"
    / "best_gradient_boosting_model.pkl"
)

model = joblib.load(MODEL_PATH)

# Collect sensor inputs
st.subheader("Engine Sensor Readings")

with st.form("prediction_form"):

    engine_rpm = st.number_input("Engine rpm", value=0.0)
    lub_oil_pressure = st.number_input("Lub oil pressure", value=0.0)
    fuel_pressure = st.number_input("Fuel pressure", value=0.0)
    coolant_pressure = st.number_input("Coolant pressure", value=0.0)
    lub_oil_temp = st.number_input("lub oil temp", value=0.0)
    coolant_temp = st.number_input("Coolant temp", value=0.0)

    submitted = st.form_submit_button("Predict Engine Condition")

if submitted:

    # Store inputs in a DataFrame
    input_data = pd.DataFrame([{
        "Engine rpm": engine_rpm,
        "Lub oil pressure": lub_oil_pressure,
        "Fuel pressure": fuel_pressure,
        "Coolant pressure": coolant_pressure,
        "lub oil temp": lub_oil_temp,
        "Coolant temp": coolant_temp
    }])

    st.subheader("Submitted Sensor Data")
    st.dataframe(input_data)

    # Make prediction
    prediction = model.predict(input_data)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.error("Predicted Condition: Faulty Engine")
    else:
        st.success("Predicted Condition: Active Engine")
