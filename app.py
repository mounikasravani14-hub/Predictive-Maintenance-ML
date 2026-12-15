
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

try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error("Model file not found. Please check the artifacts folder.")
    st.stop()
except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Collect sensor inputs
st.subheader("Engine Sensor Readings")

with st.form("prediction_form"):

    engine_rpm = st.number_input(
        "Engine rpm",
        min_value=0,
        value=746,
        step=1
    )

    lub_oil_pressure = st.number_input(
        "Lub oil pressure",
        min_value=0.0,
        value=3.2,
        step=0.1
    )

    fuel_pressure = st.number_input(
        "Fuel pressure",
        min_value=0.0,
        value=6.2,
        step=0.1
    )

    coolant_pressure = st.number_input(
        "Coolant pressure",
        min_value=0.0,
        value=2.2,
        step=0.1
    )

    lub_oil_temp = st.number_input(
        "lub oil temp",
        min_value=0.0,
        value=76.8,
        step=0.1
    )

    coolant_temp = st.number_input(
        "Coolant temp",
        min_value=0.0,
        value=78.4,
        step=0.1
    )

    submitted = st.form_submit_button(
        "Predict Engine Condition"
    )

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
    try:
        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("Predicted Condition: Faulty Engine")
        else:
            st.success("Predicted Condition: Healthy Engine")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
