
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details below to predict "
    "the survival outcome using a Machine Learning model."
)

# Load the trained model only once
@st.cache_resource
def load_model():
    model = joblib.load("model.joblib")
    features = joblib.load("features.joblib")
    return model, features

# Handle missing model files
try:
    model, feature_names = load_model()
except FileNotFoundError:
    st.error(
        "Model files are missing. Please upload "
        "model.joblib and features.joblib."
    )
    st.stop()
except Exception:
    st.error("Unable to load the model. Please check the model files.")
    st.stop()

st.subheader("Passenger Information")

# Input widgets
pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3],
    index=2
)

sex = st.radio(
    "Sex",
    ["Male", "Female"]
)

age = st.slider(
    "Age",
    min_value=1,
    max_value=80,
    value=25
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=520.0,
    value=30.0,
    step=1.0
)

# Prediction
if st.button("Predict Survival", type="primary"):

    try:
        sex_value = 0 if sex == "Male" else 1

        input_data = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=feature_names
        )

        prediction = model.predict(input_data)[0]

        st.subheader("Prediction Result")

        if prediction == 1:
            st.success("Prediction: Passenger may have survived.")
        else:
            st.warning("Prediction: Passenger may not have survived.")

        # Display probability when available
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_data)[0]
            survived_index = list(model.classes_).index(1)
            survival_probability = probabilities[survived_index] * 100

            st.metric(
                "Estimated Survival Probability",
                f"{survival_probability:.2f}%"
            )

            st.progress(float(survival_probability / 100))

    except Exception as e:
        st.error("Unable to make a prediction. Please check the inputs.")

st.divider()

st.caption(
    "Educational demonstration using a Decision Tree trained "
    "on the public Titanic dataset. Predictions are estimates "
    "and do not represent historical certainty."
)
