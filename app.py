
import streamlit as st
import pandas as pd
import joblib

# Page Configuration
st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

# Load Saved Files
@st.cache_resource
def load_model():
    model = joblib.load("knn_heart_model.pkl")
    scaler = joblib.load("heart_scaler.pkl")
    columns = joblib.load("heart_columns.pkl")
    return model, scaler, columns

model, scaler, expected_columns = load_model()

# Header
st.title("❤️ Heart Disease Prediction")
st.caption("Machine Learning Prediction System using KNN")
st.divider()

# Patient Information
st.subheader("Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.slider("Age", 18, 100, 40)
    sex = st.selectbox("Sex", ["M", "F"])
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
    resting_bp = st.number_input("Resting BP (mm Hg)", 80, 200, 120)
    cholesterol = st.number_input("Cholesterol (mg/dL)", 100, 600, 200)

with col2:
    fasting_bs = st.selectbox("Fasting Blood Sugar", [0, 1])
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)
    exercise_angina = st.selectbox("Exercise Angina", ["Y", "N"])
    oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0, 0.1)
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

st.divider()

# Prediction
if st.button("Predict Heart Disease", type="primary", use_container_width=True):

    try:
        # Prepare Input Data
        data = {
            "Age": age,
            "RestingBP": resting_bp,
            "Cholesterol": cholesterol,
            "FastingBS": fasting_bs,
            "MaxHR": max_hr,
            "Oldpeak": oldpeak,
            "Sex_" + sex: 1,
            "ChestPainType_" + chest_pain: 1,
            "RestingECG_" + resting_ecg: 1,
            "ExerciseAngina_" + exercise_angina: 1,
            "ST_Slope_" + st_slope: 1
        }

        input_df = pd.DataFrame([data]).reindex(
            columns=expected_columns,
            fill_value=0
        )

        # Scale Input
        scaled_data = scaler.transform(input_df)

        # Model Prediction
        prediction = model.predict(scaled_data)[0]

        # Prediction Result
        st.subheader("Prediction Result")

        if prediction == 1:
            st.error("⚠️ High Risk of Heart Disease")
        else:
            st.success("✅ Low Risk of Heart Disease")

        # Model Information
        st.divider()
        st.subheader("Model Information")

        st.write("Prediction:", prediction)
        st.write("Model Classes:", model.classes_)

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(scaled_data)[0]

            for cls, probability in zip(model.classes_, probabilities):
                st.write(f"Class {cls} Probability: {probability * 100:.2f}%")

        st.caption(
            "Model probabilities are not medically validated risk estimates."
        )

    except Exception as e:
        st.error(f"Prediction Error: {e}")

# Footer
st.divider()
st.caption("Developed by Arfat Khan | Python • Streamlit • KNN")
st.caption("For educational purposes only. Not a medical diagnosis.")
