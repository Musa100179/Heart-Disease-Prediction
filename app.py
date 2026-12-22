import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# Set page config
st.set_page_config(page_title="Heart Disease Predictor", page_icon="🫀", layout="centered")

# Load the trained model safely from the same folder as app.py
@st.cache_resource
def load_model():
    model_path = Path(__file__).parent / "heart_model.pkl"
    return joblib.load(model_path)

model = load_model()

# App Title and Description
st.title("🫀 Heart Disease Risk Predictor")
st.markdown("""
This app predicts the likelihood of **Heart Disease** based on your medical data. 
Please enter your details below and click **Predict**.
*Disclaimer: This is for educational purposes only and not a substitute for professional medical advice.*
""")

st.divider()

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
    cp = st.selectbox("Chest Pain Type (cp)", options=[0, 1, 2, 3], 
                      help="0: Typical angina, 1: Atypical angina, 2: Non-anginal pain, 3: Asymptomatic")
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
    chol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl (fbs)", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    restecg = st.selectbox("Resting ECG (restecg)", options=[0, 1, 2],
                           help="0: Normal, 1: ST-T abnormality, 2: LV hypertrophy")

with col2:
    thalach = st.number_input("Max Heart Rate Achieved (thalach)", min_value=60, max_value=220, value=150)
    exang = st.selectbox("Exercise Induced Angina (exang)", options=[1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=7.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of Peak Exercise ST Segment", options=[0, 1, 2],
                         help="0: Upsloping, 1: Flat, 2: Downsloping")
    ca = st.selectbox("Number of Major Vessels (ca)", options=[0, 1, 2, 3, 4])
    thal = st.selectbox("Thalassemia (thal)", options=[0, 1, 2, 3],
                        help="1: Normal, 2: Fixed defect, 3: Reversible defect")

st.divider()

# Prediction Logic
if st.button("🔍 Predict Heart Disease Risk", use_container_width=True, type="primary"):
    
    # Create a dataframe from user inputs
    input_data = pd.DataFrame({
        'age': [age], 'sex': [sex], 'cp': [cp], 'trestbps': [trestbps],
        'chol': [chol], 'fbs': [fbs], 'restecg': [restecg], 'thalach': [thalach],
        'exang': [exang], 'oldpeak': [oldpeak], 'slope': [slope], 'ca': [ca], 'thal': [thal]
    })
    
    # Make prediction
    prediction = model.predict(input_data)
    prediction_proba = model.predict_proba(input_data)
    
    # Display results
    if prediction[0] == 1:
        st.error(f"⚠️ **High Risk of Heart Disease**")
        st.write(f"The model predicts a **{prediction_proba[0][1]*100:.2f}%** probability of Heart Disease.")
        st.write("Please consult a doctor for further medical advice.")
    else:
        st.success(f"✅ **Low Risk of Heart Disease**")
        st.write(f"The model predicts a **{prediction_proba[0][0]*100:.2f}%** probability of being Healthy.")
        st.write("Keep up the healthy lifestyle!")
