import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier

# --- Load Model ---
# Replace with your actual model if saved as .pkl
# with open('model.pkl', 'rb') as f:
#     model = pickle.load(f)

# For now, define a dummy model (REPLACE this with your actual model)
model = RandomForestClassifier()
model.fit(np.random.rand(100, 8), np.random.randint(0, 2, 100))  # Fake fit

# --- Streamlit App ---
st.set_page_config(page_title="Diabetes Predictor", layout="centered")
st.title("🩺 Diabetes Risk Prediction App")
st.write("Enter the following health metrics to predict the likelihood of diabetes.")

# --- Input Fields ---
pregnancies = st.number_input("Pregnancies", min_value=0, step=1)
glucose = st.slider("Glucose Level", 0, 200, 100)
blood_pressure = st.slider("Blood Pressure", 0, 150, 70)
skin_thickness = st.slider("Skin Thickness (mm)", 0, 100, 20)
insulin = st.slider("Insulin Level", 0, 900, 80)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0, step=0.1)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=2.5, value=0.5, step=0.01)
age = st.slider("Age", 10, 100, 30)

input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                        insulin, bmi, dpf, age]])

# --- Predict ---
if st.button("Predict Diabetes Risk"):
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Diabetes! (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Low Risk of Diabetes (Probability: {probability:.2f})")
