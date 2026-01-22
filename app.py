import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
loaded = joblib.load("model/titanic_knn_model.pkl")
model = loaded["model"]
scaler = loaded["scaler"]
le_sex = loaded["sex_encoder"]
features = loaded["features"]

st.title("🚢 Titanic Survival Prediction — KNN")
st.write("K-Nearest Neighbors Classifier with Missing Values Handled")

# User inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0)
fare = st.number_input("Fare", min_value=0.0)
embarked = st.selectbox("Embarked Port", ["C", "Q", "S"])

# Encode inputs
sex_encoded = le_sex.transform([sex])[0]
user_df = pd.DataFrame({
    "pclass": [pclass],
    "sex": [sex_encoded],
    "age": [age],
    "fare": [fare],
    "embarked_C": [1 if embarked=="C" else 0],
    "embarked_Q": [1 if embarked=="Q" else 0]
})

# Ensure columns match training features
for col in features:
    if col not in user_df.columns:
        user_df[col] = 0
user_df = user_df[features]

# Scale features
input_scaled = scaler.transform(user_df)

if st.button("Predict Survival"):
    prediction = model.predict(input_scaled)[0]
    if prediction == 1:
        st.success("🟢 Passenger Survived")
    else:
        st.error("🔴 Passenger Did Not Survive")
