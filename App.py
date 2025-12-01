import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load best trained model

MODEL_PATH = "models/xgb_model.pkl"
model = joblib.load(MODEL_PATH)

# Streamlit UI

st.set_page_config(page_title="Athlete Injury Risk Predictor", layout="centered")

st.title("🏥 Athlete Injury Risk Prediction")
st.write("Predict next-season injury risk based on athlete metrics.")

st.markdown("---")

# User input

col1, col2 = st.columns(2)

with col1:
    Age = st.slider("Age", 15, 45, 22)
    Height_cm = st.slider("Height (cm)", 150, 220, 185)
    Weight_kg = st.slider("Weight (kg)", 50, 130, 85)
    Training_Hours = st.slider("Training Hours / Week", 1, 30, 10)
    Matches_Played = st.slider("Matches Played Last Season", 0, 60, 20)
    Previous_Injury_Count = st.slider("Previous Injuries", 0, 10, 1)

with col2:
    Knee_Strength_Score = st.slider("Knee Strength Score", 0, 100, 70)
    Hamstring_Flexibility = st.slider("Hamstring Flexibility", 0, 100, 60)
    Reaction_Time_ms = st.slider("Reaction Time (ms)", 150, 450, 250)
    Balance_Test_Score = st.slider("Balance Score", 0, 100, 75)
    Sprint_Speed = st.slider("Sprint Speed (10m, m/s)", 2.0, 6.0, 4.5)
    Agility_Score = st.slider("Agility Score", 0, 100, 70)

# Wellness
Sleep_Hours = st.slider("Sleep Hours per Night", 4.0, 12.0, 8.0)
Stress_Level_Score = st.slider("Stress Level Score", 0, 100, 40)
Nutrition_Quality_Score = st.slider("Nutrition Quality Score", 0, 100, 70)
Warmup_Routine_Adherence = st.slider("Warmup Routine Adherence", 0, 100, 80)

# Position
st.header("Player Position")
Position = st.selectbox("Select Position", ["Forward", "Midfielder", "Defender", "Goalkeeper"])

# One-hot encode (MATCH TRAINING)

Position_Forward = 1 if Position == "Forward" else 0
Position_Midfielder = 1 if Position == "Midfielder" else 0
Position_Defender = 1 if Position == "Defender" else 0
Position_Goalkeeper = 1 if Position == "Goalkeeper" else 0

if Position == "Defender":
    Position_Forward = 0
    Position_Midfielder = 0
    Position_Goalkeeper = 0  # baseline case

# BMI

BMI = Weight_kg / ((Height_cm / 100) ** 2)


# Build input vector WITH CORRECT COLUMN ORDER


input_data = pd.DataFrame([[
    Age,
    Height_cm,
    Weight_kg,
    Training_Hours,
    Matches_Played,
    Previous_Injury_Count,
    Knee_Strength_Score,
    Hamstring_Flexibility,
    Reaction_Time_ms,
    Balance_Test_Score,
    Sprint_Speed,
    Agility_Score,
    Sleep_Hours,
    Stress_Level_Score,
    Nutrition_Quality_Score,
    Warmup_Routine_Adherence,
    BMI,
    Position_Forward,
    Position_Goalkeeper,
    Position_Midfielder
]], columns=[
    'Age',
    'Height_cm',
    'Weight_kg',
    'Training_Hours_Per_Week',
    'Matches_Played_Past_Season',
    'Previous_Injury_Count',
    'Knee_Strength_Score',
    'Hamstring_Flexibility',
    'Reaction_Time_ms',
    'Balance_Test_Score',
    'Sprint_Speed_10m_s',
    'Agility_Score',
    'Sleep_Hours_Per_Night',
    'Stress_Level_Score',
    'Nutrition_Quality_Score',
    'Warmup_Routine_Adherence',
    'BMI',
    'Position_Forward',
    'Position_Goalkeeper',
    'Position_Midfielder'
])

st.write("### Input Summary")
st.dataframe(input_data)


# Scaling (optional)

try:
    scaler = joblib.load("models/scaler.pkl")
    continuous_cols = [
        'Age','Height_cm','Weight_kg','Knee_Strength_Score','Hamstring_Flexibility',
        'Reaction_Time_ms','Balance_Test_Score','Sprint_Speed_10m_s','Agility_Score',
        'Sleep_Hours_Per_Night','Stress_Level_Score','Nutrition_Quality_Score',
        'Warmup_Routine_Adherence','BMI'
    ]
    input_data_scaled = input_data.copy()
    input_data_scaled[continuous_cols] = scaler.transform(input_data[continuous_cols])
except:
    st.warning("Scaler not found — using raw inputs.")
    input_data_scaled = input_data


# Prediction

if st.button("Predict Injury Risk"):
    pred = model.predict(input_data_scaled)[0]
    prob = model.predict_proba(input_data_scaled)[0][1]

    st.subheader("🩺 Prediction Result")
    if pred == 1:
        st.error(f"**High Injury Risk** — Probability: {prob:.2f}")
    else:
        st.success(f"**Low Injury Risk** — Probability: {prob:.2f}")
