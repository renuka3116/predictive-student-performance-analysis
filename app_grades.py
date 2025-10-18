import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Grade Predictor")
st.title("🎓 Student Grade Predictor")
st.write("Enter details and get predicted grade.")

MODEL_PATH = "models/grade_model_RF.joblib"
ENC_PATH = "models/grade_encoder.joblib"

try:
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENC_PATH)
except Exception:
    st.error("Model files not found. Please run src/train_grades.py first.")
    st.stop()

attendance = st.number_input("Attendance %", 0, 100, 80)
test1 = st.number_input("Test1", 0, 100, 70)
test2 = st.number_input("Test2", 0, 100, 72)
assignment_avg = st.number_input("Assignment Average", 0, 100, 75)
prev_year_percent = st.number_input("Previous Year %", 0, 100, 68)

if st.button("Predict Grade"):
    X = pd.DataFrame([{
        "attendance_pct": attendance,
        "test1": test1,
        "test2": test2,
        "assignment_avg": assignment_avg,
        "prev_year_percent": prev_year_percent
    }])
    pred = model.predict(X)[0]
    grade = encoder.inverse_transform([pred])[0]
    st.subheader(f"Predicted Grade: **{grade}**")
    try:
        probs = model.predict_proba(X)[0]
        for g, p in zip(encoder.classes_, probs):
            st.write(f"Probability of Grade {g}: {p:.2f}")
    except Exception:
        pass
    st.info("Demo only. Interpret with academic context.")
