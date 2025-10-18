import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Pass/Fail Predictor")
st.title("🎓 Student Pass/Fail Predictor")
st.write("Enter details and get risk prediction.")

MODEL_PATH = "models/pass_fail_model_RandomForest.joblib"
try:
    model = joblib.load(MODEL_PATH)
except Exception:
    st.error("Model file not found. Please run src/train_pass_fail.py first.")
    st.stop()

attendance = st.number_input("Attendance %", 0, 100, 80)
test1 = st.number_input("Test1", 0, 100, 70)
test2 = st.number_input("Test2", 0, 100, 72)
assignment_avg = st.number_input("Assignment Average", 0, 100, 75)
prev_year_percent = st.number_input("Previous Year %", 0, 100, 68)

if st.button("Predict Pass/Fail"):
    X = pd.DataFrame([{
        "attendance_pct": attendance,
        "test1": test1,
        "test2": test2,
        "assignment_avg": assignment_avg,
        "prev_year_percent": prev_year_percent
    }])
    pred = model.predict(X)[0]
    label = "Pass" if int(pred) == 1 else "Fail"
    st.subheader(f"Prediction: **{label}**")
    try:
        prob = model.predict_proba(X)[:,1][0]
        st.write(f"Estimated probability of **Pass**: {prob:.2f}")
    except Exception:
        pass
    st.info("Demo only. Interpret with academic context.")
