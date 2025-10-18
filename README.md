# 🎓 Predictive Student Performance Analysis — Step-by-Step

## 1) Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## 2) Generate sample dataset
```bash
python src/generate_data.py
# writes data/students.csv
```

## 3) Train Pass/Fail model
```bash
python src/train_pass_fail.py
# saves models/pass_fail_model_<Algo>.joblib and metrics
```

## 4) Train Grade (A/B/C/D) model
```bash
python src/train_grades.py
# saves models/grade_model_RF.joblib and models/grade_encoder.joblib
```

## 5) Run Streamlit apps
```bash
streamlit run apps/app_pass_fail.py
streamlit run apps/app_grades.py
```

## 6) Replace with your real data
Columns required:
```
attendance_pct, test1, test2, assignment_avg, prev_year_percent, final_score
```
If you don’t have `final_score`, you can compute it or provide labels directly in scripts.
