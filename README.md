# PageLeaf Churn Risk Predictor — Deployed Demo (Task 5)

**Live Demo Link:** https://edvyro-task5-churn-demo-dsek2iczknafdf2fms9ms.streamlit.app

⚠️ *Note: This demo uses fictional subscription data for educational prototyping only and is not intended for real business decisions.*

---

## Overview
An interactive Streamlit web application that loads a serialized preprocessing + **Tuned Random Forest** classification pipeline (`app/churn_pipeline.joblib`), validates customer inputs against `app/input_rules.json`, and displays churn probability alongside the top contributing risk factors.

---

## Project Structure
- `app/streamlit_app.py` — Streamlit web interface with input validation and prediction explanation
- `app/train_pipeline.py` — Script that trains the Tuned Random Forest pipeline and saves `churn_pipeline.joblib`
- `app/churn_pipeline.joblib` — Serialized `ColumnTransformer` + `RandomForestClassifier` pipeline
- `app/input_rules.json` — Numeric ranges and allowed categorical values enforced by the UI
- `app/requirements.txt` — Python dependencies required for deployment
- `data/subscription-churn-sample.csv` — Fictional customer subscription dataset

---

## Run Locally
```bash
cd app
pip install -r requirements.txt
python train_pipeline.py
python -m streamlit run streamlit_app.py
