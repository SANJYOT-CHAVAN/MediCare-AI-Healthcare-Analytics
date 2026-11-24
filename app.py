from pathlib import Path
import json
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "diabetes.csv"
MODEL_PATH = ROOT / "models" / "diabetes_pipeline.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
KB_PATH = ROOT / "knowledge" / "health_information.txt"

st.set_page_config(page_title="MediCare AI", page_icon="🩺", layout="wide")
st.title("🩺 MediCare AI")
st.caption("Healthcare analytics and educational diabetes-risk model demo — not a medical diagnostic tool.")

if not DATA_PATH.exists():
    st.error("Dataset not found. In the project terminal, run: python src/download_data.py")
    st.stop()
if not MODEL_PATH.exists():
    st.error("Trained model not found. In the project terminal, run: python src/train_model.py")
    st.stop()

df = pd.read_csv(DATA_PATH)
model = joblib.load(MODEL_PATH)
tabs = st.tabs(["Overview & Analytics", "Risk Estimator", "Health Information Search"])

with tabs[0]:
    st.subheader("Dataset overview")
    total = len(df)
    positive = int(df["Outcome"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{total:,}")
    c2.metric("Outcome = 1", f"{positive:,}")
    c3.metric("Outcome = 0", f"{total-positive:,}")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.histogram(df, x="Age", color="Outcome", barmode="overlay", title="Age distribution by dataset outcome"), use_container_width=True)
    with right:
        st.plotly_chart(px.box(df, x="Outcome", y="Glucose", color="Outcome", title="Glucose by dataset outcome"), use_container_width=True)
    st.subheader("Dataset preview")
    st.dataframe(df.head(15), use_container_width=True)
    st.subheader("Descriptive statistics")
    st.dataframe(df.describe().T, use_container_width=True)

with tabs[1]:
    st.subheader("Educational risk estimate")
    st.warning("This model is a learning demonstration trained on a small, limited dataset. It cannot diagnose diabetes or guide treatment.")
    with st.form("risk_form"):
        a, b = st.columns(2)
        with a:
            pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=1)
            glucose = st.number_input("Glucose", min_value=1.0, max_value=300.0, value=120.0)
            bp = st.number_input("Blood pressure (diastolic)", min_value=1.0, max_value=200.0, value=70.0)
            skin = st.number_input("Skin thickness", min_value=1.0, max_value=100.0, value=20.0)
        with b:
            insulin = st.number_input("Insulin", min_value=1.0, max_value=1000.0, value=80.0)
            bmi = st.number_input("BMI", min_value=1.0, max_value=80.0, value=28.0)
            pedigree = st.number_input("Diabetes pedigree function", min_value=0.0, max_value=3.0, value=0.4)
            age = st.number_input("Age", min_value=21, max_value=100, value=30)
        submitted = st.form_submit_button("Estimate")
    if submitted:
        input_df = pd.DataFrame([{
            "Pregnancies": pregnancies, "Glucose": glucose, "BloodPressure": bp,
            "SkinThickness": skin, "Insulin": insulin, "BMI": bmi,
            "DiabetesPedigreeFunction": pedigree, "Age": age
        }])
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])
        st.metric("Model estimated class", "Class 1" if pred == 1 else "Class 0")
        st.metric("Model score for class 1", f"{prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption("This score is not a clinically calibrated probability and should not be interpreted as a diagnosis or personal medical risk.")

    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            metrics = json.load(f)
        st.subheader("Test-set model comparison")
        rows = []
        for name, m in metrics["models"].items():
            rows.append({"Model": name, "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"], "F1": m["f1"], "ROC-AUC": m["roc_auc"]})
        st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"), use_container_width=True)

with tabs[2]:
    st.subheader("Health information search (retrieval demo)")
    st.write("This prototype retrieves relevant sentences from the bundled educational notes using TF-IDF similarity. It does not generate medical advice.")
    if KB_PATH.exists():
        text = KB_PATH.read_text(encoding="utf-8")
        chunks = [p.strip() for p in text.split("\n") if p.strip()]
        vectorizer = TfidfVectorizer(stop_words="english")
        matrix = vectorizer.fit_transform(chunks)
        question = st.text_input("Ask a general health-information question", placeholder="What are common diabetes symptoms?")
        if st.button("Search reference notes") and question.strip():
            qv = vectorizer.transform([question])
            scores = cosine_similarity(qv, matrix).flatten()
            best = np.argsort(scores)[::-1][:2]
            st.markdown("**Retrieved passages:**")
            for idx in best:
                st.write(chunks[idx])
                st.caption(f"Similarity score: {scores[idx]:.3f}")
            st.caption("Reference source listed in knowledge/health_information.txt. Verify medical information with a clinician.")
    else:
        st.info("Knowledge file not found.")
