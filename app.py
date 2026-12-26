import streamlit as st
st.set_page_config(page_title="HEALTH RISK PREDICTOR",page_icon="🩺",layout="centered")
from core.pipeline import HealthPipeline
from core.charts import create_charts
@st.cache_resource
def load_pipeline():
    pipeline = HealthPipeline("healthcare-dataset-stroke-data.csv")
    pipeline.run()
    return pipeline

st.markdown("""
<style>
.stApp {
    background: linear-gradient(180deg, #0b3d91 0%, #1e88c7 45%, #dff4ff 100%);
}
.block-container {
    max-width: 480px;
    padding-top: 2rem;
}
.hero {
    background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.45);
    border-radius: 32px;
    padding: 32px 24px;
    text-align: center;
    color: white;
    backdrop-filter: blur(14px);
    box-shadow: 0 20px 45px rgba(0,40,90,0.35);
    margin-bottom: 22px;
}
.hero h1 { color: white; font-size: 38px; margin: 8px 0; }
.hero span { color: #67e8f9; }
.hero p { color: #e0f2fe; font-size: 15px; }
div[data-testid="stForm"], .card {
    background: rgba(255,255,255,0.88);
    border-radius: 28px;
    padding: 22px;
    box-shadow: 0 14px 35px rgba(0,60,120,0.22);
}
.stButton > button, .stFormSubmitButton > button {
    width: 100%;
    border: none;
    border-radius: 999px;
    padding: 14px;
    color: white;
    font-weight: 700;
    font-size: 16px;
    background: linear-gradient(90deg, #38bdf8, #0891b2);
    box-shadow: 0 10px 24px rgba(8,145,178,0.4);
}
input, .stSelectbox div[data-baseweb="select"] > div {
    border-radius: 16px !important;
}
label { color: #0c4a6e !important; font-weight: 600 !important; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div style="font-size:64px">🩺</div>
  <h1>Stroke<span>Care</span></h1>
  <p><b>Healthy Life, Confident You</b></p>
  <p>Advanced care for early stroke risk detection.</p>
</div>
""", unsafe_allow_html=True)

pipeline = load_pipeline()

st.subheader("Model performance")
metrics = pipeline.evaluate()
col1, col2, col3 = st.columns(3)
col1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
col2.metric("Precision", f"{metrics['Precision']:.1%}")
col3.metric("Recall", f"{metrics['Recall']:.1%}")
st.subheader("Charts")
for fig in create_charts(pipeline.data):
    st.pyplot(fig,use_container_width=True)
st.subheader("Patient details")

with st.form("patient_form"):
    gender = st.selectbox("Gender", ["Male", "Female", "Other"])
    age = st.number_input("Age", min_value=0, max_value=120, value=50)
    hypertension = st.selectbox("Hypertension", [0, 1])
    heart_disease = st.selectbox("Heart disease", [0, 1])
    ever_married = st.selectbox("Ever married", ["Yes", "No"])
    work_type = st.selectbox(
        "Work type",
        ["Private", "Self-employed", "Govt_job", "children", "Never_worked"],
    )
    residence_type = st.selectbox("Residence type", ["Urban", "Rural"])
    avg_glucose_level = st.number_input(
        "Average glucose level", min_value=0.0, value=100.0
    )
    bmi = st.number_input("BMI", min_value=0.0, value=25.0)
    smoking_status = st.selectbox(
        "Smoking status",
        ["never smoked", "formerly smoked", "smokes", "Unknown"],
    )
    submitted = st.form_submit_button("Predict risk")

if submitted:
    patient = {
        "gender": gender,
        "age": age,
        "hypertension": hypertension,
        "heart_disease": heart_disease,
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence_type,
        "avg_glucose_level": avg_glucose_level,
        "bmi": bmi,
        "smoking_status": smoking_status,
    }
    risk = pipeline.predict_risk(patient)
    st.metric("Estimated stroke risk", f"{risk:.1%}")
    st.progress(risk)

    if risk >= 0.5:
        st.error("High Risk of Stroke")
    elif risk >= 0.25:
        st.warning("Medium Risk of Stroke")
    else:
        st.success("Low Risk of Stroke")

    st.write("Main risk factors:")
    if avg_glucose_level > 140:
        st.write("- High glucose level")
    if bmi > 30:
        st.write("- High BMI")
    if hypertension == 1:
        st.write("- Hypertension")
    if age > 60:
        st.write("- Age above 60")

    st.caption("This app is for educational purposes only, not medical advice.")
