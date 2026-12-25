import streamlit as st
st.set_page_config(page_title="HEALTH RISK PREDICTOR",page_icon="🩺",layout="wide")
from core.pipeline import HealthPipeline
from core.charts import create_charts
@st.cache_resource
def load_pipeline():
    pipeline = HealthPipeline("healthcare-dataset-stroke-data.csv")
    pipeline.run()
    return pipeline

st.title("Stroke Risk Predictor")
st.write("Enter patient details to estimate the risk of stroke.")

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
