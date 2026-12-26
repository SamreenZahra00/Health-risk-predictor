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
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');
* { font-family: 'Poppins', sans-serif !important; }
header, footer { visibility: hidden; }
.stApp {
    background:
      radial-gradient(circle at 15% 10%, rgba(103,232,249,.55), transparent 32%),
      radial-gradient(circle at 90% 25%, rgba(59,130,246,.5), transparent 35%),
      linear-gradient(180deg, #082f6b 0%, #0b5fa5 38%, #38bdf8 72%, #e0f2fe 100%);
    background-attachment: fixed;
}
.block-container { max-width: 500px; padding-top: 1.6rem; padding-bottom: 3rem; }
.hero {
    background: linear-gradient(145deg, rgba(255,255,255,.28), rgba(255,255,255,.10));
    border: 1px solid rgba(255,255,255,.55);
    border-radius: 36px; padding: 34px 24px 28px;
    text-align: center; color: white; backdrop-filter: blur(18px);
    box-shadow: 0 24px 50px rgba(2,32,71,.38); margin-bottom: 18px;
}
.logo {
    width: 92px; height: 92px; margin: 0 auto 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 52px; border-radius: 30px; background: rgba(255,255,255,.92);
    box-shadow: 0 14px 30px rgba(2,32,71,.28);
}
.hero h1 { color: white; font-size: 42px; font-weight: 800; margin: 4px 0; }
.hero h1 span { color: #67e8f9; }
.hero .tag { color: white; font-weight: 700; margin: 2px 0; }
.hero p { color: #e0f2fe; font-size: 14px; margin: 4px 0; }
.chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 16px; }
.chip {
    background: rgba(255,255,255,.22); color: white; font-size: 12px; font-weight: 600;
    padding: 7px 12px; border-radius: 999px; border: 1px solid rgba(255,255,255,.45);
}
.grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
.tile {
    background: rgba(255,255,255,.94); border-radius: 26px; padding: 22px 14px;
    text-align: center; box-shadow: 0 14px 30px rgba(2,60,110,.22);
}
.tile .icon { font-size: 38px; }
.tile b { color: #075985; display: block; margin-top: 6px; }
.tile small { color: #64748b; }
div[data-testid="stTabs"] div[role="tablist"] {
    background: rgba(255,255,255,.92); border-radius: 999px; padding: 6px;
    gap: 4px; box-shadow: 0 12px 28px rgba(2,60,110,.22);
}
div[data-testid="stTabs"] button[role="tab"] {
    border-radius: 999px; padding: 8px 13px; color: #075985; font-weight: 700;
}
div[data-testid="stTabs"] button[aria-selected="true"] {
    background: linear-gradient(90deg, #22d3ee, #0284c7); color: white !important;
}
div[data-testid="stTabs"] div[data-baseweb="tab-highlight"],
div[data-testid="stTabs"] div[data-baseweb="tab-border"] { display: none; }
h2, h3 { color: #075985 !important; font-weight: 800 !important; }
div[data-testid="stMetric"] {
    background: rgba(255,255,255,.92); border-radius: 22px; padding: 16px 10px;
    text-align: center; box-shadow: 0 12px 28px rgba(2,60,110,.20);
}
div[data-testid="stMetricValue"] { color: #075985 !important; font-weight: 800; }
div[data-testid="stMetricLabel"] { color: #0284c7 !important; font-weight: 600; }
div[data-testid="stForm"] {
    background: rgba(255,255,255,.95); border: none; border-radius: 30px;
    padding: 24px; box-shadow: 0 18px 40px rgba(2,60,110,.25);
}
label { color: #0c4a6e !important; font-weight: 600 !important; }
input, .stSelectbox div[data-baseweb="select"] > div {
    border-radius: 16px !important; background: #f0f9ff !important;
}
.stButton > button, .stFormSubmitButton > button {
    width: 100%; border: none; border-radius: 999px; padding: 15px;
    color: white; font-weight: 800; font-size: 16px;
    background: linear-gradient(90deg, #22d3ee, #0284c7);
    box-shadow: 0 12px 26px rgba(2,132,199,.45);
}
div[data-testid="stAlert"] { border-radius: 20px; }
.card {
    background: rgba(255,255,255,.95); border-radius: 28px; padding: 24px;
    box-shadow: 0 16px 36px rgba(2,60,110,.22); color: #334155;
}
div[data-testid="stTabs"] button[role="tab"] p {
    color: #075985 !important; font-weight: 700 !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, #22d3ee, #0284c7) !important;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] p {
    color: white !important;
}
button[data-baseweb="tab"], button[data-baseweb="tab"] * {
    color: #075985 !important;
    -webkit-text-fill-color: #075985 !important;
    opacity: 1 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: linear-gradient(90deg, #22d3ee, #0284c7) !important;
}
button[data-baseweb="tab"][aria-selected="true"] * {
    color: white !important;
    -webkit-text-fill-color: white !important;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <div class="logo">🩺</div>
  <h1>Stroke<span>Care</span></h1>
  <p class="tag">Healthy Life, Confident You</p>
  <p>Advanced AI care for early stroke risk detection.</p>
  <div class="chips">
    <span class="chip">🤖 AI Powered</span>
    <span class="chip">⚡ Instant Result</span>
    <span class="chip">❤️ Early Detection</span>
  </div>
</div>
""", unsafe_allow_html=True)

pipeline = load_pipeline()

tab_home, tab_check, tab_model, tab_about = st.tabs(
    ["🏠 Home", "🩺 Check Risk", "📊 Model", "ℹ️ About"]
)

with tab_home:
    st.markdown("""
    <div class="grid">
      <div class="tile"><div class="icon">🩺</div><b>Risk Check</b><small>Check your stroke risk</small></div>
      <div class="tile"><div class="icon">❤️</div><b>Health Tips</b><small>Stay active, eat healthy</small></div>
      <div class="tile"><div class="icon">📊</div><b>Model Info</b><small>Accuracy and performance</small></div>
      <div class="tile"><div class="icon">🚨</div><b>Emergency</b><small>Call 1122 in Pakistan</small></div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.info("Apna risk check karne ke liye upar **Check Risk** wala tab dabao.")

with tab_check:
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
        avg_glucose_level = st.number_input("Average glucose level", 50.0, 300.0, 100.0)
        bmi = st.number_input("BMI", 10.0, 60.0, 25.0)
        smoking_status = st.selectbox("Smoking status", ["never smoked", "formerly smoked", "smokes", "Unknown"])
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

with tab_model:
    st.subheader("Model performance")
    metrics = pipeline.evaluate()
    col1, col2, col3 = st.columns(3)
    col1.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
    col2.metric("Precision", f"{metrics['Precision']:.1%}")
    col3.metric("Recall", f"{metrics['Recall']:.1%}")
    st.subheader("Charts")
    for fig in create_charts(pipeline.data):
        st.pyplot(fig, use_container_width=True)

with tab_about:
    st.markdown("""
    <div class="card">
      <h3>About StrokeCare</h3>
      <p>Ye app machine learning se stroke ka risk estimate karti hai,
      patient ki age, glucose, BMI aur health history dekh kar.</p>
      <p><b>Note:</b> This app is for educational purposes only, not medical advice.</p>
    </div>
    """, unsafe_allow_html=True)
