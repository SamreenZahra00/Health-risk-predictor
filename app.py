import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from core.model import train_model

DATA_PATH = "data/cleaned_data.csv"
NUMBERS = ["age", "avg_glucose_level", "bmi"]
WORDS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
NAMES = ["No stroke", "Stroke"]
COLORS = ["green", "red"]
NEEDED = WORDS + ["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "stroke"]

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');
* { font-family: 'Poppins', sans-serif !important; }
.stApp { background: radial-gradient(circle at 15% 8%, rgba(103,232,249,.55), transparent 32%), radial-gradient(circle at 90% 22%, rgba(59,130,246,.5), transparent 35%), linear-gradient(180deg, #082f6b 0%, #0b5fa5 38%, #38bdf8 72%, #e0f2fe 100%); background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 520px; padding-top: 1.2rem; padding-bottom: 4rem; }
.glass { background: linear-gradient(145deg, rgba(255,255,255,.28), rgba(255,255,255,.10)); border: 1px solid rgba(255,255,255,.55); border-radius: 36px; padding: 30px 22px 24px; margin-bottom: 16px; backdrop-filter: blur(18px); box-shadow: 0 24px 50px rgba(2,32,71,.38); text-align: center; }
.glass h1 { font-size: 2.5rem; font-weight: 800; margin: 4px 0; color: #fff !important; }
.glass h1 span { color: #67e8f9; }
.glass .tag { color: #fff !important; font-weight: 700; margin: 2px 0; }
.glass .sub { color: #e0f2fe !important; font-size: .92rem; margin: 2px 0; }
.logo { width: 88px; height: 88px; margin: 0 auto 8px; border-radius: 28px; background: rgba(255,255,255,.95); display: flex; align-items: center; justify-content: center; font-size: 50px; box-shadow: 0 14px 30px rgba(2,32,71,.28); }
.chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 14px; }
.chip { background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.45); border-radius: 999px; padding: 6px 12px; font-size: .74rem; color: #fff; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
.tile { background: rgba(255,255,255,.94); border-radius: 20px; padding: 14px 4px; text-align: center; font-size: .72rem; font-weight: 600; color: #075985; box-shadow: 0 10px 24px rgba(2,60,110,.22); }
.tile .ic { font-size: 1.7rem; display: block; margin-bottom: 4px; }
div[data-testid="stTabs"] div[role="tablist"] { background: rgba(255,255,255,.96) !important; border-radius: 999px; padding: 6px; gap: 4px; box-shadow: 0 12px 28px rgba(2,60,110,.25); }
button[data-baseweb="tab"] { border-radius: 999px !important; height: 42px; padding: 0 13px !important; background: transparent !important; }
button[data-baseweb="tab"] * { color: #075985 !important; -webkit-text-fill-color: #075985 !important; opacity: 1 !important; font-weight: 700 !important; }
button[data-baseweb="tab"][aria-selected="true"] { background: linear-gradient(90deg, #22d3ee, #0284c7) !important; }
button[data-baseweb="tab"][aria-selected="true"] * { color: #fff !important; -webkit-text-fill-color: #fff !important; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none !important; }
p, label p { color: #0c4a6e !important; }
div[data-testid="stAlert"] { border-radius: 20px; }
.stButton > button, .stDownloadButton > button { width: 100%; border: none; border-radius: 999px; padding: .8rem 1rem; color: #fff !important; font-weight: 700; background: linear-gradient(90deg, #22d3ee, #0284c7) !important; box-shadow: 0 12px 26px rgba(2,132,199,.45); }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { border-radius: 16px !important; background: rgba(255,255,255,.96) !important; border: 1.5px solid #bae6fd !important; }
div[data-baseweb="select"] span, input { color: #0c4a6e !important; }
[data-testid="stMetric"] { background: rgba(255,255,255,.95); border-radius: 20px; padding: 14px; text-align: center; box-shadow: 0 10px 24px rgba(2,60,110,.20); }
[data-testid="stMetricValue"] { color: #075985 !important; font-weight: 800; }
.stDataFrame, [data-testid="stImage"] { background: rgba(255,255,255,.92); border-radius: 18px; padding: 8px; }
.badge { border-radius: 20px; padding: 16px; text-align: center; font-weight: 700; margin: 10px 0; }
.badge-low { background: rgba(34,197,94,.20); border: 1.5px solid #22c55e; color: #14532d; }
.badge-high { background: rgba(239,68,68,.20); border: 1.5px solid #ef4444; color: #7f1d1d; }
</style>
"""

st.set_page_config(page_title="StrokeCare", page_icon="🩺", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown('<div class="glass"><div class="logo">🩺</div><h1>Stroke<span>Care</span></h1><p class="tag">Healthy Life, Confident You</p><p class="sub">AI care for early stroke risk detection.</p><div class="chips"><span class="chip">🤖 AI Powered</span><span class="chip">⚡ Instant Result</span><span class="chip">❤️ Early Detection</span></div></div><div class="tiles"><div class="tile"><span class="ic">📊</span>Charts</div><div class="tile"><span class="ic">📁</span>Data</div><div class="tile"><span class="ic">🧠</span>Results</div><div class="tile"><span class="ic">🩺</span>Check</div></div>', unsafe_allow_html=True)
st.warning("Student project to learn about stroke risk. It is not a medical diagnosis.")

data = pd.read_csv(DATA_PATH)
data = data.drop(columns=["id"], errors="ignore")
missing = [c for c in NEEDED if c not in data.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()
data["bmi"] = data["bmi"].fillna(data["bmi"].median())

@st.cache_resource
def train(frame):
    return train_model(frame)

model, X_test, y_test, predictions = train(data)
added = st.session_state.setdefault("added", [])
all_data = pd.concat([data, pd.DataFrame(added)], ignore_index=True) if added else data

st.sidebar.header("Controls")
ages = st.sidebar.slider("Age range", 0, 120, (0, 120))
number = st.sidebar.selectbox("Number to
