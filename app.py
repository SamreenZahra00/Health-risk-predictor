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
number = st.sidebar.selectbox("Number to plot", NUMBERS)
category = st.sidebar.selectbox("Compare stroke rate by", WORDS)
view = all_data[all_data["age"].between(ages[0], ages[1])]
if view.empty:
    st.info("No patients in this age range.")
    st.stop()

def new_chart(title, x="", y=""):
    fig, ax = plt.subplots()
    ax.set_title(title); ax.set_xlabel(x); ax.set_ylabel(y)
    return fig, ax

def pie_chart(df):
    fig, ax = new_chart("Patients with and without stroke")
    ax.pie([(df["stroke"] == 0).sum(), (df["stroke"] == 1).sum()],
           labels=NAMES, colors=COLORS, autopct="%1.1f%%")
    return fig

def bar_chart(df, column):
    rate = df.groupby(column)["stroke"].mean() * 100
    fig, ax = new_chart(f"Stroke rate by {column}", column,
                        "Patients with stroke (%)")
    ax.bar(rate.index.astype(str), rate.values)
    ax.tick_params(axis="x", rotation=30); fig.tight_layout()
    return fig
    def histogram(df, column):
    fig, ax = new_chart(f"Distribution of {column}", column, "Patients")
    ax.hist(df[column], bins=25)
    return fig

def box_plot(df, column):
    fig, ax = new_chart(f"{column} by stroke", "Group", column)
    ax.boxplot([df.loc[df["stroke"] == v, column] for v in [0, 1]])
    ax.set_xticks([1, 2], NAMES)
    return fig

def scatter_chart(df):
    fig, ax = new_chart("Age and glucose level", "Age", "Glucose level")
    for v in [0, 1]:
        part = df[df["stroke"] == v]
        ax.scatter(part["age"], part["avg_glucose_level"], s=10,
                   alpha=0.5, color=COLORS[v], label=NAMES[v])
    ax.legend()
    return fig

def heatmap(df):
    table = df[NUMBERS + ["hypertension", "heart_disease", "stroke"]].corr()
    fig, ax = new_chart("Correlation heatmap")
    image = ax.imshow(table, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(table)), table.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(table)), table.columns)
    fig.colorbar(image, ax=ax); fig.tight_layout()
    return fig
    def confusion_chart(matrix):
    fig, ax = new_chart("Confusion matrix", "Predicted", "Actual")
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], NAMES); ax.set_yticks([0, 1], NAMES)
    for row in [0, 1]:
        for col in [0, 1]:
            ax.text(col, row, matrix[row][col], ha="center",
                    bbox={"facecolor": "white"})
    return fig

def score_chart(score):
    fig, ax = new_chart("Model risk score for this patient", "", "Score")
    ax.bar(["This patient"], [score * 100],
           color=COLORS[int(score >= 0.5)])
    ax.axhline(50, linestyle="--", color="gray",
               label="Higher-risk line")
    ax.set_ylim(0, 100); ax.legend()
    return fig

def compare_chart(df, patient, column):
    averages = [df.loc[df["stroke"] == v, column].mean() for v in [0, 1]]
    fig, ax = new_chart(f"{column}: patient and averages", "", column)
    ax.bar(NAMES + ["This patient"], averages + [patient[column]],
           color=COLORS + ["blue"])
    return fig

def show(figures):
    for figure in figures:
        st.pyplot(figure); plt.close(figure)
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Charts", "📁 Data", "🧠 Results", "🩺 Check"])

with tab1:
    st.write(f"Patients shown: {len(view)}")
    if added:
        st.info(f"{len(added)} added patient(s) included. "
                "Their result is predicted, not confirmed.")
    show([pie_chart(view), bar_chart(view, category),
          histogram(view, number), box_plot(view, number),
          scatter_chart(view), heatmap(view)])

with tab2:
    st.write("First 10 rows")
    st.dataframe(view.head(10))
    st.write("Statistics")
    st.dataframe(view[NUMBERS].describe())
    st.download_button("Download cleaned CSV",
                       data.to_csv(index=False),
                       "cleaned_data.csv", "text/csv")

with tab3:
    st.write("Tested on patients the model did not learn from.")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{accuracy_score(y_test, predictions):.1%}")
    b.metric("Stroke recall",
             f"{recall_score(y_test, predictions):.1%}")
    c.metric("Stroke precision",
             f"{precision_score(y_test, predictions, zero_division=0):.1%}")
    show([confusion_chart(confusion_matrix(y_test, predictions))])
      with tab4:
         yes_no = {"No": 0, "Yes": 1}
        patient = {
            "age": st.number_input("Age", 0, 120, 45),
            "avg_glucose_level": st.number_input("Glucose level", 40, 300, 100),
            "bmi": st.number_input("BMI", 10, 100, 28),
            "hypertension": yes_no[st.selectbox("High blood pressure", yes_no)],
            "heart_disease": yes_no[st.selectbox("Heart disease", yes_no)],
        }
        for word in WORDS:
            patient[word] = st.selectbox(word, sorted(data[word].unique()))
        row = pd.DataFrame([patient])[list(X_test.columns)]
        score = float(model.predict_proba(row)[0][1])
        high = score >= 0.5
        st.markdown('<div class="badge ' + ("badge-high" if high else "badge-low") + '">'
                    + ("Higher risk, please see a doctor" if high else "Lower risk")
                    + "</div>", unsafe_allow_html=True)
        st.caption("The score ranks risk. It is not the real chance of a stroke.")
        show([score_chart(score)] + [compare_chart(data, patient, m) for m in NUMBERS])
        new_row = {**patient, "stroke": int(score >= 0.5)}
        st.button("Add this patient to the charts",
                  on_click=added.append, args=(new_row,))
        if added:
            st.button("Remove added patients", on_click=added.clear)
