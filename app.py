import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score)

from core.model import train_model

DATA_PATH = "data/cleaned_data.csv"
NUMBERS = ["age", "avg_glucose_level", "bmi"]
WORDS = ["gender", "ever_married", "work_type",
         "Residence_type", "smoking_status"]
NAMES = ["No stroke", "Stroke"]
COLORS = ["green", "red"]
NEEDED = WORDS + ["age", "hypertension", "heart_disease",
                  "avg_glucose_level", "bmi", "stroke"]

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }

/* page background: dark blue at top, light at bottom */
.stApp {
    background: linear-gradient(180deg, #1d4e89 0%, #5aa9d6 35%, #cfe8f6 75%, #eef6fb 100%);
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 520px; padding-top: 1.2rem; padding-bottom: 4rem; }

/* glass card */
.glass {
    background: rgba(255, 255, 255, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.6);
    border-radius: 26px;
    padding: 22px;
    margin-bottom: 16px;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    box-shadow: 0 8px 30px rgba(20, 70, 120, 0.18);
    color: #0f2a43;
}
.glass h1 { font-size: 2rem; margin: 0; color: #ffffff; text-align: center; }
.glass .sub { text-align: center; color: #ffffff; opacity: .95; font-size: .95rem; }
.logo {
    width: 70px; height: 70px; margin: 0 auto 10px auto; border-radius: 20px;
    background: rgba(255,255,255,.85); display: flex; align-items: center;
    justify-content: center; font-size: 36px;
}

/* little pills under the title */
.chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 12px; }
.chip {
    background: rgba(255,255,255,.45); border: 1px solid rgba(255,255,255,.7);
    border-radius: 999px; padding: 4px 12px; font-size: .75rem; color: #0f2a43;
}

/* icon tiles */
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
.tile {
    background: rgba(255,255,255,.55); border: 1px solid rgba(255,255,255,.8);
    border-radius: 18px; padding: 12px 4px; text-align: center;
    font-size: .72rem; color: #0f2a43; box-shadow: 0 4px 14px rgba(20,70,120,.12);
}
.tile .ic { font-size: 1.6rem; display: block; margin-bottom: 4px; }

.section { color: #0f2a43; font-weight: 600; margin: 8px 0; }

/* result badge */
.badge-low  { background: rgba(34,197,94,.2);  border: 1px solid #22c55e; color: #14532d; }
.badge-high { background: rgba(239,68,68,.2);  border: 1px solid #ef4444; color: #7f1d1d; }
.badge { border-radius: 18px; padding: 14px; text-align: center; font-weight: 600; }

/* tabs as pills */
.stTabs [data-baseweb="tab-list"] {
    background: rgba(255,255,255,.55); border-radius: 999px; padding: 4px; gap: 2px;
}
.stTabs [data-baseweb="tab"] { border-radius: 999px; height: 40px; padding: 0 12px; }
.stTabs [aria-selected="true"] { background: rgba(255,255,255,.95); }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

.stTabs [data-baseweb="tab"], .stTabs [data-baseweb="tab"] * {
    color: #0f2a43 !important;
    -webkit-text-fill-color: #0f2a43 !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(90deg, #1d6fb8, #27b5c4) !important;
}
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] * {
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
/* buttons */
.stButton > button, .stDownloadButton > button {
    width: 100%; border: none; border-radius: 16px; padding: .7rem 1rem;
    color: white; font-weight: 600;
    background: linear-gradient(90deg, #1d6fb8, #27b5c4);
    box-shadow: 0 6px 18px rgba(29,111,184,.35);
}
.stButton > button:hover { filter: brightness(1.08); color: white; }

/* inputs and charts sit on white-ish glass */
[data-testid="stMetric"], .stDataFrame, [data-testid="stImage"] {
    background: rgba(255,255,255,.55); border-radius: 18px; padding: 10px;
}
</style>
"""



st.set_page_config(page_title="StrokeCare", page_icon="🩺", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)

# Header card (shown on top of every page)
st.markdown(
    '<div class="glass"><div class="logo">🩺</div><h1>StrokeCare</h1>'
    '<p class="sub"><b>Healthy Life, Confident You</b><br>'
    'AI care for early stroke risk detection.</p>'
    '<div class="chips"><span class="chip">AI Powered</span>'
    '<span class="chip">Instant Result</span>'
    '<span class="chip">Early Detection</span></div></div>',
    unsafe_allow_html=True)
st.warning("Student project to learn about stroke risk. "
           "It is not a medical diagnosis.")

# ---------- Step A: load the data ----------
uploaded = st.file_uploader("Upload a CSV (or use the default)", type=["csv"])
try:
    data = pd.read_csv(uploaded or DATA_PATH)
except Exception as error:
    st.error(f"Could not read the data: {error}")
    st.stop()

data = data.drop(columns=["id"], errors="ignore")
missing = [c for c in NEEDED if c not in data.columns]
if missing:
    st.error(f"Missing columns: {missing}")
    st.stop()
data["bmi"] = data["bmi"].fillna(data["bmi"].median())


# ---------- Step B: train the model (Member 2's function) ----------
@st.cache_resource
def train(frame):
    return train_model(frame)


model, X_test, y_test, predictions = train(data)

# Patients added by the user stay until the page is closed
added = st.session_state.setdefault("added", [])
all_data = data
if added:
    all_data = pd.concat([data, pd.DataFrame(added)], ignore_index=True)

# ---------- Step C: controls in the sidebar ----------
st.sidebar.header("Controls")
ages = st.sidebar.slider("Age range", 0, 120, (0, 120))
number = st.sidebar.selectbox("Number to plot", NUMBERS)
category = st.sidebar.selectbox("Compare stroke rate by", WORDS)

view = all_data[all_data["age"].between(ages[0], ages[1])]
if view.empty:
    st.info("No patients in this age range.")
    st.stop()


# ---------- Step D: chart functions ----------
def new_chart(title, x="", y=""):
    fig, ax = plt.subplots()
    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    return fig, ax


def pie_chart(df):
    counts = [(df["stroke"] == 0).sum(), (df["stroke"] == 1).sum()]
    fig, ax = new_chart("Patients with and without stroke")
    ax.pie(counts, labels=NAMES, colors=COLORS, autopct="%1.1f%%")
    return fig


def bar_chart(df, column):
    rate = df.groupby(column)["stroke"].mean() * 100
    fig, ax = new_chart(f"Stroke rate by {column}", column,
                        "Patients with stroke (%)")
    ax.bar(rate.index.astype(str), rate.values)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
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
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    return fig


def confusion_chart(matrix):
    fig, ax = new_chart("Confusion matrix", "Predicted", "Actual")
    ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1], NAMES)
    ax.set_yticks([0, 1], NAMES)
    for row in [0, 1]:
        for col in [0, 1]:
            ax.text(col, row, matrix[row][col], ha="center",
                    bbox={"facecolor": "white"})
    return fig


def score_chart(score):
    fig, ax = new_chart("Model risk score for this patient", "", "Score")
    ax.bar(["This patient"], [score * 100], color=COLORS[int(score >= 0.5)])
    ax.axhline(50, linestyle="--", color="gray", label="Higher-risk line")
    ax.set_ylim(0, 100)
    ax.legend()
    return fig


def compare_chart(df, patient, column):
    averages = [df.loc[df["stroke"] == v, column].mean() for v in [0, 1]]
    fig, ax = new_chart(f"{column}: patient and averages", "", column)
    ax.bar(NAMES + ["This patient"], averages + [patient[column]],
           color=COLORS + ["blue"])
    return fig


def show(figures):
    """Show charts one under another (good for phones)."""
    for figure in figures:
        st.pyplot(figure)
        plt.close(figure)


# ---------- Step E: the tabs ----------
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
    st.download_button("Download cleaned CSV", data.to_csv(index=False),
                       "cleaned_data.csv", "text/csv")

with tab3:
    st.write("Tested on patients the model did not learn from.")
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{accuracy_score(y_test, predictions):.1%}")
    b.metric("Stroke recall", f"{recall_score(y_test, predictions):.1%}")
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
    st.markdown(
        '<div class="badge ' + ("badge-high" if high else "badge-low") + '">'
        + ("Higher risk, please see a doctor" if high else "Lower risk")
        + "</div>", unsafe_allow_html=True)
    st.caption("The score ranks risk. It is not the real chance of a stroke.")
    show([score_chart(score)] +
         [compare_chart(data, patient, m) for m in NUMBERS])

    new_row = {**patient, "stroke": int(score >= 0.5)}
    st.button("Add this patient to the charts",
              on_click=added.append, args=(new_row,))
    if added:
        st.button("Remove added patients", on_click=added.clear)
