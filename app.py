import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from core.model import train_model
NUMBERS = ["age", "avg_glucose_level", "bmi"]
WORDS = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
NAMES = ["No stroke", "Stroke"]
COLORS = ["green", "red"]
STYLE = "<style>@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');*{font-family:'Poppins',sans-serif!important}.stApp{background:linear-gradient(180deg,#082f6b,#0b5fa5 38%,#38bdf8 72%,#e0f2fe);background-attachment:fixed}header[data-testid='stHeader']{background:transparent}footer{visibility:hidden}.block-container{max-width:520px;padding-top:1.2rem}.glass{background:linear-gradient(145deg,rgba(255,255,255,.28),rgba(255,255,255,.1));border:1px solid rgba(255,255,255,.55);border-radius:36px;padding:30px 22px 24px;margin-bottom:16px;backdrop-filter:blur(18px);box-shadow:0 24px 50px rgba(2,32,71,.38);text-align:center}.glass h1{font-size:2.5rem;font-weight:800;margin:4px 0;color:#fff!important}.glass h1 span{color:#67e8f9}.glass .tag{color:#fff!important;font-weight:700}.glass .sub{color:#e0f2fe!important;font-size:.92rem}.logo{width:88px;height:88px;margin:0 auto 8px;border-radius:28px;background:rgba(255,255,255,.95);display:flex;align-items:center;justify-content:center;font-size:50px}.chips{display:flex;gap:8px;justify-content:center;flex-wrap:wrap;margin-top:14px}.chip{background:rgba(255,255,255,.22);border:1px solid rgba(255,255,255,.45);border-radius:999px;padding:6px 12px;font-size:.74rem;color:#fff;font-weight:600}div[data-testid='stTabs'] div[role='tablist']{background:rgba(255,255,255,.96)!important;border-radius:999px;padding:6px;gap:4px}button[data-baseweb='tab']{border-radius:999px!important;height:42px;padding:0 13px!important;background:transparent!important}button[data-baseweb='tab'] *{color:#075985!important;-webkit-text-fill-color:#075985!important;opacity:1!important;font-weight:700!important}button[data-baseweb='tab'][aria-selected='true']{background:linear-gradient(90deg,#22d3ee,#0284c7)!important}button[data-baseweb='tab'][aria-selected='true'] *{color:#fff!important;-webkit-text-fill-color:#fff!important}div[data-baseweb='tab-highlight'],div[data-baseweb='tab-border']{display:none!important}p,label p{color:#0c4a6e!important}.stButton>button,.stDownloadButton>button{width:100%;border:none;border-radius:999px;padding:.8rem;color:#fff!important;font-weight:700;background:linear-gradient(90deg,#22d3ee,#0284c7)!important}div[data-baseweb='select']>div,div[data-baseweb='input']>div{border-radius:16px!important;background:rgba(255,255,255,.96)!important;border:1.5px solid #bae6fd!important}div[data-baseweb='select'] span,input{color:#0c4a6e!important}[data-testid='stMetric']{background:rgba(255,255,255,.95);border-radius:20px;padding:14px;text-align:center}[data-testid='stMetricValue']{color:#075985!important;font-weight:800}.badge{border-radius:20px;padding:16px;text-align:center;font-weight:700;margin:10px 0}.badge-low{background:rgba(34,197,94,.2);border:1.5px solid #22c55e;color:#14532d}.badge-high{background:rgba(239,68,68,.2);border:1.5px solid #ef4444;color:#7f1d1d}</style>"
st.set_page_config(page_title="StrokeCare", page_icon="🩺", layout="centered")
st.markdown(STYLE, unsafe_allow_html=True)
st.markdown('<div class="glass"><div class="logo">🧠</div><h1>Stroke<span>Care</span></h1><p class="tag">Healthy Life, Confident You</p><p class="sub">Advanced care for a healthier tomorrow.</p><div class="chips"><span class="chip">🤖 AI Powered</span><span class="chip">⚡ Instant Result</span><span class="chip">❤️ Early Detection</span></div></div>', unsafe_allow_html=True)
st.warning("Student project. It is not a medical diagnosis.")
data = pd.read_csv("data/cleaned_data.csv").drop(columns=["id"], errors="ignore")
data["bmi"] = data["bmi"].fillna(data["bmi"].median())
model, X_test, y_test, predictions = st.cache_resource(lambda f: train_model(f))(data)
added = st.session_state.setdefault("added", [])
view = pd.concat([data, pd.DataFrame(added)], ignore_index=True) if added else data
st.sidebar.header("Controls")
ages = st.sidebar.slider("Age range", 0, 120, (0, 120))
number = st.sidebar.selectbox("Number to plot", NUMBERS)
category = st.sidebar.selectbox("Compare stroke rate by", WORDS)
view = view[view["age"].between(ages[0], ages[1])]
def chart(title, x="", y=""): fig, ax = plt.subplots(); ax.set_title(title); ax.set_xlabel(x); ax.set_ylabel(y); return fig, ax
def pie(df): fig, ax = chart("Patients with and without stroke"); ax.pie([(df["stroke"]==0).sum(),(df["stroke"]==1).sum()], labels=NAMES, colors=COLORS, autopct="%1.1f%%"); return fig
def bar(df, col): rate = df.groupby(col)["stroke"].mean()*100; fig, ax = chart(f"Stroke rate by {col}", col, "Stroke (%)"); ax.bar(rate.index.astype(str), rate.values); ax.tick_params(axis="x", rotation=30); fig.tight_layout(); return fig
def hist(df, col): fig, ax = chart(f"Distribution of {col}", col, "Patients"); ax.hist(df[col], bins=25); return fig
def box(df, col): fig, ax = chart(f"{col} by stroke", "Group", col); ax.boxplot([df.loc[df["stroke"]==v,col] for v in [0,1]]); ax.set_xticks([1,2], NAMES); return fig
def scatter(df): fig, ax = chart("Age and glucose", "Age", "Glucose"); [ax.scatter(df[df["stroke"]==v]["age"], df[df["stroke"]==v]["avg_glucose_level"], s=10, alpha=.5, color=COLORS[v], label=NAMES[v]) for v in [0,1]]; ax.legend(); return fig
def heat(df): t = df[NUMBERS+["hypertension","heart_disease","stroke"]].corr(); fig, ax = chart("Correlation heatmap"); im = ax.imshow(t, cmap="coolwarm", vmin=-1, vmax=1); ax.set_xticks(range(len(t)), t.columns, rotation=45, ha="right"); ax.set_yticks(range(len(t)), t.columns); fig.colorbar(im, ax=ax); fig.tight_layout(); return fig
def conf(m): fig, ax = chart("Confusion matrix", "Predicted", "Actual"); ax.imshow(m, cmap="Blues"); ax.set_xticks([0,1], NAMES); ax.set_yticks([0,1], NAMES); [ax.text(c,r,m[r][c],ha="center",bbox={"facecolor":"white"}) for r in [0,1] for c in [0,1]]; return fig
def score_fig(s): fig, ax = chart("Risk score", "", "Score"); ax.bar(["This patient"], [s*100], color=COLORS[int(s>=.5)]); ax.axhline(50, linestyle="--", color="gray"); ax.set_ylim(0,100); return fig
def compare(df, p, col): avg = [df.loc[df["stroke"]==v,col].mean() for v in [0,1]]; fig, ax = chart(f"{col}: patient and averages", "", col); ax.bar(NAMES+["This patient"], avg+[p[col]], color=COLORS+["blue"]); return fig
def show(tab, figs): [tab.pyplot(f) or plt.close(f) for f in figs]; return None
home, charts, datatab, results, check = st.tabs(["🏠 Home","📊 Charts","📁 Data","🧠 Results","🩺 Check"])
tile = '<div style="background:rgba(255,255,255,.96);border-radius:28px;padding:26px 12px;text-align:center;box-shadow:0 14px 30px rgba(2,60,110,.22)"><div style="font-size:42px">{}</div><b style="color:#075985">{}</b><br><small style="color:#64748b">{}</small></div>'
home.markdown('<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px">' + tile.format("🩺","Risk Check","Check your stroke risk") + tile.format("❤️","Health Tips","Stay active, eat healthy") + tile.format("📊","Model Info","Accuracy and performance") + tile.format("🚨","Emergency","Call 1122 in Pakistan") + '</div>', unsafe_allow_html=True)
home.info("Apna risk check karne ke liye upar Check wala tab dabao.")
charts.write(f"Patients shown: {len(view)}")
show(charts, [pie(view), bar(view, category), hist(view, number), box(view, number), scatter(view), heat(view)])
datatab.write("First 10 rows"); datatab.dataframe(view.head(10))
datatab.write("Statistics"); datatab.dataframe(view[NUMBERS].describe())
datatab.download_button("Download cleaned CSV", data.to_csv(index=False), "cleaned_data.csv", "text/csv")
a, b, c = results.columns(3)
a.metric("Accuracy", f"{accuracy_score(y_test, predictions):.1%}")
b.metric("Stroke recall", f"{recall_score(y_test, predictions):.1%}")
c.metric("Stroke precision", f"{precision_score(y_test, predictions, zero_division=0):.1%}")
show(results, [conf(confusion_matrix(y_test, predictions))])
yn = {"No": 0, "Yes": 1}
patient = {"age": check.number_input("Age",0,120,45), "avg_glucose_level": check.number_input("Glucose level",40,300,100), "bmi": check.number_input("BMI",10,100,28), "hypertension": yn[check.selectbox("High blood pressure", yn)], "heart_disease": yn[check.selectbox("Heart disease", yn)]}
patient.update({w: check.selectbox(w, sorted(data[w].unique())) for w in WORDS})
score = float(model.predict_proba(pd.DataFrame([patient])[list(X_test.columns)])[0][1])
check.markdown('<div class="badge ' + ("badge-high" if score>=.5 else "badge-low") + '">' + ("Higher risk, please see a doctor" if score>=.5 else "Lower risk") + "</div>", unsafe_allow_html=True)
check.caption("The score ranks risk. It is not the real chance of a stroke.")
show(check, [score_fig(score)] + [compare(data, patient, m) for m in NUMBERS])
check.button("Add this patient to the charts", on_click=added.append, args=({**patient, "stroke": int(score>=.5)},))
_ = added and check.button("Remove added patients", on_click=added.clear)
