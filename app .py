"""Streamlit screen. All data work is done in the core package."""
import io

import matplotlib.pyplot as plt
import streamlit as st

from core.pipeline import HealthPipeline

DEFAULT_FILE = "data/healthcare-dataset-stroke-data.csv"

st.set_page_config(page_title="Patient Health Risk Detector", layout="wide")
st.title("Patient Health Risk Detector")
st.caption("Student project. Not for medical decisions.")


@st.cache_resource
def run_pipeline(file_bytes, test_size):
    """Cached, so the model is not trained again on every click."""
    source = io.BytesIO(file_bytes) if file_bytes else DEFAULT_FILE
    return HealthPipeline(source, test_size).run()


# ---------- Sidebar controls ----------
uploaded = st.sidebar.file_uploader("Upload a CSV (or use the default data)", type="csv")
test_size = st.sidebar.slider("Test set size", 0.1, 0.4, 0.2, 0.05)
threshold = st.sidebar.slider("Risk threshold", 0.1, 0.9, 0.5, 0.05)

try:
    pipe = run_pipeline(uploaded.getvalue() if uploaded else None, test_size)
except Exception as error:
    st.error(f"Could not process the file: {error}")
    st.stop()

data = pipe.data
tab_data, tab_charts, tab_model, tab_patient = st.tabs(
    ["Data", "Charts", "Model results", "Check a patient"])

# ---------- Data ----------
with tab_data:
    st.write(f"Rows: {len(data)}, columns: {data.shape[1]}")
    st.dataframe(data.head(20))
    if st.checkbox("Show statistics"):
        st.dataframe(pipe.summary)
    if st.checkbox("Show correlation"):
        st.dataframe(pipe.correlation)
    if st.checkbox("Show outlier counts"):
        st.write(pipe.outliers)
    st.download_button("Download cleaned data", data.to_csv(index=False),
                       "cleaned_data.csv", "text/csv")

# ---------- Four chart types ----------
with tab_charts:
    column = st.selectbox("Choose a number column", ["age", "avg_glucose_level", "bmi"])
    bins = st.slider("Histogram bins", 10, 60, 30)
    groups = [(0, "No stroke", "tab:blue"), (1, "Stroke", "tab:red")]
    left, right = st.columns(2)

    # 1. Histogram
    fig, ax = plt.subplots()
    ax.hist([data.loc[data.stroke == v, column] for v, _, _ in groups], bins=bins,
            stacked=True, label=[n for _, n, _ in groups],
            color=[c for _, _, c in groups])
    ax.set(title=f"Distribution of {column}", xlabel=column, ylabel="Patients")
    ax.legend()
    left.pyplot(fig)
    plt.close(fig)

    # 2. Bar chart
    category = right.selectbox("Choose a category",
                               ["gender", "smoking_status", "work_type", "Residence_type"])
    rates = data.groupby(category)["stroke"].mean() * 100
    fig, ax = plt.subplots()
    ax.bar(rates.index.astype(str), rates.values, label="Stroke rate")
    ax.set(title=f"Stroke rate by {category}", xlabel=category, ylabel="Stroke (%)")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    right.pyplot(fig)
    plt.close(fig)

    # 3. Scatter plot
    fig, ax = plt.subplots()
    for value, name, color in groups:
        part = data[data.stroke == value]
        ax.scatter(part["age"], part["avg_glucose_level"], s=8, alpha=0.5,
                   label=name, color=color)
    ax.set(title="Age and glucose level", xlabel="Age (years)",
           ylabel="Average glucose level")
    ax.legend()
    left.pyplot(fig)
    plt.close(fig)

    # 4. Box plot
    fig, ax = plt.subplots()
    boxes = ax.boxplot([data.loc[data.stroke == v, column] for v, _, _ in groups],
                       patch_artist=True)
    for box, (_, name, color) in zip(boxes["boxes"], groups):
        box.set(facecolor=color, alpha=0.6, label=name)
    ax.set_xticks([1, 2], [n for _, n, _ in groups])
    ax.set(title=f"{column} by stroke result", xlabel="Result", ylabel=column)
    ax.legend()
    right.pyplot(fig)
    plt.close(fig)

# ---------- Model results ----------
with tab_model:
    scores = pipe.evaluate(threshold)
    matrix = scores.pop("matrix")
    for box, (name, value) in zip(st.columns(4), scores.items()):
        box.metric(name, f"{value:.2f}")
    st.write(f"Stroke patients found: **{matrix[1, 1]}**, missed: **{matrix[1, 0]}**, "
             f"false alarms: **{matrix[0, 1]}**")
    st.info("Stroke cases are rare, so check Recall and Precision, not only Accuracy.")
    report = "\n".join(f"{k}: {v:.3f}" for k, v in scores.items())
    st.download_button("Download model report",
                       f"Threshold: {threshold}\nTest size: {test_size}\n{report}",
                       "report.txt")

# ---------- Single patient ----------
with tab_patient:
    with st.form("patient"):
        yes_no = lambda v: "Yes" if v else "No"
        patient = {
            "gender": st.selectbox("Gender", sorted(data.gender.unique())),
            "age": st.number_input("Age", 1, 100, 50),
            "hypertension": st.selectbox("Hypertension", [0, 1], format_func=yes_no),
            "heart_disease": st.selectbox("Heart disease", [0, 1], format_func=yes_no),
            "ever_married": st.selectbox("Ever married", ["Yes", "No"]),
            "work_type": st.selectbox("Work type", sorted(data.work_type.unique())),
            "Residence_type": st.selectbox("Residence", sorted(data.Residence_type.unique())),
            "avg_glucose_level": st.number_input("Average glucose level", 50.0, 300.0, 100.0),
            "bmi": st.number_input("BMI", 10.0, 100.0, 28.0),
            "smoking_status": st.selectbox("Smoking", sorted(data.smoking_status.unique())),
        }
        submitted = st.form_submit_button("Check risk")
    if submitted:
        score = pipe.predict_risk(patient)
        if score >= threshold:
            st.error(f"Higher risk. Model score: {score:.2f}")
        else:
            st.success(f"Lower risk. Model score: {score:.2f}")
        st.caption("This score is not a real medical probability.")
