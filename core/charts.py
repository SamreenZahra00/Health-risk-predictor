import matplotlib.pyplot as plt
import seaborn as sns

# Function 1: Age Distribution
def age_chart(df):
    plt.figure(figsize=(8, 5))
    sns.histplot(df["age"], bins=30, kde=True)
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    return plt.gcf()

# Function 2: Stroke Count
def stroke_chart(df):
    plt.figure(figsize=(8, 5))
    sns.countplot(x="stroke", data=df)
    plt.title("Stroke Count")
    plt.xlabel("Stroke")
    plt.ylabel("Count")
    return plt.gcf()

# Function 3: BMI Outliers
def bmi_chart(df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["bmi"])
    plt.title("BMI Outliers")
    return plt.gcf()

# Function 4: Glucose Level Outliers
def glucose_chart(df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(x=df["avg_glucose_level"])
    plt.title("Glucose Level Outliers")
    return plt.gcf()

# Function 5: Correlation Heatmap
def correlation_chart(df):
    plt.figure(figsize=(10, 6))
    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm",
    )
    plt.title("Correlation Heatmap")
    return plt.gcf()

# Run all charts
def create_charts(df):
    return [
        age_chart(df),
        stroke_chart(df),
        bmi_chart(df),
        glucose_chart(df),
        correlation_chart(df),
    ]
