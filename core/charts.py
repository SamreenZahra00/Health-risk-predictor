import matplotlib.pyplot as plt
import seaborn as sns

# Function 1: Age Histogram
def age_chart(df):

    plt.figure(figsize=(8, 5))

    plt.hist(df["age"], bins=20)

    plt.title("Age Distribution")

    plt.xlabel("Age")

    plt.ylabel("Number of People")

    plt.show()


# Function 2: Stroke Count Chart
def stroke_chart(df):

    sns.countplot(data=df, x="stroke")

    plt.title("Stroke Count")

    plt.xlabel("Stroke (0 = No, 1 = Yes)")

    plt.ylabel("Count")

    plt.show()


# Function 3: BMI Box Plot
def bmi_chart(df):

    sns.boxplot(data=df, x="bmi")

    plt.title("BMI Outliers")

    plt.show()


# Function 4: Glucose Box Plot
def glucose_chart(df):

    sns.boxplot(data=df, x="avg_glucose_level")

    plt.title("Glucose Level Outliers")

    plt.show()


# Function 5: Correlation Heatmap
def correlation_chart(df):

    plt.figure(figsize=(10, 6))

    sns.heatmap(
        df.corr(numeric_only=True),
        annot=True,
        cmap="coolwarm"
    )

    plt.title("Correlation Heatmap")

    plt.show()


# Run all charts
def create_charts(df):

    age_chart(df)

    stroke_chart(df)

    bmi_chart(df)

    glucose_chart(df)

    correlation_chart(df)
 # Wrapper class for pipeline compatibility
class ChartGenerator:
    """Wraps create_charts() so pipeline.py can use it."""

    def __init__(self, df):
        self.df = df

    def generate_all(self):
        create_charts(self.df)
