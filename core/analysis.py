
import pandas as pd
import numpy as np


# Function 1: Calculate numerical statistics
def get_numeric_statistics(df):

    numeric_data = df.select_dtypes(include=np.number)

    statistics = pd.DataFrame({
        "Mean": numeric_data.mean(),
        "Median": numeric_data.median(),
        "Mode": numeric_data.mode().iloc[0],
        "Standard Deviation": numeric_data.std(),
        "Minimum": numeric_data.min(),
        "Maximum": numeric_data.max()
    })

    return statistics


# Function 2: Analyze categorical columns
def get_categorical_statistics(df):

    categorical_data = df.select_dtypes(include="object")

    results = {}

    for column in categorical_data.columns:

        results[column] = categorical_data[column].value_counts()

    return results


# Function 3: Detect outliers using IQR
def detect_outliers(df):

    columns = ["age", "avg_glucose_level", "bmi"]

    results = []

    for column in columns:

        Q1 = df[column].quantile(0.25)

        Q3 = df[column].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR

        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[column] < lower_limit) |
            (df[column] > upper_limit)
        ]

        results.append({
            "Column": column,
            "Q1": Q1,
            "Q3": Q3,
            "IQR": IQR,
            "Lower Limit": lower_limit,
            "Upper Limit": upper_limit,
            "Outliers Count": len(outliers)
        })

    return pd.DataFrame(results)


# Function 4: Calculate correlation
def get_correlation(df):

    numeric_data = df.select_dtypes(include=np.number)

    correlation = numeric_data.corr()

    return correlation


# Function 5: Analyze target distribution
def get_target_distribution(df):

    counts = df["stroke"].value_counts().sort_index()

    percentages = df["stroke"].value_counts(
        normalize=True
    ).sort_index() * 100

    result = pd.DataFrame({
        "Count": counts,
        "Percentage": percentages
    })

    return result


# Main analysis function
def run_analysis(df):

    print("\n===== NUMERICAL STATISTICS =====")

    print(get_numeric_statistics(df))

    print("\n===== CATEGORICAL STATISTICS =====")

    categorical_results = get_categorical_statistics(df)

    for column, values in categorical_results.items():

        print(f"\n{column}:")

        print(values)

    print("\n===== OUTLIER ANALYSIS =====")

    print(detect_outliers(df))

    print("\n===== CORRELATION MATRIX =====")

    print(get_correlation(df))

    print("\n===== STROKE DISTRIBUTION =====")

    print(get_target_distribution(df))

    print("\nAnalysis completed successfully!")
# Wrapper class for pipeline compatibility
class Analyzer:
    """Wraps the analysis functions above so pipeline.py can use them."""

    def __init__(self, df):
        self.df = df

    def analyze(self):
        run_analysis(self.df)
        return get_numeric_statistics(self.df)
    def summary(self):
        return get_numeric_statistics(self.df)

    def correlation(self):
        return get_correlation(self.df)

    def outliers(self):
        return detect_outliers(self.df)
