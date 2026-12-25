import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

class Cleaner:
    """Cleans the raw stroke dataset and builds the preprocessor."""

    def __init__(self, target="stroke"):
        self.target = target
        self.numerical_columns = []
        self.categorical_columns = []

    def clean(self, df, fill_missing=True):
        data = df.copy()
        data = data.drop(columns=["id"], errors="ignore")
        data = data.drop_duplicates()

        if "bmi" in data.columns:
            data["bmi"] = pd.to_numeric(data["bmi"], errors="coerce")

        if fill_missing:
            for col in data.select_dtypes(include="number").columns:
                data[col] = data[col].fillna(data[col].median())
            for col in data.select_dtypes(exclude="number").columns:
                data[col] = data[col].fillna(data[col].mode()[0])
        else:
            data = data.dropna()

        features = data.drop(columns=[self.target], errors="ignore")
        self.numerical_columns = list(
        features.select_dtypes(include="number").columns
        )
        self.categorical_columns = list(
        features.select_dtypes(exclude="number").columns
        )
        return data.reset_index(drop=True)

    def build_preprocessor(self):
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        return ColumnTransformer([
            ("num", numeric_pipeline, self.numerical_columns),
            ("cat", categorical_pipeline, self.categorical_columns),
        ])
