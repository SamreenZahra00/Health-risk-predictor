
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# Main function
def train_model(df,test_size=0.2):

    # Separate input and output
    X = df.drop("stroke", axis=1)

    y = df["stroke"]

    # Select numerical columns
    numerical_columns = X.select_dtypes(
        include="number"
    ).columns

    # Select categorical columns
    categorical_columns = X.select_dtypes(
        include="object"
    ).columns

    # Prepare numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numerical_columns),

            ("cat", OneHotEncoder(handle_unknown="ignore"),
             categorical_columns)
        ]
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("preprocessing", preprocessor),

        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ))
    ])

    # Split data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )

    # Train the model
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, predictions)

    print("Model Training Completed!")

    print("\nAccuracy:", accuracy)

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    print("\nConfusion Matrix:")

    print(confusion_matrix(y_test, predictions))

    return model, X_test, y_test, predictions
class ModelTrainer:
    """Wrapper so pipeline.py can use train_model() as a class."""

    def __init__(self, preprocessor=None):
        self.preprocessor = preprocessor

    def train(self, df, test_size=0.2):
        model, x_test, y_test, predictions = train_model(df, test_size)
        return {
            "model": model,
            "x_test": x_test,
            "y_test": y_test,
            "predictions": predictions,
        }
