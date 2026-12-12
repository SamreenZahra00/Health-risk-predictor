import os
import joblib
import pandas as pd
from core.model import train_model

# Keep the same dataset and model function used by Member 2
DATA_PATH = "data/cleaned_data.csv"
MODEL_PATH = "stroke_pipeline.joblib"

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Upload cleaned_data.csv into the data folder first."
        )

    df = pd.read_csv(DATA_PATH)

    # Train the complete preprocessing + Logistic Regression pipeline
    model, X_test, y_test, predictions = train_model(df)

    # Save the complete pipeline (preprocessing + classifier)
    joblib.dump(model, MODEL_PATH)

    print(f"\nPipeline saved successfully as: {MODEL_PATH}")
    print("The saved file can now be loaded by the Streamlit application.")

if __name__ == "__main__":
    main()
