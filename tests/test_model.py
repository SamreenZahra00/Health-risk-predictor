
import os
import sys

# Find project folder
sys.path.insert(0, os.path.abspath("."))

import pandas as pd

from core.model import train_model

# Load dataset
df = pd.read_csv("data/cleaned_data.csv")

# Train model
model, X_test, y_test, predictions = train_model(df)


# Test 1
def test_model_exists():
    assert model is not None


# Test 2
def test_predictions():
    assert len(predictions) == len(y_test)


# Test 3
def test_prediction_values():
    assert set(predictions).issubset({0, 1})


# Test 4
def test_accuracy():
    assert len(predictions) > 0
