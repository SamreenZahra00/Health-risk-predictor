"""Connects loading, cleaning, analysis and the model into one pipeline."""
import logging
from pathlib import Path

import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from core.analysis import Analyzer
from core.cleaning import Cleaner
from core.loader import Dataset
from core.model import ModelTrainer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class HealthPipeline:
    """Uses the other classes (composition) to run every step in order."""

    def __init__(self, source, test_size=0.2):
        self.source = source        # file path or uploaded file
        self.test_size = test_size  # share of rows kept for testing
        self.cleaner = Cleaner()

    def load(self):
        self.raw = Dataset(self.source).load()
        logger.info("Loaded %d rows", len(self.raw))

    def clean(self):
        # Filled copy: for charts and download.
        self.data = self.cleaner.clean(self.raw, fill_missing=True)
        # Unfilled copy: for the model, so test rows do not affect the filling.
        self.model_data = self.cleaner.clean(self.raw, fill_missing=False)
        logger.info("Cleaned data has %d rows", len(self.data))

    def analyze(self):
        analyzer = Analyzer(self.data)
        self.summary = analyzer.summary()
        self.correlation = analyzer.correlation()
        self.outliers = analyzer.outliers()

    def train(self):
        trainer = ModelTrainer(self.cleaner.build_preprocessor())
        self.model, x_test, self.y_test = trainer.train(self.model_data, self.test_size)
        # Probability of stroke for every test patient.
        self.probabilities = self.model.predict_proba(x_test)[:, 1]
        logger.info("Model trained")

    def run(self):
        """Run all steps. Errors are logged and passed on to the app."""
        try:
            self.load()
            self.clean()
            self.analyze()
            self.train()
        except Exception:
            logger.exception("Pipeline failed")
            raise
        return self

    def evaluate(self, threshold=0.5):
        """Scores on the test set for a chosen risk threshold."""
        predicted = (self.probabilities >= threshold).astype(int)
        return {
            "Accuracy": accuracy_score(self.y_test, predicted),
            "Precision": precision_score(self.y_test, predicted, zero_division=0),
            "Recall": recall_score(self.y_test, predicted, zero_division=0),
            "F1": f1_score(self.y_test, predicted, zero_division=0),
            "matrix": confusion_matrix(self.y_test, predicted, labels=[0, 1]),
        }

    def predict_risk(self, patient):
        """patient is a dictionary: column name -> value."""
        return float(self.model.predict_proba(pd.DataFrame([patient]))[0, 1])

    def save_outputs(self, folder="reports"):
        folder = Path(folder)
        folder.mkdir(exist_ok=True)
        self.data.to_csv(folder / "cleaned_data.csv", index=False)
        self.summary.to_csv(folder / "summary.csv")
        logger.info("Saved outputs in %s", folder)


if __name__ == "__main__":
    pipeline = HealthPipeline("data/healthcare-dataset-stroke-data.csv").run()
    pipeline.save_outputs()
    scores = pipeline.evaluate()
    scores.pop("matrix")
    print(scores)
