import pandas as pd

class Dataset:
    """Loads the patient dataset from a CSV or Excel file."""

    def __init__(self, source):
        self.source = source
        self.data = None

    def load(self):
        if str(self.source).lower().endswith((".xlsx", ".xls")):
            self.data = pd.read_excel(self.source)
        else:
            self.data = pd.read_csv(self.source)
        return self.data
