# Patient Health Risk Detector

Lab 14 project, Programming for Artificial Intelligence. A Streamlit app that
cleans patient data, shows charts and estimates stroke risk.
It is a student project and must not be used for medical decisions.

## Team
| Member | Name | Roll no. | Work |
|---|---|---|---|
| 1 | Samreen Zahra | | dataset, loader.py, cleaning.py |
| 2 | | | analysis.py, model.py, tests |
| 3 | | | pipeline.py, app.py, README |

## Dataset
- Name: Stroke Prediction Dataset (author: fedesoriano)
- URL: https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
- Licence: (copy it from the Kaggle page)
- Size: 5,110 rows, 12 columns
- Problems: 201 missing BMI values, rare target (249 stroke cases)

## How to run
    pip install -r requirements.txt
    streamlit run app.py

## Run on Google Colab
1. Open colab.research.google.com and upload `Lab14_Colab.ipynb`.
2. Choose Runtime, then Run all.
3. Upload the dataset CSV when asked.
4. Open the link printed by the last cell.

## Project structure
- `app.py`: the screen
- `core/`: loading, cleaning, analysis, model and pipeline
- `data/`: dataset
- `tests/`: tests

## Screenshots
(add from the reports folder)

## Sources and AI tools used
Claude (AI) helped write pipeline.py, app.py and this README.
