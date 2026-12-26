import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_score, recall_score)
from core.model import train_model

DATA_PATH = "data/cleaned_data.csv"
NUMBERS = ["age", "avg_glucose_level", "bmi"]
WORDS = ["gender", "ever_married", "work_type",
         "Residence_type", "smoking_status"]
NAMES = ["No stroke", "Stroke"]
COLORS = ["green", "red"]
NEEDED = WORDS + ["age", "hypertension", "heart_disease",
                  "avg_glucose_level", "bmi", "stroke"]

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;700;800&display=swap');
* { font-family: 'Poppins', sans-serif !important; }
.stApp { background: radial-gradient(circle at 15% 8%, rgba(103,232,249,.55), transparent 32%), radial-gradient(circle at 90% 22%, rgba(59,130,246,.5), transparent 35%), linear-gradient(180deg, #082f6b 0%, #0b5fa5 38%, #38bdf8 72%, #e0f2fe 100%); background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
footer { visibility: hidden; }
.block-container { max-width: 520px; padding-top: 1.2rem; padding-bottom: 4rem; }
.glass { background: linear-gradient(145deg, rgba(255,255,255,.28), rgba(255,255,255,.10)); border: 1px solid rgba(255,255,255,.55); border-radius: 36px; padding: 30px 22px 24px; margin-bottom: 16px; backdrop-filter: blur(18px); box-shadow: 0 24px 50px rgba(2,32,71,.38); text-align: center; }
.glass h1 { font-size: 2.5rem; font-weight: 800; margin: 4px 0; color: #fff !important; }
.glass h1 span { color: #67e8f9; }
.glass .tag { color: #fff !important; font-weight: 700; margin: 2px 0; }
.glass .sub { color: #e0f2fe !important; font-size: .92rem; margin: 2px 0; }
.logo { width: 88px; height: 88px; margin: 0 auto 8px; border-radius: 28px; background: rgba(255,255,255,.95); display: flex; align-items: center; justify-content: center; font-size: 50px; box-shadow: 0 14px 30px rgba(2,32,71,.28); }
.chips { display: flex; gap: 8px; justify-content: center; flex-wrap: wrap; margin-top: 14px; }
.chip { background: rgba(255,255,255,.22); border: 1px solid rgba(255,255,255,.45); border-radius: 999px; padding: 6px 12px; font-size: .74rem; color: #fff; font-weight: 600; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }
.tile { background: rgba(255,255,255,.94); border-radius: 20px; padding: 14px 4px; text-align: center; font-size: .72rem; font-weight: 600; color: #075985; box-shadow: 0 10px 24px rgba(2,60,110,.22); }
.tile .ic { font-size: 1.7rem; display: block; margin-bottom: 4px; }
</style>
"""
