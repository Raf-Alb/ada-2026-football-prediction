import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

df = pd.read_csv(ROOT / "data/processed/features.csv")

FEATURES = ["elo_diff",
    "home_form_pts", "home_form_gf", "home_form_ga", "home_form_shots",
    "away_form_pts", "away_form_gf", "away_form_ga", "away_form_shots"]

df = df[df["season_year"] >= "2016/2017"].dropna(subset=FEATURES)
train = df[df["season_year"] <= "2021/2022"]
val   = df[df["season_year"] == "2022/2023"]
print("train", train.shape, "val", val.shape)

# Baseline: always predict a home win
print(f"Baseline (val): {(val['result'] == 'H').mean():.1%}")

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[FEATURES], train["result"])

pred  = model.predict(val[FEATURES])
proba = model.predict_proba(val[FEATURES])
print(f"LogReg accuracy (val): {accuracy_score(val['result'], pred):.1%}")
print(f"LogReg log-loss (val): {log_loss(val['result'], proba, labels=model.classes_):.3f}")
print(pd.Series(pred).value_counts(normalize=True).round(3))