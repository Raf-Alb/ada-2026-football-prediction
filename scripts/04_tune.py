# Written with help from Claude (Anthropic): hyperparameter search with rolling-origin validation.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import FINAL_FEATURES, RESULTS
from src.data import load_features

df = load_features().dropna(subset=FINAL_FEATURES)
df["y"] = df["result"].map({"A": 0, "D": 1, "H": 2})   # XGBoost needs numbers, not letters

# The models to compare
models = {}
for C in [0.001, 0.01, 0.1, 1]:
    models[f"LogReg C={C}"] = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
for lr in [0.03, 0.1]:
    for depth in [2, 3, 5]:
        models[f"XGBoost lr={lr} depth={depth}"] = XGBClassifier(
            learning_rate=lr, max_depth=depth, n_estimators=200, random_state=0)

# Train on the past, predict the next season, move forward one year
rows = []
for season in ["2019/2020", "2020/2021", "2021/2022", "2022/2023"]:
    train, val = df[df["season_year"] < season], df[df["season_year"] == season]
    for name, model in models.items():
        model.fit(train[FINAL_FEATURES], train["y"])
        proba = model.predict_proba(val[FINAL_FEATURES])
        rows.append({"model": name, "acc": accuracy_score(val["y"], proba.argmax(1)),
                     "logloss": log_loss(val["y"], proba)})

res = pd.DataFrame(rows).groupby("model").mean().sort_values("logloss").round(4)
print(res)
res.to_csv(RESULTS / "tuning.csv")