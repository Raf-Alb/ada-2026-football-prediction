import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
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

def evaluate(name, model):
    model.fit(train[FEATURES], train["result"])
    p = model.predict_proba(val[FEATURES])
    acc = accuracy_score(val["result"], model.classes_[p.argmax(1)])
    ll = log_loss(val["result"], p, labels=model.classes_)
    return {"model": name, "acc": round(acc, 3), "logloss": round(ll, 4)}

results = []

# 1. Logistic regression: C = strength of regularisation
for C in [0.01, 0.1, 1, 10]:
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000))
    results.append(evaluate(f"LogReg C={C}", m))

# 2. Gradient boosting: small grid
for lr in [0.03, 0.1]:
    for depth in [3, 5]:
        m = HistGradientBoostingClassifier(learning_rate=lr, max_depth=depth,
                                           max_iter=300, random_state=0)
        results.append(evaluate(f"HGB lr={lr} depth={depth}", m))

res = pd.DataFrame(results).sort_values("logloss")
print(res.to_string(index=False))
res.to_csv(ROOT / "results/tuning.csv", index=False)