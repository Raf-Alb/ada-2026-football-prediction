# Written with help from Claude (Anthropic): hyperparameter search for logistic regression and gradient boosting.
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

from src.config import FEATURES, RESULTS
from src.data import load_split

train, val = load_split()
print("train", train.shape, "val", val.shape)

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