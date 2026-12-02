# Written with help from Claude (Anthropic): baseline and first logistic regression on the validation season
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

from src.config import FEATURES, RESULTS
from src.data import load_split

train, val = load_split()
print("train", train.shape, "val", val.shape)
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