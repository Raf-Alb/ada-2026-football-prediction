# Written with help from Claude (Anthropic): final evaluation on the 2023/24 test season.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix

# Load features and build the final split (train+val = 2016/17–2022/23, test = 2023/24)
from src.config import FINAL_FEATURES as FEATURES, RESULTS
from src.data import load_split, final_model

train, test = load_split(final=True)

# Train a logistic regression model on the training set and evaluate it on the test set
model = final_model()   # LogReg C=0.01, defined in src/data.py
model.fit(train[FEATURES], train["result"])
# Evaluate the model on the test set, with 3 possible outcomes: H, D, A (home win, draw, away win)
proba = model.predict_proba(test[FEATURES])
# Get the predicted class labels based on the highest predicted probability for each match
pred = model.classes_[proba.argmax(1)]

print("Test size:", len(test))
print(f"Baseline (always H): {(test['result'] == 'H').mean():.1%}")
print(f"Model accuracy:      {accuracy_score(test['result'], pred):.1%}")
print(f"Model log-loss:      {log_loss(test['result'], proba, labels=model.classes_):.4f}")  #quality of probabilities (penalizes a model that is confident but wrong)

print("\nConfusion matrix (rows = true, cols = predicted):")
print(pd.DataFrame(confusion_matrix(test["result"], pred, labels=["H", "D", "A"]),
                   index=["H", "D", "A"], columns=["H", "D", "A"]))

print("\nAccuracy per league:")
test = test.assign(correct=(pred == test["result"]))
print(test.groupby("League")["correct"].mean().round(3))

#weight of each feature in the model (positive values mean that the feature makes the outcome more likely)
coefs = pd.DataFrame(model[-1].coef_.T, index=FEATURES, columns=model.classes_)
print("\nCoefficients (standardised):")
print(coefs.round(3))
coefs.to_csv(RESULTS / "coefficients.csv")

# Same test matches, simpler models: what did each step add?
from src.config import FEATURES as FORM_FEATURES
rows = []
for name, cols in {"Elo": ["elo_diff"], "Elo + form": FORM_FEATURES,
                   "Elo + form + dominance (final)": FEATURES}.items():
    m = final_model().fit(train[cols], train["result"])
    rows.append({"model": name, "acc": accuracy_score(test["result"], m.predict(test[cols])),
                 "logloss": log_loss(test["result"], m.predict_proba(test[cols]), labels=m.classes_)})
table = pd.DataFrame(rows).round(4)
print(table.to_string(index=False))
table.to_csv(RESULTS / "test_comparison.csv", index=False)