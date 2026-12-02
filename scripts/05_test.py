import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss, confusion_matrix

# Load the processed features dataset and prepare training and testing sets
df = pd.read_csv(ROOT / "data/processed/features.csv")
FEATURES = ["elo_diff",
    "home_form_pts", "home_form_gf", "home_form_ga", "home_form_shots",
    "away_form_pts", "away_form_gf", "away_form_ga", "away_form_shots"]
df = df[df["season_year"] >= "2016/2017"].dropna(subset=FEATURES)
#split the dataset into training (train + val) and testing sets based on season_year
train = df[df["season_year"] <= "2022/2023"]   # train + val
test  = df[df["season_year"] == "2023/2024"]

# Train a logistic regression model on the training set and evaluate it on the test set
model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=1000))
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
coefs.to_csv(ROOT / "results/coefficients.csv")