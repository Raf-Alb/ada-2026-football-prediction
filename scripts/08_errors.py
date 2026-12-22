# Written with help from Claude (Anthropic): when is the model wrong, and why do leagues differ?
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd

from src.config import FINAL_FEATURES, FIGURES, RESULTS
from src.data import load_features, final_model

df = load_features().dropna(subset=FINAL_FEATURES)

# Predict five seasons, each time training on the seasons before it
parts = []
for season in ["2019/2020", "2020/2021", "2021/2022", "2022/2023", "2023/2024"]:
    train, val = df[df["season_year"] < season], df[df["season_year"] == season]
    model = final_model().fit(train[FINAL_FEATURES], train["result"])
    proba = model.predict_proba(val[FINAL_FEATURES])
    parts.append(val.assign(pred=model.classes_[proba.argmax(1)], confidence=proba.max(1)))
res = pd.concat(parts)
res["correct"] = res["pred"] == res["result"]

# 1. Is the model right more often when it is more confident?
res["level"] = pd.cut(res["confidence"], [0, 0.4, 0.5, 0.6, 1], labels=["<40%", "40-50%", "50-60%", ">60%"])
conf = res.groupby("level", observed=True).agg(
    matches=("correct", "size"), accuracy=("correct", "mean"),
    draws=("result", lambda r: (r == "D").mean())).round(3)
print(conf)
conf.to_csv(RESULTS / "confidence.csv")

# 2. Are balanced leagues harder to predict? One point per league and season
league = res.groupby(["League", "season_year"]).agg(
    accuracy=("correct", "mean"), elo_spread=("elo_diff", "std")).reset_index()
r = league["elo_spread"].corr(league["accuracy"])
print(f"Correlation between Elo spread and accuracy: {r:.2f} ({len(league)} points)")
league.round(3).to_csv(RESULTS / "league_balance.csv", index=False)

fig, ax = plt.subplots(figsize=(7, 4.5))
for name, g in league.groupby("League"):
    ax.scatter(g["elo_spread"], g["accuracy"], label=name)
ax.set_xlabel("Spread of Elo differences in the league (standard deviation, points)")
ax.set_ylabel("Accuracy of the model")
ax.set_title("Unequal leagues are easier to predict")
ax.legend(fontsize=8, loc="lower right")
plt.savefig(FIGURES / "league_balance.png", dpi=150, bbox_inches="tight")
plt.close()