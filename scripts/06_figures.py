
# Make the project folder importable, whatever folder we run from 
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]   # project root (parent of scripts/)
sys.path.insert(0, str(ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import ConfusionMatrixDisplay

FIG = ROOT / "figures"                        # output folder for the PNGs

# Load features and rebuild the same split as 05_test.py 
df = pd.read_csv(ROOT / "data/processed/features.csv")
FEATURES = ["elo_diff",
    "home_form_pts", "home_form_gf", "home_form_ga", "home_form_shots",
    "away_form_pts", "away_form_gf", "away_form_ga", "away_form_shots"]
df = df[df["season_year"] >= "2016/2017"].dropna(subset=FEATURES)  # seasons with shot stats, no missing form
train = df[df["season_year"] <= "2022/2023"]                       # train + validation
test = df[df["season_year"] == "2023/2024"].copy()                 # held-out test season

# Refit the final model (same settings as the test) and predict
model = make_pipeline(StandardScaler(),                             # scale features to mean 0, std 1
                      LogisticRegression(C=0.01, max_iter=1000))    # C chosen in 04_tune.py
model.fit(train[FEATURES], train["result"])
test["pred"] = model.predict(test[FEATURES])                       # most likely outcome per match

# --- Figure 1: confusion matrix with % of true outcome AND raw counts ---
import numpy as np
from sklearn.metrics import confusion_matrix

labels = ["H", "D", "A"]
cm = confusion_matrix(test["result"], test["pred"], labels=labels)  # raw counts
cm_pct = cm / cm.sum(axis=1, keepdims=True)                         # % of each true row

fig, ax = plt.subplots(figsize=(5, 4))
im = ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=1)                # colour = %
for i in range(3):
    for j in range(3):
        ax.text(j, i, f"{cm_pct[i, j]:.0%}\n({cm[i, j]})",           # "82%\n(718)"
                ha="center", va="center",
                color="white" if cm_pct[i, j] > 0.5 else "black")   # readable on dark cells
ax.set_xticks(range(3), labels); ax.set_yticks(range(3), labels)
ax.set_xlabel("Predicted"); ax.set_ylabel("True")
fig.colorbar(im, format=lambda x, _: f"{x:.0%}")
ax.set_title("Confusion matrix – 2023/24")
plt.savefig(FIG / "confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Figure 2: model vs baseline per league, labelled with the gain in points ---
g = test.groupby("League").apply(lambda t: pd.Series({
    "Model": (t["pred"] == t["result"]).mean(),
    "Baseline (always H)": (t["result"] == "H").mean()}))
g = g.sort_values("Model")
ax = g.plot.barh(figsize=(7, 4))
gain = (g["Model"] - g["Baseline (always H)"]) * 100                 # difference in % points
for i, (m, d) in enumerate(zip(g["Model"], gain)):
    ax.text(max(m, g["Baseline (always H)"].iloc[i]) + 0.005, i,      # just right of the longer bar
            f"{d:+.1f} pts", va="center", fontsize=9,
            color="green" if d > 0 else "red")
ax.set_xlim(0, 0.68)                                                 # room for the labels
ax.legend(loc="lower right", bbox_to_anchor=(1, 1.02), ncol=2, frameon=False)  # legend above the plot
plt.xlabel("Accuracy"); plt.title("Accuracy per league – 2023/24", pad=25)
plt.savefig(FIG / "accuracy_per_league.png", dpi=150, bbox_inches="tight"); 
plt.close()

# Figure 3: feature weights for the "home win" class
h = list(model.classes_).index("H")                                 # row of coef_ for class H
coef = pd.Series(model[-1].coef_[h], index=FEATURES)                # model[-1] = the LogisticRegression
coef.sort_values().plot.barh(figsize=(6, 4), color="steelblue")
ax = coef.sort_values().plot.barh(figsize=(6, 4), color="steelblue")
ax.bar_label(ax.containers[0], fmt="%+.3f", padding=3, fontsize=9)  # write each coefficient
ax.set_xlim(coef.min() - 0.05, coef.max() + 0.08)                   # room for the labels
plt.axvline(0, color="black", lw=0.8)                               # 0 line: left = against H, right = for H
plt.xlabel("Standardised coefficient (home win)")
plt.title("Feature weights – Elo dominates")
plt.savefig(FIG / "coefficients.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved 3 figures to", FIG)