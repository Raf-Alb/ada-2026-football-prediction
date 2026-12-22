# Written with help from Claude (Anthropic): code for the three report figures.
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

# Load features and rebuild the same split as 05_test.py 
from src.config import FINAL_FEATURES as FEATURES, FIGURES
from src.data import load_split, final_model

train, test = load_split(final=True)
test = test.copy()          # we add a "pred" column to it below                # held-out test season

# Refit the final model (same settings as the test) and predict
model = final_model()    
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
plt.savefig(FIGURES / "confusion_matrix.png", dpi=150, bbox_inches="tight")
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
plt.xlabel("Accuracy"); plt.title("Accuracy per league – 2023/24", pad=40)
plt.savefig(FIGURES / "accuracy_per_league.png", dpi=150, bbox_inches="tight"); 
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
plt.savefig(FIGURES / "coefficients.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Figure 4: calibration, are the predicted probabilities right? ---
from sklearn.calibration import calibration_curve

proba = model.predict_proba(test[FEATURES])
fig, ax = plt.subplots(figsize=(5, 5))
ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
for label, name in [("H", "Home win"), ("D", "Draw"), ("A", "Away win")]:
    p = proba[:, list(model.classes_).index(label)]
    real, predicted = calibration_curve(test["result"] == label, p, n_bins=8, strategy="quantile")
    ax.plot(predicted, real, marker="o", label=name)
ax.set_xlabel("Predicted probability"); ax.set_ylabel("How often it happened")
ax.set_title("Calibration – 2023/24"); ax.legend()
plt.savefig(FIGURES / "calibration.png", dpi=150, bbox_inches="tight")
plt.close()

# --- Figure 5: map of team styles (PCA) coloured by style group (k-means) ---
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from src.data import load_features
from src.styles import STYLE, HOME_STYLE, AWAY_STYLE

d = load_features()
d = d[d["season_year"] < "2022/2023"]                                # training seasons only
X = pd.concat([d[["home_team"] + HOME_STYLE].set_axis(["team"] + STYLE, axis=1),
               d[["away_team"] + AWAY_STYLE].set_axis(["team"] + STYLE, axis=1)]).dropna()
pca = make_pipeline(StandardScaler(), PCA(n_components=2)).fit(X[STYLE])
S = pca.transform(X[STYLE])
km = KMeans(n_clusters=3, n_init=10, random_state=0).fit(S)

# Name the groups from their averages, because k-means numbers them at random
means = X[STYLE].groupby(km.labels_).mean()
dominant = means["possession"].idxmax()
physical = means["fouls"].drop(dominant).idxmax()
names = {g: "Dominant" if g == dominant else "Physical" if g == physical else "Calm" for g in means.index}

# One point per team: its average position
teams = pd.DataFrame(S, columns=["PC1", "PC2"]).assign(team=X["team"].to_numpy()).groupby("team").mean()
teams["group"] = [names[g] for g in km.predict(teams[["PC1", "PC2"]].to_numpy())]

fig, ax = plt.subplots(figsize=(9, 6))
for name, color in [("Dominant", "tab:blue"), ("Physical", "tab:orange"), ("Calm", "tab:green")]:
    t = teams[teams["group"] == name]
    ax.scatter(t["PC1"], t["PC2"], s=18, color=color, label=name)
for t in ["Manchester City", "Liverpool", "Bayern Munich", "PSG", "Juventus",
          "Atalanta", "Torino", "Burnley", "Norwich"]:
    ax.annotate(t, teams.loc[t, ["PC1", "PC2"]], xytext=(4, 4), textcoords="offset points", fontsize=9)
ax.set_xlim(right=teams["PC1"].max() + 1.5)                          # room for the labels
share = pca[-1].explained_variance_ratio_
ax.set_xlabel(f"PC1: domination ({share[0]:.0%} of variance)")
ax.set_ylabel(f"PC2: offsides and fouls ({share[1]:.0%} of variance)")
ax.set_title("Map of team styles – 2016/17 to 2021/22"); ax.legend()
plt.savefig(FIGURES / "style_map.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved 5 figures to", FIGURES)