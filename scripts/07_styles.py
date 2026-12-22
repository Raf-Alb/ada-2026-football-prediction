# Written with help from Claude (Anthropic): does the style match-up add anything beyond Elo and form?
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, RESULTS, BEST_C
from src.data import load_features
from src.styles import add_matchup, HOME_STYLE, AWAY_STYLE

# The same matches for all three models, so the comparison is fair
df = load_features().dropna(subset=HOME_STYLE + AWAY_STYLE)

rows = []
losses = {}   # log-loss of every single match, for each model
for season in ["2019/2020", "2020/2021", "2021/2022", "2022/2023"]:
    # Train on every season before this one, then predict this one
    train, val = add_matchup(df[df["season_year"] < season], df[df["season_year"] == season])

    # One 0/1 column per pair of styles
    pairs = sorted(train["pair"].unique())
    for p in pairs:
        train[p] = (train["pair"] == p).astype(int)
        val[p] = (val["pair"] == p).astype(int)

    dominance = ["home_style_possession", "away_style_possession", "home_style_shot_share", "away_style_shot_share"]

    models = {"Elo": ["elo_diff"],
              "Elo + form": FEATURES,
              "Elo + form + style": FEATURES + pairs,
              "Elo + form + dominance": FEATURES + dominance,
              "Elo + form + dominance + style": FEATURES + dominance + pairs}
    for name, cols in models.items():
        model = make_pipeline(StandardScaler(), LogisticRegression(C=BEST_C, max_iter=1000))
        model.fit(train[cols], train["result"])
        proba = model.predict_proba(val[cols])
        pred = model.classes_[proba.argmax(1)]
        # Probability the model gave to what really happened
        p_true = proba[np.arange(len(val)), model.classes_.searchsorted(val["result"])]
        losses.setdefault(name, []).append(-np.log(p_true))
        rows.append({"season": season, "model": name,
                     "acc": accuracy_score(val["result"], pred),
                     "logloss": log_loss(val["result"], proba, labels=model.classes_)})

res = pd.DataFrame(rows)
print(res.pivot(index="season", columns="model", values="logloss").round(4).to_string())
print(res.groupby("model")[["acc", "logloss"]].mean().round(4))
res.to_csv(RESULTS / "ablation.csv", index=False)

# Bootstrap: is each gain bigger than luck?
losses = {name: np.concatenate(parts) for name, parts in losses.items()}
rng = np.random.default_rng(0)
boot = []
for a, b in [("Elo", "Elo + form"),
             ("Elo + form", "Elo + form + style"),
             ("Elo + form", "Elo + form + dominance"),
             ("Elo + form + dominance", "Elo + form + dominance + style")]:
    gain = losses[a] - losses[b]   # positive = b is better
    means = [rng.choice(gain, len(gain)).mean() for _ in range(2000)]
    low, high = np.percentile(means, [2.5, 97.5])
    boot.append({"from": a, "to": b, "gain": gain.mean(), "low": low, "high": high})

boot = pd.DataFrame(boot).round(4)
print(boot.to_string(index=False))
boot.to_csv(RESULTS / "bootstrap.csv", index=False)