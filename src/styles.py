# Written with help from Claude (Anthropic): playing-style features
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# short name -> column prefix in the raw data (each exists as _Home and _Host)
STYLE_STATS = {
    "possession": "Ball_Possession",
    "corners": "Corner_Kicks",
    "fouls": "Fouls",
    "offsides": "Offsides",
}


def style_long(df):
    """One row per team per match, with that team's own stats."""
    sides = []
    for side, team_col, suffix in [("home", "home_team", "Home"), ("away", "away_team", "Host")]:
        part = pd.DataFrame({"match_id": df.index, "side": side,
                             "date": df["date"], "team": df[team_col]})
        for name, prefix in STYLE_STATS.items():
            part[name] = df[f"{prefix}_{suffix}"]
        total_shots = df["Goal_Attempts_Home"] + df["Goal_Attempts_Host"]
        part["shot_share"] = 100 * df[f"Goal_Attempts_{suffix}"] / total_shots
        sides.append(part)
    return pd.concat(sides).sort_values(["team", "date"]).reset_index(drop=True)

def add_style(df, n=20, min_periods=10):
    """Add home_style_* and away_style_*: each team's average over its last n matches."""
    long = style_long(df)
    names = list(STYLE_STATS) + ["shot_share"]

    # shift(1) removes the current match: only past matches are used
    past = long.groupby("team")[names].transform(
        lambda s: s.shift(1).rolling(n, min_periods=min_periods).mean())

    # Put the averages back on the match table, for the home team then the away team
    out = df.copy()
    for side in ["home", "away"]:
        rows = long["side"] == side
        part = past[rows].set_index(long.loc[rows, "match_id"])
        out = out.join(part.add_prefix(f"{side}_style_"))
    return out

STYLE = ["possession", "shot_share", "corners", "fouls", "offsides"]
HOME_STYLE = [f"home_style_{s}" for s in STYLE]
AWAY_STYLE = [f"away_style_{s}" for s in STYLE]


def add_matchup(train, val, k=3):
    """Learn the style groups on train only, then give every match its pair of groups."""
    both = pd.concat([train[HOME_STYLE].set_axis(STYLE, axis=1),
                      train[AWAY_STYLE].set_axis(STYLE, axis=1)])
    grouper = make_pipeline(StandardScaler(), PCA(n_components=2),
                            KMeans(n_clusters=k, n_init=10, random_state=0)).fit(both)
    out = []
    for part in [train, val]:
        h = grouper.predict(part[HOME_STYLE].set_axis(STYLE, axis=1))
        a = grouper.predict(part[AWAY_STYLE].set_axis(STYLE, axis=1))
        out.append(part.assign(pair=[f"{i}-{j}" for i, j in zip(h, a)]))
    return out