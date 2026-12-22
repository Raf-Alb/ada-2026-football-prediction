# Written with help from Claude (Anthropic): playing-style features
import pandas as pd

# short name -> column prefix in the raw data (each exists as _Home and _Host)
STYLE_STATS = {
    "possession": "Ball_Possession",
    "shots": "Goal_Attempts",
    "shots_on_goal": "Shots_on_Goal",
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
        sides.append(part)
    return pd.concat(sides).sort_values(["team", "date"]).reset_index(drop=True)

def add_style(df, n=20, min_periods=10):
    """Add home_style_* and away_style_*: each team's average over its last n matches."""
    long = style_long(df)
    names = list(STYLE_STATS)

    # shift(1) removes the current match: only past matches are used
    past = long.groupby("team")[names].transform(
        lambda s: s.shift(1).rolling(n, min_periods=min_periods).mean())

    # Share of shots on target, instead of a second "how many shots" column
    past["shot_accuracy"] = past["shots_on_goal"] / past["shots"]
    past = past.drop(columns="shots_on_goal")

    # Put the averages back on the match table, for the home team then the away team
    out = df.copy()
    for side in ["home", "away"]:
        rows = long["side"] == side
        part = past[rows].set_index(long.loc[rows, "match_id"])
        out = out.join(part.add_prefix(f"{side}_style_"))
    return out