# Written with help from Claude (Anthropic): rolling form features (last 5 matches) and Elo rating computation
import pandas as pd

## split each match into two rows, one per team, to follow the team over time and compute rolling features
def team_long(df):
    """One row per team per match."""
    home = pd.DataFrame({"match_id": df.index, "date": df["date"], "team": df["home_team"],
        "gf": df["home_score"], "ga": df["away_score"],
        "shots": df["Shots_on_Goal_Home"], "xg": df["expected_goals_xg_home"]})
    away = pd.DataFrame({"match_id": df.index, "date": df["date"], "team": df["away_team"],
        "gf": df["away_score"], "ga": df["home_score"],
        "shots": df["Shots_on_Goal_Host"], "xg": df["expected_goals_xg_host"]})
    long = pd.concat([home, away]).sort_values(["team", "date"])
    long["pts"] = (long["gf"] > long["ga"]) * 3 + (long["gf"] == long["ga"]) * 1
    return long

## compute teams recent form, and exclude the current game to prevent data leakage. 
def add_form(df, n=5):
    long = team_long(df)
    cols = ["pts", "gf", "ga", "shots", "xg"]
    roll = (long.groupby("team")[cols]
                .transform(lambda s: s.shift(1).rolling(n, min_periods=3).mean()))
    roll.columns = [f"form_{c}" for c in cols]
    long = pd.concat([long[["match_id", "team"]], roll], axis=1)
    out = df.copy()
    for side in ["home", "away"]:
        f = long.rename(columns={c: f"{side}_{c}" for c in roll.columns})
        out = out.merge(f, left_index=True, right_on="match_id", how="left",
                        suffixes=("", "_drop"))
        out = out[out[f"{side}_team"] == out["team"]].drop(columns=["team", "match_id"])
    return out.reset_index(drop=True)

#give each team an Elo rating, which is a strength score going up or down based on match results (same as chess score).
def add_elo(df, k=20, home_adv=60, start=1500):
    elo, h_list, a_list = {}, [], []
    for h, a, hs, as_ in zip(df["home_team"], df["away_team"], df["home_score"], df["away_score"]):
        rh, ra = elo.get(h, start), elo.get(a, start)
        h_list.append(rh); a_list.append(ra)  # Elo BEFORE the match
        exp_h = 1 / (1 + 10 ** ((ra - rh - home_adv) / 400))
        score_h = 1 if hs > as_ else 0.5 if hs == as_ else 0
        elo[h] = rh + k * (score_h - exp_h)
        elo[a] = ra - k * (score_h - exp_h)
    df = df.copy()
    df["home_elo"], df["away_elo"] = h_list, a_list
    df["elo_diff"] = df["home_elo"] - df["away_elo"]
    return df