# Written with help from Claude (Anthropic): cleaning function (league/season filter, date reconstruction, result, type conversion, duplicates)
import pandas as pd

LEAGUES = ["Premier-league", "Serie-a", "Bundesliga", "2-bundesliga", "Ligue-1", "Ligue-2"]
LAST_SEASON = "2023/2024"

# The stats we keep for features (home/host pairs)
STAT_COLS = [
    "expected_goals_xg_home", "expected_goals_xg_host",
    "Ball_Possession_Home", "Ball_Possession_Host",
    "Goal_Attempts_Home", "Goal_Attempts_Host",
    "Shots_on_Goal_Home", "Shots_on_Goal_Host",
    "Corner_Kicks_Home", "Corner_Kicks_Host",
    "Fouls_Home", "Fouls_Host",
    "Red_Cards_Home", "Red_Cards_Host",
    "Yellow_Cards_Home", "Yellow_Cards_Host",
]
BASE_COLS = ["Country", "League", "season_year", "date",
             "home_team", "away_team", "home_score", "away_score", "result"]


def build_date(df):
    """Date_day is 'day.month' with no year: take the year from the season."""
    dm = df["Date_day"].astype(str).str.split(".", expand=True)
    day = dm[0].astype(int)
    month = dm[1].replace("1", "10").astype(int) # The raw file writes October as "1" (30.1) and January as "01" (30.01)
    start_year = df["season_year"].str[:4].astype(int)
    year = start_year.where(month >= 7, start_year + 1)
    return pd.to_datetime(dict(year=year, month=month, day=day), errors="coerce")


def clean(df):
    df = df.copy()

    # 1. Keep the 6 complete leagues, up to the test season
    df = df[df["League"].isin(LEAGUES) & (df["season_year"] <= LAST_SEASON)]

    # 2. Date, then sort by time (needed for rolling features and Elo)
    df["date"] = build_date(df)
    print("Unparsed dates:", df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    # 3. Scores and result (rebuilt so we're sure it's right)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["home_score", "away_score"])
    df["result"] = "D"
    df.loc[df["home_score"] > df["away_score"], "result"] = "H"
    df.loc[df["home_score"] < df["away_score"], "result"] = "A"

    # 4. Possession "47%" -> 47.0, then all stats to numbers
    for c in ["Ball_Possession_Home", "Ball_Possession_Host"]:
        df[c] = df[c].astype(str).str.rstrip("%")
    for c in STAT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # 5. Team names: remove stray spaces
    df["home_team"] = df["home_team"].str.strip()
    df["away_team"] = df["away_team"].str.strip()

    # 6. Duplicates
    dup = df.duplicated(subset=["date", "home_team", "away_team"])
    print("Duplicates removed:", dup.sum())
    df = df[~dup]

    return df[BASE_COLS + STAT_COLS].sort_values("date").reset_index(drop=True)