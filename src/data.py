# Loading the feature table and building the train/val/test splits.
# Written with help from Claude (Anthropic): data split helpers.
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from src.config import DATA_PROCESSED, FEATURES, FIRST_SEASON, VAL_SEASON, TEST_SEASON, BEST_C, FINAL_FEATURES

def load_features():
    """Feature table restricted to the modelling window, rows with missing form dropped."""
    df = pd.read_csv(DATA_PROCESSED / "features.csv")
    return df[df["season_year"] >= FIRST_SEASON].dropna(subset=FEATURES)

def load_split(final=False):
    """final=False -> (train, val) for tuning; final=True -> (train+val, test)."""
    df = load_features()
    if final:
        df = df.dropna(subset=FINAL_FEATURES)
        return df[df["season_year"] <= VAL_SEASON], df[df["season_year"] == TEST_SEASON]
    return df[df["season_year"] < VAL_SEASON], df[df["season_year"] == VAL_SEASON]

def final_model():
    """The model selected on validation."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=BEST_C, max_iter=1000))