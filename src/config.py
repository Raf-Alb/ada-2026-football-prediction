# Shared settings for the whole pipeline.
# Written with help from Claude (Anthropic): project constants.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # project root
DATA_PROCESSED = ROOT / "data/processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FEATURES = ["elo_diff",
    "home_form_pts", "home_form_gf", "home_form_ga", "home_form_shots",
    "away_form_pts", "away_form_gf", "away_form_ga", "away_form_shots"]

FIRST_SEASON = "2016/2017"   # shot stats ≥99% complete from here
VAL_SEASON = "2022/2023"
TEST_SEASON = "2023/2024"
BEST_C = 0.01    # chosen in 04_tune.py

# Long-run dominance, added after the comparison in 07_styles.py
DOMINANCE = ["home_style_possession", "away_style_possession",
             "home_style_shot_share", "away_style_shot_share"]
FINAL_FEATURES = FEATURES + DOMINANCE