# Written with help from Claude (Anthropic): script that adds Elo and form features and saves features.csv
## Compute features for each match, including Elo ratings and recent form, and save to a CSV file.
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.features import add_elo, add_form
from src.styles import add_style

df = pd.read_csv(ROOT / "data/processed/matches.csv", parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)
df = add_elo(df)
df = add_form(df)
df = add_style(df)
df.to_csv(ROOT / "data/processed/features.csv", index=False)
print(df.shape)
print(df.filter(like="form_").isna().mean().round(2))
print(df.filter(like="style_").isna().mean().round(2))