# Written with help from Claude (Anthropic): script that runs the cleaning step and saves matches.csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from src.cleaning import clean

raw = pd.read_csv(ROOT / "data/raw/Football.csv", low_memory=False)
df = clean(raw)
print(df.shape)
print(pd.crosstab(df["League"], df["season_year"]))
(ROOT / "data/processed").mkdir(parents=True, exist_ok=True)  # create the folder if it's missing
df.to_csv(ROOT / "data/processed/matches.csv", index=False)