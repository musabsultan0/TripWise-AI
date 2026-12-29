from pathlib import Path
import pandas as pd
from .config import FEATURES, TARGETS

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "tripwise_demo_dataset.csv"

def load_dataset(path=None):
    p = Path(path) if path else DATA_PATH
    df = pd.read_csv(p)
    required = FEATURES + TARGETS + ["total_cost_inr"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df

def validate_trip_input(row):
    missing = [c for c in FEATURES if c not in row]
    if missing:
        raise ValueError(f"Missing input fields: {missing}")
    if row["duration_days"] < 1 or row["travellers"] < 1:
        raise ValueError("Duration and travellers must be at least 1.")
