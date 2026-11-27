"""Load persisted evaluation artifacts for display."""
from pathlib import Path
import json
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def load_metrics():
    p=ROOT/'results'/'model_metrics.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
def load_comparison():
    p=ROOT/'results'/'model_comparison.csv'
    return pd.read_csv(p) if p.exists() else None
