"""Score a saved model on any labeled CSV file.

    python scripts/evaluate_on.py data/new_holdout.csv
    python scripts/evaluate_on.py data/new_holdout.csv --model models/model.joblib --min-f1 0.85
"""
import argparse
import sys

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--model", default="models/model.joblib")
ap.add_argument("--min-f1", type=float, default=None)
args = ap.parse_args()

df = pd.read_csv(args.csv)
pred = joblib.load(args.model).predict(df["text"])
f1 = f1_score(df["label"], pred, average="macro")
acc = accuracy_score(df["label"], pred)
print(f"{args.csv}: f1_macro={f1:.3f} accuracy={acc:.3f} (n={len(df)})")

if args.min_f1 is not None and f1 < args.min_f1:
    print(f"FAIL: f1_macro {f1:.3f} < {args.min_f1}")
    sys.exit(1)
