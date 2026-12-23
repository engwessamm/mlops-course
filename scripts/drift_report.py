"""Compare what the model sees NOW with what it was trained on.

    python scripts/drift_report.py
    python scripts/drift_report.py --last 300

Reference = the training data (data/reviews.csv)
Current   = the last N requests the API logged (logs/predictions.jsonl)
Writes reports/drift_report.html and exits with code 1 if drift is found.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from sentiment.data import clean_text

ap = argparse.ArgumentParser()
ap.add_argument("--reference", default="data/reviews.csv")
ap.add_argument("--log", default="logs/predictions.jsonl")
ap.add_argument("--last", type=int, default=300, help="how many recent requests to check")
ap.add_argument("--max-drift-share", type=float, default=0.5)
args = ap.parse_args()

model = joblib.load("models/model.joblib")
vocab = model.named_steps["tfidf"].vocabulary_
LATIN = re.compile(r"[a-zA-Z]")


def features(texts: pd.Series, labels: pd.Series) -> pd.DataFrame:
    """Turn text into numbers we can compare."""
    words = texts.map(lambda t: clean_text(t).split())
    return pd.DataFrame({
        "n_words": words.map(len),
        "unknown_word_share": words.map(lambda w: sum(x not in vocab for x in w) / max(len(w), 1)),
        "has_latin": texts.map(lambda t: int(bool(LATIN.search(t)))),
        "predicted_label": labels.astype(str),
    })


ref_df = pd.read_csv(args.reference)
ref_texts = ref_df["text"].sample(min(1000, len(ref_df)), random_state=0)
reference = features(ref_texts, pd.Series(model.predict(ref_texts), index=ref_texts.index))

rows = [json.loads(line) for line in Path(args.log).read_text(encoding="utf-8").splitlines()]
cur = pd.DataFrame(rows).tail(args.last)
current = features(cur["text"], cur["label"])

definition = DataDefinition(numerical_columns=["n_words", "unknown_word_share", "has_latin"],
                            categorical_columns=["predicted_label"])
result = Report([DataDriftPreset()]).run(
    Dataset.from_pandas(current, data_definition=definition),
    Dataset.from_pandas(reference, data_definition=definition),
)
Path("reports").mkdir(exist_ok=True)
result.save_html("reports/drift_report.html")

print(f"reference: {len(reference)} rows from {args.reference} | current: last {len(current)} requests")
print(f"{'column':22s}{'reference':>10s}{'now':>10s}")
for col in ["n_words", "unknown_word_share", "has_latin"]:
    print(f"{col:22s}{reference[col].mean():10.2f}{current[col].mean():10.2f}")
for label in sorted(reference["predicted_label"].unique()):
    r = (reference["predicted_label"] == label).mean()
    c = (current["predicted_label"] == label).mean()
    print(f"{'share ' + label:22s}{r:10.0%}{c:10.0%}")

share = next(m["value"]["share"] for m in result.dict()["metrics"]
             if str(m.get("metric_name", "")).startswith("DriftedColumnsCount"))
print(f"\ndrifted columns: {share:.0%}  (alarm at {args.max_drift_share:.0%})")
print("report: reports/drift_report.html")
if share >= args.max_drift_share:
    print("DRIFT DETECTED")
    sys.exit(1)
print("no drift")
