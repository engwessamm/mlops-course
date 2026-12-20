"""Train the model from the command line. Same result every run.

Run:  python -m sentiment.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import yaml

from .data import load_reviews, split
from .evaluate import scores
from .model import build_model


def main(params_path: str = "params.yaml") -> dict:
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, d = cfg["train"], cfg["data"]

    df = load_reviews(d["path"])
    X_train, X_test, y_train, y_test = split(df, d["test_size"], p["seed"])

    model = build_model(p)
    model.fit(X_train, y_train)
    metrics = scores(model, X_test, y_test)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")  # one file: cleaning + TF-IDF + classifier
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()