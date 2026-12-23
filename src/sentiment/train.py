"""Train the model and record the run in MLflow.

Run:  python -m sentiment.train
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow.models import infer_signature

from .data import load_reviews, split
from .evaluate import scores
from .model import build_model


def main(params_path: str = "params.yaml") -> dict:
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, d = cfg["train"], cfg["data"]

    df = load_reviews(d["path"])
    X_train, X_test, y_train, y_test = split(df, d["test_size"], p["seed"])

    # Where MLflow is, and which experiment (folder) the runs go into.
    # In CI there is no server, so the MLFLOW_TRACKING_URI variable wins.
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    # One run = one page in MLflow, named after its settings
    with mlflow.start_run(run_name=f"C={p['C']}-feat={p['max_features']}-min_df={p['min_df']}") as run:
        mlflow.log_params(p)                            # 1. the settings
        mlflow.set_tag("dataset", d["path"])

        model = build_model(p)
        model.fit(X_train, y_train)

        metrics = scores(model, X_test, y_test)
        metrics["vocab_size"] = len(model.named_steps["tfidf"].vocabulary_)
        mlflow.log_metrics(metrics)                     # 2. the score

        mlflow.sklearn.log_model(                       # 3. the model itself
            model,
            name="model",
            signature=infer_signature(list(X_test[:5]), model.predict(X_test[:5])),
            input_example=list(X_test[:2]),
            skops_trusted_types=["sentiment.data.clean_text"],  # our own cleaning function is safe
        )

        Path("models").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)
        joblib.dump(model, "models/model.joblib")
        with open("metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        with open("reports/run.json", "w") as f:        # used by register_last.py
            json.dump({"run_id": run.info.run_id}, f)
        print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
