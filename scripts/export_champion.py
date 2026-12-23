"""Copy the @champion model out of MLflow into models/, ready to be served.

    python scripts/export_champion.py

Writes:
    models/model.joblib        the model itself
    models/model_version.txt   which registry version it is (the API returns it)
"""
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")
NAME = "ArabicSentiment"

version = MlflowClient().get_model_version_by_alias(NAME, "champion").version
model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")

Path("models").mkdir(exist_ok=True)
joblib.dump(model, "models/model.joblib")
Path("models/model_version.txt").write_text(str(version))
print(f"Exported {NAME} v{version} (@champion) -> models/")