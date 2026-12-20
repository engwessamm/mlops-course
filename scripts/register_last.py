"""Register the model of the LAST training run as a new version of ArabicSentiment."""
import json

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

with open("reports/run.json") as f:
    run_id = json.load(f)["run_id"]

version = mlflow.register_model(f"runs:/{run_id}/model", "ArabicSentiment").version
print(f"Registered the last run as ArabicSentiment v{version}")