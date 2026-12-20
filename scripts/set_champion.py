"""Move the @champion alias to another version.

    python scripts/set_champion.py 2
"""
import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")

version = sys.argv[1]
MlflowClient().set_registered_model_alias("ArabicSentiment", "champion", version)
print(f"@champion -> v{version}")