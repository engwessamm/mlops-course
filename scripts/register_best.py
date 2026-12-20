"""Find the best run, register it as ArabicSentiment, and put @champion on it."""
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")

best = mlflow.search_runs(
    experiment_names=["arabic-sentiment"],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1_macro DESC"],
    max_results=1,
).iloc[0]
print(f"best run: {best['tags.mlflow.runName']}  f1_macro={best['metrics.f1_macro']:.4f}")

version = mlflow.register_model(f"runs:/{best.run_id}/model", "ArabicSentiment").version
MlflowClient().set_registered_model_alias("ArabicSentiment", "champion", version)
print(f"ArabicSentiment v{version} is now @champion")