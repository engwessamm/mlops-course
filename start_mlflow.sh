#!/usr/bin/env bash
# Start the MLflow tracking server. Leave this terminal open while you work.
#   settings and scores -> mlflow.db
#   model files         -> mlartifacts/
#   allowed-hosts       -> lets the browser reach it on your laptop AND in Codespaces
mlflow server \
  --backend-store-uri sqlite:///mlflow.db \
  --artifacts-destination ./mlartifacts \
  --host 127.0.0.1 --port 5000 \
  --allowed-hosts "localhost,localhost:*,127.0.0.1,127.0.0.1:*,*.app.github.dev" \
  --cors-allowed-origins "https://*.app.github.dev"
