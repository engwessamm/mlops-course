# Lab 1: Put the champion behind an API

**Time:** about 25 minutes
**You need:** Session 1 finished (a `@champion` in MLflow), and the session 2 files

Your champion lives inside MLflow on your laptop. Nobody can ask it anything. In this lab you put it behind a web API: send a review, get an answer, and see **which model** answered.

---

## 0. Get the session 2 files

Unzip `mlops-course-session2-files.zip` **inside** your `mlops-course` folder and allow it to replace files. You get new data, ready-made monitoring files, and a new `pyproject.toml`.

Install the new libraries (FastAPI, Prometheus client, Evidently):

```bash
pip install -e ".[dev,tracking,api,monitoring]"
```

> This also moves pandas back to version 2. That is on purpose: Evidently does not work with pandas 3 yet.

Start MLflow in its own terminal and leave it open:

```bash
bash start_mlflow.sh
```

---

## 1. Take the champion out of MLflow

The API should not depend on MLflow while it runs. So we copy the champion into `models/`, with a small file that says which version it is.

### `scripts/export_champion.py`

```python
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
```

```bash
python scripts/export_champion.py
```

You should see:

```
Exported ArabicSentiment v3 (@champion) -> models/
```

(Your number may differ: it is whatever version is `@champion` for you.)

---

## 2. The API

Four things make a model API different from a normal API. Find them in the code by their numbers:

1. The model is loaded **once**, when the server starts.
2. The input is **checked** before it reaches the model (empty or too long → rejected).
3. Every request is **written to a log file**. Lab 3 reads this file.
4. Every answer says **which model version** gave it.

### `src/sentiment/api.py`

```python
"""The model as a web API.

Run:   uvicorn sentiment.api:app --port 8000
Docs:  http://localhost:8000/docs
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
VERSION_PATH = MODEL_PATH.with_name("model_version.txt")
LOG_PATH = Path(os.getenv("LOG_PATH", "logs/predictions.jsonl"))

# 1) Load the model ONCE, when the server starts. Never inside a request.
model = joblib.load(MODEL_PATH)
MODEL_VERSION = VERSION_PATH.read_text().strip() if VERSION_PATH.exists() else "unknown"

app = FastAPI(title="Arabic Sentiment API")


# 2) Check what comes in. The model never says "I don't understand", so we do.
class Review(BaseModel):
    text: str = Field(min_length=1, max_length=500)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text is empty")
        return v


class Prediction(BaseModel):
    label: str
    model_version: str


def log_prediction(text: str, label: str, ms: float) -> None:
    """3) Write every request to a file. Monitoring (Lab 3) reads this file."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {"ts": datetime.now(timezone.utc).isoformat(), "text": text, "label": label,
           "model_version": MODEL_VERSION, "latency_ms": round(ms, 2)}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


@app.get("/health")
def health():
    """Ready only if the model really answers."""
    try:
        model.predict(["تجربة"])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"model not ready: {e}")
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict", response_model=Prediction)
def predict(review: Review):
    start = time.perf_counter()
    label = str(model.predict([review.text])[0])
    log_prediction(review.text, label, (time.perf_counter() - start) * 1000)
    # 4) Always say WHICH model answered.
    return Prediction(label=label, model_version=MODEL_VERSION)
```

Run it:

```bash
uvicorn sentiment.api:app --port 8000
```

Open **http://localhost:8000/docs**. Click **POST /predict** → **Try it out**, and send:

```json
{"text": "المنتج رائع وجودة عالية"}
```

You should get:

```json
{"label": "positive", "model_version": "3"}
```

Now try these, and look at the answers:

| Send | You should get |
|---|---|
| `{"text": "التوصيل اتأخر والمنتج مضروب"}` | `negative` |
| `{"text": "   "}` | **422**: `text is empty` |
| `GET /health` | `{"status": "ok", "model_version": "3"}` |

Open `logs/predictions.jsonl`. Every request you sent is there, with the time, the text, the answer, the version and how many milliseconds it took.

> **Think:** why does the API refuse an empty text? What would the model answer if we let it through?

Stop the server with **Ctrl+C**.

---

## 3. Test it

### `tests/test_api.py`

```python
"""Test the API without starting a server (TestClient calls it directly)."""
import os

import pytest

if not os.path.exists("models/model.joblib"):
    pytest.skip("no models/model.joblib yet (train first)", allow_module_level=True)

from fastapi.testclient import TestClient  # noqa: E402

from sentiment.api import app  # noqa: E402

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict_returns_label_and_version():
    r = client.post("/predict", json={"text": "المنتج رائع وجودة عالية"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"positive", "negative", "neutral"}
    assert "model_version" in body


def test_empty_text_is_rejected():
    r = client.post("/predict", json={"text": "   "})
    assert r.status_code == 422


def test_too_long_text_is_rejected():
    r = client.post("/predict", json={"text": "ا" * 501})
    assert r.status_code == 422
```

```bash
pytest -q
ruff check src tests scripts
```

You should see `11 passed` and `All checks passed!`.

Commit:

```bash
git add .
git commit -m "Serve the champion with FastAPI"
```
