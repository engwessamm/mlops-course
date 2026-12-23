# Lab 3: Watch the model, catch the drift

**Time:** about 30 minutes
**You need:** Lab 2 finished, Docker Desktop running

Your API works. Now you watch it, in the 3 layers from the theory: the **system** (speed, requests), the **data** going in, and the **answers** coming out. Then the world changes, and you catch it.

---

## 1. Give Prometheus some numbers

Prometheus reads numbers from a `/metrics` page. Add 3 numbers to the API: how many answers of each label, how long each answer took, and which model version is serving. The new lines are marked `Lab 3`.

### `src/sentiment/api.py`

```python
"""The model as a web API.

Run:      uvicorn sentiment.api:app --port 8000
Docs:     http://localhost:8000/docs
Metrics:  http://localhost:8000/metrics   (Prometheus reads this)
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/model.joblib"))
VERSION_PATH = MODEL_PATH.with_name("model_version.txt")
LOG_PATH = Path(os.getenv("LOG_PATH", "logs/predictions.jsonl"))

# 1) Load the model ONCE, when the server starts. Never inside a request.
model = joblib.load(MODEL_PATH)
MODEL_VERSION = VERSION_PATH.read_text().strip() if VERSION_PATH.exists() else "unknown"

# --- Lab 3: what Prometheus will collect --------------------------------------
PREDICTIONS = Counter("predictions_total", "Predictions made, by label", ["label"])
LATENCY = Histogram("predict_latency_seconds", "Time to answer /predict",
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1))
MODEL_INFO = Gauge("model_info", "Which model version is serving", ["version"])
MODEL_INFO.labels(version=MODEL_VERSION).set(1)
# -------------------------------------------------------------------------------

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
    """3) Write every request to a file. The drift report reads this file."""
    row = {"ts": datetime.now(timezone.utc).isoformat(), "text": text, "label": label,
           "model_version": MODEL_VERSION, "latency_ms": round(ms, 2)}
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError as e:  # never fail the customer because of logging
        print(f"WARNING: could not write log: {e}")


@app.get("/metrics")
def metrics():
    """Lab 3: Prometheus reads the numbers from here every 5 seconds."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
    seconds = time.perf_counter() - start
    LATENCY.observe(seconds)              # Lab 3
    PREDICTIONS.labels(label=label).inc() # Lab 3
    log_prediction(review.text, label, seconds * 1000)
    # 4) Always say WHICH model answered.
    return Prediction(label=label, model_version=MODEL_VERSION)
```

---

## 2. Start the API, Prometheus and Grafana together

These files came in the session 2 zip. You don't need to write them, just know what they do:

| File | What it does |
|---|---|
| `docker-compose.yml` | Starts 3 containers: `api`, `prometheus`, `grafana` |
| `monitoring/prometheus.yml` | Tells Prometheus to read `api:8000/metrics` every 5 seconds |
| `monitoring/grafana/...` | A ready dashboard, already connected to Prometheus |

```bash
mkdir -p logs
docker compose up -d --build
docker compose ps
```

> On **Linux** only: if `docker compose logs api` says `Permission denied: 'logs/predictions.jsonl'`, run `chmod 777 logs` and send the traffic again.

Open:

| | |
|---|---|
| API | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 → **Status → Target health**: `sentiment-api` is **UP** |
| Grafana | http://localhost:3000 → **Dashboards → Arabic Sentiment API** |

---

## 3. A normal day

Send 300 reviews that look like the training data:

```bash
python scripts/send_traffic.py data/reviews.csv --n 300
```

You should see something close to:

```
sent 300 reviews from data/reviews.csv
  negative   116  (39%)
  neutral     59  (20%)
  positive   125  (42%)
```

In Grafana (wait 10–20 seconds): **Model version serving** = v3, requests per second go up, latency p99 is a few milliseconds, and **Share of each answer** is about 40 / 20 / 40.

Now compare what came in with the training data:

### `scripts/drift_report.py` (came in the zip, read it)

It turns every review into numbers (how many words, how many words the model never saw, is there Latin text), and asks Evidently: do the last 300 requests look like the training data?

```bash
python scripts/drift_report.py --last 300
```

```
column                 reference       now
n_words                     6.72      6.69
unknown_word_share          0.06      0.07
has_latin                   0.00      0.00
share negative               38%       39%
share neutral                21%       20%
share positive               42%       42%

drifted columns: 0%  (alarm at 50%)
no drift
```

---

## 4. The world changes

Customers start writing differently: shorter, new words, Franco-Arabic (`fash5`, `tohfa`). Send 300 of those:

```bash
python scripts/send_traffic.py data/reviews_new.csv --n 300
```

```
  negative    16  (5%)
  neutral    247  (82%)
  positive    37  (12%)
```

Look at Grafana. **No errors. Latency is fine. The system layer is all green.** But **Share of each answer** jumped: suddenly 80% neutral.

> **Think:** nobody told us the right answers yet. How do we already know something is wrong?

Run the drift report again:

```bash
python scripts/drift_report.py --last 300
```

```
column                 reference       now
n_words                     6.72      3.16
unknown_word_share          0.06      0.63
has_latin                   0.00      0.50
share negative               38%        5%
share neutral                21%       82%
share positive               42%       12%

drifted columns: 100%  (alarm at 50%)
DRIFT DETECTED
```

Open `reports/drift_report.html` in your browser and look at each column.

> **Think:** 63% of the words are words the model never saw. What does the model do with a review it cannot read? (Look at which answer grew.)

Leave the containers running for Lab 4.

```bash
git add .
git commit -m "Metrics, dashboard and drift report"
```
