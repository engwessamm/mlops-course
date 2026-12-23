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