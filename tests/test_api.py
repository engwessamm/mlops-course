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