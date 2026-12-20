"""How good is the model? The same two numbers, every run."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score


def scores(model, X, y) -> dict:
    preds = model.predict(X)
    return {
        "f1_macro": float(f1_score(y, preds, average="macro")),
        "accuracy": float(accuracy_score(y, preds)),
    }