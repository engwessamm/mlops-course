"""The model: cleaning + TF-IDF + logistic regression, in ONE sklearn Pipeline.

Because cleaning is inside the pipeline, the saved model carries it.
Nobody can forget to clean the text at prediction time.
"""
from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import clean_text


def build_model(params: dict) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, params["ngram_max"]),
            max_features=params["max_features"],
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            C=params["C"],
            max_iter=2000,
            class_weight="balanced",
            random_state=params["seed"],
        )),
    ])
