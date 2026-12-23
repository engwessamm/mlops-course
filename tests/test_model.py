"""Behavioral tests: they check what the model DOES, not its exact score."""
import pytest

from sentiment.data import load_reviews, split
from sentiment.model import build_model

PARAMS = {"seed": 42, "C": 1.0, "max_features": 20000, "ngram_max": 2, "min_df": 1}


@pytest.fixture(scope="module")
def model():
    X_train, _, y_train, _ = split(load_reviews("data/reviews.csv"), 0.2, 42)
    return build_model(PARAMS).fit(X_train, y_train)


def test_obvious_reviews(model):
    assert model.predict(["الموبايل ممتاز وجودة عالية"])[0] == "positive"
    assert model.predict(["الشاحن مضروب وضيعت فلوسي"])[0] == "negative"


def test_spelling_of_alef_does_not_matter(model):
    assert model.predict(["أسوأ حاجة اشتريتها"])[0] == model.predict(["اسوأ حاجة اشتريتها"])[0]


def test_probabilities_add_up_to_one(model):
    proba = model.predict_proba(["عادي"])[0]
    assert abs(proba.sum() - 1) < 1e-6