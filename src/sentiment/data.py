"""Load, clean and split the review data.

clean_text() is used at training time AND at prediction time,
because it lives inside the model (see model.py).
"""
from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

_ALEF = re.compile("[أإآ]")
_TASHKEEL = re.compile("[\u064b-\u0652]")
_TATWEEL = "\u0640"
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Write the same word the same way: one alef, no tashkeel, ة -> ه, ى -> ي."""
    text = str(text)
    text = _TASHKEEL.sub("", text)
    text = text.replace(_TATWEEL, "")
    text = _ALEF.sub("ا", text)
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = _SPACES.sub(" ", text)
    return text.strip().lower()


def load_reviews(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[["text", "label"]]


def split(df: pd.DataFrame, test_size: float, seed: int):
    """Same split every run (random_state=seed), same share of each label (stratify)."""
    return train_test_split(
        df["text"], df["label"],
        test_size=test_size, random_state=seed, stratify=df["label"],
    )