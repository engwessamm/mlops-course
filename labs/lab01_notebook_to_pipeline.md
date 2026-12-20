# Lab 1: From notebook to pipeline

**Time:** about 35 minutes
**Goal:** the same command gives the same score every time.

The notebook in `notebooks/` works, but run it twice and you get two different scores. In this lab you see that with your own eyes, then move the same code into a small Python package that gives one score, every run.

---

## 1. See the problem

1. In VS Code, open `notebooks/sentiment_baseline.ipynb`.
2. Top right, click **Select Kernel**. On a laptop choose **`.venv`**. In Codespaces choose **Python Environments → Python 3.11**.
3. Click **Restart**, then **Run All**.
4. Find the cell that prints `F1:`. Write down the number, and the `support` column under it.
5. **Restart** and **Run All** again. Write down the new numbers.

You should see two different F1 scores (somewhere between 0.92 and 0.95), and different `support` numbers.

> Why? The cell with `train_test_split` splits the data into train and test **randomly**, with no fixed seed. Every run the model sits a different exam, so it gets a different score.

Look at the rest of the notebook too. Can you find these?

- the setting `C` is typed in the code, and the values someone tried are lost
- a filter cell **below** training, that changes the data if you run it and go back up
- the model is saved **without** its text cleaning, in a file called `model_final_v2_FINAL.pkl`

---

## 2. Move the code into a package

You will create six files. In VS Code, right-click the folder the file belongs in (for example `src/sentiment`), choose **New File**, type the name, then paste the code.

### `params.yaml` (in the project folder)

Every setting lives here. To try a new setting, you change this file, not the code.

```yaml
data:
  path: data/reviews.csv
  test_size: 0.2

train:
  seed: 42
  C: 1.0
  max_features: 20000
  ngram_max: 2
```

### `src/sentiment/data.py`

Reading, cleaning and splitting. The split now uses `random_state=seed`, so the exam is the same every run.

```python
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
```

### `src/sentiment/model.py`

Cleaning, turning words into numbers, and the classifier, all in **one** Pipeline. When we save the model, the cleaning is saved with it.

```python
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
```

### `src/sentiment/evaluate.py`

```python
"""How good is the model? The same two numbers, every run."""
from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score


def scores(model, X, y) -> dict:
    preds = model.predict(X)
    return {
        "f1_macro": float(f1_score(y, preds, average="macro")),
        "accuracy": float(accuracy_score(y, preds)),
    }
```

### `src/sentiment/train.py`

The button that runs everything: read the settings, split, train, score, save.

```python
"""Train the model from the command line. Same result every run.

Run:  python -m sentiment.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import yaml

from .data import load_reviews, split
from .evaluate import scores
from .model import build_model


def main(params_path: str = "params.yaml") -> dict:
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, d = cfg["train"], cfg["data"]

    df = load_reviews(d["path"])
    X_train, X_test, y_train, y_test = split(df, d["test_size"], p["seed"])

    model = build_model(p)
    model.fit(X_train, y_train)
    metrics = scores(model, X_test, y_test)

    Path("models").mkdir(exist_ok=True)
    joblib.dump(model, "models/model.joblib")  # one file: cleaning + TF-IDF + classifier
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
```

### `tests/test_data.py`

Small checks that the cleaning does what we expect.

```python
from sentiment.data import clean_text


def test_alef_forms_become_one():
    assert clean_text("أحمد إبراهيم آمال") == "احمد ابراهيم امال"


def test_tashkeel_and_tatweel_removed():
    assert clean_text("مُمْتـــاز") == "ممتاز"


def test_taa_marbuta_and_alef_maqsura():
    assert clean_text("جودة على") == "جوده علي"


def test_extra_spaces_removed():
    assert clean_text("  جميل    جدا ") == "جميل جدا"
```

---

## 3. Train three times

In the terminal (on a laptop, check that `(.venv)` is showing first):

```bash
python -m sentiment.train
python -m sentiment.train
python -m sentiment.train
```

Each run should print exactly:

```
{
  "f1_macro": 0.9221727476238151,
  "accuracy": 0.9283333333333333
}
```

Same digits, all the way to the end. A new file `models/model.joblib` also appears: one file holding the cleaning and the model together.

---

## 4. Run the tests

```bash
pytest -q
```

You should see `4 passed`.

---

## 5. Save your work

```bash
git add .
git commit -m "Lab 1: reproducible training pipeline"
```

`models/` is not saved by Git on purpose (see `.gitignore`). Git keeps code; we will keep models somewhere better in Lab 2.

---

## Done when

- three runs print the same F1 score
- `pytest -q` shows `4 passed`

**Think about it:** if a teammate changes one setting and the F1 changes, can you now be sure the change caused it?

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `No module named sentiment` | Run `pip install -e ".[dev,tracking]"` again. On a laptop, check that `(.venv)` is showing first. |
| `No module named yaml` or `sklearn` in the notebook | Wrong kernel. Click **Select Kernel** and pick `.venv` (laptop) or Python 3.11 (Codespaces). |
| A different F1 every run | `seed` is missing from `params.yaml`, or `random_state=seed` is missing in `data.py`. |
| `can't open file '...ر'` or a strange letter at the end | Your keyboard is on Arabic. Press **Alt+Shift** until it shows **ENG**. |
