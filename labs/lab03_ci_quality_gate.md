# Lab 3: Break the build on purpose

**Time:** about 40 minutes
**You need:** Labs 1 and 2 finished, and a GitHub account

A teammate wants a smaller, faster model and changes one line: `max_features: 50`. The code is fine and every test passes, but the model is much worse. In this lab you make GitHub train the model on every change and **refuse** any change that makes it worse than F1 = 0.90.

---

## 1. Put the project on GitHub

**On a laptop:**

1. On **github.com**, click **+** → **New repository**.
2. Name it `mlops-course`, choose **Private**, and do **not** tick README, .gitignore or license.
3. Click **Create repository**, and copy the link it shows (`https://github.com/<you>/mlops-course.git`).

In the terminal, with your own link:

```bash
git remote add origin https://github.com/<you>/mlops-course.git
git push -u origin main
```

The first time, a browser page asks you to **Authorize Git Credential Manager**. Click it (if the button looks faded, wait a few seconds and move the mouse). You should end with `branch 'main' set up to track 'origin/main'`.

**In Codespaces:** your project is already a repository on GitHub (you created it from the template). Send your commits up:

```bash
git push
```

---

## 2. The gate, and two more tests

### `scripts/check_metrics.py`

Reads the score from `metrics.json`. Below the minimum, it prints `FAIL` and exits with code **1**, and any step that exits with 1 turns the build red.

```python
"""Quality gate: fail (exit code 1) if the model is worse than the minimum.

    python scripts/check_metrics.py --min-f1 0.90
"""
import argparse
import json
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--metrics", default="metrics.json")
parser.add_argument("--min-f1", type=float, required=True)
args = parser.parse_args()

with open(args.metrics) as f:
    f1 = json.load(f)["f1_macro"]

status = "PASS" if f1 >= args.min_f1 else "FAIL"
print(f"[{status}] f1_macro={f1:.4f}  required >= {args.min_f1}")
sys.exit(0 if status == "PASS" else 1)
```

### `tests/test_model.py`

Tests that check what the model **does**, not its exact score.

```python
"""Behavioral tests: they check what the model DOES, not its exact score."""
import pytest

from sentiment.data import load_reviews, split
from sentiment.model import build_model

PARAMS = {"seed": 42, "C": 1.0, "max_features": 20000, "ngram_max": 2}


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
```

Try them on your laptop first:

```bash
python scripts/check_metrics.py --min-f1 0.90
pytest -q
ruff check src tests scripts
```

You should see:

```
[PASS] f1_macro=0.9222  required >= 0.9
...
7 passed
All checks passed!
```

> See `[FAIL] f1_macro=0.7306`? Your last training run was the weak model from Lab 2. Check `params.yaml` says `max_features: 20000`, run `python -m sentiment.train`, and try again.

Send them to GitHub:

```bash
git add .
git commit -m "Quality gate and behavioral tests"
git push
```

---

## 3. The robot: `.github/workflows/ci.yml`

GitHub runs this file on every push to `main` and on every pull request. It does exactly what you just did by hand: install, lint, train, test, and check the score.

Create it **on the GitHub website**, on your repository page:

1. Click **Add file → Create new file**.
2. In the name box, type `.github/workflows/ci.yml` (typing the slashes creates the folders).
3. Paste this:

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  train-and-gate:
    runs-on: ubuntu-latest
    env:
      MLFLOW_TRACKING_URI: sqlite:///ci-mlflow.db
    steps:
      - uses: actions/checkout@v5

      - uses: actions/setup-python@v6
        with:
          python-version: "3.11"
          cache: pip

      - name: Install
        run: pip install -e ".[dev,tracking]"

      - name: Lint
        run: ruff check src tests scripts

      - name: Train
        run: python -m sentiment.train

      - name: Unit tests
        run: pytest -q

      - name: Quality gate
        run: python scripts/check_metrics.py --min-f1 0.90
```

4. Click **Commit changes**, keep **Commit directly to the main branch**, and confirm.

> Why the website? Pushing files inside `.github/workflows/` from a terminal needs an extra permission that a codespace may not have. The website always works.
>
> GitHub's machine has no MLflow server, so `MLFLOW_TRACKING_URI` points training to a small local file instead.

Open the **Actions** tab. After about a minute and a half, the run should turn green ✅. Click it, then **train-and-gate**, and open the **Quality gate** step:

```
[PASS] f1_macro=0.9222  required >= 0.9
```

Bring the new file to your codespace or laptop:

```bash
git pull
```

---

## 4. Play the teammate

Teams don't change `main` directly. They work on a branch and open a pull request.

```bash
git checkout -b smaller-model
```

In `params.yaml`, set `max_features: 50` and save. Then:

```bash
git add params.yaml
git commit -m "Smaller, faster model"
git push -u origin smaller-model
```

The push prints a link ending in `/pull/new/smaller-model`. Open it and click **Create pull request**.

After about a minute and a half, the check turns red ❌. Open it, then **train-and-gate**. Every step is green except **Quality gate**:

```
[FAIL] f1_macro=0.7306  required >= 0.9
Error: Process completed with exit code 1.
```

The code was fine. The tests passed. The gate still stopped a worse model.

---

## 5. Close it

On GitHub, click **Close pull request**. On your laptop:

```bash
git checkout main
```

`params.yaml` is back to `max_features: 20000` on its own, because the change lived only on the other branch.

---

## Done when

The **Actions** tab shows one green run on `main` and one red run on the pull request, and you can point to the line that made it red.

**Think about it:** a normal CI asks "does the code work?". What extra question does this one ask?

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `refusing to allow ... to create or update workflow` | Create `ci.yml` on the GitHub website instead (step 3). |
| A push to `smaller-model` starts no run | The workflow runs on `main` and on pull requests only. Open the pull request. |
| **Lint** fails with `SIM115` | Your `pyproject.toml` is missing `[tool.ruff.lint]` with `select = ["E", "F"]`. |
| **Install** fails | Check that `pyproject.toml` and `src/` are pushed: `git status` should be clean. |
| The Authorize button does nothing | Wait a few seconds, refresh, or create a token at github.com/settings/tokens with `repo` and `workflow`, and use it as the password. |
