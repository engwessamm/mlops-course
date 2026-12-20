# Lab 2: From five runs to one official model

**Time:** about 60 minutes
**You need:** Lab 1 finished

Right now every training run prints a number and forgets it. In the first half of this lab, every run is saved in MLflow with its settings, its score and the model itself, and you find the best one in seconds.

In the second half you make that best model **official**: you register it, put a **@champion** label on it, move the label to a worse model, and roll back in one second. The code that uses the model never changes.

---

## 1. Start MLflow

MLflow has to stay running the whole time, so it gets its own terminal.

Open a **new terminal** (the **+** button above the terminal). On a laptop, run `source .venv/Scripts/activate` first (Mac/Linux: `source .venv/bin/activate`). Then:

```bash
bash start_mlflow.sh
```

The script runs one `mlflow server` command. Open `start_mlflow.sh` to see it: settings and scores go into `mlflow.db`, model files go into the `mlartifacts` folder, and the server listens on port **5000**.

Wait until you see `Application startup complete`. Leave this terminal alone from now on.

Now open MLflow in your browser:

- **Codespaces:** a message offers **Open in Browser**. Missed it? Open the **PORTS** tab next to the terminal, find port **5000**, and click the globe icon.
- **Laptop:** go to **http://localhost:5000**.

At the top left, switch from **GenAI** to **Model training**.

---

## 2. Tell the project where MLflow is

Go back to your first terminal. Replace everything in `params.yaml` with this (the new part is the `mlflow:` block at the end):

```yaml
data:
  path: data/reviews.csv
  test_size: 0.2

train:
  seed: 42
  C: 1.0
  max_features: 20000
  ngram_max: 2

mlflow:
  tracking_uri: http://localhost:5000
  experiment: arabic-sentiment
```

Save the file (**Ctrl+S**).

---

## 3. Make training report to MLflow

Open `src/sentiment/train.py`, delete everything in it, and paste this:

```python
"""Train the model and record the run in MLflow.

Run:  python -m sentiment.train
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import yaml
from mlflow.models import infer_signature

from .data import load_reviews, split
from .evaluate import scores
from .model import build_model


def main(params_path: str = "params.yaml") -> dict:
    with open(params_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    p, d = cfg["train"], cfg["data"]

    df = load_reviews(d["path"])
    X_train, X_test, y_train, y_test = split(df, d["test_size"], p["seed"])

    # Where MLflow is, and which experiment (folder) the runs go into.
    # In CI there is no server, so the MLFLOW_TRACKING_URI variable wins.
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", cfg["mlflow"]["tracking_uri"]))
    mlflow.set_experiment(cfg["mlflow"]["experiment"])

    # One run = one page in MLflow, named after its settings
    with mlflow.start_run(run_name=f"C={p['C']}-feat={p['max_features']}") as run:
        mlflow.log_params(p)                            # 1. the settings
        mlflow.set_tag("dataset", d["path"])

        model = build_model(p)
        model.fit(X_train, y_train)

        metrics = scores(model, X_test, y_test)
        mlflow.log_metrics(metrics)                     # 2. the score

        mlflow.sklearn.log_model(                       # 3. the model itself
            model,
            name="model",
            signature=infer_signature(list(X_test[:5]), model.predict(X_test[:5])),
            input_example=list(X_test[:2]),
            skops_trusted_types=["sentiment.data.clean_text"],  # our own cleaning function is safe
        )

        Path("models").mkdir(exist_ok=True)
        Path("reports").mkdir(exist_ok=True)
        joblib.dump(model, "models/model.joblib")
        with open("metrics.json", "w") as f:
            json.dump(metrics, f, indent=2)
        with open("reports/run.json", "w") as f:        # used by register_last.py
            json.dump({"run_id": run.info.run_id}, f)
        print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    main()
```

Save it. Only three new things are recorded: **the settings**, **the score** and **the model**. The training itself is the same as Lab 1.

---

## 4. First run

```bash
python -m sentiment.train
```

You should see the same F1 as Lab 1 (**0.9221727...**), then two lines starting with `View run` and `View experiment`.

Refresh the browser. Open **Experiments → arabic-sentiment**. You should see one run called `C=1.0-feat=20000`. Click it and find:

- **Parameters:** `C = 1.0`, `max_features = 20000`
- **Model metrics** tab: `f1_macro`
- **Logged models:** `model` with status **Ready**

---

## 5. Four more runs

Change **one line** in `params.yaml` each time, save it, and run training again (press **↑** then **Enter** in the terminal).

| Run | `C` | `max_features` |
|-----|-----|----------------|
| 1 | 0.01 | 20000 |
| 2 | 0.1 | 20000 |
| 3 | 1.0 | 20000 (you already did this one) |
| 4 | 10 | 20000 |
| 5 | 1.0 | 50 |

After the last one, put `params.yaml` back to `C: 1.0` and `max_features: 20000`, and save.

> Forgot to save `params.yaml`? Then the run uses the old settings. If two runs show the same settings, that is why.

---

## 6. Find the winner

In MLflow, on the **Runs** page:

1. Click **Columns** and tick `f1_macro`, `C` and `max_features`.
2. Click the `f1_macro` column header to sort it, best on top.

---

## Halfway: from "best run" to "official model"

You have five runs, and each one has a model. Which one do customers get? And if a new model turns out worse, how do you go back? That is what the **model registry** is for: a list of official models, each with version numbers, and a label that says which version is live.

---

## 7. Four small scripts

Create a folder called `scripts` in the project folder, and these four files inside it.

### `scripts/register_best.py`

Finds the run with the highest F1, registers its model as `ArabicSentiment`, and puts `@champion` on it.

```python
"""Find the best run, register it as ArabicSentiment, and put @champion on it."""
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")

best = mlflow.search_runs(
    experiment_names=["arabic-sentiment"],
    filter_string="attributes.status = 'FINISHED'",
    order_by=["metrics.f1_macro DESC"],
    max_results=1,
).iloc[0]
print(f"best run: {best['tags.mlflow.runName']}  f1_macro={best['metrics.f1_macro']:.4f}")

version = mlflow.register_model(f"runs:/{best.run_id}/model", "ArabicSentiment").version
MlflowClient().set_registered_model_alias("ArabicSentiment", "champion", version)
print(f"ArabicSentiment v{version} is now @champion")
```

### `scripts/use_champion.py`

Plays the role of the website: it asks for `@champion` and never names a version.

```python
"""Plays the website: it asks for @champion and never names a version."""
import mlflow
import mlflow.sklearn

mlflow.set_tracking_uri("http://localhost:5000")

model = mlflow.sklearn.load_model("models:/ArabicSentiment@champion")
reviews = ["المنتج رائع وجودة عالية", "التوصيل اتأخر والمنتج مضروب", "عادي"]
print(model.predict(reviews))
```

### `scripts/register_last.py`

Registers the model from your **last** training run as a new version.

```python
"""Register the model of the LAST training run as a new version of ArabicSentiment."""
import json

import mlflow

mlflow.set_tracking_uri("http://localhost:5000")

with open("reports/run.json") as f:
    run_id = json.load(f)["run_id"]

version = mlflow.register_model(f"runs:/{run_id}/model", "ArabicSentiment").version
print(f"Registered the last run as ArabicSentiment v{version}")
```

### `scripts/set_champion.py`

Moves the `@champion` label to another version.

```python
"""Move the @champion alias to another version.

    python scripts/set_champion.py 2
"""
import sys

import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("http://localhost:5000")

version = sys.argv[1]
MlflowClient().set_registered_model_alias("ArabicSentiment", "champion", version)
print(f"@champion -> v{version}")
```

---

## 8. Register the best model

```bash
python scripts/register_best.py
```

You should see:

```
best run: C=1.0-feat=20000  f1_macro=0.9222
...
ArabicSentiment v1 is now @champion
```

A `WARNING` about `artifact path 'model'` may appear above it. That is normal: MLflow 3 keeps models in a new place and finds them there.

In the browser, open **Model registry**. You will see `ArabicSentiment`, version 1, with the `champion` alias.

---

## 9. Use the champion

```bash
python scripts/use_champion.py
```

You should see:

```
['positive' 'negative' 'neutral']
```

The three reviews were "المنتج رائع وجودة عالية", "التوصيل اتأخر والمنتج مضروب" and "عادي". All three are right.

---

## 10. A weaker model becomes champion

1. In `params.yaml`, set `max_features: 50`, save, and train:

   ```bash
   python -m sentiment.train
   ```

   F1 should drop to about **0.73**.

2. Register it as version 2, and move the label to it:

   ```bash
   python scripts/register_last.py
   python scripts/set_champion.py 2
   ```

3. Run **the same script** as before, without changing a single letter:

   ```bash
   python scripts/use_champion.py
   ```

   You should see:

   ```
   ['positive' 'neutral' 'neutral']
   ```

   The second review is now wrong. The script did not change. Only the label moved.

---

## 11. Roll back

Customers complain. Put the label back on version 1:

```bash
python scripts/set_champion.py 1
python scripts/use_champion.py
```

You should see `['positive' 'negative' 'neutral']` again. That rollback took one second.

---

## 12. Clean up and save

Put `params.yaml` back to `max_features: 20000`, save, then:

```bash
python -m sentiment.train
git add .
git commit -m "Lab 2: track runs and choose the champion"
```

---

## Done when

You can say, without opening any file:

> The best run used C = ___ and max_features = ___, and scored F1 = ___.

And the same `use_champion.py` gave different answers to the same three reviews, depending only on where `@champion` pointed.

**Think about it:**

- Why did run 5 score so much lower than the others?
- In a team without a registry, how would a rollback work, and how long would it take?

> Older tutorials talk about *stages* (Staging, Production). Stages were replaced by aliases in MLflow 2.9.

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `Connection refused` | MLflow is not running. Start it again (step 1). |
| The MLflow page says `Invalid Host header` or 403 | Start MLflow with `bash start_mlflow.sh`, not a command typed by hand. |
| `localhost:5000` does not open in Codespaces | Your browser is not inside the codespace. Use the **PORTS** tab, port 5000, globe icon. |
| Runs appear under **Default** | The `mlflow:` block is missing from `params.yaml`, or the file was not saved. |
| `untrusted types` error | The `skops_trusted_types` line is missing in `train.py`. |
| A page about "traces" and a `curl` command | You are in **GenAI** mode. Switch to **Model training**. Do not run that command. |
| `RESOURCE_DOES_NOT_EXIST` for version 2 | `register_last.py` did not run, or failed. Run it again and read its last line. |
| `use_champion.py` prints one answer instead of three | You have an older copy that uses `mlflow.pyfunc`. Use the version above (`mlflow.sklearn`). |
| `No such file reports/run.json` | Train once (`python -m sentiment.train`) before `register_last.py`. |
