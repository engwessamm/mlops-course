# Lab 4 (on your own): Close the loop

**Time:** about 30 minutes
**You need:** Labs 1–3 finished, containers still running

The drift is real. The support team labeled **1,000** of the new reviews for you (`data/new_labeled.csv`), and kept **500** more aside to check the new model (`data/new_holdout.csv`). The holdout is **never** used for training.

Your job: ship a model that understands the new reviews, **without breaking anything**, using everything from both sessions.

---

## Done means

- [ ] The current champion's score on `data/new_holdout.csv` is written down (before).
- [ ] A new model is trained on the old data **plus** `data/new_labeled.csv`.
- [ ] It passes the CI gate: F1 ≥ 0.90 **and** accuracy ≥ 0.90.
- [ ] It scores F1 ≥ 0.85 on `data/new_holdout.csv`.
- [ ] It is the new `@champion` in MLflow.
- [ ] The API in Docker serves it: Grafana shows the new version, and the share of answers looks normal again with the new reviews.
- [ ] The drift report, against the data the new model knows, says `no drift`.

Tool you can use (came in the zip):

```bash
python scripts/evaluate_on.py data/new_holdout.csv            # score models/model.joblib
python scripts/evaluate_on.py data/new_holdout.csv --min-f1 0.85
```

---

## Hints (open only if stuck)

<details>
<summary>Hint 1: how do I make the new training file?</summary>

Three lines of pandas: read both CSV files, `pd.concat` them, save as `data/reviews_v2.csv`. Then change `data.path` in `params.yaml`.
</details>

<details>
<summary>Hint 2: the gate fails, F1 is about 0.85. Why?</summary>

Remember Lab 4 of session 1: you set `min_df: 100`. That means "ignore any word that appears in fewer than 100 reviews". How many times does a new word like `tohfa` appear in 1,000 new reviews? Try smaller values and compare the runs in MLflow.
</details>

<details>
<summary>Hint 3: how do I put the new model in the API?</summary>

Same steps as before: register the last run, make it champion, export it. Then rebuild only the API container:

```bash
docker compose up -d --build api
```
</details>

<details>
<summary>Hint 4: the drift report still says DRIFT. Did I fail?</summary>

The report compares with `data/reviews.csv`, which is the **old** world. The reviews really are different now, and that will not change. What matters is whether the model handles them now. Compare with the data the new model learned the new world from: `--reference data/new_labeled.csv`.
</details>

---

## Bonus

Add the holdout check to `.github/workflows/ci.yml`, right after the quality gate, so no future model can forget the new words.
