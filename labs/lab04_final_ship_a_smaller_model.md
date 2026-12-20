# Lab 4: Ship a smaller model, on your own

**Time:** about 50 minutes
**You need:** Labs 1 to 3 finished, and the MLflow server running

This time there is no code to paste. You have already seen every piece you need. Each task says what to do and how to check it. If you are stuck, open the hint under the task, but try first.

---

## The idea

A teammate looks at the model and says:

> "Our vocabulary has almost two thousand words, and most of them appear in only a few reviews. If we drop the rare ones, the model gets much smaller. Maybe the score stays the same."

In `TfidfVectorizer` that setting is called `min_df`: a word is kept only if it appears in at least `min_df` reviews. Today it is not in our project, so it uses the default, `1` (keep every word).

Your job is to test the idea properly, and ship it only if it is really better.

---

## Task 1: Make `min_df` a setting

1. Add `min_df: 1` to the `train:` block in `params.yaml`.
2. Use it in `build_model` in `src/sentiment/model.py`.

**Check:** `python -m sentiment.train` still gives `"f1_macro": 0.9221727476238151`. With `min_df: 1` nothing should change.

<details>
<summary>Hint</summary>

`TfidfVectorizer` already receives `max_features=params["max_features"]`. Add one more argument the same way.

</details>

---

## Task 2: A test just broke

Run the tests:

```bash
pytest -q
```

One file fails with `KeyError: 'min_df'`. Find out why, and fix it.

**Check:** `7 passed`.

<details>
<summary>Hint</summary>

`tests/test_model.py` builds its own model with its own `PARAMS` dictionary. It does not read `params.yaml`.

</details>

> This is exactly what CI would have caught if you had pushed without running the tests.

---

## Task 3: Record the size of the model

Two small changes in `src/sentiment/train.py`:

1. Add a new metric called `vocab_size`: the number of words the model kept.
2. Change the run name so it also shows `min_df`. Otherwise every run in MLflow has the same name.

**Check:** training now prints `"vocab_size": 1846`, and the line `View run ...` ends with `min_df=1`.

<details>
<summary>Hint for the metric</summary>

The vectorizer is the step called `"tfidf"` in the Pipeline. After training, its `vocabulary_` is a dictionary with one entry per word. Add its length to the `metrics` dictionary before `mlflow.log_metrics(metrics)`.

</details>

<details>
<summary>Hint for the run name</summary>

Look at `run_name=f"C={p['C']}-feat={p['max_features']}"` and add one more part.

</details>

---

## Task 4: Four runs

Train once for each value, **in this order**, and fill in the table:

| Run | `min_df` | F1 | `vocab_size` |
|-----|----------|----|--------------|
| 1 | 1 | | |
| 2 | 30 | | |
| 3 | 200 | | |
| 4 | 100 | | |

`100` is last on purpose: you will register it in the next task, and `register_last.py` takes the last run.

**Check:** in MLflow, add the `vocab_size` and `min_df` columns. All four runs are there with their own names.

---

## Task 5: Decide, then promote

The team's rule:

> A new model replaces the champion only if its F1 is **not lower** than the champion's, and it is **smaller**.

Which of your four runs passes the rule? Which one fails, and why?

Make the winner the new champion, then check that the website still gets the right answers.

**Check:** `use_champion.py` prints `['positive' 'negative' 'neutral']`, and the **Model registry** page shows `@champion` on the new version.

<details>
<summary>Hint</summary>

You already have the scripts from Lab 2. Versions 1 and 2 exist, so the new one will be version 3.

</details>

---

## Task 6: A stricter gate

Today `scripts/check_metrics.py` only looks at F1. Change it so it also fails when accuracy is too low, with a new option `--min-accuracy`.

**Check:**

```bash
python scripts/check_metrics.py --min-f1 0.90 --min-accuracy 0.90
```

passes, and

```bash
python scripts/check_metrics.py --min-f1 0.90 --min-accuracy 0.95
```

prints a FAIL line and exits with code 1 (check with `echo $?`).

<details>
<summary>Hint</summary>

Add a second `parser.add_argument(...)`, read `accuracy` from `metrics.json` the same way as `f1_macro`, and exit with `1` if **either** check fails.

</details>

---

## Task 7: Ship it through a pull request

1. Make a new branch called `smaller-vocab`.
2. Make sure `params.yaml` has `min_df: 100`.
3. In `.github/workflows/ci.yml`, make the **Quality gate** step use your new option too: `--min-accuracy 0.90`.
4. Run `ruff check src tests scripts` and `pytest -q` before you push.
5. Commit, push the branch, and open a pull request.
6. When it is green, click **Merge pull request**. Then go back to `main` and pull.

**Check:** the **Quality gate** step on GitHub shows two `[PASS]` lines, and after the merge the run on `main` is green too.

<details>
<summary>Hint</summary>

Lab 3, step 4 has every git command you need. If GitHub refuses your push because of the workflow file, edit `ci.yml` on the GitHub website instead (on your branch), then `git pull`.

</details>

---

## Done when

- `@champion` points to version 3, and its vocabulary is about 10 times smaller than version 1, with the same F1.
- Your pull request is merged and both CI runs are green.
- You can explain in one sentence why `min_df: 100` was promoted and `min_df: 200` was not.

**Think about it:** the gate now checks F1 and accuracy. What else would you want it to check before a model reaches customers?

---

## If something goes wrong

| What you see | What to do |
|---|---|
| `KeyError: 'min_df'` during training | `min_df` is missing from `params.yaml`, or the file was not saved. |
| `KeyError: 'min_df'` in pytest | That is Task 2. |
| `AttributeError: ... vocabulary_` | You read the vocabulary before `model.fit(...)`. Move your line after training. |
| `vocab_size` does not appear in MLflow | Your line runs after `mlflow.log_metrics(metrics)`. Move it before. |
| `set_champion.py 3` says the version does not exist | Run `register_last.py` first, right after the `min_df: 100` run. |
| CI fails at **Lint** | Run `ruff check src tests scripts` and fix what it says. |
| CI fails at **Unit tests** | You did not push the test fix from Task 2. |
