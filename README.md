# MLOps in Practice: Arabic Review Sentiment

We are the ML team of an Arabic e-commerce site. Our model reads every product review and labels it `positive`, `negative` or `neutral`.

It works on one laptop, in one notebook. In these labs you turn it into a model you can rebuild, track, choose and protect.

## Session 1: a model you can trust

| Lab | You will | File |
|-----|----------|------|
| 1 | Get the same score on every run | `labs/lab01_notebook_to_pipeline.md` |
| 2 | Record every run in MLflow, choose an official model, and roll it back in one second | `labs/lab02_mlflow_runs_to_champion.md` |
| 3 | Make GitHub refuse any change that makes the model worse | `labs/lab03_ci_quality_gate.md` |
| 4 | Final lab, on your own: test an idea, promote it, and ship it through a pull request | `labs/lab04_final_ship_a_smaller_model.md` |

Before the session, follow `SETUP.md` to set up your laptop, and send your instructor the screenshot it asks for.

## What is in this folder

```
data/
  reviews.csv        6,000 labeled reviews (last month)
  reviews_new.csv    1,500 reviews from this month
notebooks/           the notebook we start from
src/sentiment/       the package you build in the labs (empty for now)
tests/               your tests go here
start_mlflow.sh      starts the MLflow server (Lab 2)
.devcontainer/       only for Codespaces (Option B in SETUP.md)
labs/                one guide per lab
params.yaml          created in Lab 1
```

## How to read a lab

Open the file in VS Code and press **Ctrl+Shift+V** to see it formatted. Commands go in the terminal (Git Bash on a Windows laptop, with `(.venv)` at the start of the line). Code blocks under a file name are pasted into that file.
