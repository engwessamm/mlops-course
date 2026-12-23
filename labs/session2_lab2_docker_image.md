# Lab 2: Put the API in a container

**Time:** about 25 minutes
**You need:** Lab 1 finished, Docker Desktop running

In this lab the model goes **inside** a Docker image. One image = one exact model. Going back to an old model = running an old image.

---

## 1. What goes into the image

### `.dockerignore`

Replace the file with this. `models/` is **not** in the list any more: the exported model must go into the image.

```
# What Docker must NOT copy into the image.
# models/ is NOT in this list: the exported model goes into the image.
.git
.venv
data
logs
mlartifacts
mlruns
mlflow.db
notebooks
reports
labs
monitoring
**/__pycache__
```

### `Dockerfile`

```dockerfile
# The Arabic Sentiment API in one image.
# The model is COPIED INTO the image (way A): this image = this exact model.
FROM python:3.12-slim

WORKDIR /app

# 1) Libraries first (this layer is cached until pyproject.toml changes)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[api]"

# 2) The model, exported from MLflow by scripts/export_champion.py
COPY models/model.joblib models/model_version.txt ./models/

# 3) Do not run as root
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000

# 4) Healthy only when the model really answers (/health runs a test prediction)
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "sentiment.api:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build it. The tag says which model is inside:

```bash
docker build -t sentiment-api:v3 .
```

The first build downloads Python and the libraries (a few minutes). The next ones are fast.

---

## 2. Run it

```bash
docker run -d --name api -p 8000:8000 sentiment-api:v3
docker ps
```

Wait about 15 seconds and run `docker ps` again. You should see **(healthy)** in the STATUS column: the HEALTHCHECK called `/health`, and the model really answered.

Open **http://localhost:8000/docs** and send a review. The answer says `"model_version": "3"`.

---

## 3. Roll back in seconds

The new model is bad, and the manager says "go back to the old one, now". Prepare an image of version 1:

```bash
python scripts/set_champion.py 1
python scripts/export_champion.py
docker build -t sentiment-api:v1 .
python scripts/set_champion.py 3
python scripts/export_champion.py
```

Now switch the running API to v1, and back to v3:

```bash
docker rm -f api
docker run -d --name api -p 8000:8000 sentiment-api:v1
```

Send a review: `"model_version": "1"`. Back to v3:

```bash
docker rm -f api
docker run -d --name api -p 8000:8000 sentiment-api:v3
```

> **Think:** we did not rebuild anything and did not touch MLflow to go back. Why is that safer at 11 at night?

Stop it before Lab 3 (Lab 3 uses port 8000):

```bash
docker rm -f api
```

---

## 4. Let CI build the image

After the quality gate passes, CI now builds the image and sends it one real request.

### `.github/workflows/ci.yml`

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
        run: pip install -e ".[dev,tracking,api]"

      - name: Lint
        run: ruff check src tests scripts

      - name: Train
        run: python -m sentiment.train

      - name: Unit tests
        run: pytest -q

      - name: Quality gate
        run: python scripts/check_metrics.py --min-f1 0.90 --min-accuracy 0.90

      # Only reached if the gate passed: package the model that passed
      - name: Build the API image
        run: |
          echo "ci-${GITHUB_SHA::7}" > models/model_version.txt
          docker build -t sentiment-api:ci .

      - name: Smoke test the image
        run: |
          docker run -d --name api -p 8000:8000 sentiment-api:ci
          for i in $(seq 1 30); do curl -sf localhost:8000/health && break; sleep 1; done
          curl -sf -X POST localhost:8000/predict -H "Content-Type: application/json" \
               -d '{"text": "المنتج رائع"}'
```

```bash
git add .
git commit -m "Docker image and CI build"
git push
```

On GitHub → **Actions**, the run should end green with two new steps: **Build the API image** and **Smoke test the image**.
