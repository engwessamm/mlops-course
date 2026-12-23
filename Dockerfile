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