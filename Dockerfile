# Pipeline container. Pinned base, no root, no data baked in.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

WORKDIR /app

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential \
 && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
 && apt-get purge -y build-essential && apt-get autoremove -y

COPY src/ ./src/
COPY pipelines/ ./pipelines/
COPY scripts/ ./scripts/
COPY tests/ ./tests/

# The image carries code, never data. Mount the raw zone read only at run time:
#   docker build -t favorita-pipeline .
#   docker run --rm -e ANON_SALT=$ANON_SALT \
#     -v "$PWD/data":/app/data -v "$PWD/reports":/app/reports -v "$PWD/logs":/app/logs \
#     favorita-pipeline
RUN useradd --create-home --uid 10001 pipeline \
 && mkdir -p /app/data /app/reports /app/logs \
 && chown -R pipeline:pipeline /app
USER pipeline

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD python -c "import pandas, great_expectations, fairlearn, prefect" || exit 1

ENTRYPOINT ["python", "-m", "pipelines.favorita_flow"]
CMD ["--source", "data/raw"]
