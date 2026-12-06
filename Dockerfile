FROM python:3.13.1-slim@sha256:031ebf3cde9f3719d2db385233bcb18df5162038e9cda20e64e08f49f4b47a2f

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONPATH=/app/src OMP_NUM_THREADS=2
WORKDIR /app

COPY requirements.lock .
RUN pip install --no-deps -r requirements.lock

COPY pyproject.toml ./
COPY src ./src
COPY tests ./tests

# Default: run the invariant tests (all but the two slow multi-universe statistical ones), then the full end-to-end demo (generate -> value -> evaluate)
CMD ["sh", "-c", "pytest -m 'not slow' && python -m illiquid_val demo --data /app/data/sample --out /app/output"]
