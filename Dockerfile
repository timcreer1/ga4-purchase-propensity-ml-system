FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=4

WORKDIR /app

# LightGBM OpenMP runtime
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install inference dependencies
COPY requirements-runtime.txt .

RUN python -m pip install --no-cache-dir \
    -r requirements-runtime.txt \
    && python -m pip check

# Copy inference code and configuration
COPY src/ ./src/
COPY api/ ./api/
COPY config/ ./config/

# Copy only the frozen inference artifact
COPY models/selected/purchase_propensity_v1.joblib ./models/selected/
COPY models/selected/model_manifest.json ./models/selected/

# Run as a non-root user
RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 \
       --no-create-home appuser

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3)"

CMD ["python", "-m", "uvicorn", "api.main:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
