# Multi-arch (linux/amd64, linux/arm64) Zero-PyTorch Runtime Image for Trans2VN
# Build example:
#   docker buildx build --platform linux/amd64,linux/arm64 -f deploy/Dockerfile -t trans2vn-server:latest .

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    CT2_VERBOSE=0 \
    TRANS2VN_CONFIG=/app/configs/serve_oracle_a1.yaml

WORKDIR /app

# Minimal native runtime libs for CTranslate2 INT8 + Opus audio decode (NO CUDA / NO PyTorch)
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libopus0 \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy only metadata & runtime sources first for optimal layer caching
COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY data/sample ./data/sample

# Install strictly the Zero-PyTorch serving extra
RUN pip install --no-cache-dir ".[serve]"

# Run as non-root user
RUN useradd --create-home --shell /usr/sbin/nologin trans2vn \
    && mkdir -p /models \
    && chown -R trans2vn:trans2vn /app /models

USER trans2vn

EXPOSE 8765

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import socket; s=socket.create_connection(('127.0.0.1', 8765), 3); s.close()"

CMD ["python3", "-m", "trans2vn.serve.ws_server", "--config", "/app/configs/serve_oracle_a1.yaml"]
