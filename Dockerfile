FROM ghcr.io/astral-sh/uv:0.12.15 AS uv
FROM nvcr.io/nvidia/tritonserver:25.11-py3

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
# Use the global Python 3.12 environment shared with Triton's Python stub.
RUN uv export --locked --no-dev --extra inference --no-emit-project \
      --output-file /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system --break-system-packages -r /tmp/requirements.txt

# Import the application from its source directory; no package build is needed.
ENV PYTHONPATH=/app/src
COPY src ./src
COPY README.md ./
COPY model_repository /models
ENV SEARCH_INDEX_DIR=/artifacts \
    HF_HOME=/cache/huggingface \
    OMP_NUM_THREADS=2 \
    TOKENIZERS_PARALLELISM=false
EXPOSE 8000 8001 8002
HEALTHCHECK --interval=10s --timeout=5s --start-period=300s --retries=3 \
    CMD python3 -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/v2/models/similar_questions/ready', timeout=3)"
CMD ["tritonserver", "--model-repository=/models", "--disable-auto-complete-config", "--exit-on-error=true", "--allow-gpu-metrics=false"]
