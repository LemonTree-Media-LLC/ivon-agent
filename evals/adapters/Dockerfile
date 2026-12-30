FROM python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76
RUN apt-get update && apt-get install -y --no-install-recommends git ffmpeg libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir 'evalscope[ocr_bench] @ git+https://github.com/modelscope/evalscope.git@7214e2713595caed0a7b2461da24c3ecce29e781' 'anthropic==2.12.0' opencv-python-headless==5.1.0.95 decord==0.6.0
RUN pip install --no-cache-dir 'torch==2.15.0+cpu' --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir 'bfcl-eval==2026.3.23' 'pyarrow==25.0.0'
COPY evals/__init__.py /app/evals/__init__.py
COPY evals/adapters/ /app/evals/adapters/
ENV PYTHONPATH=/app HF_HOME=/cache/huggingface MODELSCOPE_CACHE=/cache/modelscope EVALSCOPE_CACHE=/cache/evalscope
WORKDIR /work
