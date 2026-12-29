# SPDX-License-Identifier: Apache-2.0
# Isolated CUDA 12.1+ container for tahoebio/Tahoe-x1 (3B).
# Keeps mosaicml-composer, llm-foundry, and flash-attn strictly isolated from root persister_bench.

FROM ghcr.io/tahoebio/tahoe-x1:latest

LABEL org.opencontainers.image.title="persister-bench-tahoex1-runner" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.description="Isolated Tahoe-x1 3B embedding extraction container for PersisterBench"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/vol/persister_bench/hf_cache \
    PERSISTER_VOLUME_ROOT=/vol/persister_bench

WORKDIR /workspace

# Install tahoe-x1 source package onto the base image's pre-built PyTorch/FlashAttention/Composer stack
RUN git clone --depth 1 https://github.com/tahoebio/tahoe-x1.git /opt/tahoe-x1 && \
    pip install --no-cache-dir --no-deps -e /opt/tahoe-x1

# Install lightweight I/O helpers without altering the base image's pinned PyTorch / FlashAttention / Composer stack
RUN pip install --no-cache-dir --no-deps \
    "anndata>=0.10.8" \
    "polars>=1.0.0" \
    "boto3>=1.35.0" || pip install --no-cache-dir "anndata>=0.10.8" "polars>=1.0.0" "boto3>=1.35.0"

COPY modal_extract_embeddings.py /workspace/runners/tahoex1/modal_extract_embeddings.py

ENTRYPOINT ["python", "/workspace/runners/tahoex1/modal_extract_embeddings.py", "--standalone"]
