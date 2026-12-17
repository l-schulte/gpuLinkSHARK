FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    openssh-client \
    && rm -rf /var/lib/apt/lists/*

# pycoSHARK 2.1.0 (first version with GpuLinkResult); pinned by commit because 2.1.0 is not tagged yet.
RUN pip install --no-cache-dir \
    "mongoengine>=0.23.1" \
    "pymongo>=3.12.2" \
    "pycoshark @ git+https://github.com/smartshark/pycoSHARK.git@a4f40fae45f113be263699c3b3a3d3ea398728b9"

ARG PYCOSHARK_SPEC=""
COPY . /gpuLinkSHARK
RUN pip install --no-cache-dir --no-deps /gpuLinkSHARK \
    && if [ -n "$PYCOSHARK_SPEC" ]; then pip install --no-cache-dir --no-deps --force-reinstall "$PYCOSHARK_SPEC"; fi
