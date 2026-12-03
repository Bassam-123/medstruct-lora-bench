FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3-pip git curl \
    && rm -rf /var/lib/apt/lists/*

RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1

WORKDIR /app
COPY requirements.txt pyproject.toml ./
RUN python3 -m pip install --upgrade pip && \
    python3 -m pip install -r requirements.txt

COPY src/ ./src/
COPY configs/ ./configs/
COPY tests/ ./tests/

RUN python3 -m pip install -e . --no-deps && \
    PYTHONPATH=src python3 -m medstruct.dataset --output-dir data/processed --num-synthetic 600 --seed 42

EXPOSE 8000 5000
CMD ["python3", "-m", "medstruct.evaluate", "--help"]
