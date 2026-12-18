FROM python:3.11-slim-bookworm AS dependencies

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        poppler-utils tesseract-ocr tesseract-ocr-eng tesseract-ocr-rus \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir --only-binary=:all: torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir --only-binary=:all: -r requirements-docker.txt \
    && python -m pip check

FROM dependencies
COPY scripts/ner/ scripts/ner/
COPY extracted/docs/classes.md extracted/docs/classes.md
COPY experiments/ experiments/
RUN sha256sum --strict -c <<EOF
5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a  experiments/ner/lex-pilot/E8.pt
6a97239c0b1e4878aea2ed2ebd84e5433b4da5b3c1df31b36a352931b901a473  experiments/ner/ml_scraber/c200/sparse.pt
6c88edf560879961094635ee70a33753ec99abccf4b318d02d60b9a51f6cb762  experiments/ner/ml_scraber/c200/verifier.joblib
EOF
COPY predict.py .

CMD ["python", "predict.py", "--input", "/data/input", "--output", "/data/output"]
