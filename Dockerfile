ARG TORCH_CHANNEL=cpu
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
ARG TORCH_CHANNEL
RUN python -m pip install --no-cache-dir --timeout 90 --only-binary=:all: torch==2.9.1 \
        --index-url https://download.pytorch.org/whl/${TORCH_CHANNEL}
COPY requirements-docker.txt .
RUN python -m pip install --no-cache-dir --timeout 90 --only-binary=:all: -r requirements-docker.txt \
    && python -m pip check

FROM dependencies
COPY scripts/score.py scripts/score.py
COPY scripts/ner/ scripts/ner/
COPY extracted/docs/classes.md extracted/docs/classes.md
COPY experiments/ experiments/
RUN printf '%s\n' \
    '5bf9cc3e19778e22ea447872b84b1b046a017c205a69ff8ebe1397c5d1ffa11a  experiments/ner/lex-pilot/E8.pt' \
    '6a97239c0b1e4878aea2ed2ebd84e5433b4da5b3c1df31b36a352931b901a473  experiments/ner/ml_scraber/c200/sparse.pt' \
    '6c88edf560879961094635ee70a33753ec99abccf4b318d02d60b9a51f6cb762  experiments/ner/ml_scraber/c200/verifier.joblib' \
    '67357f1d22027b17d407a51cd07f7134658196efefcf639ffae778b789fe4ea3  scripts/ner/cpu90_candidate/fields.txt' \
    '29a8a35e5627c8ec55ca7b0e13749d5c48e320670978cc6a32be49700edd377e  scripts/ner/cpu90_candidate/roles.json' \
    | sha256sum --strict -c -
ARG DETECTOR=11b
RUN case "$DETECTOR" in 47a|48b) echo "74b8cbe402bf6e5e65eaf131176143761ae200e0a961ee005db3a4874e2da8ec  experiments/ner/field47/mlp.npz" | sha256sum --strict -c - ;; esac
ENV PRACTICUM_DETECTOR=${DETECTOR}
ARG INFERENCE_DEVICE=cpu
ENV PRACTICUM_DEVICE=${INFERENCE_DEVICE}
COPY predict.py .
RUN chmod -R a+rX /app

CMD ["python", "predict.py", "--input", "/data/input", "--output", "/data/output"]
