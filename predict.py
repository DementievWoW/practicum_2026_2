"""Contest entry point. Run with --input /data/input --output /data/output."""
import os
import sys
from pathlib import Path


def main():
    # Keep CPU parallelism at the document level, including native OCR.
    for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, str(Path(__file__).resolve().parent / "scripts" / "ner"))
    from cpu90_runtime import main as run

    run()


if __name__ == "__main__":
    main()
