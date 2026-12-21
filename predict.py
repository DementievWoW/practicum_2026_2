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

    version = os.environ.get("PRACTICUM_DETECTOR", "11b")
    if version == "48b":
        from cpu90_candidate.detector import Detector48b

        run(Detector48b)
    elif version == "47a":
        from cpu90_candidate.detector import Detector47a

        run(Detector47a)
    elif version == "46a":
        from cpu90_candidate.detector import Detector46a

        run(Detector46a)
    elif version == "41a":
        from cpu90_candidate.detector import Detector41a

        run(Detector41a)
    elif version == "40a":
        from cpu90_candidate.detector import Detector40a

        run(Detector40a)
    elif version == "30b":
        from cpu90_candidate.detector import Detector30b

        run(Detector30b)
    elif version == "11b":
        run()
    else:
        raise SystemExit("PRACTICUM_DETECTOR must be 11b, 30b, 40a, 41a, 46a, 47a or 48b")


if __name__ == "__main__":
    main()
