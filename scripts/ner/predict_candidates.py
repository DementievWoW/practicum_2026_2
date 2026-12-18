"""Write candidate-generator predictions in scorer format.

    python scripts/ner/predict_candidates.py \
        --input extracted/example_dataset/public/input/text_input.jsonl \
        --output work/candidates_out/text_pred.jsonl
"""
import argparse
import json
from pathlib import Path

from cpu_hint_candidates import collect, morphology
from reference_pipeline import CLASSES_FILE, read_classes, resolve
from rule_hints import Candidate


def predict(text, classes, morph):
    items = [Candidate(start, end, kind, min(evidence), tuple(sorted(evidence)))
             for (start, end, kind), evidence in collect(text, morph).items() if kind in classes]
    return [{"start": item.start, "end": item.end, "type": item.type,
             "category": classes[item.type], "confidence": 0.5} for item in resolve(items)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=CLASSES_FILE)
    parser.add_argument("--no-morphology", action="store_true",
                        help="Skip pymorphy3 dictionary candidates")
    args = parser.parse_args()
    classes = read_classes(args.classes)
    morph = None if args.no_morphology else morphology()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as destination:
        for line in source:
            if line.strip():
                row = json.loads(line)
                destination.write(json.dumps({"id": row["id"], "entities": predict(row["text"], classes, morph)},
                                            ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
