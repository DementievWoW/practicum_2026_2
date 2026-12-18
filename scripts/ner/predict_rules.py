"""Rule-only predictions in scorer format.

    python scripts/ner/predict_rules.py \
        --input extracted/example_dataset/public/input/text_input.jsonl \
        --output work/rules2_out/text_pred.jsonl
"""
import argparse
import json
from pathlib import Path

from pii_rules import predict
from reference_pipeline import CLASSES_FILE, read_classes


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--classes", type=Path, default=CLASSES_FILE)
    args = parser.parse_args()
    classes = read_classes(args.classes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.input.open(encoding="utf-8") as source, args.output.open("w", encoding="utf-8") as destination:
        for line in source:
            if line.strip():
                row = json.loads(line)
                destination.write(json.dumps({"id": row["id"], "entities": predict(row["text"], classes)},
                                            ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
