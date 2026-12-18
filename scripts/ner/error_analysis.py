"""Break down exact-span errors without conflating misses with bad boundaries."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import torch

from challenge import run_model
from rule_hints import CHANNELS, candidates


def classify(span, others):
    start, end, label = span
    if span in others:
        return "exact"
    overlaps = [other for other in others if other[0] < end and start < other[1]]
    if not overlaps:
        return "no_overlap"
    if any((a, b) == (start, end) for a, b, _ in overlaps):
        return "wrong_type"
    if any(kind == label for _, _, kind in overlaps):
        return "wrong_boundary"
    return "wrong_type_and_boundary"


def analyze(rows, predictions):
    counts = defaultdict(Counter)
    labels = defaultdict(Counter)
    examples = defaultdict(list)
    for row in rows:
        gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
        predicted = predictions[row["id"]]
        for side, source, counterpart in (("gold", gold, predicted), ("prediction", predicted, gold)):
            for span in sorted(source):
                error = classify(span, counterpart)
                k = f"{side}:{error}"
                for subset in ("all", row["slice"], f'{row["language"]}/{row["slice"]}'):
                    counts[subset][k] += 1
                labels[span[2]][k] += 1
                example_key = f'{row["slice"]}/{k}'
                if error != "exact" and len(examples[example_key]) < 3:
                    start, end, label = span
                    examples[example_key].append({
                        "id": row["id"], "text": row["text"], "fragment": row["text"][start:end],
                        "type": label, "span": [start,end],
                        "overlaps": [{"fragment": row["text"][a:b], "type": kind}
                                     for a,b,kind in sorted(counterpart) if a<end and start<b],
                    })
    return {"counts": counts, "labels": labels, "synthetic_examples": examples}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    rows = [json.loads(line) for line in args.input.read_text().splitlines()]
    model_only = run_model(rows, args.checkpoint, args.width)
    rules = {r["id"]: {(a,b,CHANNELS[k]) for a,b,k in candidates(r["text"])} for r in rows}
    merged = {key: spans | {item for item in rules[key] if item[2] in CHANNELS[:3]}
              for key, spans in model_only.items()}
    output = {"model_plus_technical": analyze(rows, merged), "rules_only": analyze(rows, rules)}
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
