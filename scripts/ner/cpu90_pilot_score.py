"""Score frozen CPU text outputs on training candidates only, with all predicted classes."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from cpu90_context_pilot import OUT
from cpu90_external_overlap import digest, rows
from cpu90_images import Scores, text_iou
from cpu90_luna_audit import spans


def score():
    data = list(rows(OUT / "pilot.jsonl"))
    run = json.loads((OUT / "pilot-run.json").read_text())
    inputs = "".join(json.dumps({"id": str(i), "text": r["text"]}, ensure_ascii=False)+"\n"
                     for i, r in enumerate(data, 1))
    if (hashlib.sha256(inputs.encode()).hexdigest() != run["inputs_sha256"]
            or run["datasets"] != [{"rows": len(data), "sha256": digest(OUT / "pilot.jsonl")}]):
        raise ValueError("Detector inputs changed")
    result = {}
    for name, metadata in run["arms"].items():
        predictions = OUT / f"pilot-{name}.jsonl"
        if digest(predictions) != metadata["sha256"]:
            raise ValueError("Detector predictions changed")
        meter = Scores()
        missed, added = Counter(), Counter()
        for i, (row, answer) in enumerate(zip(data, rows(predictions), strict=True), 1):
            if answer["id"] != str(i):
                raise ValueError("Output order changed")
            gold, pred = (spans(r["entities"]) for r in (row, answer))
            meter.add([(k, (a, b)) for a, b, k in sorted(gold)],
                      [(k, (a, b)) for a, b, k in sorted(pred)], text_iou)
            missed.update(k for _, _, k in gold-pred)
            if not gold:
                added.update(k for _, _, k in pred)
        result[name] = dict(meter.report(details=True), exact_misses=missed,
                            predictions_on_empty=added)
    return result


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as handle:
        print(json.dumps(score(), ensure_ascii=False, indent=2, sort_keys=True), file=handle)
