"""Build the text-only development input, then score predictions by ID."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean

from cpu90_external_overlap import rows, digest
from v3_ocr import _score, _summary, _validate


def spans(doc, text):
    items = [(e["start"], e["end"], e["type"]) for e in doc["entities"]]
    _validate(items, text)
    return [(t, (a, b)) for a, b, t in items]


def iou(a, b):
    return max(0, min(a[1], b[1])-max(a[0], b[0]))/(max(a[1], b[1])-min(a[0], b[0]))


def score(source, predictions):
    gold = {r["id"]: r for r in rows(source)}
    stats = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.]))
    counts, negative, alarms = Counter(), Counter(), Counter()
    exact = 0
    for p in rows(predictions):
        r = gold.pop(p["id"])
        truth, pred = (spans(d, r["text"]) for d in (r, p))
        exact += sum((Counter(truth) & Counter(pred)).values())
        for key in ("all", r["language"]):
            counts[key] += 1
            negative[key] += not truth
            alarms[key] += not truth and bool(pred)
            _score(stats[key], truth, pred, iou, .5)
    if gold:
        raise ValueError("Missing predictions")
    report = {}
    for key, totals in stats.items():
        scores = _summary(totals)
        classes = scores["per_class"]
        report[key] = dict(documents=counts[key], negatives=negative[key], negative_fp=alarms[key],
                           classes=len(classes), Q=mean(c["q"] for c in classes.values()), **scores)
    overall = report["all"]["micro"]
    return dict(gold_sha256=digest(source), predictions_sha256=digest(predictions),
                exact_matches=exact, exact_micro_f1=2*exact/(overall["gold"]+overall["predicted"]),
                results=report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dev", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    if args.predictions:
        print(json.dumps(score(args.dev, args.predictions), indent=2, sort_keys=True, ensure_ascii=False))
    else:
        for record in rows(args.dev):
            print(json.dumps({k: record[k] for k in ("id", "text")}, ensure_ascii=False))
