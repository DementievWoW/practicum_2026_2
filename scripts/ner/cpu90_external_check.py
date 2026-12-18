"""Independent exact-span and class coverage cross-check across the two CPU90 batches."""
import argparse
from collections import Counter, defaultdict
from itertools import chain
import json
from pathlib import Path
import re

from cpu90_external_run import sha

ARMS = ("baseline", "candidate")
SOURCES = ((("pow", "eval.jsonl"), ("sanorian", "eval.jsonl"), ("nerel", "all.jsonl"),
            ("multi", "eval.jsonl")),
           (("alexen", "eval.jsonl"), ("scrub", "eval.jsonl"), ("nemotron", "verified/eval.jsonl")))
DIRS = {"nerel": "ru", "sanorian": "san"}


def lines(path):
    with path.open(encoding="utf-8") as f:
        yield from map(json.loads, f)


def collect(directory, sources):
    for name, file in sources:
        path = directory/("luna-"+DIRS.get(name, name))/file
        for row in lines(path):
            label = {"ru": "rmr", "en": "gretel"}[row["lang"]] if name == "multi" else name
            yield label, row


def verify(directory, reports):
    guide = (Path(__file__).resolve().parents[2]/"extracted/docs/classes.md").read_text()
    classes = set(re.findall(r"\(\x60([^\x60]+)\x60\)", guide))
    if len(classes) != 51:
        raise ValueError("Incomplete inventory")
    counts, truth, totals = Counter(), defaultdict(Counter), defaultdict(Counter)
    nerel = {"CITY": "ГОРОД", "COUNTRY": "СТРАНА", "ORGANIZATION": "ОРГАНИЗАЦИЯ"}
    for suffix, sources in zip(("", "2"), SOURCES):
        run = directory/("external"+suffix)
        predictions = [lines(run/arm/"text_pred.jsonl") for arm in ARMS]
        inventory = {name: set(info["direct"]["classes"]) for name, info in reports.items()}
        for i, ((name, row), *pred) in enumerate(zip(collect(directory, sources), *predictions, strict=True), 1):
            counts[name] += 1
            gold = Counter()
            for e in row["entities"]:
                kind = nerel.get(e["type"]) if name == "nerel" else e["type"]
                if kind in classes:
                    truth[name][kind] += 1
                    gold[(kind, e["start"], e["end"])] += 1
            for arm, answer in zip(ARMS, pred, strict=True):
                if str(i) != answer["id"]:
                    raise ValueError("Order mismatch")
                guess = Counter((e["type"], e["start"], e["end"]) for e in answer["entities"]
                                if e["type"] in inventory[name])
                totals[name, arm].update(tp=(guess & gold).total(), fp=(guess-gold).total(), fn=(gold-guess).total())
    if set(counts) != set(reports)-{"nerel_test"}:
        raise ValueError("Unexpected report coverage")
    for name, n in counts.items():
        direct = reports[name]["direct"]
        if number := n - direct["documents"]:
            raise ValueError(f"{name} document count differs by {number}")
        for arm in ARMS:
            c = totals[name, arm]
            metric = direct[arm]
            exact = 2*c["tp"]/(2*c["tp"] + c["fp"] + c["fn"])
            if (c["tp"] != metric["exact_tp"] or abs(exact - metric["exact_micro_f1"]) > 1e-12
                    or c["tp"] + c["fp"] != metric["micro"]["predicted"]
                    or truth[name] != {k: v["gold"] for k, v in metric["per_class"].items()}):
                raise ValueError(f"Exact counts differ in {name}, {arm}")
    coverage = {}
    for key, chosen in (("ru", set(counts)-{"nemotron", "gretel"}), ("en", {"nemotron", "gretel"}),
                        ("new", set(counts)-{"rmr", "gretel"}), ("all", set(counts))):
        labels = sum((truth[s] for s in chosen), Counter())
        coverage[key] = {"sources": sorted(chosen), "class_count": len(labels),
                         "documents": sum(counts[s] for s in chosen),
                         "corpora_per_class": Counter(chain.from_iterable(truth[s].keys() for s in chosen)),
                         "gold_by_class": labels, "no_direct_gold": sorted(classes-set(labels))}
    exact = {name: {arm: totals[name, arm] for arm in ARMS} for name in counts}
    return {"source_labels": truth, "exact": exact, "coverage": coverage, "source_sha256": sha(Path(__file__))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    reports = {}
    for path in (args.first, args.second):
        reports.update(json.loads(path.read_text())["results"])
    result = verify(args.work, reports)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, sort_keys=True, indent=2)
        f.write("\n")
    print({k: (v["documents"], v["class_count"]) for k, v in result["coverage"].items()})
