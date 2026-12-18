"""Audit frozen V6 on seen C200 controls, using only existing CPU models."""
import json
from collections import Counter, defaultdict
from itertools import chain
from pathlib import Path

import joblib
import torch

import c200_eval as c200
import c200_train
import pii_rules
import rush_engine
import scraber80
import v3_fields
import v3_lexicon
import v3_run
import v6_restore as v6


BASE = c200.DIRECTORY.parent
LABELS, ALL = scraber80.inventory()


def load():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    frozen = json.loads((c200.DIRECTORY / "frozen.json").read_text())
    c200.verify(frozen, c200.DIRECTORY, LABELS)
    if frozen["thresholds"] != v6.ORIGINAL_THRESHOLDS:
        raise ValueError("Changed V6 thresholds")
    engine = c200_train.load_engine()
    verifier = joblib.load(c200.DIRECTORY / "verifier.joblib")

    def predict(text, route="integration"):
        result = v6.predict(text, engine, verifier, LABELS, v6.ORIGINAL_THRESHOLDS, route)
        return {span for span in result if span[2] in LABELS}

    return predict, engine


def miss_type(span, pool, protected, selected):
    a, b, label = span
    if span in pool:
        if rush_engine._overlaps(span, protected):
            return "exact_blocked_by_rules"
        if rush_engine._overlaps(span, selected):
            return "exact_blocked_by_other_output"
        return "exact_unselected"
    if any((x, y) == (a, b) for x, y, _ in pool):
        return "same_bounds_other_type"
    overlap = [(x, y, k) for x, y, k in pool if x < b and a < y]
    if any(k == label for _, _, k in overlap):
        return "same_type_partial"
    return "other_type_partial" if overlap else "no_overlap"


def audit(rows, predict, engine):
    meter = scraber80.Metrics(LABELS)
    counts, classes, recoverable = Counter(), defaultdict(Counter), Counter()
    for row in rows:
        text = row["text"]
        pred = predict(text)
        meter.add(c200.projected(row, LABELS), pred)
        missed = c200.gold(row, LABELS) - pred
        if not missed:
            continue
        raw = list(pii_rules.scan(text))
        protected = v6.rules3(text, raw)
        rules = chain(raw, v3_fields.proposals(text, raw), v3_lexicon.proposals(text, raw))
        sources = {"all_rules_including_hints": {v3_run.key(c) for c in rules},
                   "E8": set(engine._e8(text)), "Sparse": set(engine._sparse(text))}
        pool = {s for s in set.union(*sources.values()) if s[2] in LABELS}
        for span in missed:
            cause = miss_type(span, pool, protected, pred)
            counts[cause] += 1
            classes[span[2]][cause] += 1
            recoverable.update(name for name, spans in sources.items() if span in spans)
    report = meter.report()
    if sum(counts.values()) != report["FN"]:
        raise ValueError("Miss accounting error")
    return {"reference": {k: report[k] for k in v6.FIELDS},
            "misses": counts, "by_class": classes, "exact_by_source_nonexclusive": recoverable}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")


@torch.inference_mode()
def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    predict, engine = load()
    r1 = json.loads((BASE / "v6/r1.json").read_text())
    results = {}
    for split in ("cal", "dev", "blind"):
        rows = c200.load_rows(c200.DIRECTORY / f"{split}.jsonl", ALL)
        result = audit(rows, predict, engine)
        reference = r1["results"][split]["routes"]["integration"]
        if any(abs(value - reference[key]) > 1e-10 for key, value in result["reference"].items()):
            raise ValueError("V6 regression on " + split)
        results[split] = result
        print(split, result["reference"], result["misses"], flush=True)
    save(args.out, {"seen_controls_only": True, "splits": results,
                    "hashes": c200.fingerprints(c200.DIRECTORY)})


if __name__ == "__main__":
    main()
