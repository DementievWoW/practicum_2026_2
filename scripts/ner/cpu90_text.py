"""Evaluate a frozen CPU baseline and both field policies on synthetic controls."""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_fields as fields
import roadmap_eval
import scraber80
import v3_ocr


DATA = {
    **{f"c200-{s}": audit.BASE / f"c200/{s}.jsonl" for s in ("cal", "dev", "blind")},
    "roadmap-dev": audit.BASE / "roadmap/controls/dev.jsonl",
    "mixed": audit.BASE.parent / "cycle/mixed.jsonl",
    "hard": audit.BASE.parent / "hard-c4/experiment/held.jsonl",
    "cycle-dev": audit.BASE.parent / "cycle/data/dev.jsonl",
}


def rows_for(name):
    if name.startswith("c200"):
        return audit.c200.load_rows(DATA[name], audit.ALL)
    if name == "roadmap-dev":
        path = roadmap_eval.CONTROL_MANIFEST
        return roadmap_eval.load_controls(path, json.loads(path.read_text()), "dev", audit.ALL)
    return [json.loads(line) for line in DATA[name].read_text().splitlines()]


def summary(meter):
    report = meter.report()
    active = [r["Q"] for r in report["per_class"].values() if r["gold"] + r["pred"]]
    report["Q_active"] = mean(active) if active else None
    report["n_active"] = len(active)
    report["Q51"] = report.pop("Q")
    return report


def validate(text, spans):
    v3_ocr._validate(spans, text)
    last = 0
    for a, b, label in sorted(spans):
        if a < last or label not in audit.LABELS:
            raise ValueError(f"Overlapping or invalid output: {label}")
        last = b


def compare(rows, predict, variants=fields.variants):
    meters, changes = {}, {}
    start = perf_counter()
    for row in rows:
        projected = audit.c200.projected(row, audit.LABELS)
        gold = audit.c200.gold(projected, audit.LABELS)
        text = row["text"]
        base = predict(text)
        for name, result in variants(text, base).items():
            validate(text, result)
            if name not in meters:
                meters[name], changes[name] = scraber80.Metrics(audit.LABELS), Counter()
            meters[name].add(projected, result)
            changes[name].update(
                gained_tp=len((result - base) & gold), lost_tp=len((base - result) & gold),
                new_fp=len(result - base - gold), removed_fp=len(base - result - gold))
    return {"results": {k: {**summary(v), "changes": changes[k]} for k, v in meters.items()},
            "elapsed_s_including_metrics": perf_counter() - start}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATA)
    parser.add_argument("out", type=Path)
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    predict, _ = audit.load()
    import cpu90_context
    result = compare(rows_for(args.dataset), predict,
                     cpu90_context.variants if args.context else fields.variants)
    result["hashes"] = {p.name: scraber80.file_hash(p) for p in (
        DATA[args.dataset], Path(fields.__file__), Path(audit.__file__), Path(__file__),
        Path(cpu90_context.__file__))}
    audit.save(args.out, result)
    for k, r in result["results"].items():
        print(args.dataset, k, round(r["Q51"], 4), round(r["Q_active"], 4),
              r["TP"], r["FP"], r["FN"], r["empty_fp"], r["changes"])


if __name__ == "__main__":
    main()
