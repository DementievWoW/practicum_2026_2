"""Measure a neural precision filter against the frozen CPU pipeline."""
import argparse
import os
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

import cpu90_audit as audit
import cpu90_precision as precision
import cpu90_public as public
import cpu90_runtime as runtime
import cpu90_shift as shift
import cpu90_text as texts
import pii_rules
import scraber80
import v6_restore


def data(name):
    if name == "fresh":
        import cpu90_fresh
        return list(cpu90_fresh.generate())
    if name == "shift":
        return list(shift.generate())
    if name == "public":
        labels = public.rows(public.PUBLIC/"labels/text_labels.jsonl")
        return [dict(row, entities=labels[key]["entities"]) for key, row in
                public.rows(public.PUBLIC/"input/text_input.jsonl").items()]
    return texts.rows_for(name)


def variants(text, base):
    rules = v6_restore.rules3(text, list(pii_rules.scan(text)))
    clean = precision.refine(text, base, rules)
    if args.prose:
        import cpu90_prose
        previous = runtime.publish(text, clean)
        return {"first": previous, "precision": cpu90_prose.extend(text, previous)}
    return {"first": runtime.publish(text, base), "precision": runtime.publish(text, clean)}


@torch.inference_mode()
def run(name):
    rows = data(name)
    result = texts.compare(rows, predict, variants)["results"]
    print(name, [(k, round(m["Q_active"], 5), m["TP"], m["FP"], m["empty_fp"])
                 for k, m in result.items()], flush=True)
    return name, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prose", action="store_true")
    args = parser.parse_args()
    predict, _ = audit.load()
    names = ["cycle-dev", "hard", "public", "shift", *[n for n in texts.DATA if n not in ("cycle-dev", "hard")]]
    if args.prose:
        names.append("fresh")
    with ProcessPoolExecutor(min(len(names), len(os.sched_getaffinity(0))),
                             mp_context=mp.get_context("fork")) as workers:
        reports = dict(workers.map(run, names))
    source = Path(__file__).with_name("cpu90_prose.py") if args.prose else Path(precision.__file__)
    audit.save(args.out, {"results": reports, "sha256": scraber80.file_hash(source)})
