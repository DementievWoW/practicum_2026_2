"""Reproduce the 20 blind Sol low annotations on the previously adjudicated panel."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from cpu90_luna_audit import unique_pairs, offsets, spans, tally
from cpu90_external_overlap import rows, digest

PANEL = Path(__file__).resolve().parents[2] / "experiments/ner/ml_scraber/cpu90-20"
OUT = PANEL.parent / "cpu90-21"
HASHES = {
    "reviewed.jsonl": "c452ab05437942334f86aa454b210faacbf20f7eb79e840dd918ae7f74c2b21c",
    "hold.jsonl": "0a60323ff49378f8ad5e492599fc203febdfb5f679703d5d18ca69529e2530ad",
    "hold-blind.json": "4fed179beb98409fdd3b4ebdb457ea0ac09f238f303705d984332419a0e0b436",
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)


def save(path, data):
    with path.open("x", encoding="utf-8") as f:
        print(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True), file=f)


def collect(stage, panel):
    result = {}
    for i in range(20):
        expected = {f"{j:03d}": panel[j]["text"] for j in range(12*i,12*(i+1))}
        if load(stage / f"{i+1:02d}.json") != expected:
            raise ValueError(f"Input mismatch in batch {i+1}")
        answer = load(stage / f"{i+1:02d}.out")
        if answer.keys() != expected.keys() or result.keys() & answer.keys():
            raise ValueError(f"Invalid response IDs in batch {i+1}")
        result.update(answer)
    return result


def compare(order, reference, answers):
    stats = Counter()
    changes = []
    for i, row in enumerate(order):
        key = f"{i:03d}"
        gold = reference[key]
        found = answers[key]
        tally(stats, gold, found)
        if gold != found:
            changes.append(dict(id=row["id"], key=key, missing=sorted(gold-found),
                                extra=sorted(found-gold)))
    return {**stats, "exact_micro_f1": 2*stats["exact_spans"]/(stats["gold"]+stats["returned"]),
            "differences": changes}


def audit(stage, out):
    if any(digest(PANEL/name) != sha for name,sha in HASHES.items()):
        raise ValueError("Frozen reference changed")
    panel = list(rows(PANEL/"reviewed.jsonl"))
    original = list(rows(PANEL/"hold.jsonl"))
    if len(panel) != 240 or len({r["id"] for r in panel}) != 240:
        raise ValueError("Unexpected panel size or duplicate ID")
    if any((a["id"],a["text"]) != (b["id"],b["text"]) for a,b in zip(panel,original,strict=True)):
        raise ValueError("Document mismatch between references")
    random.Random(2090).shuffle(panel)
    random.Random(2090).shuffle(original)
    expected = {f"{i:03d}" for i in range(len(panel))}
    sol = collect(stage,panel) if stage else load(OUT/"sol-low.json")
    luna = load(PANEL/"hold-blind.json")
    refs = {f"{i:03d}": spans(r["entities"]) for i,r in enumerate(panel)}
    raw = {f"{i:03d}": spans(r["entities"]) for i,r in enumerate(original)}
    answers = {}
    inferred = Counter()
    for model, replies in (("sol",sol), ("luna",luna)):
        if replies.keys() != expected:
            raise ValueError("Missing or extra response")
        answers[model] = {}
        for key in sorted(expected):
            entities,n = offsets(panel[int(key)]["text"], replies[key])
            answers[model][key] = spans(entities)
            inferred[model] += n
    if stage:
        save(out/"sol-low.json",sol)
    report = dict(model="gpt-6.2-sol", reasoning_effort="low", batches=20, batch_size=12,
                  seed=2090, hashes=HASHES, inferred_occurrences=inferred,
                  sol_sha256=digest((out if stage else OUT)/"sol-low.json"),
                  sol_vs_reviewed=compare(panel,refs,answers["sol"]),
                  luna_vs_reviewed=compare(panel,refs,answers["luna"]),
                  sol_vs_original=compare(panel,raw,answers["sol"]),
                  sol_vs_luna=compare(panel,answers["luna"],answers["sol"]))
    save(out/"comparison.json",report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--stage",type=Path)
    args = p.parse_args()
    audit(args.stage,args.out)
