"""Check a frozen independent panel against training, controls and blind second readings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from cpu90_diversity import fingerprint
from cpu90_external_overlap import rows, norm, digest, CONTROLS, BASE, ROOT
from cpu90_luna_audit import unique_pairs, offsets, spans, tally
from cpu90_rehearsal import OUT, PRIOR, TRAIN

SHA = "0a60323ff49378f8ad5e492599fc203febdfb5f679703d5d18ca69529e2530ad"
GENERATOR = "1397121f2f3b10edeeb8dff98944b5b0d6be96095b55ba83684f4769c2c9d629"


def validate(stage, out):
    if digest(OUT/"hold.jsonl") != SHA or digest(OUT/"hold.py") != GENERATOR:
        raise ValueError("Panel or source changed")
    panel = list(rows(OUT/"hold.jsonl"))
    keys = {norm(r["text"]) for r in panel}
    if len(keys) != 240:
        raise ValueError("Duplicate or missing document")
    order = panel.copy()
    random.Random(2090).shuffle(order)
    stats, replies, mismatches = Counter(), {}, []
    for i in range(20):
        expected = {f"{j:03d}": order[j]["text"] for j in range(12*i,12*(i+1))}
        if stage:
            check = json.loads((stage/f"{i+1:02d}.json").read_text(), object_pairs_hook=unique_pairs)
            ans = json.loads((stage/f"{i+1:02d}.out").read_text(), object_pairs_hook=unique_pairs)
            if expected != check or ans.keys() != expected.keys():
                raise ValueError(i)
        else:
            saved = json.loads((OUT/"hold-blind.json").read_text(), object_pairs_hook=unique_pairs)
            ans = {k:saved[k] for k in expected}
        replies.update(ans)
        for k,t in expected.items():
            r = order[int(k)]
            try:
                second, count = offsets(t, ans[k])
            except (ValueError,TypeError) as exc:
                raise ValueError((i+1,k,ans[k])) from exc
            a,b = spans(r["entities"]), spans(second)
            stats["inferred"] += count
            tally(stats,a,b)
            if a != b:
                mismatches.append(dict(id=r["id"], key=k, only_gold=sorted(a-b), only_blind=sorted(b-a)))
    checks = [TRAIN, *(BASE/f for f in CONTROLS), ROOT/"extracted/example_dataset/public/input/text_input.jsonl",
              PRIOR/"pilot.jsonl", OUT/"additional.jsonl"]
    overlap = {str(f.relative_to(ROOT)):sum(norm(r["text"]) in keys for r in rows(f)) for f in checks}
    masks = {fingerprint(r)[1] for r in panel if r["entities"]}
    extra = sum(fingerprint(r)[1] in masks for f in checks[-2:] for r in rows(f) if r["entities"])
    if any(overlap.values()) or extra:
        raise ValueError("Panel collision")
    if stage:
        with (out/"hold-blind.json").open("x") as f:
            print(json.dumps(replies,ensure_ascii=False,indent=2),file=f)
    results = dict(generated_jsonl_sha256=SHA, generator_sha256=GENERATOR, seed=2090,
                   families=len({r["family"] for r in panel}), overlap=overlap,
                   new_training_positive_template_hits=extra, blind_counts=dict(stats),
                   exact_f1=2*stats["exact_spans"]/(stats["gold"]+stats["returned"]),
                   difference_count=len(mismatches), differences=mismatches)
    with (out/"hold-manifest.json").open("x") as f:
        print(json.dumps(results,ensure_ascii=False,indent=2),file=f)
    print(stats,results["exact_f1"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--stage",type=Path)
    args = p.parse_args()
    validate(args.stage,args.out)
