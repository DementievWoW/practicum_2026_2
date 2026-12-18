"""Reproduce the 2026-12-18 blind Luna sample and count exact (start, end, type) matches."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re

from cpu90_context_pilot import OUT, TRAIN, panel
from cpu90_external_overlap import digest, open_data, rows
from dual_label import LABELS, decode

BASE = TRAIN.parents[1]
UNSEEN = BASE / "cpu90-16/unseen.jsonl"
LAST = BASE / "cpu90-18"
PILOT = OUT / "pilot.jsonl"
SEED = 920261218
FOCUS = [f"unseen-{n:04d}" for n in (109, 310, 344, 262, 312)]


def selection():
    rng = random.Random(SEED)
    unseen = {r["id"]: r for r in rows(UNSEEN)}
    controls = rng.sample(sorted(set(unseen)-set(FOCUS)), 40)
    index = {}
    docs = dict(unseen)

    def pack(worker, ids):
        group = ids.copy()
        rng.shuffle(group)
        index.update({f"{worker:02d}-{j:02d}": key for j, key in enumerate(group)})

    for k in range(4):
        pack(k+1, FOCUS + controls[10*k:10*k+10])
    with open_data(TRAIN, "rb") as stream:
        chosen = rng.sample(range(sum(1 for _ in stream)), 160)
    wanted = set(chosen)
    with open_data(TRAIN, "rb") as stream:
        selected = {i: json.loads(line) for i, line in enumerate(stream) if i in wanted}
    docs.update({r["id"]: r for r in selected.values()})
    for k in range(8):
        ids = [selected[i]["id"] for i in chosen[20*k:20*k+20]]
        pack(k+5, ids)
        pack(k+13, ids)
    if index != json.loads((OUT / "index.json").read_text()):
        raise ValueError("Sample or source order changed")
    pilot = list(rows(PILOT))
    manifest = json.loads((OUT / "pilot-manifest.json").read_text())
    if panel(pilot, None) != manifest["panel_index"] or digest(PILOT) != manifest["sha256"]:
        raise ValueError("Pilot changed")
    index.update(manifest["panel_index"])
    docs.update({r["id"]: r for r in pilot})
    return index, docs


def unique_pairs(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("Duplicate JSON key")
    return result


def import_replies(stage, index, docs):
    """Check packet completeness and freeze literal replies to synthetic texts only."""
    result = {}
    for worker in range(1, 25):
        prefix = f"{worker:02d}"
        packet = {k: docs[v]["text"] for k, v in index.items() if k.startswith(prefix+"-")}
        if json.loads((stage / f"{prefix}.json").read_text(), object_pairs_hook=unique_pairs) != packet:
            raise ValueError(f"Packet changed for {prefix}")
        response = json.loads((stage / f"{prefix}.out").read_text(), object_pairs_hook=unique_pairs)
        if response.keys() != packet.keys():
            raise ValueError(f"Missing or extra response for {prefix}")
        result.update(response)
    return result


def offsets(text, response):
    """Only infer a missing occurrence when other, unambiguous spans rule out every alternative."""
    fixed, pending = [], []
    for label, value, *nth in response:
        item = [LABELS.index(label)+1, value, *nth]
        if len(item) == 2 and text.find(value) != text.rfind(value):
            pending.append(item)
        else:
            fixed.append(item)
    occupied = decode(text, fixed)
    for code, value in pending:
        starts = [m.start() for m in re.finditer("(?="+re.escape(value)+")", text)]
        choices = [n for n, i in enumerate(starts, 1)
                   if all(i >= e["end"] or i+len(value) <= e["start"] for e in occupied)]
        if len(choices) != 1:
            raise ValueError("Unresolved repeated value")
        fixed.append([code, value, choices[0]])
    return decode(text, fixed), len(pending)


def spans(entities):
    return {(e["start"], e["end"], e["type"]) for e in entities}


def tally(stats, gold, second):
    stats.update(documents=1, exact_documents=int(gold == second), gold=len(gold),
                 returned=len(second), exact_spans=len(gold & second),
                 empty=int(not gold), empty_fires=int(not gold and bool(second)))


def previous(unseen):
    mapping = json.loads((LAST / "blind-index.json").read_text())
    counts, diffs = Counter(), []
    for review in rows(LAST / "blind-annotations.jsonl"):
        key = mapping[review["id"]]
        a, b = spans(unseen[key]["entities"]), spans(review["entities"])
        tally(counts, a, b)
        if a != b:
            diffs.append(key)
    if sorted(diffs) != sorted(FOCUS) or len(set(mapping.values())) != counts["documents"]:
        raise ValueError("Different first round")
    return counts


def audit(index, docs, responses):
    if responses.keys() != index.keys():
        raise ValueError("Incomplete panel")
    totals, differences, inferred = defaultdict(Counter), [], []
    train = defaultdict(list)
    for k, doc in sorted(index.items()):
        r = docs[doc]
        worker = int(k[:2])
        if worker <= 4:
            group = "targeted" if doc in FOCUS else "controls"
        elif worker <= 20:
            group = "train_a" if worker <= 12 else "train_b"
        else:
            group = "pilot"
        gold = {s for s in spans(r["entities"]) if s[2] in LABELS}
        answer, auto = offsets(r["text"], responses[k])
        got = spans(answer)
        if auto:
            inferred.append(k)
        tally(totals[group], gold, got)
        if group.startswith("train"):
            train[doc].append((gold, got))
        if gold != got:
            differences.append(dict(group=group, review=k, doc=doc, gold_only=sorted(gold-got),
                                    review_only=sorted(got-gold)))
    paired, agreement, labels = Counter(), Counter(), Counter()
    for doc, ((gold, a), (_, b)) in train.items():
        labels.update(k for _, _, k in gold)
        tally(agreement, a, b)
        if a == b == gold:
            paired["both_match"] += 1
        elif a == b:
            paired["same_disagreement"] += 1
        elif gold in (a, b):
            paired["one_matches"] += 1
        else:
            paired["both_differ_distinctly"] += 1
    return dict(seed=SEED, hashes={f.name: digest(f) for f in (TRAIN, UNSEEN, PILOT)},
                previous_luna=previous(docs), groups=totals, paired_train=paired,
                between_train_readers=agreement, train_sample_classes=labels,
                automatic_occurrences=inferred, differences=differences)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--import-stage", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index, docs = selection()
    if args.import_stage:
        replies = import_replies(args.import_stage, index, docs)
        with (args.out / "replies.json").open("x", encoding="utf-8") as file:
            print(json.dumps(replies, ensure_ascii=False, indent=2, sort_keys=True), file=file)
    else:
        replies = json.loads((OUT / "replies.json").read_text(), object_pairs_hook=unique_pairs)
    result = audit(index, docs, replies)
    with (args.out / "blind-report.json").open("x", encoding="utf-8") as file:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), file=file)
