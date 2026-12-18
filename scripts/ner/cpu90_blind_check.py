"""Compare the two independent annotation batches and replay frozen text outputs."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path

import cpu90_audit as audit
from cpu90_external_run import sha
from cpu90_external_score import ARMS, evaluate, normalize, records

BASE = audit.BASE / "cpu90-16"
SECOND = audit.BASE / "cpu90-18"


def spans(row):
    return {(e["start"], e["end"], e["type"]) for e in row["entities"]}


def annotations():
    sol = json.loads((BASE / "sol-unseen-index.json").read_text())
    luna = json.loads((SECOND / "blind-index.json").read_text())
    if not set(sol.values()).isdisjoint(luna.values()):
        raise ValueError("Annotation panels overlap")
    combined = {}
    for mapping, file in [(sol, BASE/"sol-unseen-second-annotation.jsonl"),
                          (luna, SECOND/"blind-annotations.jsonl")]:
        for row in records(file):
            key = row["id"]
            original = mapping[key]
            if original in combined:
                raise ValueError("Repeated document")
            combined[original] = row
    if len(combined) != len(sol)+len(luna):
        raise ValueError("Missing second annotations")
    return combined


def compare(rows, alternate):
    counts, differences = Counter(), []
    if set(alternate) != {r["id"] for r in rows}:
        raise ValueError("Different selections")
    for row in rows:
        other = alternate[row["id"]]
        a, b = spans(row), spans(other)
        if any(not 0 <= i < j <= len(row["text"]) for i, j, _ in b):
            raise ValueError("Annotation outside text")
        counts.update(documents=1, matching_documents=int(a == b), gold=len(a),
                      independent=len(b), exact_matches=len(a & b))
        if a != b:
            differences.append({"document": row["id"], "review_id": other["id"],
                                "gold_only": sorted(a-b), "second_only": sorted(b-a)})
    return {"counts": counts, "disagreements": differences}


def replay(work):
    rows = list(records(BASE/"unseen.jsonl"))
    report = json.loads((BASE/"unseen-09-10.json").read_text())
    meta = json.loads((work/"manifest.json").read_text())
    if sha(BASE/"unseen.jsonl") != meta["datasets"][0]["sha256"] or sha(
            work/"input/text_input.jsonl") != meta["inputs_sha256"]:
        raise ValueError("Replay input does not match")
    for name in ARMS:
        if (report["arms"][name]["image_id"] != meta["arms"][name]["image"]
                or sha(work/name/"text_pred.jsonl") != meta["arms"][name]["sha256"]):
            raise ValueError("Different image or predictions")
    alternate = annotations()
    results = compare(rows, alternate)
    results["run"] = meta
    results["annotation_sha256"] = sha(SECOND/"blind-annotations.jsonl")
    # Keep the original reading in the audit. Correct one invalid label for sensitivity only.
    secondary = deepcopy(alternate)
    for r in secondary.values():
        for e in r["entities"]:
            if e["type"] == "КАРТА_ПAN":
                e["type"] = "КАРТА_PAN"
            if e["type"] not in audit.LABELS:
                raise ValueError("Invalid secondary label")
    known = {(e["type"], normalize(r["text"][e["start"]:e["end"]]))
             for r in records(audit.BASE/"c200/train.jsonl") for e in r["entities"]}
    results["training_sha256"] = sha(audit.BASE/"c200/train.jsonl")
    values, gains = defaultdict(Counter), Counter()
    neg = {k: Counter() for k in ARMS}
    changed_negatives = gained_rows = 0
    original_view, independent_view = [], []
    answers = [records(work/name/"text_pred.jsonl") for name in ARMS]
    for i, (row, inp, *pair) in enumerate(zip(rows, records(work/"input/text_input.jsonl"),
                                              *answers, strict=True), 1):
        if inp != {"text": row["text"], "id": str(i)} or any(p["id"] != str(i) for p in pair):
            raise ValueError("Invalid replay order")
        answer = [p["entities"] for p in pair]
        original_view.append((row, answer))
        independent_view.append((dict(row, entities=secondary[row["id"]]["entities"]), answer))
        truth, left, right = map(spans, [row, *pair])
        if not truth:
            changed_negatives += left != right
            for name, pred in zip(ARMS, (left, right)):
                neg[name].update(k for _, _, k in pred)
        for a, b, k in truth:
            bucket = "seen" if (k, normalize(row["text"][a:b])) in known else "novel"
            l, r = (a, b, k) in left, (a, b, k) in right
            values[bucket].update(mentions=1, baseline=int(l), candidate=int(r),
                                  gained=int(r and not l), lost=int(l and not r))
        if (right-left) & truth:
            gains[row["family"]] += len((right-left) & truth)
            gained_rows += 1
    results.update(normalized_typed_values=values, exact_gains_by_family=gains,
                   docs_with_exact_gains=gained_rows, changed_negatives=changed_negatives,
                   negative_predictions_by_class=neg)
    for key, view in (("primary", original_view), ("secondary_label_typo_fixed", independent_view)):
        ev = evaluate("unseen", view, False)
        results[key] = {name: {metric: ev[name][metric] for metric in
                                ("macro_q", "exact_tp", "exact_micro_f1")} for name in ARMS}
        if key == "primary":
            for name in ARMS:
                if abs(ev[name]["macro_q"] - report["arms"][name]["text"]["Q_active"]) > 1e-10:
                    raise ValueError("Text replay differs from full run")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    audit.save(args.report, replay(args.work))
