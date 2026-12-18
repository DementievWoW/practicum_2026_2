"""Post-hoc mixed-set candidate oracle, never used for inference or tuning."""

import hashlib
import json
from collections import Counter, defaultdict
from statistics import mean

import cycle_bert
import cycle_eval
import lexv2
import torch
import v3_run
import v4_markers
from scipy.optimize import linear_sum_assignment

BASE = cycle_eval.BASE
LABELS = set(v3_run.LABELS)


def match(gold, pool, typed=True, threshold=0.5):
    # One physical interval may have several labels but can explain only one entity.
    types = defaultdict(set)
    for a, b, k in sorted(pool):
        types[a, b].add(k)
    if not gold or not types:
        return {}
    bonus = len(gold) + 1
    scores = []
    for a, b, k in gold:
        row = []
        for (x, y), labels in types.items():
            iou = max(0, min(y, b) - max(x, a)) / (max(y, b) - min(x, a))
            row.append(
                bonus + iou
                if iou > 0 and iou >= threshold and (not typed or k in labels)
                else 0
            )
        scores.append(row)
    ii, jj = linear_sum_assignment(scores, maximize=True)
    return {
        int(i): scores[i][j] - bonus
        for i, j in zip(ii, jj, strict=True)
        if scores[i][j]
    }


def analyze(golds, pools):
    result = {}
    for mode, typed, threshold in [
        ("exact", True, 1),
        ("iou", True, 0.5),
        ("retype_exact", False, 1),
        ("retype_iou", False, 0.5),
        ("boundary", True, 0),
        ("both", False, 0),
    ]:
        counts = Counter()
        hits = Counter()
        overlap = Counter()
        for gold, pool in zip(golds, pools, strict=True):
            found = match(gold, pool, typed, threshold)
            for i, (_, _, label) in enumerate(gold):
                counts[label] += 1
                if i in found:
                    hits[label] += 1
                    overlap[label] += found[i] if threshold else 1
        result[mode] = {
            "matched": sum(hits.values()),
            "macro_recall": mean(hits[k] / n for k, n in counts.items()),
            "q_proxy": mean(2 * overlap[k] / (n + hits[k]) for k, n in counts.items()),
            "classes": {k: [counts[k], hits[k]] for k in sorted(counts)},
        }
    return result


def classify(span, pool):
    a, b, k = span
    if span in pool:
        return "exact"
    if any((x, y) == (a, b) for x, y, _ in pool):
        return "wrong_type"
    nearby = [label for x, y, label in pool if x < b and a < y]
    if k in nearby:
        return "boundary"
    return "both" if nearby else "missing"


def main():
    torch.set_num_threads(1)
    dest = BASE.parent / "oracle-union"
    dest.mkdir(exist_ok=True)
    raw = (BASE / "mixed.jsonl").read_bytes()
    rows = list(map(json.loads, raw.splitlines()))
    golds = [
        sorted(
            (e["start"], e["end"], e["type"])
            for e in r["entities"]
            if e["type"] in LABELS
        )
        for r in rows
    ]
    assert {k for g in golds for _, _, k in g} == LABELS
    sources = {}
    for name in (
        "rules",
        "rules3",
        "fast",
        "crf-51",
        "crf-70",
        "lex-51",
        "lex-70",
        "tiny2-51",
        "tiny2-70",
        "large-51",
        "hard",
        "sparse-42",
        "attention-42",
    ):
        if name == "hard":
            predict = cycle_bert.load(
                BASE.parent / "hard-c4/experiment/hard", 70, "tiny2"
            )
        elif name.endswith("-42"):
            predict = lexv2.load(name)
        else:
            predict = cycle_eval.get_model(name)
        sources[name] = [
            {s for s in predict(r["text"]) if s[2] in LABELS} for r in rows
        ]
        del predict
        print(name, sum(map(len, sources[name])), flush=True)
    sources["raw_rules"] = [
        set(v3_run.pool(r["text"])) | set(v4_markers.addresses(r["text"])) for r in rows
    ]
    sources["raw_rules"] = [
        {s for s in pool if s[2] in LABELS} for pool in sources["raw_rules"]
    ]

    def union(keys):
        return [set().union(*(sources[k][i] for k in keys)) for i in range(len(rows))]

    neural = set(sources) - {"rules", "rules3", "fast", "raw_rules", "crf-51", "crf-70"}
    groups = {
        "neural": neural,
        "all_outputs": set(sources) - {"raw_rules"},
        "cheap": {"raw_rules", "rules3", "fast", "crf-51", "crf-70"},
        "all": set(sources),
    }
    pools = {**sources, **{k: union(v) for k, v in groups.items()}}
    stats = {}
    for name, values in pools.items():
        stats[name] = analyze(golds, values)
        stats[name]["candidates"] = sum(map(len, values))
        stats[name]["unfiltered"] = cycle_eval.score(rows, values, LABELS)
        print(
            name,
            [
                stats[name][key]["matched"]
                for key in (
                    "exact",
                    "iou",
                    "retype_exact",
                    "retype_iou",
                    "boundary",
                    "both",
                )
            ],
            flush=True,
        )
    reasons = defaultdict(Counter)
    unique = Counter()
    details = []
    for i, gold in enumerate(golds):
        for span in gold:
            cause = classify(span, pools["all"][i])
            names = sorted(k for k in sources if span in sources[k][i])
            reasons[span[2]][cause] += 1
            if len(names) == 1:
                unique[names[0]] += 1
            details.append(
                {
                    "id": rows[i]["id"],
                    "span": span,
                    "reason": cause,
                    "exact_sources": names,
                }
            )
    output = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "documents": len(rows),
        "gold": len(details),
        "groups": {k: sorted(v) for k, v in groups.items()},
        "stats": stats,
        "causes": reasons,
        "exclusive": unique,
    }
    (dest / "metrics.json").write_text(json.dumps(output, ensure_ascii=False, indent=2))
    (dest / "cases.jsonl").write_text(
        "".join(json.dumps(d, ensure_ascii=False) + "\n" for d in details)
    )


if __name__ == "__main__":
    main()
