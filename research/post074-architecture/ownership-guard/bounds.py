"""Audit the fixed candidate pool. This diagnostic can see labels, unlike a solver."""
from collections import Counter, defaultdict
from functools import reduce
from hashlib import sha256
from pathlib import Path
import json
from operator import and_


HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "ownership-cycle/luna/results.json"
REFERENCE_SHA = "b31b6ef1aa5a43f3091c29bc4e4f1ba2a39ef2be62e4780a0bf63dc7e92f3bf3"


def link(record):
    kind, label, value = record
    return kind, tuple(label), tuple(value)


def conflict(one, two):
    return any(
        x < right and left < r and y < bottom and top < b
        for x, y, r, b in one[1:] for left, top, right, bottom in two[1:]
    )


def bounds():
    raw = REFERENCE.read_bytes()
    assert sha256(raw).hexdigest() == REFERENCE_SHA
    classes = defaultdict(list)
    for group, pages in json.loads(raw)["pages"].items():
        for page in pages:
            classes[page["input_sha256"]].append((group, page))

    counts = Counter()
    losses = []
    for cluster in classes.values():
        group, first = cluster[0]
        weight = len(cluster)
        assert all(g == group and sorted(p["words"]) == sorted(first["words"])
                   and p["outputs"] == first["outputs"] for g, p in cluster)
        base = Counter(map(link, first["outputs"]["46a"]))
        outputs = Counter(map(link, first["outputs"]["base_shared"]))
        assert not base - outputs
        additions = outputs - base
        gold = [Counter(map(link, p["gold"])) for g, p in cluster]
        # Any extra prediction must be still unmatched in every truth for this X.
        residual = reduce(and_, (truth - base for truth in gold))
        free = Counter({p: n for p, n in residual.items()
                        if not any(conflict(p, b) for b in base)})
        permitted = free & additions
        assert permitted == (residual & additions)
        assert all(n == 1 and not any(p != q and conflict(p, q) for q in free)
                   for p, n in free.items())
        counts.update({
            "observations": 1, "annotations": weight,
            "gold": sum(sum(t.values()) for t in gold),
            "base_tp": sum(sum((base & t).values()) for t in gold),
            "base_fp": sum(sum((base - t).values()) for t in gold),
            "common_remaining": weight * sum(residual.values()),
            "free_remaining": weight * sum(free.values()),
            "possible_in_pool": weight * sum(permitted.values()),
        })
        if residual != permitted:
            losses.append({"group": group, "key": first["key"],
                           "occupied_by_base": sorted((residual - free).elements()),
                           "absent_from_pool": sorted((free - permitted).elements())})
    return {"reference": REFERENCE_SHA, "counts": counts, "exceptions": losses}


if __name__ == "__main__":
    print(json.dumps(bounds(), sort_keys=True, indent=2, ensure_ascii=False))
