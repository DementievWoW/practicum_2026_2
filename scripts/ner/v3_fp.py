"""Post-hoc false positive audit of the frozen synthetic V3 benchmark."""

from collections import Counter, defaultdict

import torch
from v3_run import (
    BASE,
    OUT,
    inputs,
    intervals,
    load,
    pool,
    read,
    read_rows,
    sha,
    v3_gpu,
    weighted,
    write,
)


def category(span, gold):
    a, b, label = span
    overlaps = [
        (max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x)), k)
        for x, y, k in gold
        if a < y and b > x
    ]
    same = max((iou for iou, k in overlaps if k == label), default=0)
    if same:
        return "boundary_ge_half" if same >= 0.5 else "boundary_lt_half"
    if overlaps:
        return "wrong_type:" + max(overlaps)[1]
    return "outside" if gold else "empty"


def main():
    torch.set_num_threads(1)
    path = BASE / "v3-blind/blind.jsonl"
    assert sha(path) == read(path.with_name("manifest.json"))["sha256"]
    assert inputs() == read(OUT / "freeze.json")
    rows = read_rows(path)
    errors = []
    correct = defaultdict(Counter)
    for seed in v3_gpu.SEEDS:
        crf, _, nets = load(seed)
        cfg = read(OUT / f"v3-{seed}.json")
        ref = read(OUT / f"blind-{seed}.json")
        for i, row in enumerate(rows):
            text = row["text"]
            gold = {(e["start"], e["end"], e["type"]) for e in row["entities"]}
            for name, net in [("fast", None), ("full", nets["mixed"][0])]:
                cs = pool(text, crf, net)
                scores = weighted(cfg[name], cs)
                pred = intervals(scores, cfg[name]["threshold"])
                for a, b, k in sorted(pred):
                    f = cs[a, b, k]
                    source = "+".join(
                        s
                        for s in ("old_ok", "field_ok", "lex_ok", "crf", "net")
                        if f.get(s)
                    )
                    if (a, b, k) in gold:
                        correct[name][source] += 1
                        continue
                    errors.append(
                        {
                            "seed": seed,
                            "route": name,
                            "row": i,
                            "start": a,
                            "end": b,
                            "label": k,
                            "reason": category((a, b, k), gold),
                            "family": row.get("family"),
                            "sources": source,
                            "rules": [s[7:] for s in f if s.startswith("origin:")],
                            "score": scores[a, b, k],
                        }
                    )
        for name in ("fast", "full"):
            counts = Counter(
                e["label"] for e in errors if e["seed"] == seed and e["route"] == name
            )
            assert counts == Counter(
                {k: p - t for k, (_, p, t) in ref[name]["counts_gold_pred_tp"].items()}
            )
    summary = {}
    for name in ("fast", "full"):
        subset = [e for e in errors if e["route"] == name]
        groups = defaultdict(list)
        for e in subset:
            groups[e["row"], e["start"], e["end"], e["label"]].append(e)
        summary[name] = {
            k: Counter(e[k] for e in subset)
            for k in ("sources", "reason", "family", "label")
        }
        summary[name]["seeds_per_error"] = Counter(map(len, groups.values()))
        summary[name]["correct_by_source"] = correct[name]
        summary[name]["by_length"] = Counter(
            min(5, e["end"] - e["start"]) for e in subset
        )
    write(OUT / "fp.json", {"pooled": summary, "errors": errors})


if __name__ == "__main__":
    main()
