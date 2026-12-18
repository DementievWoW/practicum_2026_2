"""Post-hoc diagnostics, not a new holdout. Run with the V3 checkpoints."""

from collections import Counter

import torch
from v3_run import (
    BASE,
    LABELS,
    OUT,
    inputs,
    intervals,
    load,
    metrics,
    pool,
    read,
    read_rows,
    v3_gpu,
    weighted,
    write,
)
from v4_markers import adjust


def main():
    torch.set_num_threads(1)
    assert inputs() == read(OUT / "freeze.json")
    rows = read_rows(BASE / "v3-blind/blind.jsonl")
    results = {}
    review = [
        {
            "id": i + 1,
            "text": r["text"],
            "gold": sorted((e["start"], e["end"], e["type"]) for e in r["entities"]),
            "runs": {},
        }
        for i, r in enumerate(rows)
    ]
    for seed in v3_gpu.SEEDS:
        crf, _, nets = load(seed)
        for mode, net in [("fast", None), ("full", nets["mixed"][0])]:
            cfg = read(OUT / f"v3-{seed}.json")[mode]
            threshold = cfg["threshold"]
            variants = {"v3": [], "markers": [], "context": [], "v4": []}
            bins = Counter()
            for r, doc in zip(rows, review, strict=True):
                text = r["text"]
                cs = pool(text, crf, net)
                scores = weighted(cfg, cs)
                gold = {(e["start"], e["end"], e["type"]) for e in r["entities"]}
                baseline = intervals(scores, threshold)
                for span in baseline:
                    bins[
                        f"{int(scores[span] * 10)}:{'tp' if span in gold else 'fp'}"
                    ] += 1
                variants["v3"].append(baseline)

                def save(version, pred, weights, doc=doc, mode=mode, seed=seed):
                    doc["runs"][f"{version}-{mode}-{seed}"] = [
                        (*s, round(weights[s], 5)) for s in sorted(pred)
                    ]

                save("v3", baseline, scores)
                for name, floor, checks in [
                    ("markers", 0, False),
                    ("context", 0, True),
                    ("v4", 0.5, True),
                ]:
                    adjusted = adjust(text, cs, scores, threshold, floor, checks)
                    variants[name].append(intervals(adjusted, threshold))
                    if name == "v4":
                        save(name, variants[name][-1], adjusted)
            rec = {
                name: metrics(rows, preds, LABELS) for name, preds in variants.items()
            }
            assert (
                rec["v3"]["counts_gold_pred_tp"]
                == read(OUT / f"blind-{seed}.json")[mode]["counts_gold_pred_tp"]
            )
            results[f"{mode}-{seed}"] = {**rec, "score_bins": bins}
            for name, m in rec.items():
                print(
                    mode,
                    seed,
                    name,
                    round(m["q_supported"], 4),
                    m["empty_fp"],
                    sum(p - t for _, p, t in m["counts_gold_pred_tp"].values()),
                    sum(t for _, _, t in m["counts_gold_pred_tp"].values()),
                )
    dest = BASE / "v4-results"
    dest.mkdir(exist_ok=True)
    write(dest / "diagnostic.json", results)
    from v4_review import export

    export(review, dest)


if __name__ == "__main__":
    main()
