"""Replay the frozen 80k trainer's interval sampling, without training or emitting raw values."""

import json
from collections import Counter
from unittest.mock import patch

import scraber80 as trainer


def classify(a, b, gold, labels):
    hits = [e for e in gold if a < e["end"] and e["start"] < b]
    if not hits:
        return "outside"
    if len(hits) != 1:
        return "multiple"
    e = hits[0]
    x, y = e["start"], e["end"]
    if (a, b) == (x, y):
        if e["type"] in labels:
            raise ValueError("Official exact match labeled NONE")
        return "extra_exact"
    if e["type"] not in labels:
        return "extra_partial"
    if max(abs(x - a), abs(y - b)) <= 2:
        return "shift_2"
    return "other_overlap"


def main():
    import torch

    root = trainer.OUT / "80000"
    metadata = trainer.load(root / "model.pt").metadata
    foundation = trainer.Foundation()
    labels = set(foundation.labels)
    docs = trainer.Documents(
        trainer.STRICT,
        foundation.labels,
        foundation.all_labels,
        size=80000,
        expected=81959,
    )
    for k in ("selected_sha256", "sha256"):
        if docs.manifest[k] != metadata["inputs"]["train"][k]:
            raise ValueError("Wrong training split")
    ref = metadata["training"][0]
    cap = metadata["arguments"]["jitter_cap"]
    counts = {"natural": Counter(), "jitter": Counter()}
    positives = Counter()
    extras = Counter()
    found = Counter()
    totals = Counter()
    origins = Counter()
    queue = root / "none-review.jsonl"
    # Bypass feature encoding only. The original sampler still chooses every interval.
    with (
        trainer.STRICT.open("rb") as src,
        queue.with_suffix(".tmp").open("w") as stream,
        patch.object(
            trainer.s,
            "features",
            lambda text, interval, pool: (interval, pool.get(interval)),
        ),
        torch.inference_mode(),
    ):
        for offset in docs.offsets:
            src.seek(offset)
            row = json.loads(src.readline())
            gold = row["entities"]
            projected = trainer.project(row, labels, foundation.all_labels)
            extra = {
                (e["start"], e["end"]): e["type"]
                for e in gold
                if e["type"] not in labels
            }
            extras.update(extra.values())
            totals["empty70"] += not gold
            totals["empty51"] += not projected["entities"]
            candidates = []
            for ((a, b), votes), target in trainer.examples(projected, foundation, cap):
                if target != trainer.s.NONE:
                    positives[target] += 1
                    continue
                origin = "jitter" if votes is None else "natural"
                reason = classify(a, b, gold, labels)
                counts[origin][reason] += 1
                if reason == "extra_exact":
                    found[extra[a, b]] += 1
                if origin == "natural" and reason == "outside":
                    candidates.append([a, b, sorted(votes)])
                    origins.update(votes or ["untyped"])
            if candidates:
                totals["review_documents"] += 1
                stream.write(
                    json.dumps(
                        {"id": row["id"], "candidates": candidates}, ensure_ascii=False
                    )
                    + "\n"
                )
    expected = Counter(ref["class_counts"])
    none = expected.pop(trainer.s.NONE)
    if positives != expected or sum(c.total() for c in counts.values()) != none:
        raise ValueError("Audit does not reproduce original training counts")
    queue.with_suffix(".tmp").replace(queue)
    report = {
        "documents": len(docs),
        "selected_sha256": docs.manifest["selected_sha256"],
        "jitter_cap": cap,
        "positive": positives.total(),
        "none": none,
        "counts": counts,
        "totals": totals,
        "extra_labels": extras,
        "extra_exact": found,
        "outside_votes": origins,
    }
    (root / "none-audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2)
    )
    print(none, counts, totals, origins.most_common(6))


if __name__ == "__main__":
    main()
