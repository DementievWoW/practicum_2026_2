"""Descriptive paired uncertainty on seen C200 and synthetic E7. No validation claim."""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import cpu90_audit as audit
import cpu90_context as context
import cpu90_images as images
import cpu90_text as texts
import scraber80
import v3_ocr as geometry


ARMS = ("v6", "guarded")
ITERATIONS = 10000
SEED = 42


def counts(truth, predicted, similarity):
    totals = defaultdict(lambda: [0, 0, 0, 0.0])
    geometry._score(totals, truth, predicted, similarity, 0.5)
    result = np.zeros((len(audit.LABELS), 2))
    for label, (gold, pred, _, iou_sum) in totals.items():
        result[audit.LABELS.index(label)] = (2 * iou_sum, gold + pred)
    return result


def text_counts(predict):
    rows = []
    for row in texts.rows_for("c200-blind"):
        truth = [(k, (a, b)) for a, b, k in audit.c200.gold(row, audit.LABELS)]
        text = row["text"]
        base = predict(text)
        counts_by_arm = [counts(truth, [(k, (a, b)) for a, b, k in pred], images.text_iou)
                         for pred in (base, context.extend(text, base))]
        rows.append((row["id"], row["family_id"], np.array(counts_by_arm)))
    return rows


def image_counts(pages, predict):
    rows = []
    for page, cache in pages:
        ocr = cache["arms"]["rus+eng"]
        text = ocr["text"]
        base = predict(text)
        counts_by_arm = [counts(cache["gold_lines"], list(images.by_line(text, ocr["boxes"], pred)),
                                geometry._iou) for pred in (base, context.extend(text, base))]
        # Keep both render qualities together. For families merge all values and layouts.
        family = re.sub(r"(?:-[01])?-\d+$", "", page["id"])
        rows.append((page["id"], family, np.array(counts_by_arm)))
    return rows


def aggregate(rows, index):
    groups = {}
    for row in rows:
        key = row[index]
        if key not in groups:
            groups[key] = np.zeros_like(row[2])
        groups[key] += row[2]
    return np.stack(list(groups.values()))


def macro(data):
    numerator, denominator = data[..., 0], data[..., 1]
    active = denominator > 0
    q = np.divide(numerator, denominator, where=active, out=np.zeros_like(numerator))
    # A replicate entirely without gold or predictions is undefined.
    n = active.sum(axis=-1)
    return q.sum(axis=-1) / np.where(n, n, np.nan)


def draws(groups, rng):
    n = len(groups)
    flat = groups.reshape(n, -1)
    results = []
    for start in range(0, ITERATIONS, 250):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(250, ITERATIONS - start))
        totals = (weights @ flat).reshape(-1, *groups.shape[1:])
        results.append(macro(totals))
    return np.concatenate(results)


def compare(text, image, index):
    rng = np.random.default_rng(SEED)
    t, i = aggregate(text, index), aggregate(image, index)
    qt, qi = macro(t.sum(axis=0)), macro(i.sum(axis=0))
    score = 0.7 * qt + 0.3 * qi
    sample = 0.7 * draws(t, rng) + 0.3 * draws(i, rng)
    valid = sample[np.isfinite(sample).all(axis=1)]
    delta = valid[:, 1] - valid[:, 0]
    return {"text_groups": len(t), "image_groups": len(i), "valid": len(valid),
            "arms": {name: {"text": qt[j], "image": qi[j], "score": score[j],
                             "percentiles_2.5_97.5": np.quantile(valid[:, j], [.025, .975]).tolist(),
                             "share_at_least_90": float(np.mean(valid[:, j] >= .9))}
                     for j, name in enumerate(ARMS)},
            "delta_percentiles": np.quantile(delta, [.025, .975]).tolist(),
            "share_better": float(np.mean(delta > 0))}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    predict, _ = audit.load()
    text, image = text_counts(predict), image_counts(images.read_pages(args.cache), predict)
    result = {"iterations": ITERATIONS, "seed": SEED, "seen_diagnostic": True,
              "ocr": "rus+eng", "document": compare(text, image, 0),
              "family": compare(text, image, 1), "sha256": scraber80.file_hash(Path(__file__))}
    audit.save(args.out, result)
    print(result)


if __name__ == "__main__":
    main()
