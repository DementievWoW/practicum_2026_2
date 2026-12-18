"""ECON-04: fit-only WoE logistic candidate arbitration from the frozen cache."""

import argparse
import json
import math
from bisect import bisect_right
from collections import Counter

import econ03

REPORT = econ03.OUT / "04.json"
FEATURES = ("source_mask", "type", "length_bucket")


def candidate_features(row):
    """Return unique typed spans and categorical features, without reading gold."""
    masks = {}
    for i, source in enumerate(econ03.SOURCES):
        for item in row["predictions"][source]:
            span = tuple(item)
            masks[span] = masks.get(span, 0) | (1 << i)
    return {
        span: (str(mask), span[2], str(min(8, (span[1] - span[0]).bit_length())))
        for span, mask in sorted(masks.items())
    }


def fit_model(rows, alpha=0.5):
    """Fit smoothed log P(category|positive)/P(category|negative), then logit."""
    from sklearn.linear_model import LogisticRegression

    features, targets = [], []
    for row in rows:
        if row["split"] != "fit":
            continue
        gold = {tuple(span) for span in row["gold"]}
        for span, values in candidate_features(row).items():
            features.append(values)
            targets.append(int(span in gold))
    if set(targets) != {0, 1} or alpha <= 0:
        raise ValueError("Fit requires both binary classes and positive smoothing")
    totals = Counter(targets)
    tables = []
    for column in range(len(FEATURES)):
        counts = {target: Counter(values[column] for values, y in zip(features, targets) if y == target)
                  for target in (0, 1)}
        vocabulary = sorted(set(counts[0]) | set(counts[1]))
        # Reserve one smoothed category for values unseen in fit.
        bins = len(vocabulary) + 1
        def weight(value, counts=counts, bins=bins):
            # WoE — логарифм отношения сглаженных частот категории у позитивов и негативов.
            return math.log((counts[1][value] + alpha) / (totals[1] + alpha * bins)) - math.log(
                (counts[0][value] + alpha) / (totals[0] + alpha * bins))
        tables.append({"values": {value: weight(value) for value in vocabulary},
                       "unknown": weight(None)})
    model = {"feature_names": FEATURES, "alpha": alpha, "woe": tables}
    matrix = [encode(values, model) for values in features]
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=econ03.SEED)
    clf.fit(matrix, targets)
    model.update({"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
                  "fit_candidates": len(targets), "fit_positives": totals[1],
                  "logit": {"C": 1.0, "class_weight": None, "solver": "lbfgs"}})
    return model


def encode(values, model):
    return [table["values"].get(value, table["unknown"])
            for value, table in zip(values, model["woe"], strict=True)]


def score_candidates(row, model):
    result = {}
    for span, values in candidate_features(row).items():
        z = model["intercept"] + sum(w * x for w, x in zip(model["coef"], encode(values, model), strict=True))
        result[span] = 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))
    return result


def nonoverlap(scores, threshold):
    """Weighted interval scheduling on positive p-threshold; ties skip deterministically."""
    spans = sorted((b, a, label, p - threshold) for (a, b, label), p in scores.items()
                   if p > threshold)
    ends, best, links = [], [0.0], []
    for b, a, _, weight in spans:
        previous = bisect_right(ends, a)
        take = best[previous] + weight > best[-1]
        links.append(previous if take else None)
        best.append(best[previous] + weight if take else best[-1])
        ends.append(b)
    selected = set()
    i = len(spans)
    while i:
        previous = links[i - 1]
        if previous is None:
            i -= 1
        else:
            b, a, label, _ = spans[i - 1]
            selected.add((a, b, label))
            i = previous
    return selected


def exact_metrics(rows, predictions, labels):
    """Exact typed micro precision/recall/F1 and empty FP over every supplied doc."""
    labels = set(labels)
    gold_count = pred_count = tp = empty = empty_fp = 0
    for row, prediction in zip(rows, predictions, strict=True):
        gold = {tuple(span) for span in row["gold"] if span[2] in labels}
        pred = {tuple(span) for span in prediction if span[2] in labels}
        gold_count += len(gold)
        pred_count += len(pred)
        tp += len(gold & pred)
        empty += not gold
        empty_fp += not gold and bool(pred)
    return {"documents": len(rows), "gold": gold_count, "predicted": pred_count, "tp": tp,
            "precision": tp / max(pred_count, 1), "recall": tp / max(gold_count, 1),
            "f1": 2 * tp / max(gold_count + pred_count, 1),
            "empty": empty, "empty_fp": empty_fp}


def evaluate(rows, predictions, labels):
    """Return exact metrics plus the official lex_run Q and empty-document metrics."""
    import lex_run

    official_rows = [{"entities": [{"start": a, "end": b, "type": label}
                                   for a, b, label in row["gold"]]} for row in rows]
    official = lex_run.metrics(official_rows, predictions, labels=labels)
    return {"exact": exact_metrics(rows, predictions, labels),
            "Q": official["q_supported"], "empty_fp": official["empty_fp"],
            "official": official}


def tune_threshold(rows, model, labels):
    """Choose on calibration exact F1 only; ties prefer the higher threshold."""
    # Порог выбирается только по calibration F1; dev и final не участвуют в настройке.
    calibration = [row for row in rows if row["split"] == "calibration"]
    if not calibration:
        raise ValueError("Missing calibration documents")
    scores = [score_candidates(row, model) for row in calibration]
    trials = []
    for i in range(101):
        threshold = i / 100
        predictions = [nonoverlap(score, threshold) for score in scores]
        trials.append({"threshold": threshold, **exact_metrics(calibration, predictions, labels)})
    best = max(trials, key=lambda trial: (trial["f1"], trial["threshold"]))
    return best["threshold"], trials


def predict(row, model, threshold):
    return nonoverlap(score_candidates(row, model), threshold)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Reuse saved model and threshold on final")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires a frozen 04.json model and threshold")
    rows = econ03.load_cache()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha:
            raise ValueError("Frozen candidate cache has changed")
    else:
        from lex51_run import read_classes

        labels = list(read_classes())
        model = fit_model(rows)
        threshold, trials = tune_threshold(rows, model, labels)
        report = {"experiment": "ECON-04", "input": "cache.jsonl", "cache_sha256": cache_sha,
                  "seed": econ03.SEED, "sources": econ03.SOURCES, "official51": labels,
                  "model": model, "threshold": threshold, "calibration_trials": trials,
                  "selection": "Calibration exact micro-F1; grid 0..1 step .01; ties higher threshold",
                  "decoder": "Maximum total positive probability-minus-threshold, nonoverlapping spans",
                  "final": {"status": "withheld; requires explicit --final"}}
    split = "final" if args.final else "dev"
    selected = [row for row in rows if row["split"] == split]
    predictions = [predict(row, report["model"], report["threshold"]) for row in selected]
    report[split] = evaluate(selected, predictions, report["official51"])
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
