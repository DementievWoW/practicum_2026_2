"""ECON-03: frozen C4 candidates and calibration; final evaluation is opt-in."""

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter_ns

BASE = Path(__file__).resolve().parents[2] / "experiments" / "ner"
OUT = BASE / "econ"
CACHE = OUT / "cache.jsonl"
REPORT = OUT / "03.json"
SEED = 42
SOURCES = ("raw_rules", "crf-70", "sparse-42", "tiny2-70")
SPLITS = {"fit": 12, "calibration": 2, "dev": 3, "final": 3}
SCORES = [i / len(SOURCES) for i in range(len(SOURCES) + 1)]


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_families(rows, seed=SEED):
    """Assign whole domain/family groups; validate all C4 documents and pairs."""
    if len(rows) != 10000 or len({row["id"] for row in rows}) != 10000:
        raise ValueError("Expected all 10000 distinct C4 documents")
    domains = defaultdict(set)
    pairs = defaultdict(list)
    for row in rows:
        domain, family = row["family_id"].split("/", 1)
        if not domain or not family:
            raise ValueError("Expected family_id structured as domain/family")
        domains[domain].add(row["family_id"])
        pairs[row["pair_id"]].append(row)
    if len(domains) != 10 or any(len(families) != 20 for families in domains.values()):
        raise ValueError("Expected 20 families in each of 10 domains")
    if len(pairs) != 5000 or any(
        len(pair) != 2 or pair[0]["family_id"] != pair[1]["family_id"]
        for pair in pairs.values()
    ):
        raise ValueError("Expected 5000 complete pairs within families")
    assignment = {}
    for domain in sorted(domains):
        # Разделяем целые семейства внутри домена, чтобы связанные пары не утекали между выборками.
        families = sorted(domains[domain])
        random.Random(seed).shuffle(families)
        start = 0
        for split, count in SPLITS.items():
            assignment.update((family, split) for family in families[start:start + count])
            start += count
    return assignment


def load_sources():
    """Load only the four pre-C4 CPU predictors and the official 51 labels."""
    import cycle_eval
    import lexv2
    import torch
    import v3_run

    torch.set_num_threads(1)
    labels = frozenset(v3_run.LABELS)
    if len(labels) != 51:
        raise ValueError("Expected 51 official labels")
    return labels, {
        "raw_rules": lambda text: v3_run.pool(text).keys(),
        "crf-70": cycle_eval.get_model("crf-70"),
        "sparse-42": lexv2.load("sparse-42"),
        "tiny2-70": cycle_eval.get_model("tiny2-70"),
    }


def build_cache():
    """Read only C4 pairs; never overwrite an existing frozen cache."""
    import torch

    if CACHE.exists():
        raise FileExistsError(CACHE)
    path = BASE / "hard-c4" / "pairs.jsonl"
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assignment = split_families(rows)
    labels, predictors = load_sources()
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = CACHE.with_suffix(".jsonl.tmp")
    with torch.inference_mode():
        # Fixed synthetic warmup is not a corpus example or a timed observation.
        for predict in predictors.values():
            for _ in range(3):
                list(predict("Warmup 123 example."))
        with temporary.open("x", encoding="utf-8") as stream:
            for row in rows:
                predictions, timings = {}, {}
                for source, predict in predictors.items():
                    started = perf_counter_ns()
                    spans = set(predict(row["text"]))
                    timings[source] = perf_counter_ns() - started
                    predictions[source] = sorted(span for span in spans if span[2] in labels)
                gold = sorted({
                    (entity["start"], entity["end"], entity["type"])
                    for entity in row["entities"] if entity["type"] in labels
                })
                cached = {
                    "id": row["id"], "pair_id": row["pair_id"],
                    "family_id": row["family_id"],
                    "split": assignment[row["family_id"]], "gold": gold,
                    "predictions": predictions, "timings_ns": timings,
                }
                stream.write(json.dumps(cached, ensure_ascii=False) + "\n")
    temporary.replace(CACHE)
    return {"input_sha256": hashlib.sha256(raw).hexdigest(), "official_labels": sorted(labels)}


def load_cache(path=CACHE):
    """Load and validate the complete text-free frozen candidate cache."""
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    assignment = split_families(rows)
    for row in rows:
        if "text" in row or row["split"] != assignment[row["family_id"]]:
            raise ValueError("Cache text or split invariant violated")
        if set(row["predictions"]) != set(SOURCES) or set(row["timings_ns"]) != set(SOURCES):
            raise ValueError("Cache sources do not match frozen ECON-03 sources")
    return rows


def candidate_samples(rows, split):
    """Return vote fractions and binary exact-gold targets, once per typed span."""
    scores, targets = [], []
    for row in rows:
        if row["split"] != split:
            continue
        gold = {tuple(span) for span in row["gold"]}
        votes = Counter(
            span for source in SOURCES
            for span in {tuple(item) for item in row["predictions"][source]}
        )
        for span in sorted(votes):
            scores.append(votes[span] / len(SOURCES))
            targets.append(int(span in gold))
    return scores, targets


def fit_calibrators(scores, targets):
    """Fit calibration-only isotonic and Platt maps, serialized on the vote grid."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    if not scores or set(targets) != {0, 1}:
        raise ValueError("Calibration requires candidate examples from both binary classes")
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(scores, targets)
    # Калибраторы обучаются только на calibration; таблица значений задана сеткой долей голосов.
    platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=SEED)
    platt.fit([[score] for score in scores], targets)
    return {
        "raw": SCORES,
        "isotonic": isotonic.predict(SCORES).tolist(),
        "platt": platt.predict_proba([[score] for score in SCORES])[:, 1].tolist(),
    }


def calibration_metrics(probabilities, targets, bins=10):
    """Candidate-micro Brier and equal-width ECE, with p=1 in the last bin."""
    if not targets or len(probabilities) != len(targets):
        raise ValueError("Expected nonempty aligned probabilities and targets")
    buckets = [[] for _ in range(bins)]
    for probability, target in zip(probabilities, targets, strict=True):
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid calibrated probability")
        buckets[min(int(probability * bins), bins - 1)].append((probability, target))
    details = []
    for i, bucket in enumerate(buckets):
        details.append({
            "lower": i / bins, "upper": (i + 1) / bins, "count": len(bucket),
            "mean_probability": sum(p for p, _ in bucket) / len(bucket) if bucket else None,
            "positive_fraction": sum(y for _, y in bucket) / len(bucket) if bucket else None,
        })
    return {
        "candidates": len(targets), "positives": sum(targets),
        "brier": sum((p - y) ** 2 for p, y in zip(probabilities, targets, strict=True)) / len(targets),
        "ece": sum(
            item["count"] * abs(item["mean_probability"] - item["positive_fraction"])
            for item in details if item["count"]
        ) / len(targets),
        "bins": details,
    }


def evaluate(rows, split, calibrators):
    scores, targets = candidate_samples(rows, split)
    return {
        method: calibration_metrics([table[round(score * len(SOURCES))] for score in scores], targets)
        for method, table in calibrators.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Evaluate final using the frozen cache and calibrators")
    args = parser.parse_args()
    if args.final and (not CACHE.exists() or not REPORT.exists()):
        raise FileNotFoundError("--final requires the existing frozen cache and 03.json")
    provenance = build_cache() if not CACHE.exists() else {}
    rows = load_cache()
    cache_sha = file_sha256(CACHE)
    previous = json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else None
    if previous is not None and previous["cache_sha256"] != cache_sha:
        raise ValueError("Frozen cache differs from 03.json")
    if args.final:
        report = previous
        report["final"] = evaluate(rows, "final", report["calibrators"])
    else:
        scores, targets = candidate_samples(rows, "calibration")
        calibrators = fit_calibrators(scores, targets)
        report = {
            "experiment": "ECON-03", "cache": "cache.jsonl", "cache_sha256": cache_sha,
            "input": "hard-c4/pairs.jsonl", "sources": SOURCES, "seed": SEED,
            "family_split_per_domain": SPLITS,
            "split_method": "Sort domain families, shuffle each domain with Random(42), allocate 12/2/3/3",
            "documents": dict(Counter(row["split"] for row in rows)),
            "families": {family: split for family, split in sorted(split_families(rows).items())},
            "provenance": provenance or (previous or {}).get("provenance", {}),
            "timing": "One CPU thread; three warmups per source; perf_counter_ns per document, prediction materialization included; official-label filtering excluded",
            "calibration": {"split": "calibration", "candidates": len(targets), "positives": sum(targets),
                            "platt": "LogisticRegression on vote fraction, C=1e6, no class weighting"},
            "score_grid": SCORES, "calibrators": calibrators,
            "metric_population": "Unique typed spans in source union per document; missed gold spans are not binary candidates; ECE uses 10 equal-width bins",
            "dev": evaluate(rows, "dev", calibrators),
            "final": {"status": "withheld; requires explicit --final"},
        }
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
