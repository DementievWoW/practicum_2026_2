"""ECON-09: cheap-only utility/CPU routing replay on the frozen candidate cache."""

import argparse
import json
import math
import statistics
from collections import Counter

import econ03
import econ04
import econ08

REPORT = econ03.OUT / "09.json"
CHEAP = ("raw_rules", "crf-70")
EXPENSIVE = tuple(source for source in econ03.SOURCES if source not in CHEAP)
Q_TOLERANCE = 0.005
TRADEOFFS = [0.0, 0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]


def route_features(row):
    """Only cheap predictions/timings; empty outputs get explicit indicators."""
    # Признаки маршрутизатора строятся только по дешёвым источникам и их времени.
    predictions = {source: {tuple(span) for span in row["predictions"][source]} for source in CHEAP}
    union = set().union(*predictions.values())
    features = {"empty": int(not union), "candidate_count": len(union),
                "agreement_count": len(set.intersection(*predictions.values())),
                "mean_length": sum(b - a for a, b, _ in union) / max(len(union), 1),
                "max_length": max((b - a for a, b, _ in union), default=0)}
    ordered = sorted(union)
    features["overlap_count"] = sum(a < y and x < b
                                    for i, (a, b, _) in enumerate(ordered)
                                    for x, y, _ in ordered[i + 1:])
    for source, spans in predictions.items():
        features[f"count:{source}"] = len(spans)
        features[f"empty:{source}"] = int(not spans)
        features[f"cpu_log_ms:{source}"] = math.log1p(row["timings_ns"][source] / 1e6)
        for label, count in Counter(span[2] for span in spans).items():
            features[f"type:{source}:{label}"] = count
    return features


def realized_utility(prediction, gold, penalty):
    """Same independent best-overlap reward/FP definition as ECON-08 calibration."""
    utility = 0.0
    for span in prediction:
        reward = econ08.best_same_type_iou(span, gold)
        utility += reward - penalty * int(reward == 0)
    return utility


def replay(rows, decoder, split):
    """Prepare both cached actions; expensive results never enter route features."""
    result = []
    for row in rows:
        if row["split"] != split:
            continue
        cheap = econ08.predict(row, decoder["scorer"], decoder["reward_model"], decoder["penalty"], CHEAP)
        full = econ08.predict(row, decoder["scorer"], decoder["reward_model"], decoder["penalty"], econ03.SOURCES)
        result.append({"row": row, "features": route_features(row), "cheap": cheap, "all": full,
                       "cheap_ms": sum(row["timings_ns"][source] for source in CHEAP) / 1e6,
                       "incremental_ms": sum(row["timings_ns"][source] for source in EXPENSIVE) / 1e6})
    if not result:
        raise ValueError(f"Missing {split} documents")
    return result


def fit_router(calibration, penalty):
    """Fit calibration-only ridge estimates of utility gain and log incremental CPU."""
    from sklearn.feature_extraction import DictVectorizer
    from sklearn.linear_model import Ridge

    if any(item["row"]["split"] != "calibration" for item in calibration):
        raise ValueError("Router fitting is calibration-only")
    vectorizer = DictVectorizer(sparse=True, sort=True)
    matrix = vectorizer.fit_transform([item["features"] for item in calibration])
    # VOI оценивается как прирост полезности полного набора над дешёвым действием.
    gains = [realized_utility(item["all"], item["row"]["gold"], penalty)
             - realized_utility(item["cheap"], item["row"]["gold"], penalty) for item in calibration]
    costs = [math.log1p(item["incremental_ms"]) for item in calibration]
    models = {}
    for name, targets in (("gain", gains), ("log_cpu_ms", costs)):
        regressor = Ridge(alpha=1.0, solver="lsqr", tol=1e-8)
        regressor.fit(matrix, targets)
        models[name] = {"coef": regressor.coef_.tolist(), "intercept": float(regressor.intercept_)}
    return {"vocabulary": vectorizer.vocabulary_, "feature_names": vectorizer.feature_names_,
            "models": models, "alpha": 1.0, "fit_split": "calibration",
            "fit_documents": len(calibration), "cost_unit": "milliseconds"}


def estimate(replayed, router):
    """Batched cheap-feature gain and cost predictions; no gold/expensive features."""
    import numpy as np
    from sklearn.feature_extraction import DictVectorizer

    vectorizer = DictVectorizer(sparse=True, sort=True)
    vectorizer.vocabulary_ = router["vocabulary"]
    vectorizer.feature_names_ = router["feature_names"]
    matrix = vectorizer.transform([item["features"] for item in replayed])
    values = {name: matrix @ np.asarray(node["coef"]) + node["intercept"]
              for name, node in router["models"].items()}
    return [(float(gain), max(1e-6, math.expm1(max(0.0, min(30.0, float(cost))))))
            for gain, cost in zip(values["gain"], values["log_cpu_ms"], strict=True)]


def route(estimated, policy):
    """Call expensive sources iff expected gain exceeds CPU price times expected ms."""
    if policy["mode"] == "always_all":
        return [True] * len(estimated)
    if policy["mode"] == "always_cheap":
        return [False] * len(estimated)
    if policy["mode"] != "utility_cpu":
        raise ValueError("Unknown routing mode")
    return [gain > policy["cpu_price"] * cost for gain, cost in estimated]


def evaluate(replayed, decisions, labels, penalty):
    """Score all documents and replay source-only CPU, excluding router overhead."""
    predictions = [item["all"] if call else item["cheap"]
                   for item, call in zip(replayed, decisions, strict=True)]
    times = [item["cheap_ms"] + (item["incremental_ms"] if call else 0)
             for item, call in zip(replayed, decisions, strict=True)]
    metrics = econ04.evaluate([item["row"] for item in replayed], predictions, labels)
    total_ms = sum(times)
    metrics["cpu"] = {"total_ms": total_ms, "mean_ms": statistics.mean(times),
                      "median_ms": statistics.median(times),
                      "docs_per_second": 1000 * len(times) / max(total_ms, 1e-9),
                      "expensive_documents": sum(decisions), "documents": len(times)}
    metrics["realized_utility"] = sum(realized_utility(pred, item["row"]["gold"], penalty)
                                       for item, pred in zip(replayed, predictions, strict=True))
    return metrics


def tune_policy(dev, router, labels, penalty):
    """Dev-only minimum CPU subject to Q >= always-all Q minus fixed tolerance."""
    estimated = estimate(dev, router)
    policies = [{"mode": "always_all"}, {"mode": "always_cheap"}]
    policies.extend({"mode": "utility_cpu", "cpu_price": price} for price in TRADEOFFS)
    trials = []
    for policy in policies:
        metrics = evaluate(dev, route(estimated, policy), labels, penalty)
        trials.append({"policy": policy, "Q": metrics["Q"], "exact": metrics["exact"],
                       "empty_fp": metrics["empty_fp"], "cpu": metrics["cpu"]})
    minimum_q = trials[0]["Q"] - Q_TOLERANCE
    eligible = [trial for trial in trials if trial["Q"] >= minimum_q]
    best = min(eligible, key=lambda trial: (trial["cpu"]["total_ms"], -trial["Q"], -trial["exact"]["f1"]))
    return best["policy"], trials


def compare(replayed, router, policy, labels, penalty):
    estimated = estimate(replayed, router)
    return {name: evaluate(replayed, route(estimated, candidate), labels, penalty)
            for name, candidate in (("always_cheap", {"mode": "always_cheap"}),
                                    ("always_all", {"mode": "always_all"}), ("routed", policy))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", action="store_true", help="Replay final with the frozen decoder and router")
    args = parser.parse_args()
    if args.final and not REPORT.exists():
        raise FileNotFoundError("--final requires frozen 09.json")
    rows = econ03.load_cache()
    cache_sha = econ03.file_sha256(econ03.CACHE)
    if args.final:
        report = json.loads(REPORT.read_text(encoding="utf-8"))
        if report["cache_sha256"] != cache_sha:
            raise ValueError("Frozen candidate cache has changed")
        replayed = replay(rows, report["decoder"], "final")
    else:
        path = econ03.OUT / "08.json"
        frozen = json.loads(path.read_text(encoding="utf-8"))
        if frozen["cache_sha256"] != cache_sha:
            raise ValueError("ECON-08 decoder refers to a different candidate cache")
        decoder = {key: frozen[key] for key in ("scorer", "reward_model", "penalty", "official51")}
        router = fit_router(replay(rows, decoder, "calibration"), decoder["penalty"])
        replayed = replay(rows, decoder, "dev")
        policy, trials = tune_policy(replayed, router, decoder["official51"], decoder["penalty"])
        report = {"experiment": "ECON-09", "inputs": ["cache.jsonl", "08.json"],
                  "cache_sha256": cache_sha, "decoder_sha256": econ03.file_sha256(path),
                  "cheap_sources": CHEAP, "expensive_sources": EXPENSIVE,
                  "decoder": decoder, "router": router, "policy": policy, "dev_trials": trials,
                  "selection": "Dev minimum cached CPU with Q >= always-all Q minus 0.005; ties higher Q then exact F1",
                  "q_tolerance": Q_TOLERANCE,
                  "timing_scope": "Replayed sum of individual warm cached source CPU; excludes routing and decoding overhead, not wall-clock throughput",
                  "final": {"status": "withheld; requires explicit --final"}}
    split = "final" if args.final else "dev"
    decoder = report["decoder"]
    report[split] = compare(replayed, report["router"], report["policy"], decoder["official51"], decoder["penalty"])
    temporary = REPORT.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(REPORT)
    print(REPORT)


if __name__ == "__main__":
    main()
