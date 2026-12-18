"""Calibrate rush routes and score two previously seen Q51 diagnostics."""

import argparse
import hashlib
import json
import os
import statistics
import time

import scraber80 as s

BASE = s.ROOT / "experiments/ner/ml_scraber"
CALIBRATION = "balance/calibration.jsonl"
DIAGNOSTICS = ("balance/final.jsonl", "roadmap/controls/final.jsonl")
REPORT = BASE / "rush/report.json"
ROUTES = ("e8", "sparse")
FP_BUDGET = 10
ABSTAIN = 1.0
WARMUP = 8
METRICS = ("Q", "exact_f1", "TP", "FP", "FN", "empty_fp", "documents")


def load_rows(relative, labels, all_labels):
    raw = (BASE / relative).read_bytes()
    rows = []
    for line in raw.decode("utf-8").split("\n"):
        if not line.strip():
            continue
        row = json.loads(line)
        row["entities"] = [
            {**e, "type": e["label"] if "label" in e else e["type"]}
            for e in row["entities"]
        ]
        rows.append(s.project(row, labels, all_labels))
    if not rows:
        raise ValueError(f"Empty split: {relative}")
    return rows, hashlib.sha256(raw).hexdigest()


def summary(meter):
    result = meter.report()
    return {key: result[key] for key in METRICS}


def official(spans, labels):
    return {span for span in spans if span[2] in labels}


def new_exact(row, rules, extra):
    return sum(span in extra and span not in rules for span in s.s.gold_set(row))


def decode(select, rules, extra, threshold):
    return rules if threshold == ABSTAIN else select(rules, extra, threshold)


def calibrate(rows, labels, rules_predict, engine, select):
    baseline = s.Metrics(labels)
    for row in rows:
        baseline.add(row, rules_predict(row["text"]))
    rules = {**summary(baseline), "new_exact_candidates": 0}
    cap = rules["FP"] + FP_BUDGET
    result = {"rules": rules, "fp_cap": cap, "routes": {}}
    for route in ROUTES:
        meters = {threshold: s.Metrics(labels) for threshold in s.GRID}
        available = 0
        for row in rows:
            fixed, extra = engine.candidates(row["text"], route)
            available += new_exact(row, fixed, extra)
            for threshold, meter in meters.items():
                pred = decode(select, fixed, extra, threshold)
                meter.add(row, official(pred, labels))
        grid = [{"threshold": t, **summary(meter)} for t, meter in meters.items()]
        chosen = max((point for point in grid if point["FP"] <= cap),
                     key=lambda point: (point["Q"], -point["FP"], point["threshold"]))
        result["routes"][route] = {"selected": chosen, "grid": grid,
                                    "new_exact_candidates": available}
    return result


def measure(rows, labels, predict):
    # Warm the route without priming predictions for any measured document.
    for i in range(WARMUP):
        predict(f"Unscored CPU warmup document {i}. Contact: test{i}@example.org.")
    meter = s.Metrics(labels)
    wall = []
    available = 0
    for row in rows:
        start = time.perf_counter_ns()
        pred, rules, extra = predict(row["text"])
        wall.append(max(1, time.perf_counter_ns() - start))
        meter.add(row, pred)
        available += new_exact(row, rules, extra)
    p50 = statistics.median(wall)
    p95 = sorted(wall)[(95 * len(wall) + 99) // 100 - 1]
    return {**summary(meter), "new_exact_candidates": available,
            "cpu": {"p50_wall_ms": p50 / 1e6, "p95_wall_ms": p95 / 1e6,
                    "p50_docs_s": 1e9 / p50, "p95_docs_s": 1e9 / p95,
                    "docs_s": 1e9 * len(wall) / sum(wall)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if REPORT.exists():
        parser.error(f"Report already exists: {REPORT}")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    import pii_rules
    import rush_engine
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    names, all_labels = s.inventory()
    labels = frozenset(names)

    def rules_predict(text):
        return {(c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text))
                if c.type in labels}

    def rules_timed(text):
        rules = rules_predict(text)
        return rules, rules, ()

    def route_predictor(route, threshold):
        # A fresh engine per timed route/split isolates it from calibration and other arms.
        engine = rush_engine.Engine()

        def predict(text):
            rules, extra = engine.candidates(text, route)
            pred = decode(rush_engine.select, rules, extra, threshold)
            return official(pred, labels), rules, extra

        return predict

    with threadpool_limits(limits=1), torch.inference_mode():
        rows, sha256 = load_rows(CALIBRATION, labels, all_labels)
        calibration = calibrate(rows, labels, rules_predict, rush_engine.Engine(), rush_engine.select)
        thresholds = {route: calibration["routes"][route]["selected"]["threshold"]
                      for route in ROUTES}
        report = {
            "labels": names,
            "protocol": {"fp_budget_vs_rules": FP_BUDGET, "threshold_grid": s.GRID,
                         "selection": "max (Q, -exact FP, threshold) subject to the cap, per route",
                         "abstain_threshold": ABSTAIN,
                         "new_exact_candidates": "sum of (extra keys intersect gold) minus rules per document, before decoding"},
            "calibration": {"path": CALIBRATION, "sha256": sha256, **calibration},
            "cpu": {"threads": 1, "warmup_calls_per_arm": WARMUP,
                    "timing": "fresh single-document calls including candidate generation even at abstain; "
                              "p50/p95 docs_s are reciprocals of the respective wall latency percentiles"},
            "diagnostics": {},
        }
        for path in DIAGNOSTICS:
            rows, sha256 = load_rows(path, labels, all_labels)
            arms = {"rules": measure(rows, labels, rules_timed)}
            for route, threshold in thresholds.items():
                arms[route] = {"threshold": threshold, **measure(
                    rows, labels, route_predictor(route, threshold))}
            report["diagnostics"][path] = {"sha256": sha256,
                                           "status": "previously seen diagnostic, not a holdout",
                                           "arms": arms}

    content = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with REPORT.open("x", encoding="utf-8") as stream:
        stream.write(content + "\n")
    print(REPORT)


if __name__ == "__main__":
    main()
