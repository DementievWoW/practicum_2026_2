"""Freeze on cal/dev; read blind labels only with explicit ``final`` subcommand.

CLI: python scripts/ner/c200_eval.py freeze | final
Requires c200_train.load_engine() and directory/verifier.joblib. No fitting here.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import c200_model
import pii_rules
import rush_engine
import scraber80

DIRECTORY = scraber80.ROOT / "experiments/ner/ml_scraber/c200"
ROUTES = ("rules", "e8", "sparse")
GRID = (0.0, *scraber80.GRID)
POLICY = {"cal_documents": 406, "extra_fp": 10, "p95_ms": 6.0}


def evidence(text, engine, verifier, labels, sparse=True):
    """Score once per route, with identical E8-only evidence in both arms."""
    rules, features = c200_model.candidates(text, engine, sparse=sparse)
    e8, only = {}, {}
    for span, feature in features.items():
        if span[2] not in labels:
            continue
        if feature["e8"]:
            # Remove sparse membership AND its type interaction, not lexical cues.
            e8[span] = {
                key: (0.0 if key == "sparse" or key.endswith("|sparse") else value)
                for key, value in feature.items()
            }
        else:
            only[span] = feature
    return rules, c200_model.scores(verifier, e8), c200_model.scores(verifier, only)


def select(rules, e8, only, thresholds, route):
    protected = rush_engine.select(rules, e8, thresholds["e8"])
    if route == "e8":
        return protected
    if route != "sparse":
        raise ValueError(f"Unknown learned route: {route}")
    return rush_engine.select(protected, only, thresholds["sparse"])


def predict(text, engine, verifier, labels, thresholds, route):
    """Uncached complete route: scanning, predictors, features, scores, selection."""
    if route == "rules":
        return {
            (c.start, c.end, c.type) for c in pii_rules.select(pii_rules.scan(text))
        }
    rules, e8, only = evidence(text, engine, verifier, labels, sparse=route == "sparse")
    return select(rules, e8, only, thresholds, route)


def gold(row, labels):
    return {
        (e["start"], e["end"], e["type"])
        for e in row["entities"]
        if e["type"] in labels
    }


def projected(row, labels):
    return {**row, "entities": [e for e in row["entities"] if e["type"] in labels]}


def calibrate(rows, engine, verifier, labels, extra_fp=10):
    """E8 first; spend only the residual rules+extra_fp budget on sparse-only."""
    cache = [evidence(row["text"], engine, verifier, labels) for row in rows]
    base = scraber80.Metrics(labels)
    for row, (rules, _, _) in zip(rows, cache, strict=True):
        base.add(projected(row, labels), {s for s in rules if s[2] in labels})
    cap = base.report()["FP"] + extra_fp
    thresholds, grids = {"e8": 1.0, "sparse": 1.0}, {}
    for route in ("e8", "sparse"):
        grid = []
        for threshold in GRID:
            trial = {**thresholds, route: threshold}
            meter = scraber80.Metrics(labels)
            for row, (rules, e8, only) in zip(rows, cache, strict=True):
                pred = select(rules, e8, only, trial, route)
                meter.add(projected(row, labels), {s for s in pred if s[2] in labels})
            grid.append({"threshold": threshold, **meter.report()})
        feasible = [r for r in grid if r["FP"] <= cap]
        best = max(
            feasible, key=lambda r: (r["Q"], r["exact_f1"], -r["FP"], r["threshold"])
        )
        thresholds[route] = best["threshold"]
        grids[route] = grid
    return thresholds, {"rules": base.report(), "fp_cap": cap, "grid": grids}


def evaluate(rows, engine, verifier, labels, thresholds):
    results = {}
    for route in ROUTES:
        meter, wall = scraber80.Metrics(labels), []
        # Warm lazy model initialization, never cache document predictions.
        for row in rows[:3]:
            predict(row["text"], engine, verifier, labels, thresholds, route)
        for row in rows:
            start = time.perf_counter()
            pred = predict(row["text"], engine, verifier, labels, thresholds, route)
            wall.append((time.perf_counter() - start) * 1000)
            meter.add(projected(row, labels), {s for s in pred if s[2] in labels})
        results[route] = {
            **meter.report(),
            "latency": {
                "threads": 1,
                "full_route": True,
                "cached": False,
                "p50_ms": statistics.median(wall),
                "p95_ms": sorted(wall)[math.ceil(0.95 * len(wall)) - 1],
            },
        }
    # Separate diagnostic pass, not included in or reused by timed inference.
    available = {
        "e8_new_tp": 0,
        "sparse_only_new_tp": 0,
        "sparse_compatible_new_tp": 0,
        "selected_e8_new_tp": 0,
        "selected_sparse_new_tp": 0,
    }
    for row in rows:
        rules, e8, only = evidence(row["text"], engine, verifier, labels)
        target = gold(row, labels) - rules
        protected = select(rules, e8, only, thresholds, "e8")
        combined = select(rules, e8, only, thresholds, "sparse")
        compatible = {s for s in only if not rush_engine._overlaps(s, protected)}
        available["e8_new_tp"] += len(target & e8.keys())
        available["sparse_only_new_tp"] += len(target & only.keys())
        available["sparse_compatible_new_tp"] += len(target & compatible)
        available["selected_e8_new_tp"] += len(target & protected)
        available["selected_sparse_new_tp"] += len(target & (combined - protected))
    return {"routes": results, "available_new_tps": available}


def promotion(report):
    routes = report["routes"]
    rules = routes["rules"]
    accepted = {"rules": True}
    for route in ("e8", "sparse"):
        r = routes[route]
        reference = (
            max(rules["Q"], routes["e8"]["Q"]) if route == "sparse" else rules["Q"]
        )
        accepted[route] = (
            r["FP"] <= rules["FP"] + POLICY["extra_fp"]
            and r["Q"] > reference
            and r["latency"]["p95_ms"] <= POLICY["p95_ms"]
        )
    selected = max((r for r in ROUTES if accepted[r]), key=lambda r: routes[r]["Q"])
    return {"selected_route": selected, "accepted": accepted}


def load_rows(path, all_labels):
    rows, ids = [], set()
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if (
                not isinstance(row.get("text"), str)
                or not isinstance(row.get("family_id"), (str, int))
                or "id" not in row
                or not isinstance(row.get("entities"), list)
            ):
                raise ValueError("Invalid control row")
            identity = json.dumps(row["id"], sort_keys=True)
            if identity in ids:
                raise ValueError("Duplicate control ID")
            ids.add(identity)
            scraber80.project(row, all_labels, all_labels)
            rows.append(row)
    if not rows:
        raise ValueError("Empty control split")
    return rows


def audit_splits(left, right):
    audit_keys(split_keys(left), split_keys(right))


def split_keys(rows):
    import hashlib

    def digest(value):
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()

    return {
        "ID": sorted({digest(json.dumps(r["id"], sort_keys=True)) for r in rows}),
        "family": sorted({digest(r["family_id"]) for r in rows}),
        "text": sorted({scraber80.text_hash(r["text"]) for r in rows}),
    }


def audit_keys(left, right):
    for name in ("ID", "family", "text"):
        if set(left[name]) & set(right[name]):
            raise ValueError(f"Control split {name} overlap")


def fingerprints(directory):
    # Blind is hashed as opaque bytes here, not parsed until explicit final.
    paths = {
        name: directory / name
        for name in (
            "sparse.pt",
            "verifier.joblib",
            "manifest.json",
            "cal.jsonl",
            "dev.jsonl",
            "blind.jsonl",
        )
    }
    paths.update(
        {"pilot_E8": rush_engine.BASE / "lex-pilot/E8.pt", "labels": scraber80.LABELS}
    )
    for name in (
        "c200_eval",
        "c200_model",
        "c200_train",
        "rush_engine",
        "scraber80",
        "scraber",
        "pii_rules",
    ):
        paths["source:" + name] = Path(__file__).with_name(name + ".py")
    return {name: scraber80.file_hash(path) for name, path in paths.items()}


def verify(frozen, directory, labels):
    if (
        frozen["format"] != 1
        or frozen["policy"] != POLICY
        or frozen["labels"] != list(labels)
        or frozen["hashes"] != fingerprints(directory)
    ):
        raise ValueError("Frozen artifacts, sources, inventory or splits changed")
    if set(frozen["thresholds"]) != {"e8", "sparse"} or any(
        not isinstance(t, (int, float)) or not 0 <= t <= 1
        for t in frozen["thresholds"].values()
    ):
        raise ValueError("Invalid frozen thresholds")
    if frozen["decision"] != promotion(frozen["dev"]):
        raise ValueError("Invalid frozen promotion decision")


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "final"))
    args = parser.parse_args(argv)
    directory = DIRECTORY
    frozen_path = directory / "frozen.json"
    report_path = directory / "final-report.json"
    if (
        args.command == "freeze"
        and frozen_path.exists()
        or args.command == "final"
        and report_path.exists()
    ):
        raise FileExistsError("Refusing to overwrite evaluation results")
    import joblib
    import torch
    from c200_train import load_engine
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    labels, all_labels = scraber80.inventory()
    with threadpool_limits(limits=1):
        if args.command == "final":
            frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
            verify(frozen, directory, labels)
            rows = load_rows(directory / "blind.jsonl", all_labels)
            for split in ("cal", "dev"):
                audit_keys(frozen["split_keys"][split], split_keys(rows))
            engine, verifier = load_engine(), joblib.load(directory / "verifier.joblib")
            report = evaluate(rows, engine, verifier, labels, frozen["thresholds"])
            if fingerprints(directory) != frozen["hashes"]:
                raise ValueError("Inputs changed during final")
            save_json(
                report_path,
                {
                    "split": "holdout",
                    "decision": frozen["decision"],
                    "frozen_sha256": scraber80.file_hash(frozen_path),
                    "results": report,
                },
            )
            output = report_path
        else:
            hashes = fingerprints(directory)
            cal = load_rows(directory / "cal.jsonl", all_labels)
            dev = load_rows(directory / "dev.jsonl", all_labels)
            if len(cal) != POLICY["cal_documents"]:
                raise ValueError("Calibration requires exactly 406 documents")
            audit_splits(cal, dev)
            engine, verifier = load_engine(), joblib.load(directory / "verifier.joblib")
            thresholds, calibration = calibrate(cal, engine, verifier, labels)
            cal_report = evaluate(cal, engine, verifier, labels, thresholds)
            dev_report = evaluate(dev, engine, verifier, labels, thresholds)
            if hashes != fingerprints(directory):
                raise ValueError("Inputs changed during freeze")
            frozen = {
                "format": 1,
                "policy": POLICY,
                "labels": list(labels),
                "hashes": hashes,
                "thresholds": thresholds,
                "split_keys": {"cal": split_keys(cal), "dev": split_keys(dev)},
                "calibration": calibration,
                "cal": cal_report,
                "dev": dev_report,
                "decision": promotion(dev_report),
            }
            save_json(frozen_path, frozen)
            output = frozen_path
    print(json.dumps({"report": str(output)}))


if __name__ == "__main__":
    main()
