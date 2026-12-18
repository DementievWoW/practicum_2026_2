"""Offline R1 restoration experiment on already-seen C200 controls.

No training, calibration, case dumps, or production mutations. Run directly to
write experiments/ner/ml_scraber/v6/r1.json (refuses to overwrite).
"""

import json
import math
import statistics
import time
from itertools import combinations
from pathlib import Path

import c200_eval as c200
import c200_model
import pii_rules
import rush_engine
import scraber80
import v3_fields
import v3_lexicon
import v3_run

OUT = scraber80.ROOT / "experiments/ner/ml_scraber/v6/r1.json"
ROUTES = ("rules", "rules3", "c200", "v3_e8", "compat", "integration")
ORIGINAL_THRESHOLDS = {"e8": 0.4, "sparse": 0.7}
FIELDS = ("TP", "FP", "FN", "Q", "exact_f1", "empty_fp")


def rules3(text, raw):
    """Exactly v3_run.methods()['rules3'], reusing the caller's raw scan.

    Only publication/source flags affect that route; arbitration-model features
    and neural proposals are deliberately absent.
    """
    scores = {}
    for weight, proposals in (
        (0.85, raw),
        (1.0, v3_fields.proposals(text, raw)),
        (1.0, v3_lexicon.proposals(text, raw)),
    ):
        for candidate in proposals:
            if candidate.publish:
                span = v3_run.key(candidate)
                scores[span] = max(weight, scores.get(span, 0.0))
    return v3_run.intervals(scores, 0.5)


def evidence(text, engine, verifier, labels, protected, sparse=True):
    """C200 features/scores with an explicit prefilter, never the old base implicitly."""
    if not text.strip():
        return {}, {}
    e8 = set(engine._e8(text))
    only = set(engine._sparse(text)) if sparse else set()
    e8_features, sparse_features = {}, {}
    for span in sorted(e8 | only):
        a, b, kind = span
        if (kind not in labels or not 0 <= a < b <= len(text)
                or rush_engine._overlaps(span, protected)):
            continue
        # E8 always has sparse membership and its interaction zeroed, just as
        # c200_eval.evidence does, even when both predictors propose the span.
        feature = c200_model._features(text, span, span in e8, span not in e8)
        (e8_features if span in e8 else sparse_features)[span] = feature
    return (c200_model.scores(verifier, e8_features),
            c200_model.scores(verifier, sparse_features))


def predict(text, engine, verifier, labels, thresholds, route):
    if route not in ROUTES:
        raise ValueError(f"Unknown R1 route: {route}")
    if route == "c200":
        return c200.predict(text, engine, verifier, labels, thresholds, "sparse")
    raw = list(pii_rules.scan(text))
    if route == "rules":
        return {v3_run.key(c) for c in pii_rules.select(raw)}
    protected = rules3(text, raw)
    if route == "rules3":
        return protected
    prefilter = ({v3_run.key(c) for c in pii_rules.select(raw)}
                 if route == "compat" else protected)
    e8, only = evidence(text, engine, verifier, labels, prefilter,
                        sparse=route != "v3_e8")
    return c200.select(protected, e8, only, thresholds,
                       "e8" if route == "v3_e8" else "sparse")


def delta(result, reference):
    return {
        **{key: result[key] - reference[key] for key in FIELDS},
        "per_class": {
            kind: {key: values[key] - reference["per_class"][kind][key]
                   for key in ("gold", "pred", "tp", "FP", "FN", "Q", "exact_f1")}
            for kind, values in result["per_class"].items()
        },
    }


def evaluate(rows, engine, verifier, labels, thresholds):
    results = {}
    for route in ROUTES:
        meter, wall = scraber80.Metrics(labels), []
        for row in rows[:3]:
            predict(row["text"], engine, verifier, labels, thresholds, route)
        for row in rows:
            start = time.perf_counter()
            pred = predict(row["text"], engine, verifier, labels, thresholds, route)
            wall.append((time.perf_counter() - start) * 1000)
            meter.add(c200.projected(row, labels), {s for s in pred if s[2] in labels})
        report = meter.report()
        for values in report["per_class"].values():
            values["FN"] = values["gold"] - values["tp"]
        results[route] = {
            **report,
            "latency": {"threads": 1, "full_route": True, "cached": False,
                        "samples": len(wall), "total_ms": sum(wall),
                        "p50_ms": statistics.median(wall),
                        "p95_ms": sorted(wall)[math.ceil(.95 * len(wall)) - 1]},
        }
    return {"routes": results, "deltas": {
        f"{name}-minus-{reference}": delta(results[name], results[reference])
        for reference, name in combinations(ROUTES, 2)
    }}


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    import joblib
    import torch
    from c200_train import load_engine
    from threadpoolctl import threadpool_limits

    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    labels, all_labels = scraber80.inventory()
    directory = c200.DIRECTORY
    frozen_path = directory / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    c200.verify(frozen, directory, labels)
    if frozen["thresholds"] != ORIGINAL_THRESHOLDS:
        raise ValueError("Not the original C200 fixed thresholds")
    sources = ("v6_restore", "v3_run", "v3_fields", "v3_lexicon", "pii_names", "pii_checks")

    def hashes():
        return {**c200.fingerprints(directory),
                "frozen.json": scraber80.file_hash(frozen_path),
                **{f"source:{name}": scraber80.file_hash(Path(__file__).with_name(name + ".py"))
                   for name in sources}}

    before = hashes()
    rows = {split: c200.load_rows(directory / f"{split}.jsonl", all_labels)
            for split in ("cal", "dev", "blind")}
    for left, right in combinations(rows, 2):
        c200.audit_splits(rows[left], rows[right])
    with threadpool_limits(limits=1):
        engine = load_engine()
        verifier = joblib.load(directory / "verifier.joblib")
        results = {split: evaluate(items, engine, verifier, labels, ORIGINAL_THRESHOLDS)
                   for split, items in rows.items()}
    if before != hashes():
        raise ValueError("Inputs changed during R1")
    compat = results["blind"]["routes"]["compat"]
    reproduced = ((compat["TP"], compat["FP"], compat["FN"]) == (227, 15, 79)
                  and round(compat["Q"], 6) == .798472)
    report = {
        "experiment": "V6 R1", "offline": True, "production_changes": False,
        "seen_blind": True, "tuning": False, "retraining": False,
        "raw_cases_reviewed": False, "thresholds": ORIGINAL_THRESHOLDS,
        "rules3_threshold": .5, "labels": list(labels), "hashes": before,
        "route_semantics": {
            "c200": "Original old-base prefilter, protection and C200 E8 + Sparse scores",
            "v3_e8": "V3 prefilter/protection + C200-scored E8 only",
            "compat": "Old-base prefilter and C200 scores; V3 final protection only",
            "integration": "V3 prefilter/protection + C200 E8 then Sparse; no old-base suppression",
        },
        "compat_reproduced": reproduced, "results": results,
        "execution_seconds": time.perf_counter() - started,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c200.save_json(OUT, report)
    print(json.dumps({"report": str(OUT), "compat_reproduced": reproduced,
                      "blind": {name: {key: result[key] for key in FIELDS}
                                for name, result in results["blind"]["routes"].items()}}))
    if not reproduced:
        raise ValueError("Compatibility reference did not reproduce; aggregate report saved")


if __name__ == "__main__":
    main()
