"""Diagnostic-only paired V3 comparison; no training or threshold selection.

Run after paired_v3_train has written all three arms. Both corpora are seen
controls, not an unbiased holdout. Only aggregate metrics are written.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments/ner/ml_scraber/paired-v1"
ROADMAP = ROOT / "experiments/ner/ml_scraber/roadmap/manifest.json"
ARMS = ("raw", "guided", "paired")
VIEWS = (("raw", False), ("guided", True), ("paired", False), ("paired", True))


def load_rows(path, labels):
    """Normalize type/label annotations without printing any source text."""
    rows, identities = [], set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            error = f"Invalid control schema: {path.name}:{line_no}"
            if (not isinstance(row, dict) or not isinstance(row.get("text"), str)
                    or not isinstance(row.get("entities"), list)
                    or type(row.get("id")) not in (str, int)):
                raise ValueError(error)
            identity = (type(row["id"]), row["id"])
            if identity in identities:
                raise ValueError(error + " (duplicate ID)")
            identities.add(identity)
            entities, seen = [], set()
            for entity in row["entities"]:
                if not isinstance(entity, dict):
                    raise ValueError(error)
                a, b = entity.get("start"), entity.get("end")
                kind = entity.get("type", entity.get("label"))
                if (not isinstance(kind, str) or kind not in labels
                        or ("label" in entity and entity["label"] != kind)
                        or type(a) is not int or type(b) is not int
                        or not 0 <= a < b <= len(row["text"]) or (a, b, kind) in seen):
                    raise ValueError(error)
                seen.add((a, b, kind))
                entities.append({"start": a, "end": b, "type": kind})
            rows.append({**row, "entities": entities})
    if not rows:
        raise ValueError(f"Empty diagnostic corpus: {path.name}")
    return rows


def checked(spans, text, labels):
    result = set()
    for span in spans:
        if (not isinstance(span, tuple) or len(span) != 3
                or type(span[0]) is not int or type(span[1]) is not int
                or not isinstance(span[2], str) or span[2] not in labels
                or not 0 <= span[0] < span[1] <= len(text)):
            raise ValueError("Invalid predicted span (source text suppressed)")
        result.add(span)
    return result


def additive(baseline, proposals):
    """Protect every native baseline span; add exact proposals, never trim them.

    Deterministic lexicographic arbitration also prevents overlaps between new
    proposals. No labels, scores, or corpus statistics participate in selection.
    """
    result = set(baseline)
    for a, b, kind in sorted(proposals):
        if not any(a < y and x < b for x, y, _ in result):
            result.add((a, b, kind))
    return result


def model_predict(text, *, model, guided, labels):
    return checked(model(text, guided=guided), text, labels)


def union_predict(text, *, baseline, model):
    # Both calls are inside the measured route, including hint and baseline work.
    protected = baseline(text)
    return additive(protected, model(text))


def measure(rows, predictor, labels, all_labels, warmup):
    import scraber80

    meter, wall, cpu = scraber80.Metrics(labels), [], []
    allowed = frozenset(labels)
    for index in range(warmup):
        predictor(rows[index % len(rows)]["text"])
    for row in rows:
        start, process = time.perf_counter_ns(), time.process_time_ns()
        pred = predictor(row["text"])
        cpu.append((time.process_time_ns() - process) / 1e6)
        wall.append((time.perf_counter_ns() - start) / 1e6)
        pred = checked(pred, row["text"], all_labels)
        projected = {"entities": [e for e in row["entities"] if e["type"] in allowed]}
        meter.add(projected, {span for span in pred if span[2] in allowed})
    report = meter.report()
    for values in report["per_class"].values():
        values["FN"] = values["gold"] - values["tp"]
    return {**report, "latency": {
        "device": "cpu", "threads": 1, "cached": False, "full_route": True,
        "includes_all_work_of_named_route": True,
        "excludes": "artifact loading, warmup, metrics, and report I/O",
        "warmup_calls": warmup, "samples": len(wall), "total_ms": sum(wall),
        "p50_ms": statistics.median(wall),
        "p95_ms": sorted(wall)[math.ceil(.95 * len(wall)) - 1],
        "mean_cpu_ms": statistics.mean(cpu),
        "p95_cpu_ms": sorted(cpu)[math.ceil(.95 * len(cpu)) - 1],
    }}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=OUT,
                        help="out directory passed to paired_v3_train.load")
    parser.add_argument("--roadmap-manifest", type=Path, default=ROADMAP)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--without-hints-ablation", action="store_true",
                        help="also evaluate guided-trained arm with guided=False")
    args = parser.parse_args(argv)
    output = OUT / "eval.json"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if args.warmup < 0:
        parser.error("--warmup must be nonnegative")
    # Set before importing numerical libraries; all inference is CPU-only.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = "1"
    import joblib
    import torch
    import c200_eval
    import scraber80
    import v6_restore
    from c200_train import load_engine
    from paired_v3_train import load
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    labels, all_labels = scraber80.inventory()
    directory = c200_eval.DIRECTORY
    frozen_path = directory / "frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    c200_eval.verify(frozen, directory, labels)
    if frozen["thresholds"] != v6_restore.ORIGINAL_THRESHOLDS:
        raise ValueError("Expected original C200 frozen thresholds")
    manifest = json.loads(args.roadmap_manifest.read_text(encoding="utf-8"))
    entry = manifest["splits"]["final"]
    if entry["path"] != "controls/final.jsonl":
        raise ValueError("Expected previously seen roadmap controls/final partition")
    roadmap_path = args.roadmap_manifest.parent / entry["path"]
    if scraber80.file_hash(roadmap_path) != entry["sha256"]:
        raise ValueError("Roadmap controls do not match manifest")
    paths = {"c200_dev": directory / "dev.jsonl", "roadmap_controls_final": roadmap_path,
             "roadmap_manifest": args.roadmap_manifest, "frozen": frozen_path,
             "labels": scraber80.LABELS}
    sources = ("paired_v3_eval", "paired_v3_train", "v6_restore", "v3_run",
               "v3_fields", "v3_lexicon", "rule_hints", "pii_rules", "pii_names",
               "pii_checks", "c200_eval", "c200_train", "c200_model", "rush_engine",
               "scraber80", "scraber")
    paths.update({f"source:{name}": Path(__file__).with_name(name + ".py")
                  for name in sources})
    checkpoint_paths = sorted(p for p in args.checkpoints.rglob("*")
                              if p.is_file() and p.resolve() != output.resolve())
    if not checkpoint_paths:
        raise ValueError("No checkpoint artifacts found")
    paths.update({f"checkpoint:{p.relative_to(args.checkpoints)}": p for p in checkpoint_paths})

    def fingerprints():
        return {**c200_eval.fingerprints(directory),
                **{name: scraber80.file_hash(path) for name, path in paths.items()}}

    before = fingerprints()
    corpora = {name: load_rows(paths[name], all_labels)
               for name in ("c200_dev", "roadmap_controls_final")}
    if len(corpora["roadmap_controls_final"]) != entry["rows"]:
        raise ValueError("Roadmap row count does not match manifest")
    results = {name: {"documents": len(rows), "routes": {}} for name, rows in corpora.items()}
    with threadpool_limits(limits=1), torch.inference_mode(), torch.device("cpu"):
        engine = load_engine()
        # E8 is lazy; load its artifact outside timing even with --warmup 0.
        _ = engine._e8
        verifier = joblib.load(directory / "verifier.joblib")
        baseline = partial(v6_restore.predict, engine=engine, verifier=verifier,
                           labels=labels, thresholds=frozen["thresholds"], route="integration")
        rules = partial(v6_restore.predict, engine=engine, verifier=verifier,
                        labels=labels, thresholds=frozen["thresholds"], route="rules3")

        def evaluate(name, predictor):
            for corpus, rows in corpora.items():
                results[corpus]["routes"][name] = measure(
                    rows, predictor, labels, all_labels, args.warmup)

        evaluate("rules_v3", rules)
        evaluate("restored_integration", baseline)
        for arm in ARMS:
            model = load(args.checkpoints, arm=arm)
            views = [guided for name, guided in VIEWS if name == arm]
            if arm == "guided" and args.without_hints_ablation:
                views.append(False)
            for guided in views:
                name = f"{arm}_{'guided' if guided else 'raw'}"
                predict = partial(model_predict, model=model, guided=guided, labels=all_labels)
                evaluate(name, predict)
                evaluate("restored+" + name, partial(union_predict, baseline=baseline, model=predict))
            del predict, model
    if before != fingerprints():
        raise ValueError("Evaluation inputs changed during execution")
    for corpus in results.values():
        reference = corpus["routes"]["restored_integration"]
        corpus["deltas_vs_restored_integration"] = {
            name: {key: values[key] - reference[key]
                   for key in ("Q", "exact_f1", "TP", "FP", "FN", "empty_fp")}
            for name, values in corpus["routes"].items()
        }
    report = {
        "format_version": 1, "experiment": "paired-v1", "diagnostic_only": True,
        "previously_seen_controls": True, "unbiased_holdout": False,
        "training": False, "calibration": None, "model_threshold": None,
        "threshold_note": "Span-only trainer API; no confidence threshold available or fitted",
        "baseline": "v6_restore.predict route=integration (not compat or original C200)",
        "baseline_thresholds": frozen["thresholds"],
        "union_policy": "add_all_nonoverlap ablation; protect full native baseline; "
                        "sort proposals by (start,end,type), reject overlaps, never alter offsets",
        "projection": "51 labels after native decoding and full-label union arbitration",
        "labels": list(labels), "views": {"raw": [False], "guided": [True], "paired": [False, True]},
        "without_hints_ablation": args.without_hints_ablation,
        "raw_cases_reviewed": False, "hashes": before, "results": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    c200_eval.save_json(output, report)
    print(json.dumps({"report": str(output)}))


if __name__ == "__main__":
    main()
