"""Offline epoch-2 dispute evaluation; freeze on C200 cal/dev before diagnostic blind.

Default invocation creates frozen-disputes.json and disputes-report.json. --extra
scores a local labelled JSONL with that frozen configuration, without reselection.
Only aggregate metrics and input hashes are written, never text or predictions.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import c200_eval as c200
import colab_disputes_data as data
import colab_disputes_train as training
import rush_engine
import scraber80
import v6_restore

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / training.BASE
MODELS = ("tiny2", "linear")
ROUTES = ("protected", "conflict")
CHECKSUMS = {
    "tiny2": "f6be343941667a448eab10444eb459112434ccc296e66033d29b3b2ba620c19b",
    "linear": "3f6f10fa069d69f485eab2b288d4b19ed09df25257eae2d03627de785d565830",
}
POLICY = {
    "extra_fp": 10,
    "addition_grid": [.5, .7, .8, .9, .95, .98, .995, 1.0],
    "conflict_grid": [.95, .98, .995, 1.0],
    "margin_grid": [.3, .5],
    "incumbent_max": .2,
    "conflict_dev_q_gain_over_protected": .002,
    "baseline": "v6_restore integration with original C200 thresholds",
    "protected": "retain every baseline span; add nonoverlapping trained-pool hypotheses",
    "conflict": "protected plus same-boundary retyping of exactly one incumbent; "
                "require E8/sparse support, positive domain evidence, negative incumbent "
                "domain evidence, low incumbent probability, strict threshold and margin",
    "selection": "per model: positive dev Q51 uplift and FP <= baseline+10; "
                 "conflict additionally beats protected Q51 by >=.002, "
                 "with no more FP or harmed documents; otherwise abstain to base",
    "harmed_improved": "documents with increased/decreased exact symmetric-difference error; "
                       "also count lost/gained exact true positives separately",
}


def offline():
    for key, value in {
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1", "TOKENIZERS_PARALLELISM": "false",
        "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "RAYON_NUM_THREADS": "1",
    }.items():
        os.environ[key] = value


def encode(records, tokenizer, cfg, schema):
    """The training segments, marked_ids, padding-to-eight, and feature layout."""
    import torch

    segments = []
    for row in records:
        left, opening, rest = row["text"].partition(training.MARKERS[0])
        span, closing, right = rest.partition(training.MARKERS[1])
        if not opening or not closing or not span or any(
            marker in part for marker in training.MARKERS for part in (left, span, right)
        ):
            raise ValueError("Missing or ambiguous candidate markers")
        segments.extend((left, span, right))
    pieces = tokenizer(segments, add_special_tokens=False, verbose=False,
                       return_attention_mask=False, return_token_type_ids=False)["input_ids"]
    sequences = [training.marked_ids(*pieces[3*i:3*i+3], tokenizer, cfg.length)
                 for i in range(len(records))]
    width = min(cfg.length, (max(len(s[0]) for s in sequences) + 7) // 8 * 8)
    ids = torch.full((len(records), width), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids, dtype=torch.bool)
    extra = torch.zeros((len(records), len(schema["types"]) + len(schema["evidence"])))
    for i, (row, (seq, _, _)) in enumerate(zip(records, sequences, strict=True)):
        ids[i, :len(seq)] = torch.tensor(seq)
        mask[i, :len(seq)] = True
        extra[i, schema["types"][row["type"]]] = 1
        for key, value in row.get("evidence", {}).items() if cfg.evidence else ():
            if not math.isfinite(value):
                raise ValueError("Non-finite evidence")
            # Unknown inference features were absent (zero) in the training schema.
            if key in schema["evidence"]:
                extra[i, len(schema["types"]) + schema["evidence"][key]] = value
    return ids, mask, torch.tensor([s[1] for s in sequences]), torch.tensor([s[2] for s in sequences]), extra


class Scorer:
    def __init__(self, name):
        import torch
        from transformers import AutoTokenizer

        path = BASE / name / "epoch-2.pt"
        if training.checkpoint_sha(path) != CHECKSUMS[name]:
            raise ValueError("Unexpected epoch-2 checkpoint checksum")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        meta = ck["meta"]
        self.cfg = training.Config(linear=name == "linear")
        if (ck["epoch"] != 2 or ck["seen"] != training.POS + training.NEG
                or meta["format"] != 1 or meta["fit_sha256"] != training.FIT_SHA
                or meta["rows"] != training.POS + training.NEG
                or meta["model"] != training.MODEL or meta["revision"] != training.REVISION
                or meta["config"] != training.asdict(self.cfg)):
            raise ValueError("Checkpoint training metadata mismatch")
        self.tokenizer = AutoTokenizer.from_pretrained(
            training.MODEL, revision=training.REVISION, use_fast=True,
            trust_remote_code=False, local_files_only=True)
        self.tokenizer.add_special_tokens({"additional_special_tokens": list(training.MARKERS)})
        if self.tokenizer.convert_tokens_to_ids(list(training.MARKERS)) != meta["markers"]:
            raise ValueError("Tokenizer candidate marker mismatch")
        self.schema = meta["schema"]
        for mapping in self.schema.values():
            if mapping != {k: i for i, k in enumerate(sorted(mapping))}:
                raise ValueError("Noncanonical training feature schema")
        self.model = training.make_model(self.cfg, self.tokenizer, self.schema).cpu().eval()
        self.model.load_state_dict(ck["model"], strict=True)
        self.tokenizer_sha256 = hashlib.sha256(
            self.tokenizer.backend_tokenizer.to_str().encode()).hexdigest()

    def __call__(self, examples):
        import torch

        examples = [(s, row) for s, row in examples if row["type"] in self.schema["types"]]
        scores = {}
        with torch.inference_mode():
            for off in range(0, len(examples), self.cfg.batch):
                batch = examples[off:off+self.cfg.batch]
                values = self.model(*encode([r for _, r in batch], self.tokenizer,
                                            self.cfg, self.schema)).sigmoid().tolist()
                if any(not math.isfinite(v) for v in values):
                    raise ValueError("Non-finite model score")
                scores.update(zip((s for s, _ in batch), values, strict=True))
        return scores


def decode(base, scores, records, config):
    if config["route"] == "base":
        return set(base)
    if config["route"] not in ROUTES:
        raise ValueError("Unknown dispute route")
    retained = set(base)
    if config["route"] == "conflict":
        replacements = []
        for span, p in scores.items():
            overlaps = {s for s in base if rush_engine._overlaps(span, {s})}
            if span in base or len(overlaps) != 1:
                continue
            old = next(iter(overlaps))
            ev = records[span]["evidence"]
            old_ev = records.get(old, {}).get("evidence", {})
            if (span[:2] != old[:2] or span[2] == old[2]
                    or not (ev.get("e8") or ev.get("sparse"))
                    or not any(k.startswith("hypothesis:") and v > 0 for k, v in ev.items())
                    or not any(k.startswith("hypothesis:") and v < 0 for k, v in old_ev.items())
                    or old not in scores or scores[old] > POLICY["incumbent_max"]
                    or p <= config["conflict_threshold"] or p - scores[old] <= config["margin"]):
                continue
            replacements.append((p - scores[old], span, old))
        used = set()
        for _, span, old in sorted(replacements, reverse=True):
            if old not in used:
                retained.remove(old)
                retained.add(span)
                used.add(old)
    # Never turn rejection of an incumbent into deletion; output is base on abstention.
    return rush_engine.select(retained, scores, config["addition_threshold"])


class Pipeline:
    def __init__(self, labels):
        import joblib
        import c200_train

        self.labels = labels
        self.engine = c200_train.load_engine()
        self.verifier = joblib.load(c200.DIRECTORY / "verifier.joblib")

    def baseline(self, text):
        return v6_restore.predict(text, self.engine, self.verifier, self.labels,
                                  v6_restore.ORIGINAL_THRESHOLDS, "integration")

    def prepare(self, text, scorer):
        base = self.baseline(text)
        # Reuse the training generator verbatim, including the unprojected pool
        # when computing conflict counts and source membership evidence.
        examples = list(data.examples(text, self.engine))
        scores = {s: p for s, p in scorer(examples).items() if s[2] in self.labels}
        return base, scores, dict(examples)

    def predict(self, text, scorer, config):
        if config["route"] == "base":
            return self.baseline(text), (set(), {})
        base, scores, records = self.prepare(text, scorer)
        return decode(base, scores, records, config), (base, scores)


def summarize(rows, predictions, bases, labels, pools=None):
    meter = scraber80.Metrics(labels)
    counts = dict(harmed=0, improved=0, changed=0, lost_tp=0, gained_tp=0,
                  routed_documents=0, candidate_hypotheses=0, candidate_gold=0,
                  missing_base_gold=0, recoverable_missing_gold=0)
    for i, (row, pred, base) in enumerate(zip(rows, predictions, bases, strict=True)):
        gold = c200.gold(row, labels)
        pred, base = ({s for s in group if s[2] in labels} for group in (pred, base))
        meter.add(c200.projected(row, labels), pred)
        counts["harmed"] += len(pred ^ gold) > len(base ^ gold)
        counts["improved"] += len(pred ^ gold) < len(base ^ gold)
        counts["changed"] += pred != base
        counts["lost_tp"] += len((base & gold) - pred)
        counts["gained_tp"] += len((pred & gold) - base)
        if pools is not None:
            pool = set(pools[i])
            counts["routed_documents"] += bool(pool)
            counts["candidate_hypotheses"] += len(pool)
            counts["candidate_gold"] += len(pool & gold)
            counts["missing_base_gold"] += len(gold - base)
            counts["recoverable_missing_gold"] += len((gold - base) & pool)
    report = meter.report()
    report["Q51"] = report["Q"]
    report["vs_baseline"] = {k: counts[k] for k in ("harmed", "improved", "changed", "lost_tp", "gained_tp")}
    report["coverage"] = {k: v for k, v in counts.items() if k not in report["vs_baseline"]}
    report["coverage"]["document_fraction"] = counts["routed_documents"] / len(rows)
    return report


def cached_report(rows, cache, labels, config):
    return summarize(rows, [decode(*item, config) for item in cache],
                     [b for b, _, _ in cache], labels, [s for _, s, _ in cache])


def calibrate(rows, cache, labels):
    base = cached_report(rows, cache, labels, {"route": "base"})
    cap = base["FP"] + POLICY["extra_fp"]
    grid = []
    for t in POLICY["addition_grid"]:
        cfg = {"route": "protected", "addition_threshold": t}
        report = cached_report(rows, cache, labels, cfg)
        grid.append({"config": cfg, "Q51": report["Q51"], "FP": report["FP"], "exact_f1": report["exact_f1"]})
    def best(points):
        return max((p for p in points if p["FP"] <= cap),
                   key=lambda p: (p["Q51"], p["exact_f1"], -p["FP"],
                                  p["config"]["addition_threshold"],
                                  p["config"].get("conflict_threshold", 1),
                                  p["config"].get("margin", 1)))["config"]
    protected = best(grid)
    conflicts = []
    for t in POLICY["conflict_grid"]:
        for margin in POLICY["margin_grid"]:
            cfg = {**protected, "route": "conflict", "conflict_threshold": t, "margin": margin}
            report = cached_report(rows, cache, labels, cfg)
            conflicts.append({"config": cfg, "Q51": report["Q51"], "FP": report["FP"], "exact_f1": report["exact_f1"]})
    return {"protected": protected, "conflict": best(conflicts)}, {"fp_cap": cap, "grid": grid + conflicts}


def select_route(base, reports):
    accepted = {"base": True}
    for route in ROUTES:
        r = reports[route]
        accepted[route] = r["Q51"] > base["Q51"] and r["FP"] <= base["FP"] + POLICY["extra_fp"]
    conflict, protected = reports["conflict"], reports["protected"]
    accepted["conflict"] &= (
        conflict["Q51"] >= protected["Q51"] + POLICY["conflict_dev_q_gain_over_protected"]
        and conflict["FP"] <= protected["FP"]
        and conflict["vs_baseline"]["harmed"] <= protected["vs_baseline"]["harmed"])
    points = {"base": base, **{r: reports[r] for r in ROUTES}}
    return max((r for r in points if accepted[r]),
               key=lambda r: (points[r]["Q51"], -points[r]["FP"], r == "base", r == "protected")), accepted


def measure(rows, pipeline, scorer, config, labels, bases):
    for row in rows[:3]:
        pipeline.predict(row["text"], scorer, config)
    predictions, pools, wall = [], [], []
    for row in rows:
        start = time.perf_counter()
        pred, (_, scores) = pipeline.predict(row["text"], scorer, config)
        wall.append((time.perf_counter() - start) * 1000)
        predictions.append(pred)
        pools.append(scores)
    report = summarize(rows, predictions, bases, labels, pools)
    report["latency"] = {"threads": 1, "device": "cpu", "full_route": True,
                         "cached": False, "samples": len(wall),
                         "p50_ms": statistics.median(wall),
                         "p95_ms": sorted(wall)[math.ceil(.95 * len(wall)) - 1]}
    return report


def fingerprints():
    paths = {f"checkpoint:{name}": BASE / name / "epoch-2.pt" for name in MODELS}
    paths.update({f"source:{p.stem}": p for p in Path(__file__).parent.glob("*.py")
                  if not p.name.startswith("test_")})
    return {**c200.fingerprints(c200.DIRECTORY),
            **{k: scraber80.file_hash(p) for k, p in paths.items()}}


def evaluate_split(rows, pipeline, scorers, configs, decisions, labels):
    bases = [pipeline.baseline(r["text"]) for r in rows]
    result = {"baseline": measure(rows, pipeline, None, {"route": "base"}, labels, bases)}
    for name in MODELS:
        result[name] = {route: measure(rows, pipeline, scorers[name], configs[name][route], labels, bases)
                        for route in ROUTES}
        route = decisions[name]["selected_route"]
        result[name]["selected_route"] = route
        result[name]["selected"] = result["baseline"] if route == "base" else result[name][route]
    return result


def run(args):
    import torch
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    labels, all_labels = scraber80.inventory()
    before = fingerprints()
    frozen_path = BASE / "frozen-disputes.json"
    if args.output.exists() or (not args.extra and frozen_path.exists()):
        raise FileExistsError("Refusing to overwrite evaluation artifacts")
    if args.extra:
        # No discovery of other datasets and no path-based access to closed tests.
        if any("closed" in part.lower() or "test" in part.lower() for part in args.extra.resolve().parts):
            raise ValueError("Closed/test paths are outside this evaluator's scope")
        frozen = json.loads(frozen_path.read_text())
        if frozen["policy"] != POLICY or frozen["hashes"] != before or frozen["labels"] != list(labels):
            raise ValueError("Frozen policy or input fingerprint changed")
    with threadpool_limits(limits=1), torch.inference_mode():
        scorers = {name: Scorer(name) for name in MODELS}
        tokenizer_hashes = {k: s.tokenizer_sha256 for k, s in scorers.items()}
        if len(set(tokenizer_hashes.values())) != 1:
            raise ValueError("Model tokenizers differ")
        pipeline = Pipeline(labels)
        results = {}
        if args.extra:
            if tokenizer_hashes != frozen["tokenizers"]:
                raise ValueError("Frozen tokenizer changed")
            rows = c200.load_rows(args.extra, all_labels)
            for keys in frozen["split_keys"].values():
                c200.audit_keys(keys, c200.split_keys(rows))
            results["extra"] = evaluate_split(rows, pipeline, scorers, frozen["configs"], frozen["decisions"], labels)
            inputs = {"extra_sha256": scraber80.file_hash(args.extra)}
        else:
            rows = {s: c200.load_rows(c200.DIRECTORY / f"{s}.jsonl", all_labels) for s in ("cal", "dev")}
            if len(rows["cal"]) != c200.POLICY["cal_documents"]:
                raise ValueError("Unexpected calibration size")
            c200.audit_splits(rows["cal"], rows["dev"])
            configs, decisions, calibration = {}, {}, {}
            for name in MODELS:
                print(f"Calibrating {name} on cal only", flush=True)
                cache = [pipeline.prepare(r["text"], scorers[name]) for r in rows["cal"]]
                configs[name], calibration[name] = calibrate(rows["cal"], cache, labels)
            for split in ("cal", "dev"):
                print(f"Measuring {split} end-to-end CPU", flush=True)
                # Selection is below, and cannot change thresholds.
                results[split] = evaluate_split(rows[split], pipeline, scorers, configs,
                                               {n: {"selected_route": "base"} for n in MODELS}, labels)
            for name in MODELS:
                route, accepted = select_route(results["dev"]["baseline"], results["dev"][name])
                decisions[name] = {"selected_route": route, "accepted": accepted}
            frozen = {"format": 1, "policy": POLICY, "labels": list(labels), "hashes": before,
                      "tokenizers": tokenizer_hashes, "configs": configs, "decisions": decisions,
                      "calibration": calibration,
                      "split_keys": {s: c200.split_keys(r) for s, r in rows.items()}}
            if fingerprints() != before:
                raise ValueError("Inputs changed before freezing")
            c200.save_json(frozen_path, frozen)
            # Only now open original C200 blind labels. This split has historical
            # prior exposure in this repository; it is diagnostic, not a new test.
            print("Configuration persisted; evaluating original C200 diagnostic blind", flush=True)
            rows["blind"] = c200.load_rows(c200.DIRECTORY / "blind.jsonl", all_labels)
            for split in ("cal", "dev"):
                c200.audit_splits(rows[split], rows["blind"])
            results["blind"] = evaluate_split(rows["blind"], pipeline, scorers, configs, decisions, labels)
            for split in ("cal", "dev"):
                for name in MODELS:
                    route = decisions[name]["selected_route"]
                    results[split][name]["selected_route"] = route
                    results[split][name]["selected"] = (results[split]["baseline"] if route == "base"
                                                         else results[split][name][route])
            # Record blind keys only after its diagnostic evaluation, not for selection.
            inputs = {s: before[f"{s}.jsonl"] for s in rows}
        if fingerprints() != before:
            raise ValueError("Inputs changed during evaluation")
    report = {"format": 1, "offline": True, "device": "cpu", "threads": 1,
              "diagnostic_blind_previously_seen": True, "closed_test_accessed": False,
              "frozen_sha256": scraber80.file_hash(frozen_path), "inputs": inputs,
              "checkpoints_sha256": CHECKSUMS, "policy": POLICY,
              "decisions": frozen["decisions"], "configs": frozen["configs"],
              "torch": str(torch.__version__), "results": results}
    c200.save_json(args.output, report)
    print(json.dumps({"report": str(args.output), "decisions": report["decisions"]}))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, help="Local labelled C200-schema JSONL; frozen config only")
    parser.add_argument("--output", type=Path, help="New aggregate JSON report path")
    args = parser.parse_args(argv)
    args.output = args.output or BASE / ("extra-disputes-report.json" if args.extra else "disputes-report.json")
    offline()
    run(args)


if __name__ == "__main__":
    main()
