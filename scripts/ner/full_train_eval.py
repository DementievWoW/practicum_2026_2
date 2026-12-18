"""Evaluate completed cycle_bert checkpoints on the two frozen NER splits."""

import argparse
import json
import os
from collections import Counter
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FULL = ROOT / "experiments/ner/ml_scraber/full"
CYCLE_DATA = ROOT / "experiments/ner/cycle/data"
ROADMAP_SHA = "0d41481a340815673d01ce245fddc1280c7e11ded232b5e999c5af30749f6492"
CYCLE_SHA = "bae88c2243eb748b0a4bc395d0eff18e65d5e16a81ad0e18fdcaac90f26f8b32"


def load_cycle_holdout(entry, labels, evaluation):
    raw = evaluation.pinned_bytes(CYCLE_DATA / "holdout.jsonl", entry["sha256"])
    rows, ids, coverage = [], set(), Counter()
    allowed = frozenset(labels)
    for line in raw.splitlines():
        row = json.loads(line)
        if row["id"] in ids:
            raise ValueError("Duplicate cycle holdout document ID")
        ids.add(row["id"])
        projected = evaluation.scraber80.project(row, labels, allowed)
        coverage.update(e["type"] for e in projected["entities"])
        rows.append({**projected, "language": row["language"]})
    if not rows or len(rows) != entry["rows"] or dict(coverage) != entry["label_counts"]:
        raise ValueError("Cycle holdout counts do not match its manifest")
    return rows


def predict_prior(text, rules, foundation, model, threshold, hybrid):
    fixed = rules(text)
    scores = hybrid.model_scores(text, foundation, model, offsets=True)
    return hybrid.decode("additive", fixed, scores, threshold)


def run(args):
    import balance_hybrid as hybrid
    import cycle_bert as bert
    import roadmap_eval as evaluation
    from roadmap_hybrid import B7_SHA, FP_BUDGET, PRIOR, RULES_SHA, TRAIN_SHA

    bert.torch.set_num_threads(1)
    bert.torch.set_num_interop_threads(1)
    hash_file = evaluation.scraber80.file_hash
    pin = evaluation.pinned_bytes
    roadmap = json.loads(pin(evaluation.CONTROL_MANIFEST, ROADMAP_SHA))
    cycle = json.loads(pin(CYCLE_DATA / "manifest.json", CYCLE_SHA))
    label_path = evaluation.scraber80.LABELS
    label_sha = roadmap["inputs"][str(label_path.relative_to(ROOT))]
    label_map = json.loads(pin(label_path, label_sha))
    names = tuple(label_map[str(i)] for i in range(1, 71))
    if (len(label_map) != 70 or len(set(names)) != 70
            or list(names[:51]) != list(hybrid.n.LABELS)
            or set(names) != set(cycle["allowed_labels"])):
        raise ValueError("Incompatible 51/70 label inventories")

    final = roadmap["splits"]["final"]
    holdout = cycle["splits"]["holdout"]
    blocked_training = {final["sha256"], holdout["sha256"], cycle["input"]["sha256"]}
    checkpoints = {}
    for model in bert.MODELS:
        for size in bert.LABEL_COUNTS:
            name = f"{model}-{size}"
            directory = args.checkpoints / name
            if not directory.exists():
                continue
            meta_path = directory / "metadata.json"
            raw = meta_path.read_bytes()
            meta = json.loads(raw)
            if meta["labels"] != list(names[:size]):
                raise ValueError(f"Noncanonical checkpoint label order: {name}")
            if meta["train_sha256"] in blocked_training:
                raise ValueError(f"Checkpoint used a holdout or its unsplit source: {name}")
            checkpoints[name] = {"model": model, "labels": size,
                                 "metadata_sha256": evaluation.sha256(raw),
                                 "weights_sha256": hash_file(directory / "weights.pt"),
                                 "train_sha256": meta["train_sha256"]}
    if not checkpoints:
        raise ValueError(f"No cycle_bert checkpoints under {args.checkpoints}")

    rules_path = Path(evaluation.pii_rules.__file__)
    b7_path = hybrid.OUT / "B7/model.pt"
    e8_path = ROOT / "experiments/ner/lex-pilot/E8.pt"
    if hash_file(rules_path) != RULES_SHA or hash_file(b7_path) != B7_SHA:
        raise ValueError("Frozen rules or B7 checkpoint changed")
    b7, metadata = hybrid.load_checkpoint(b7_path)
    if (metadata["arm"], metadata["types"], metadata["train"]) != ("B7", hybrid.n.TYPES, TRAIN_SHA):
        raise ValueError("Unexpected B7 checkpoint metadata")
    e8 = hybrid.foundations_with_e8(e8_path)["e8"]

    splits = {
        "roadmap_final": evaluation.load_controls(evaluation.CONTROL_MANIFEST, roadmap, "final", names),
        "cycle_holdout": load_cycle_holdout(holdout, names, evaluation),
    }
    results = {split: {} for split in splits}

    def measure(name, predictor):
        for split, rows in splits.items():
            results[split][name] = evaluation.measure(rows, predictor, names, args.warmup)

    rules = partial(evaluation.rules_predict, allowed=frozenset(names))
    with bert.torch.inference_mode():
        measure("rules", rules)
        measure("prior+25", partial(predict_prior, rules=rules, foundation=e8,
                                    model=b7, threshold=PRIOR["common"], hybrid=hybrid))
        for name, spec in checkpoints.items():
            predictor = bert.load(args.checkpoints, spec["labels"], spec["model"])
            measure(name, predictor)
            measure(f"rules+{name}", partial(evaluation.protected_predict, rules=rules, model=predictor))
            del predictor

    for methods in results.values():
        baseline = methods["rules"]["scores"]["all"]
        for point in methods.values():
            point["delta_vs_rules"] = {
                size: {key: score[key] - baseline[size][key]
                       for key in ("Q", "exact_f1", "TP", "FP", "FN", "empty_fp")}
                for size, score in point["scores"]["all"].items()
            }
        prior = methods["prior+25"]
        prior["within_prior_fp_budget_51"] = prior["delta_vs_rules"]["51"]["FP"] <= FP_BUDGET

    return {
        "format_version": 1,
        "labels": {"51": names[:51], "70": names},
        "labels_sha256": label_sha,
        "splits": {key: {"manifest_sha256": digest, "sha256": entry["sha256"], "rows": entry["rows"]}
                   for key, digest, entry in (("roadmap_final", ROADMAP_SHA, final),
                                              ("cycle_holdout", CYCLE_SHA, holdout))},
        "checkpoints_root": str(args.checkpoints.resolve()),
        "checkpoints": checkpoints,
        "baseline_sha256": {"rules": RULES_SHA, "B7": B7_SHA, "E8": hybrid.E8_HASH},
        "policy": {"torch_version": str(bert.torch.__version__), "torch_threads": 1,
                   "projection": "project gold and predictions after decoding",
                   "hybrid": "retain rules; add only non-overlapping model spans",
                   "prior+25": {**PRIOR, "calibration_fp_budget": FP_BUDGET},
                   "limits": "No tuning or selection. The prior budget is not enforced on either split. "
                             "Checkpoint digests do not prove training-data disjointness. Q is local."},
        "results": results,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=FULL,
                        help="cycle_bert --out root (default: experiments/ner/ml_scraber/full)")
    parser.add_argument("--warmup", type=int, default=8, help="untimed calls per split and method")
    args = parser.parse_args(argv)
    output = FULL / "eval-report.json"
    if args.warmup < 0 or output.exists():
        parser.error("Require nonnegative --warmup and a new report at " + str(output))

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["HF_HUB_OFFLINE"] = "1"
    report = run(args)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(output)


if __name__ == "__main__":
    main()
