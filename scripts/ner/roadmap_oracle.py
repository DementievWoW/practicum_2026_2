"""Post-hoc candidate availability on the already seen synthetic confirmation set."""

import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

from scipy.optimize import linear_sum_assignment

MODES = {
    "typed_exact": (True, 1),
    "typed_iou50": (True, .5),
    "boundary_typed_overlap": (True, 0),
    "retype_exact": (False, 1),
    "retype_iou50": (False, .5),
    "boundary_and_retype_overlap": (False, 0),
}
CAUSES = ("typed_exact", "exact_wrong_type", "exact_untyped", "typed_boundary_only",
          "overlap_without_type", "no_overlap")


def iou(left, right):
    a, b = left
    x, y = right
    return max(0, min(b, y) - max(a, x)) / (max(b, y) - min(a, x))


def match(gold, pool, typed, threshold):
    """Maximize match count, then IoU, using each physical interval at most once."""
    if not gold or not pool:
        return {}
    intervals = sorted(pool)
    overlaps = [[iou((a, b), ab) for ab in intervals] for a, b, _ in gold]
    bonus = len(gold) + 1
    scores = [[bonus + value if value > 0 and value >= threshold
               and (not typed or label in pool[ab]) else 0
               for ab, value in zip(intervals, row, strict=True)]
              for (_, _, label), row in zip(gold, overlaps, strict=True)]
    ii, jj = linear_sum_assignment(scores, maximize=True)
    return {int(i): overlaps[i][j] for i, j in zip(ii, jj, strict=True) if scores[i][j]}


def cause(span, pool):
    a, b, label = span
    if (a, b) in pool:
        votes = pool[a, b]
        return ("typed_exact" if label in votes else
                "exact_wrong_type" if votes else "exact_untyped")
    votes = [labels for (x, y), labels in pool.items() if a < y and x < b]
    if any(label in labels for labels in votes):
        return "typed_boundary_only"
    return "overlap_without_type" if votes else "no_overlap"


def union(*pools):
    output = defaultdict(set)
    for pool in pools:
        for ab, labels in pool.items():
            output[ab].update(labels)
    return dict(output)


def typed_pool(spans, text, labels):
    pool = defaultdict(set)
    for a, b, label in spans:
        if label in labels and 0 <= a < b <= len(text):
            pool[a, b].add(label)
    return dict(pool)


def report(golds, pools, labels):
    counts = Counter(k for g in golds for _, _, k in g)
    per_class = {k: {"gold": counts[k], "exact_gap_causes": dict.fromkeys(CAUSES, 0),
                     "matches": dict.fromkeys(MODES, 0), "iou50_sum": 0.0,
                     "same_type_overlap_on_exact_retype_case": 0} for k in labels}
    for gold, pool in zip(golds, pools, strict=True):
        for a, b, k in gold:
            kind = cause((a, b, k), pool)
            per_class[k]["exact_gap_causes"][kind] += 1
            if kind in ("exact_wrong_type", "exact_untyped"):
                per_class[k]["same_type_overlap_on_exact_retype_case"] += any(
                    a < y and x < b and k in votes for (x, y), votes in pool.items())
        for mode, settings in MODES.items():
            for idx, overlap in match(gold, pool, *settings).items():
                stats = per_class[gold[idx][2]]
                stats["matches"][mode] += 1
                if mode == "typed_iou50":
                    stats["iou50_sum"] += overlap
    for stats in per_class.values():
        stats["typed_exact_gap"] = stats["gold"] - stats["matches"]["typed_exact"]
        stats["typed_iou50_gap"] = stats["gold"] - stats["matches"]["typed_iou50"]
    total = sum(counts.values())
    metrics = {}
    for mode in MODES:
        matched = sum(c["matches"][mode] for c in per_class.values())
        metrics[mode] = {"matched": matched, "recall": matched / total,
                         "macro_recall": sum(c["matches"][mode] / c["gold"]
                                             for c in per_class.values()) / len(labels)}
    metrics["typed_iou50"]["iou_weighted_recall"] = (
        sum(c["iou50_sum"] for c in per_class.values()) / total)
    return {"intervals": sum(map(len, pools)),
            "typed_candidates": sum(len(v) for pool in pools for v in pool.values()),
            "untyped_intervals": sum(not v for pool in pools for v in pool.values()),
            "aggregate": metrics,
            "exact_gap_causes": {k: sum(c["exact_gap_causes"][k] for c in per_class.values())
                                 for k in CAUSES},
            "per_class": per_class}


def main():
    from hybrid_confirm import generate
    from balance_hybrid import (
        OUT, decode, foundations_with_e8, load_checkpoint, model_scores, n, s, save, torch,
    )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dest = OUT.parent / "roadmap/oracle.json"
    if dest.exists():
        raise FileExistsError(dest)
    frozen_path = OUT / "confirmation.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    e8_path = s.ROOT / "experiments/ner/lex-pilot/E8.pt"
    b7_path = OUT / "B7/model.pt"
    scripts = Path(__file__).parent
    paths = {"confirmation_script": scripts / "hybrid_confirm.py", "rules": scripts / "pii_rules.py",
             "hybrid_script": scripts / "balance_hybrid.py", "b7": b7_path, "e8": e8_path}
    hashes = {k: s.file_hash(path) for k, path in paths.items()}
    model, meta = load_checkpoint(b7_path)
    if (meta["arm"], meta["types"]) != ("B7", n.TYPES):
        raise ValueError("Unexpected B7 checkpoint metadata")
    hashes["b7_selected_train"] = meta["train"]
    rows = generate()
    payload = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    hashes["holdout_jsonl"] = sha256(payload.encode()).hexdigest()
    if any(v != frozen["sha256"][k] for k, v in hashes.items()):
        raise ValueError("Inputs differ from frozen confirmation")
    labels = set(n.LABELS)
    golds = [sorted(s.s.gold_set(row)) for row in rows]
    if len(labels) != 51 or Counter(k for gold in golds for _, _, k in gold) != dict.fromkeys(labels, 6):
        raise ValueError("Expected six gold spans for each of the 51 classes")

    foundations = foundations_with_e8(e8_path)
    plain, enhanced = foundations["no_e8"], foundations["e8"]
    pools = defaultdict(list)
    meters = {name: s.Metrics(n.LABELS) for name in frozen["frozen"]}
    with torch.inference_mode():
        for row in rows:
            text = row["text"]
            published = plain.raw(text)
            real = {"rules_published": typed_pool(published, text, labels),
                    "rules_and_structural": plain.propose(text),
                    "e8_native": typed_pool(enhanced.crf(text), text, labels)}
            scores = {}
            for name, foundation in foundations.items():
                for shifted in (False, True):
                    values = model_scores(text, foundation, model, shifted)
                    scores[name, shifted] = values
                    stage = "shifted" if shifted else "unshifted"
                    real[f"b7_{name}_{stage}"] = typed_pool(values, text, labels)
            real["E1"] = union(*(p for name, p in real.items() if not name.endswith("_shifted")))
            real["E2"] = union(real["E1"], real["b7_no_e8_shifted"], real["b7_e8_shifted"])
            for name, pool in real.items():
                pools[name].append(pool)
            for name, config in frozen["frozen"].items():
                spans = published if config["mode"] == "rules" else decode(
                    config["mode"], published, scores[config["source"], config["offsets"]],
                    config["calibration"]["threshold"])
                meters[name].add(row, spans)

    decoded = {name: meter.report() for name, meter in meters.items()}
    for name, result in decoded.items():
        if any(result[k] != frozen["results"][name][k]
               for k in ("Q", "exact_f1", "TP", "FP", "FN", "empty_fp", "per_class")):
            raise ValueError(f"Frozen decoded confirmation results failed parity: {name}")
    stats = {name: report(golds, values, n.LABELS) for name, values in pools.items()}
    e1, e2 = stats["E1"], stats["E2"]
    for label, cls in e2["per_class"].items():
        exact = cls["matches"]["typed_exact"]
        cls["exact_added_over_E1"] = exact - e1["per_class"][label]["matches"]["typed_exact"]
        cls["decoded_exact_gap"] = {name: exact - result["per_class"][label]["tp"]
                                    for name, result in decoded.items()}
    dest.parent.mkdir(exist_ok=True)
    save(dest, {
        "scope": "Already seen hybrid confirmation: synthetic Russian only, no final/private tests.",
        "documents": len(rows), "empty_documents": sum(not g for g in golds),
        "labels": list(n.LABELS), "gold": sum(map(len, golds)),
        "sha256": {**hashes, "confirmation_report": s.file_hash(frozen_path),
                   "oracle_script": s.file_hash(__file__),
                   **{name: s.file_hash(scripts / name) for name in (
                       "balance_eval.py", "scraber.py", "scraber80.py", "v3_run.py",
                       "v3_fields.py", "v3_lexicon.py", "lex_speed.py")}},
        "sources": {
            "rules_published": "Selected pii_rules output.",
            "rules_and_structural": "Actual pre-decoding rule/field/lexicon votes and untyped field intervals.",
            "e8_native": "Compact E8 CRF decoded token spans mapped to source character offsets.",
            "b7": "Actual top-1 B7 type, pre-threshold and pre-WIS, on each foundation. "
                  "Shifted uses the actual argmax offsets and drops invalid intervals.",
            "E1": "Union of published rules, pre-decoding proposals, E8 and unshifted B7 (both foundations).",
            "E2": "E1 plus actual shifted B7 candidates (both foundations); no enumerated character/token jitter, "
                  "gold endpoints, or additional token expander in the measured route.",
        },
        "objective": "Gold-aware one-to-one assignment per document, maximum pair count then sum IoU; "
                     "each physical candidate interval is usable once, even with multiple labels. "
                     "Distinct overlapping intervals may both be assigned; no WIS, confidence or FP budget. "
                     "These are coverage diagnostics, not an upper bound on official score.",
        "diagnostics": "Boundary overlap keeps the generated type and requires positive overlap; retype "
                       "ignores type, including on unlabeled intervals, but cannot move endpoints. "
                       "Boundary-and-retype overlap permits both hypothetically. Exact-gap causes are "
                       "per-gold, prioritize an exact interval, and are not assignment deltas. "
                       "The same-type-overlap field records alternate boundary evidence in exact retype cases.",
        "decoded_frozen_parity": decoded,
        "pools": stats,
    })
    for name, pool in stats.items():
        print(name, {k: v["matched"] for k, v in pool["aggregate"].items()}, flush=True)
    print(dest, flush=True)


if __name__ == "__main__":
    main()
