"""Offline E5/E6/E8 protected Q51 additive ablation. See freeze/final --help."""

import argparse
import json
import platform
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from statistics import median

from balance_eval import n, s, torch
from balance_hybrid import E8_HASH, OUT, load_checkpoint, overlaps, save
from lex_features import _TOKEN
from lex_run import Lex, examples, infer
from lex_speed import compact

PILOTS = {
    "E5": "396f1f04ea9c276285647080376c7392f73a00be6e63bc095c1296ef0dd4c9fb",
    "E6": "de76a3d7ad9800d1d74e0dfe4ad7b413f13e1101b333137c270efc0a234b32ad",
    "E8": E8_HASH,
}
B7_SHA = "2ddbcb393c5bd3443ef933920c74219aca23b73535fced6381aa3bb9132f9d74"
TRAIN_SHA = "09ab9f66c5aadfb77a2590408a263a3d2cbd6bf4989e326f0fafa1bbafeb1d2a"
RULES_SHA = "8fc338e35a844c6f62f20171eb92356fe5001862881f699cb0417bb7c6e10d38"
LABELS = frozenset(n.LABELS)
BOUNDARIES = ("none", "offset", "token")
FP_BUDGET = 25
MIN_FAMILIES = 3
MIN_EXAMPLES_PER_OUTCOME = 2
SHRINK_FAMILIES = 8
PRIOR = {"pilot": "E8", "boundary": "offset", "common": .90, "groups": {}}
POLICY_VERSION = 1
SUMMARY = ("Q", "exact_f1", "TP", "FP", "FN", "documents", "empty", "empty_fp")
SLICES = ("language", "source", "kind")


@dataclass(frozen=True)
class Proposal:
    interval: tuple
    shifted: tuple
    label: str
    confidence: float
    source: str


def checked_bytes(path, expected):
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"Expected a SHA-256 for {path.name}")
    content = path.read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Hash mismatch for {path.name}")
    return content


def read_split(path, sha, split):
    rows = []
    for i, line in enumerate(checked_bytes(path, sha).splitlines(), 1):
        row = json.loads(line)
        if row.get("split") != split or row.get("synthetic") is False:
            raise ValueError(f"Expected E0 {split}, row {i}")
        for key in ("id", "template_id", "language", "kind", "text"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Missing {key} in {split}, row {i}")
        if (row["language"] not in ("en", "ru", "mixed")
                or row["kind"] not in ("positive", "hard_negative", "multi")
                or row.get("sha256") != sha256(row["text"].encode()).hexdigest()):
            raise ValueError(f"Invalid E0 metadata or text digest in {split}, row {i}")
        for entity in row["entities"]:
            if "type" not in entity:
                entity["type"] = entity["label"]
            if "label" in entity and entity["label"] != entity["type"]:
                raise ValueError(f"Conflicting labels in {split}, row {i}")
        projected = s.project(row, n.LABELS, n.ALL)
        end = 0
        for entity in sorted(row["entities"], key=lambda e: (e["start"], e["end"])):
            a, b = entity["start"], entity["end"]
            if a < end or entity.get("text", row["text"][a:b]) != row["text"][a:b]:
                raise ValueError(f"Invalid gold in {split}, row {i}")
            end = b
        rows.append({**projected, "family_id": row["template_id"], "source": "E0",
                     "language": row["language"], "kind": row["kind"]})
    if not rows:
        raise ValueError(f"Empty {split}")
    return rows


def signatures(rows):
    result = {"id": sorted(s.s.digest(r["id"]) for r in rows),
              "family": sorted({s.s.digest(r["family_id"]) for r in rows}),
              "text": sorted(s.text_hash(r["text"]) for r in rows)}
    if len(set(result["id"])) != len(rows) or len(set(result["text"])) != len(rows):
        raise ValueError("Duplicate ID or normalized text within a split")
    return result


def disjoint(first, second):
    for key in ("id", "family", "text"):
        if set(first[key]).intersection(second[key]):
            raise ValueError(f"Split overlap by {key}")


def artifacts():
    directory = Path(__file__).resolve().parent
    checkpoint = OUT / "B7/model.pt"
    paths = {"B7": checkpoint, "ordinary_rules": directory / "pii_rules.py",
             **{name: s.ROOT / "experiments/ner/lex-pilot" / f"{name}.pt" for name in PILOTS}}
    expected = {"B7": B7_SHA, "ordinary_rules": RULES_SHA, **PILOTS}
    consumed = {key: s.file_hash(path) for key, path in paths.items()}
    if consumed != expected:
        raise ValueError(f"Unexpected fixed artifacts: {[k for k in expected if consumed[k] != expected[k]]}")
    code = s.s.source_hashes()
    for name in ("roadmap_hybrid", "balance_eval", "balance_hybrid", "balance_train",
                 "none_heads", "none_run", "scraber80", "lex_speed", "lex_features"):
        code[name] = s.file_hash(directory / f"{name}.py")
    return paths, {"artifacts": consumed, "code": code, "inventory": s.file_hash(s.LABELS),
                   "b7_train": TRAIN_SHA, "torch_version": str(torch.__version__)}


class Predictor:
    def __init__(self, paths):
        self.foundation = s.Foundation()
        self.model, meta = load_checkpoint(paths["B7"])
        if (meta["arm"], meta["types"], meta["train"]) != ("B7", n.TYPES, TRAIN_SHA):
            raise ValueError("Unexpected B7 metadata")
        self.donors = {}
        for name in PILOTS:
            stage = int(name[1:])
            donor = Lex(stage).eval()
            donor.load_state_dict(torch.load(paths[name], map_location="cpu", weights_only=True)["weights"])
            self.donors[name] = compact(donor)[0] if stage == 8 else partial(self.lex, donor, stage)

    @staticmethod
    def lex(model, stage, text):
        return infer(model, list(examples([{"text": text}], stage)))[0]

    def propose(self, text, pilot):
        pool = self.foundation.propose(text)
        ordinary = set(pool)
        learned = set()
        for a, b, label in self.donors[pilot](text):
            if label in LABELS and 0 <= a < b <= len(text):
                learned.add((a, b))
                pool.setdefault((a, b), set()).add(label)
        if not pool:
            return []
        ab = sorted(pool)
        entity, kind, start, end, _ = self.model(n.matrix(s.s.features(text, interval, pool) for interval in ab))
        best, types = kind.softmax(-1).max(-1)
        proposals = []
        for (a, b), confidence, k, da, db in zip(
            ab, (entity.sigmoid() * best).tolist(), types.tolist(), start.argmax(-1).tolist(),
            end.argmax(-1).tolist(), strict=True,
        ):
            label = n.TYPES[k]
            if label in LABELS:
                source = ("both" if (a, b) in ordinary else "pilot") if (a, b) in learned else "ordinary"
                proposals.append(Proposal((a, b), (a + da - 2, b + db - 2), label, confidence, source))
        return proposals

    def predict(self, text, config):
        rules = self.foundation.raw(text)
        if config is None:
            return rules, {}
        eligible = candidates(text, rules, self.propose(text, config["pilot"]), config["boundary"])
        return decode(rules, eligible, config)


def candidates(text, rules, proposals, boundary):
    if boundary == "token":
        tokens = [m.span() for m in _TOKEN.finditer(text)]
        starts, ends = {a for a, _ in tokens}, {b for _, b in tokens}
    result = []
    for proposal in proposals:
        a, b = proposal.interval if boundary == "none" else proposal.shifted
        if not 0 <= a < b <= len(text):
            continue
        if boundary == "token":
            orig_a, orig_b = proposal.interval
            options = ((x, y) for x in range(orig_a - 2, orig_a + 3) if x in starts
                       for y in range(orig_b - 2, orig_b + 3) if y in ends and x < y)
            snapped = min(options, key=lambda span: (abs(span[0] - a) + abs(span[1] - b),
                          abs(span[0] - orig_a) + abs(span[1] - orig_b), span), default=None)
            if snapped is None:
                continue
            a, b = snapped
        span = a, b, proposal.label
        if not overlaps(span, rules):
            result.append((span, proposal))
    return result


def group_key(proposal):
    return f"{proposal.source}/{proposal.label}"


def decode(rules, eligible, config):
    weights, provenance = {}, {}
    for span, proposal in eligible:
        margin = proposal.confidence - config["groups"].get(group_key(proposal), config["common"])
        if margin > weights.get(span, 0):
            weights[span] = margin
            provenance[span] = proposal
    selected = s.s.wis(weights, 0.)
    return rules | selected, {span: provenance[span] for span in selected}


def cached_candidates(rows, rules, predictor, pilot):
    bundles = {boundary: [] for boundary in BOUNDARIES}
    for row, fixed in zip(rows, rules, strict=True):
        text = row["text"]
        proposals = predictor.propose(text, pilot)
        for boundary in BOUNDARIES:
            bundles[boundary].append(candidates(text, fixed, proposals, boundary))
    return bundles


def metrics(rows, predictions):
    meter = s.Metrics(n.LABELS)
    for row, pred in zip(rows, predictions, strict=True):
        meter.add(row, pred)
    return meter.report()


def fit_thresholds(rows, rules, eligible):
    gold = [s.s.gold_set(row) for row in rows]
    cap = sum(len(fixed - target) for fixed, target in zip(rules, gold, strict=True)) + FP_BUDGET
    grid = []
    for threshold in s.GRID:
        cfg = {"common": threshold, "groups": {}}
        report = metrics(rows, (decode(fixed, cs, cfg)[0] for fixed, cs in zip(rules, eligible, strict=True)))
        grid.append({"threshold": threshold, **{key: report[key] for key in SUMMARY}})
    common = max((point for point in grid if point["FP"] <= cap),
                 key=lambda p: (p["Q"], p["exact_f1"], -p["FP"], p["threshold"]))["threshold"]

    samples = defaultdict(list)
    for row, target, cs in zip(rows, gold, eligible, strict=True):
        best = {}
        for span, proposal in cs:
            key = group_key(proposal), span
            best[key] = max(best.get(key, 0), proposal.confidence)
        for (key, span), confidence in best.items():
            samples[key].append((confidence, span in target, row["family_id"]))
    groups, support = {}, {}
    for key, entries in sorted(samples.items()):
        families = len({family for _, _, family in entries})
        positives = sum(hit for _, hit, _ in entries)
        negatives = len(entries) - positives
        support[key] = {"families": families, "positive": positives, "negative": negatives,
                        "threshold": common, "fallback": True}
        if families < MIN_FAMILIES or min(positives, negatives) < MIN_EXAMPLES_PER_OUTCOME:
            continue
        per_family = Counter(family for _, _, family in entries)

        def utility(t):
            # Weight each family equally to reduce repeated-template influence.
            value = sum((1 if hit else -2) / per_family[family]
                        for p, hit, family in entries if p > t)
            return value, -abs(t - common), t

        local = max(s.GRID, key=utility)
        alpha = families / (families + SHRINK_FAMILIES)
        groups[key] = common + alpha * (local - common)
        support[key].update(threshold=groups[key], local=local, weight=alpha, fallback=False)
    return common, groups, {"common_grid": grid, "fp_cap": cap, "group_support": support}


def evaluate(rows, predictions, anchor):
    meter = s.Metrics(n.LABELS)
    slices = defaultdict(Counter)
    origins = defaultdict(Counter)
    for row, fixed, (pred, provenance) in zip(rows, anchor, predictions, strict=True):
        if not fixed <= pred or set(provenance) != pred - fixed:
            raise AssertionError("Additive protection or provenance failed")
        gold = s.s.gold_set(row)
        fps, baseline_fp = pred - gold, fixed - gold
        meter.add(row, pred)
        dims = [(k, row[k]) for k in SLICES]
        dims += [("gold_presence", "positive" if gold else "empty"),
                 ("language/kind", f'{row["language"]}/{row["kind"]}')]
        for dim, value in dims:
            c = slices[dim, value]
            c.update(documents=1, gold=len(gold), FP=len(fps), rules_FP=len(baseline_fp),
                     added_FP=len(fps - baseline_fp), added_TP=len((pred - fixed) & gold),
                     empty=int(not gold), empty_fp=int(not gold and bool(pred)),
                     rules_empty_fp=int(not gold and bool(fixed)))
        for span, proposal in provenance.items():
            c = origins[proposal.source, proposal.label]
            c.update(selected=1, FP=int(span not in gold), TP=int(span in gold),
                     moved=int(span[:2] != proposal.interval),
                     differs_from_offset=int(span[:2] != proposal.shifted))
    report = meter.report()
    report["subgroups"] = grouped_dict(slices)
    report["added_by_proposal_source_label"] = grouped_dict(origins)
    return report


def grouped_dict(values):
    grouped = defaultdict(dict)
    for (dimension, value), counts in sorted(values.items()):
        grouped[dimension][value] = dict(counts)
    return dict(grouped)


def guard(report, baseline):
    failures = []
    if report["FP"] - baseline["FP"] > FP_BUDGET:
        failures.append("overall/added_FP")
    for dim, slices in report["subgroups"].items():
        for value, point in slices.items():
            if point["added_FP"] > (point["documents"] + 9) // 10:
                failures.append(f"{dim}/{value}/added_FP")
    if report["empty_fp"] - baseline["empty_fp"] > (report["empty"] + 9) // 10:
        failures.append("empty/added_FP_documents")
    for label, point in report["per_class"].items():
        if point["FP"] - baseline["per_class"][label]["FP"] > max(1, (point["gold"] + 9) // 10):
            failures.append(f"label/{label}/added_FP")
    return failures


def ruled(rules):
    return ((fixed, {}) for fixed in rules)


def freeze(cal, dev, predictor):
    cal_rules = [predictor.foundation.raw(row["text"]) for row in cal]
    dev_rules = [predictor.foundation.raw(row["text"]) for row in dev]
    baseline_cal = evaluate(cal, ruled(cal_rules), cal_rules)
    baseline_dev = evaluate(dev, ruled(dev_rules), dev_rules)
    arms = {"rules": None, "prior+25": PRIOR}
    fit, cal_reports, dev_reports = {}, {"rules": baseline_cal}, {"rules": baseline_dev}
    for pilot in PILOTS:
        cal_cs = cached_candidates(cal, cal_rules, predictor, pilot)
        dev_cs = cached_candidates(dev, dev_rules, predictor, pilot)
        # Fit once per pilot on realized offsets; other boundary arms reuse exact cuts.
        common, groups, fit[pilot] = fit_thresholds(cal, cal_rules, cal_cs["offset"])
        names = []
        for policy, cuts in (("common", {}), ("grouped", groups)):
            for boundary in BOUNDARIES:
                key = f"{pilot}/{policy}/{boundary}"
                arms[key] = {"pilot": pilot, "boundary": boundary, "common": common, "groups": cuts}
                names.append(key)
        if pilot == PRIOR["pilot"]:
            names.append("prior+25")
        for key in names:
            config = arms[key]
            for rows, cached, fixed, reports in ((cal, cal_cs, cal_rules, cal_reports),
                                                  (dev, dev_cs, dev_rules, dev_reports)):
                decoded = (decode(r, c, config) for r, c in zip(fixed, cached[config["boundary"]], strict=True))
                reports[key] = evaluate(rows, decoded, fixed)
        print(f"Fitted {pilot}: common={common:g}; supported groups={len(groups)}", flush=True)
    failures = {name: guard(row, baseline_dev) for name, row in dev_reports.items()}
    viable = [name for name, row in dev_reports.items() if not failures[name] and row["Q"] > baseline_dev["Q"]]
    picked = max(sorted(viable), key=lambda name: (dev_reports[name]["Q"], dev_reports[name]["exact_f1"],
                 -dev_reports[name]["FP"])) if viable else "rules"
    return {"arms": arms, "selected_on_dev": picked, "dev_guard_failures": failures,
            "calibration_fit": fit, "calibration_results": cal_reports, "dev_results": dev_reports}


def measure(rows, anchor, predict):
    wall, cpu = [], []
    for row in rows[:8]:
        predict(row["text"])

    def timed():
        for row in rows:
            start_wall, start_cpu = time.perf_counter_ns(), time.process_time_ns()
            output = predict(row["text"])
            cpu.append((time.process_time_ns() - start_cpu) / 1e6)
            wall.append((time.perf_counter_ns() - start_wall) / 1e6)
            yield output

    report = evaluate(rows, timed(), anchor)
    report["timing"] = {**{f"p{p}_{clock}_ms": median(ts) if p == 50 else sorted(ts)[(95 * len(ts) + 99) // 100 - 1]
                           for clock, ts in (("cpu", cpu), ("wall", wall)) for p in (50, 95)},
                        "docs_s": 1000 * len(wall) / sum(wall), "warmup_docs": min(8, len(rows))}
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="phase", required=True)
    for phase, inputs in (("freeze", ("calibration", "dev")), ("final", ("frozen", "final"))):
        mode = actions.add_parser(phase)
        for name in inputs:
            mode.add_argument(f"--{name}", type=Path, required=True)
            mode.add_argument(f"--{name}-sha", required=True)
        mode.add_argument("--output", type=Path, required=True, help="New JSON report; never overwritten")
    return parser.parse_args(argv)


@torch.inference_mode()
def main(argv=None):
    args = parse_args(argv)
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("Output must be a new file under an existing directory")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    paths, provenance = artifacts()
    if args.phase == "freeze":
        cal = read_split(args.calibration, args.calibration_sha, "calibration")
        dev = read_split(args.dev, args.dev_sha, "dev")
        cal_keys, dev_keys = signatures(cal), signatures(dev)
        disjoint(cal_keys, dev_keys)
        frozen = freeze(cal, dev, Predictor(paths))
        save(args.output, {"version": POLICY_VERSION, "provenance": provenance, **frozen,
                           "control_hashes": {"calibration": args.calibration_sha, "dev": args.dev_sha},
                           "nonfinal_signatures": {"calibration": cal_keys, "dev": dev_keys}})
        print(f"Frozen {args.output} SHA256={s.file_hash(args.output)}; picked {frozen['selected_on_dev']}")
        return

    frozen = json.loads(checked_bytes(args.frozen, args.frozen_sha))
    if frozen["version"] != POLICY_VERSION or frozen["provenance"] != provenance:
        raise ValueError("Frozen policy version or inference artifact mismatch")
    if (frozen["arms"].get("prior+25") != PRIOR or "rules" not in frozen["arms"]
            or frozen["arms"]["rules"] is not None or frozen["selected_on_dev"] not in frozen["arms"]):
        raise ValueError("Invalid frozen control arms")
    if args.final_sha in frozen["control_hashes"].values():
        raise ValueError("Final is a policy-selection split")
    predictor = Predictor(paths)
    # No final I/O above this point. No threshold fitting or selection below it.
    final = read_split(args.final, args.final_sha, "final")
    final_keys = signatures(final)
    for keys in frozen["nonfinal_signatures"].values():
        disjoint(keys, final_keys)
    anchor = [predictor.foundation.raw(row["text"]) for row in final]
    results = {}
    for name, config in frozen["arms"].items():
        results[name] = measure(final, anchor, partial(predictor.predict, config=config))
        point = results[name]
        print(name, {k: round(point[k], 5) for k in ("Q", "exact_f1", "FP", "empty_fp")},
              point["timing"], flush=True)
    baseline = results["rules"]
    for point in results.values():
        point["delta_vs_rules"] = {k: point[k] - baseline[k] for k in ("Q", "exact_f1", "TP", "FP", "FN", "empty_fp")}
        for label, detail in point["per_class"].items():
            detail["added_FP"] = detail["FP"] - baseline["per_class"][label]["FP"]
    save(args.output, {"version": POLICY_VERSION, "provenance": provenance, "frozen_sha": args.frozen_sha,
                       "control_hashes": {**frozen["control_hashes"], "final": args.final_sha},
                       "selected_on_dev": frozen["selected_on_dev"], "arms": frozen["arms"],
                       "limits": "Synthetic controls only; dev budgets are not final guarantees.",
                       "cpu": {"machine": platform.machine(), "torch_threads": torch.get_num_threads(),
                               "torch_interop_threads": torch.get_num_interop_threads(),
                               "method": "uncached single-document prediction, excluding metrics and warmup"},
                       "final_guard_failures": {name: guard(point, baseline) for name, point in results.items()},
                       "results": results})


if __name__ == "__main__":
    main()
