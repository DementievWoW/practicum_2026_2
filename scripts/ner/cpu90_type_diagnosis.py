"""Explain wrong-type proposals and final substitutions on two open text panels.

Uses the frozen verifier and stage outputs, never a new predictor or the test split.
Each paired FN/FP has one record. Missing labels with only wrong proposals are
separate. No source text, feature token strings or literal credentials are exported.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from math import isclose
from pathlib import Path
from types import SimpleNamespace

import joblib
from scipy.special import expit

import c200_model
import cpu90_relations
import cpu90_runtime as runtime
import pii_rules
import v3_fields
import v3_lexicon
import v3_run
import v6_restore
from cpu90_error_clusters import HERE, DATA, compatible, iou, rows, digest

LIMITS = {"e8": .4, "lex": .7}
assert LIMITS == {"e8": v6_restore.ORIGINAL_THRESHOLDS["e8"],
                  "lex": v6_restore.ORIGINAL_THRESHOLDS["sparse"]}


def geometry(g, p):
    a, b = g[:2]
    x, y = p[:2]
    if min(b, y) <= max(a, x):
        raise ValueError("Disjoint spans")
    if (a, b) == (x, y):
        return "same"
    if a <= x and y <= b:
        return "inner"
    if x <= a and b <= y:
        return "outer"
    return "partial"


def feature_group(name):
    key = name.split("|", 1)[-1] if name.startswith("type:") else name
    role = key.split(":", 1)[0]
    if role in {"left", "right"}:
        return role
    if role in {"head", "tail", "prefix", "suffix"}:
        return "value"
    if role in {"e8", "sparse", "bias"}:
        return "route"
    if role in {"line_left", "line_right", "field_left", "cuts_left", "cuts_right"}:
        return "layout"
    return "shape"


def explain_score(model, text, span, route, score):
    # Decompose the actual linear logit after signed feature hashing. Hash collisions
    # are included. Counterfactuals zero groups for this fixed proposed span only.
    features = c200_model._features(text, span, route == "e8", route == "lex")
    groups = defaultdict(dict)
    for k, v in features.items():
        groups[feature_group(k)][k] = v
    X = model.hasher.transform(groups.values())
    parts = dict(zip(groups, map(float, X @ model.classifier.coef_[0]), strict=True))
    intercept = float(model.classifier.intercept_[0])
    logit = intercept+sum(parts.values())
    if not isclose(expit(logit), score, abs_tol=1e-10, rel_tol=0):
        raise ValueError("Verifier decomposition failed")
    limit = LIMITS[route]
    return dict(model=route, score=round(score, 9), threshold=limit, passed=score > limit,
                intercept=round(intercept, 8),
                logit_contributions={k: round(v, 8) for k, v in parts.items()},
                flips_if_removed=[k for k, v in parts.items() if (expit(logit-v) > limit) != (score > limit)])


def replay(text, trace, model):
    raw = list(pii_rules.scan(text))
    candidates = defaultdict(list)
    for name, records in (("rules", raw), ("fields", v3_fields.proposals(text, raw)),
                          ("lexicon", v3_lexicon.proposals(text, raw))):
        for c in records:
            candidates[v3_run.key(c)].append({"source": name, "rule": c.rule, "publish": bool(c.publish)})
    sources = {k: set(map(tuple, v)) for k, v in trace["sources"].items()}
    stages = {k: set(map(tuple, v)) for k, v in trace["stages"].items()}
    if v6_restore.rules3(text, raw) != stages["rules3"]:
        raise ValueError("Inconsistent protected rules")
    engine = SimpleNamespace(_e8=lambda _: sources["e8"], _sparse=lambda _: sources["lex"])
    e8, lex = v6_restore.evidence(text, engine, model, runtime_labels(), stages["rules3"])
    if (set(e8) != sources["eligible_e8"] or set(lex) != sources["eligible_lex"] or
            v6_restore.c200.select(stages["rules3"], e8, lex,
                                   v6_restore.ORIGINAL_THRESHOLDS, "sparse") != stages["v6"]):
        raise ValueError("Inconsistent ML replay")

    @lru_cache(maxsize=None)
    def explain(span):
        outputs = [name for name, v in stages.items() if span in v]
        origin = None
        for name, v in stages.items():
            origin = (origin or name) if span in v else None
        item = dict(span=span, sources=[name for name, values in sources.items()
                                        if not name.startswith("eligible_") and span in values],
                    first=outputs[0] if outputs else None, final_origin=origin)
        if candidates.get(span):
            item["rules"] = candidates[span]
        if span in sources["relations"]:
            item["relation_groups"] = sorted({k for k, p in cpu90_relations.candidates(text) if p == span})
        protected = sorted(p for p in stages["rules3"] if iou(p, span) > 0)
        if span in e8 or span in lex:
            route = "e8" if span in e8 else "lex"
            score = e8[span] if span in e8 else lex[span]
            item["verifier"] = explain_score(model, text, span, route, score)
        if origin:
            if origin == "v6":
                if not item["verifier"]["passed"]:
                    raise ValueError("Final ML prediction below threshold")
                item["status"] = "passed_"+item["verifier"]["model"]
            else:
                item["status"] = "accepted_"+origin
        elif outputs:
            item["status"] = "removed"
            item["removed_at"] = list(stages)[list(stages).index(outputs[-1])+1]
        elif span in lex or span in e8:
            if not item["verifier"]["passed"]:
                item["status"] = "below_threshold"
            else:
                item["status"] = "lost_selection"
                item["blockers"] = sorted(p for p in stages["v6"] if iou(p, span) > 0)
        elif protected and (span in sources["e8"] or span in sources["lex"]):
            item.update(status="rule_block", blockers=protected)
        elif candidates.get(span):
            if any(r["publish"] for r in candidates[span]):
                item.update(status="rule_overlap", blockers=protected)
            else:
                item["status"] = "unpublished_rule"
        else:
            item["status"] = "context_not_applied"
        return item

    return explain, set().union(*sources.values(), *stages.values())


def failure_class(g, p, text):
    pair = (g[2], p[2])
    if g[2] == "COOKIE" and "=" in text[g[0]:g[1]]:
        return "cookie_pair"
    if pair[0] in {"ТОКЕН", "ПАРОЛЬ", "ЛОГИН", "COOKIE"}:
        return "credential"
    if pair[0] in {"МЕСТОПОЛОЖЕНИЕ", "МЕСТО_РОЖДЕНИЯ", "ГОРОД", "СТРАНА", "УЛИЦА", "ДОМ_КВАРТИРА"}:
        return "geographic_role"
    if pair[0] == "ПАСПОРТ_КЕМ_ВЫДАН":
        return "issuer"
    if pair[0] in {"ФАМИЛИЯ", "ИМЯ", "ОТЧЕСТВО", "ДОЛЖНОСТЬ"}:
        return "person_role"
    if pair[0] in {"БАНК", "ОРГАНИЗАЦИЯ", "ОТРАСЛЬ"}:
        return "organization_role"
    if pair[0] in {"СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ"} and pair[1] in {
            "СЧЕТ", "РАСЧЕТНЫЙ_СЧЕТ", "КОРР_СЧЕТ"}:
        return "account_role"
    value = text[p[0]:p[1]]
    if any(c.isdigit() for c in value) and not any(c.isalpha() for c in value):
        return "numeric_fragment" if geometry(g, p) == "inner" else "numeric_role"
    if any(c.isdigit() for c in value):
        return "mixed_identifier"
    return "text_role"


@lru_cache(maxsize=1)
def runtime_labels():
    return runtime.categories()


def intervene(text, trace, model, g, chosen, start):
    """Exclude the reported span at its committing stage, then replay downstream."""
    from cpu90_trace23 import GROUPED
    from cpu90_runtime import cpu90_precision as precision

    sources = {k: set(map(tuple, v)) for k, v in trace["sources"].items()}
    stages = {k: set(map(tuple, v)) for k, v in trace["stages"].items()}
    if start not in {"rules3", "v6", "publish", "relations"}:
        raise ValueError(f"Uninstrumented source {start}")

    def execute(block):
        protected = stages["rules3"]
        if start == "rules3":
            scores = {}
            raw = list(pii_rules.scan(text))
            for weight, proposals in ((.85, raw), (1., v3_fields.proposals(text, raw)),
                                      (1., v3_lexicon.proposals(text, raw))):
                for candidate in proposals:
                    span = v3_run.key(candidate)
                    if candidate.publish and not (block and span == chosen):
                        scores[span] = max(weight, scores.get(span, 0.))
            protected = v3_run.intervals(scores, .5)
        engine = SimpleNamespace(_e8=lambda _: sources["e8"], _sparse=lambda _: sources["lex"])
        e8, lex = v6_restore.evidence(text, engine, model, runtime_labels(), protected)
        if block and start == "v6":
            e8.pop(chosen, None)
            lex.pop(chosen, None)
        v6 = v6_restore.c200.select(protected, e8, lex, v6_restore.ORIGINAL_THRESHOLDS, "sparse")
        base = {p for p in precision.refine(text, v6, protected) if p[2] in runtime_labels()}
        published = runtime.publish(text, base)
        if block and start == "publish":
            # Remove the new output only. Do not revive values it displaced.
            published.discard(chosen)
        active = runtime.cpu90_prose.extend(text, published)
        for mod in GROUPED:
            batch = list(mod.candidates(text))
            if block and start == "relations" and mod is cpu90_relations:
                batch = [(k, p) for k, p in batch if p != chosen]
            active = mod.apply(text, active, batch)
        for mod in runtime.FIELD_STAGES:
            active = mod.extend(text, active)
        return active

    baseline = execute(False)
    if baseline != set(map(tuple, trace["final"])) or chosen not in baseline:
        raise ValueError("Unmodified run disagrees with trace")
    altered = execute(True)
    if any(compatible(g, p) for p in altered):
        outcome = "recovered"
    elif chosen in altered:
        outcome = "repeated"
    elif any(iou(g, p) > 0 for p in altered):
        outcome = "other_overlap"
    else:
        outcome = "empty"
    return dict(outcome=outcome, added=sorted(altered-baseline), removed=sorted(baseline-altered))


def classify(text, entry, trace, model):
    explain, pool = replay(text, trace, model)
    paired = {((*e["span"], e["type"]), tuple(e["other"])) for e in entry["issues"]
              if e["kind"] == "FN" and "other" in e and e["other"][2] != e["type"]}
    subs = {(tuple(e["other"]), (*e["span"], e["type"])) for e in entry["issues"]
            if e["reason"] == "wrong_type"}
    if paired != subs:
        raise ValueError("Unpaired confusion requires explicit arbitration")
    for e in entry["issues"]:
        if e["kind"] != "FN":
            continue
        g = (*e["span"], e["type"])
        wrong = sorted((p for p in pool if p[2] != g[2] and iou(p, g) > 0),
                       key=lambda p: (-iou(p, g), p))
        right = sorted((p for p in pool if p[2] == g[2] and iou(p, g) > 0),
                       key=lambda p: (-iou(p, g), p))
        if "other" in e and e["other"][2] != g[2]:
            event, chosen = "final", tuple(e["other"])
        elif e["reason"] == "other_type_only":
            event, chosen = "proposal", wrong[0]
        else:
            continue
        alternatives = [explain(p) for p in right if compatible(g, p)]
        if alternatives:
            path = alternatives[0]["status"]
        elif right:
            path = "weak_bounds"
        else:
            path = "no_correct_type"
        ablation = (intervene(text, trace, model, g, chosen, explain(chosen)["final_origin"])
                    if event == "final" else None)
        yield dict(id=entry["id"], event=event, gold=g, predicted=explain(chosen), ablation=ablation,
                   gap=path, geometry=geometry(g, chosen), iou=round(iou(g, chosen), 6),
                   group=failure_class(g, chosen, text), cause=e["reason"],
                   right_candidates=[explain(p) for p in right],
                   remaining_wrong=[explain(p) for p in wrong if p != chosen])


def run(root, out, model, panel):
    data = HERE/"dev.jsonl" if panel == "dev" else DATA/"cpu90-20/reviewed.jsonl"
    ledger = {d["id"]: d for d in rows(HERE/f"{panel}-issues.jsonl")}
    trace = root/f"{panel}-trace23.jsonl"
    ref = json.loads((HERE/f"{panel}-errors.json").read_text())
    if digest(trace) != ref["trace_sha256"] or digest(data) != ref["gold_sha256"]:
        raise ValueError("Input changed")
    stats = {k: defaultdict(Counter) for k in ("final", "proposal")}
    with (out/f"{panel}-types.jsonl").open("x", encoding="utf-8") as handle:
        for doc, t in zip(rows(data), rows(trace), strict=True):
            if doc["id"] != t["id"]:
                raise ValueError("Row order changed")
            entry = ledger.pop(doc["id"], None)
            if not entry or not any(e["reason"] in ("wrong_type", "other_type_only") for e in entry["issues"]):
                continue
            for event in classify(doc["text"], entry, t, model):
                print(json.dumps(event, ensure_ascii=False, separators=(",", ":")), file=handle)
                s = stats[event["event"]]
                p = event["predicted"]
                for key in ("gap", "geometry", "group", "cause"):
                    s[key][event[key]] += 1
                s["origin"][p["status"]] += 1
                s["pair"][event["gold"][2]+" → "+p["span"][2]] += 1
                if event["ablation"]:
                    s["ablation"][event["ablation"]["outcome"]] += 1
                if "verifier" in p:
                    v = p["verifier"]
                    s["flips"].update(v["flips_if_removed"])
                    s["top_positive"][max(v["logit_contributions"], key=v["logit_contributions"].get)] += 1
                if p.get("rules"):
                    s["rules"].update(r["rule"] for r in p["rules"] if r["publish"])
    if ledger:
        raise ValueError("Incomplete panel")
    totals = {k: sum(v["pair"].values()) for k, v in stats.items()}
    if totals["final"] != ref["summary"]["fp_reasons"]["wrong_type"]:
        raise ValueError("Missing substitutions")
    if totals["proposal"]+stats["final"]["cause"]["other_type_only"] != ref["summary"]["fn_reasons"]["other_type_only"]:
        raise ValueError("Missing proposal diagnostics")
    result = dict(panel=panel, totals=totals, stats=stats, trace_sha256=digest(trace),
                  thresholds=LIMITS, prediction_hash=digest(out/f"{panel}-types.jsonl"))
    with (out/f"{panel}-type-summary.json").open("x", encoding="utf-8") as handle:
        print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True), file=handle)
    print(panel, totals, dict(stats["final"]["origin"]), dict(stats["final"]["gap"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    artifact = runtime.C200/"verifier.joblib"
    if digest(artifact) != runtime.WEIGHTS[artifact]:
        raise ValueError("Verifier changed")
    verifier = joblib.load(artifact)
    for name in ("reviewed", "dev"):
        run(args.work, args.out, verifier, name)
