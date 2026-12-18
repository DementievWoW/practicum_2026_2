"""Optimistic per-class quality if we could choose the best available candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import torch

import cpu90_audit as audit
import cpu90_context
import cpu90_images as scores
import cpu90_links
import cpu90_prose
import cpu90_runtime
import cpu90_text as texts
import pii_rules
import v3_fields
import v3_lexicon
import v3_run


def best(values):
    # Relax conflicts and allow the same candidate to serve multiple gold spans.
    # For k matches, precision can only worsen when there are more than k predictions.
    acc = score = 0.
    for k, x in enumerate(sorted(values, reverse=True), 1):
        if x < .5:
            break
        acc += x
        score = max(score, 2 * acc / (len(values) + k))
    return score


@torch.inference_mode()
def measure(rows, model, stages=()):
    maxima = defaultdict(list)
    meter = scores.Scores()
    for row in rows:
        t = row["text"]
        pred = {(a,b,d["type"]) for a,b,d in model.spans(t)}
        gold = audit.c200.gold(row, audit.LABELS)
        meter.add([(k, (a,b)) for a,b,k in gold], [(k, (a,b)) for a,b,k in pred], scores.text_iou)
        pool = set(pred)
        if gold - pred:
            raw = list(pii_rules.scan(t))
            for source in (raw, v3_fields.proposals(t, raw), v3_lexicon.proposals(t, raw)):
                pool.update(v3_run.key(x) for x in source)
            for source in (cpu90_context.proposals(t), cpu90_prose.proposals(t), cpu90_links.linked(t),
                           model.engine._e8(t), model.engine._sparse(t)):
                pool.update(source)
            for stage in stages:
                pool.update(span for _,span in stage.candidates(t))
        for a,b,k in gold:
            maxima[k].append(max((scores.text_iou((a,b), (x,y)) for x,y,label in pool if label==k), default=0.))
    upper = mean(best(values) for values in maxima.values())
    q = meter.report()["Q_active"]
    result = {"rows": len(rows), "observed": q, "upper_bound": upper,
            "room_pp": 100*(upper-q), "classes": len(maxima),
            "without_exact": sum(x<1 for seq in maxima.values() for x in seq),
            "without_match": sum(x<.5 for seq in maxima.values() for x in seq)}
    if stages:
        result["missing_by_class"] = {k:sum(x<.5 for x in seq) for k,seq in maxima.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    versions = parser.add_mutually_exclusive_group()
    versions.add_argument("--v09", action="store_true", help="Include the later candidate generators and controls")
    versions.add_argument("--v10", action="store_true", help="Include the 10 candidate pool and Unseen")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = cpu90_runtime.Detector()
    reports = {}
    sources = {name:texts.rows_for(name) for name in ("c200-dev", "roadmap-dev", "mixed")}
    stages = ()
    if args.v09 or args.v10:
        import cpu90_diversity
        import cpu90_relations, cpu90_answers, cpu90_records, cpu90_typography, cpu90_scope, cpu90_evidence
        stages = (cpu90_relations,cpu90_answers,cpu90_records,cpu90_typography,cpu90_scope,cpu90_evidence)
        for folder,name in (("cpu90-12","diverse"),("cpu90-12","balanced"),("cpu90-15","cross")):
            sources[name] = list(cpu90_diversity.read(audit.BASE/folder/(name+".jsonl")))
        if args.v10:
            import cpu90_pairs, cpu90_places
            stages += (cpu90_places, cpu90_pairs)
            sources["unseen"] = list(cpu90_diversity.read(audit.BASE/"cpu90-16/unseen.jsonl"))
    for name,rows in sources.items():
        reports[name] = measure(rows, model, stages)
        print(name, {k:v for k,v in reports[name].items() if k != "missing_by_class"}, flush=True)
    audit.save(args.out, reports)
