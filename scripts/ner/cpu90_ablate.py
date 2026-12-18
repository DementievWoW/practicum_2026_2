"""Compare a release to its extension with one group or replacement removed."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import torch

import cpu90_audit as audit
import cpu90_answers as answers
import cpu90_hold
import cpu90_precision_eval
import cpu90_records as records
import cpu90_relations as relations
import cpu90_runtime as runtime
import cpu90_text as texts
import cpu90_typography as typography
import cpu90_scope as scope
import cpu90_evidence as evidence
import cpu90_pairs as pairs
import cpu90_places as places
import scraber80


class Revision10:
    GROUPS = {**places.GROUPS, **pairs.GROUPS}

    @staticmethod
    def candidates(text):
        yield from places.candidates(text)
        yield from pairs.candidates(text)

    @staticmethod
    def apply(text, predictions, proposals, skip=None, replace=True):
        for stage in (places, pairs):
            part = ((g, s) for g, s in proposals if g in stage.GROUPS)
            predictions = stage.apply(text, predictions, part, skip=skip, replace=replace)
        return predictions


def variants(text, base):
    for stage in (relations, answers, records, typography, scope, evidence):
        if stage == extension:
            break
        base = stage.apply(text, base, stage.candidates(text))
    proposals = list(extension.candidates(text))
    current = extension.apply(text, base, proposals)
    results = {baseline: base, "full": current,
               "add_only": extension.apply(text, base, proposals, replace=False)}
    for group in [*extension.GROUPS, *(["labels"] if extension in (answers,records,scope,evidence,Revision10) else [])]:
        results["without_" + group] = extension.apply(text, base, proposals, skip=group)
    return results


def predict(text):
    base = runtime.cpu90_precision.predict(text, detector.engine, detector.verifier, detector.categories)
    return runtime.cpu90_prose.extend(text, runtime.publish(text, {s for s in base if s[2] in detector.categories}))


@torch.inference_mode()
def run(name):
    if name in {"diverse", "contrast", "balanced", "cross"}:
        import cpu90_diversity
        folder = "cpu90-15" if name == "cross" else "cpu90-12"
        rows = list(cpu90_diversity.read(audit.BASE/folder/(name+".jsonl")))
    elif name == "transfer":
        import cpu90_transfer
        rows = list(cpu90_transfer.generate())
    elif name == "reserve":
        import cpu90_reserve
        rows = list(cpu90_reserve.generate())
    else:
        rows = (list(cpu90_hold.generate()) if name == "hold" else cpu90_precision_eval.data(name))
    started = perf_counter()
    keys = list(variants("", set()))
    meters = {key: scraber80.Metrics(audit.LABELS) for key in keys}
    gained = {key: [0,0,0,0] for key in keys}
    for row in rows:
        t = row["text"]
        candidates = variants(t, predict(t))
        base = candidates[keys[0]]
        projected = audit.c200.projected(row, audit.LABELS)
        truth = audit.c200.gold(projected, audit.LABELS)
        for key, spans in candidates.items():
            texts.validate(t, spans)
            meters[key].add(projected, spans)
            if spans != base:
                for i, diff in enumerate(((spans-base)&truth, (base-spans)&truth,
                                          spans-base-truth, base-spans-truth)):
                    gained[key][i] += len(diff)
    result = {key:{k:v for k,v in texts.summary(m).items() if k != "per_class"}
              for key,m in meters.items()}
    for key in keys:
        result[key]["tp_added_lost_fp_added_lost"] = gained[key]
    print(name, [(k, round(m["Q_active"], 5), m["TP"], m["FP"], m["empty_fp"],gained[k])
                 for k,m in result.items() if k in (keys[0],"full")], flush=True)
    return name, {"results":result, "seconds":perf_counter()-started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--answers", action="store_true")
    group.add_argument("--records", action="store_true")
    group.add_argument("--typography", action="store_true")
    group.add_argument("--scope", action="store_true")
    group.add_argument("--evidence", action="store_true")
    group.add_argument("--pairs", action="store_true")
    args = parser.parse_args()
    extension, baseline = ((Revision10, "v09") if args.pairs else
                           (evidence, "v08") if args.evidence else
                           (scope, "v07") if args.scope else
                           (typography, "v06") if args.typography else
                           (records, "v05b") if args.records else
                           (answers, "v04") if args.answers else (relations, "v03"))
    if args.pairs and places.GROUPS.keys() & pairs.GROUPS.keys():
        raise ValueError("Ablation names must be distinct")

    def digest():
        if args.pairs:
            return {m.__name__: scraber80.file_hash(Path(m.__file__)) for m in (places, pairs)}
        return scraber80.file_hash(Path(extension.__file__))

    source_digest = digest()
    torch.set_num_threads(1)
    detector = runtime.Detector()
    names = list(dict.fromkeys(["cycle-dev", "hard", "hold", "public", "shift", "fresh", *texts.DATA]))
    if extension != relations:
        names.append("reserve")
    if extension in (records, typography, scope, evidence, Revision10):
        names.append("transfer")
    if extension in (scope, evidence, Revision10):
        names.extend(["diverse","contrast"])
    if extension in (evidence, Revision10):
        names.append("balanced")
    if extension == Revision10:
        names.append("cross")
    with ProcessPoolExecutor(min(runtime.available_cpus(), len(names)),
                             mp_context=mp.get_context("fork")) as workers:
        reports = dict(workers.map(run, names))
    if digest() != source_digest:
        raise RuntimeError("Experiment source changed during evaluation")
    audit.save(args.out, {"results": reports, "sha256": source_digest})
