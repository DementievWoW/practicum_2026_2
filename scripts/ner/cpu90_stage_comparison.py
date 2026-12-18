"""Measure incremental effects of the 11 field stages on development data."""
import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path

import torch

import cpu90_audit as audit
import cpu90_hold
import cpu90_precision_eval
import cpu90_reserve
import cpu90_runtime as runtime
import cpu90_text as texts
import cpu90_transfer
from cpu90_rehearsal_eval import SPLITS, OUT, rows, digest, Scores, encoded, text_iou


def sources():
    for name in texts.DATA:
        yield name, texts.rows_for(name)
    for name in ("public", "shift", "fresh"):
        yield name, cpu90_precision_eval.data(name)
    for name, generator in (("hold_old",cpu90_hold),("transfer",cpu90_transfer),("reserve",cpu90_reserve)):
        yield name, list(generator.generate())
    for name,src in SPLITS.items():
        yield name, list(rows(OUT.parent/("cpu90-"+src+".jsonl")))
    yield "additional_fit", list(rows(OUT/"additional.jsonl"))


@torch.inference_mode()
def measure(name):
    batch = DATA[name]
    meters = {"v10":Scores(), **{s.__name__:Scores() for s in STAGES}}
    differences = {k:Counter() for k in meters}
    for r in batch:
        t = r["text"]
        truth = audit.c200.gold(audit.c200.projected(r,audit.LABELS),audit.LABELS)
        answer = {(a,b,d["type"]) for a,b,d in MODEL.spans(t)}
        meters["v10"].add(encoded(truth),encoded(answer),text_iou)
        for stage in STAGES:
            before = answer
            answer = stage.extend(t, before)
            texts.validate(t,answer)
            meters[stage.__name__].add(encoded(truth),encoded(answer),text_iou)
            differences[stage.__name__].update(tp_gain=len((answer-before)&truth),tp_loss=len((before-answer)&truth),
                                               fp_gain=len(answer-before-truth),fp_loss=len(before-answer-truth))
    scores = {k:{**m.report(details=k in {"v10",STAGES[-1].__name__}), "vs_previous":dict(differences[k])}
              for k,m in meters.items()}
    print(name,len(batch),*(round(v["Q_active"]*100,3) for v in scores.values()),flush=True)
    return name,dict(count=len(batch),scores=scores)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--workers",type=int,default=runtime.available_cpus())
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    STAGES = runtime.FIELD_STAGES
    runtime.FIELD_STAGES = ()
    MODEL = runtime.Detector()
    DATA = dict(sources())
    with mp.get_context("fork").Pool(min(len(DATA),args.workers)) as pool:
        report = dict(pool.imap_unordered(measure,sorted(DATA,key=lambda k:-len(DATA[k]))))
    meta = {s.__name__:digest(Path(s.__file__)) for s in STAGES}
    audit.save(args.out,dict(order=list(meta),sha=meta,results=report))
