"""Frozen offline ensembles. Inputs to the decision functions are text and flags only."""
import argparse
from collections import Counter
import json
import multiprocessing as mp
from pathlib import Path
from time import thread_time_ns
from zipfile import ZipFile

import torch

import cpu90_runtime as rt
import cpu90_text
import cpu90_micro_transfer as micro
from cpu90_external_overlap import rows, digest, ROOT
from cpu90_fusion_cache import IMAGE
from cpu90_sol_audit import load, save
import pii_rules
import rush_engine
import v6_restore


def combine(anchor, ballots, minimum):
    """Preserve 11b. Each distinct predictor votes once per exact typed interval."""
    votes = Counter(span for ballot in ballots for span in set(ballot))
    extra = {span: n for span,n in votes.items() if n >= minimum}
    return rush_engine.select(anchor,extra,0.0)


def verify_release():
    release = ROOT/"release/cpu90-11b/submission.zip"
    with ZipFile(release) as archive:
        files = [f for f in archive.namelist() if f.endswith(".py")]
        if not files or not any(f.endswith("cpu90_runtime.py") for f in files):
            raise ValueError("Missing runtime")
        for f in files:
            if (ROOT/f).read_bytes() != archive.read(f):
                raise ValueError("Release code mismatch: "+f)
    return dict(python_files=len(files),zip_sha256=digest(release))


@torch.inference_mode()
def predict(text, pdf=False, ocr=False):
    start = thread_time_ns()
    frozen = {(a,b,d["type"]) for a,b,d in MODEL.spans(text,document_page=pdf,ocr=ocr)}
    t1 = thread_time_ns()
    small,large = (set(micro.full.proposals(model,labels,text)) if text.strip() else set()
                   for model,labels in EXTRA)
    t2 = thread_time_ns()
    both = combine(frozen,[small,large],1)
    consensus = combine(frozen,[small,large],2)
    t3 = thread_time_ns()
    def valid(spans):
        return {(a,b,k) for a,b,k in spans if k in MODEL.categories and 0 <= a < b <= len(text)}
    e8 = valid(MODEL.engine._e8(text)) if text.strip() else set()
    lex = valid(MODEL.engine._sparse(text)) if text.strip() else set()
    rules = valid(v6_restore.rules3(text,list(pii_rules.scan(text))))
    v6 = valid(v6_restore.predict(text,MODEL.engine,MODEL.verifier,MODEL.categories,
                                  v6_restore.ORIGINAL_THRESHOLDS,"integration"))
    voters = [rules,e8,lex,small,large]
    result = dict(rules3=rules,e8=e8,lex=lex,micro128=small,micro256=large,v6=v6,
                  release=frozen,micro_union=both,micro_agree=consensus,
                  all_union=combine(frozen,voters,1),vote2=combine(frozen,voters,2),
                  vote3=combine(frozen,voters,3))
    for k,spans in result.items():
        cpu90_text.validate(text,spans)
        if k in ("micro_union","micro_agree","all_union","vote2","vote3") and not frozen <= spans:
            raise ValueError(k)
    return {k:sorted(v) for k,v in result.items()},[t1-start,t2-t1,t3-t2]


def project(pred,capture):
    return rt.project([(a,b,{"type":k}) for a,b,k in pred], capture["ocr"],capture["boxes"],
                      capture["width"],capture["height"],capture["margin"])


def process(row):
    c = row["capture"]
    text,t = predict(row["text"])
    image,i = predict(c["ocr"],c["pdf"],True)
    if text["release"] != [(e["start"],e["end"],e["type"]) for e in c["text_ref"]]:
        raise ValueError("Text replay differs from frozen Docker: "+row["id"])
    if project(image["release"],c) != [{k:e[k] for k in ("type","bbox")} for e in c["image_ref"]]:
        raise ValueError("Image replay differs from frozen Docker: "+row["id"])
    return dict(id=row["id"], text=text, image=image, thread_ns=dict(text=t,image=i))


def initialize():
    global MODEL, EXTRA
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL = rt.Detector()
    EXTRA = []
    info = {}
    for w in (128,256):
        model,labels,meta = micro.load(w,"full")
        EXTRA.append((model,labels))
        info[str(w)] = meta
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("names",nargs="+")
    p.add_argument("--workers",type=int,default=rt.available_cpus())
    args = p.parse_args()
    file = Path(__file__)
    run = dict(code=digest(file),release=verify_release(),models=initialize())
    with mp.get_context("fork").Pool(args.workers) as pool:
        for name in args.names:
            folder = args.work/name
            meta = load(folder/"meta.json")
            source = folder/"paired.jsonl"
            out = folder/"predictions.jsonl"
            if digest(source) != meta["paired_sha256"] or IMAGE != meta["image"]:
                raise ValueError("Cache mismatch")
            with out.open("x") as handle:
                for r in pool.imap(process,rows(source),chunksize=6):
                    print(json.dumps(r,ensure_ascii=False),file=handle)
            if digest(file) != run["code"]:
                raise ValueError("Decision functions changed")
            save(folder/"run.json",dict(**run,predictions=digest(out),input=meta))
            print(name,"verified Docker parity and generated alternatives",flush=True)
