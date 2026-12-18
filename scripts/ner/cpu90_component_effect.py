"""Disable individual learned components inside 11b while retaining the complete rule stack."""
import argparse
from collections import defaultdict
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

import cpu90_images as scores
import cpu90_resample as samples
import cpu90_runtime as rt
from cpu90_external_overlap import rows,digest
from cpu90_fusion import combine,project
from cpu90_fusion_score import encoded,intervals
from cpu90_sol_audit import load,save
import v3_ocr


ARMS = ("release","no_lex","no_e8","rules_full","unfiltered","add128","add256")


def extract(t, predictions, pdf=False, ocr=False):
    # Reuse actual network outputs from the original pass, never reference annotations.
    e8,lex,base = (set(map(tuple,predictions[k])) for k in ("e8","lex","release"))
    def infer(use_e8,use_lex):
        MODEL.engine._e8 = lambda s:e8 if use_e8 else set()
        MODEL.engine._sparse = lambda s:lex if use_lex else set()
        return {(a,b,d["type"]) for a,b,d in MODEL.spans(t,document_page=pdf,ocr=ocr)}
    result = dict(release=infer(True,True),no_lex=infer(True,False),no_e8=infer(False,True),
                  rules_full=infer(False,False))
    if result["release"] != base:
        raise ValueError("Component replay changed the reference")
    # Keep protected intervals and E8 priority. Replace verifier scores with acceptance.
    module = rt.cpu90_precision.v6_restore.c200_model
    previous = module.scores
    try:
        module.scores = lambda verifier,features:{span:1.0 for span in features}
        result["unfiltered"] = infer(True,True)
    finally:
        module.scores = previous
    for width in ("128","256"):
        result["add"+width] = combine(base,[set(map(tuple,predictions["micro"+width]))],1)
    return {k:sorted(v) for k,v in result.items()}


def run(pair):
    r,data = pair
    if r["id"] != data["id"]:
        raise ValueError("Mismatched cached inputs")
    c = r["capture"]
    before = extract(r["text"],data["text"])
    after = extract(c["ocr"],data["image"],c["pdf"],True)
    return (r["family"],[encoded(r["entities"],False),encoded(r["page"],True)],
            {k:[[(label,(x,y)) for x,y,label in before[k]],encoded(project(after[k],c),True)] for k in ARMS})


def score(folder,pool,ref):
    files = ("paired.jsonl","predictions.jsonl")
    frozen = ref["frozen"]
    if [digest(folder/f) for f in files] != [frozen["input"]["paired_sha256"],frozen["predictions"]]:
        raise ValueError("Digest mismatch")
    meters = {k:[scores.Scores(),scores.Scores()] for k in ARMS}
    groups = defaultdict(lambda:np.zeros((len(ARMS),2,51,2)))
    tasks = zip(*(rows(folder/f) for f in files),strict=True)
    for group,gold,preds in pool.imap(run,tasks,chunksize=8):
        for j,k in enumerate(ARMS):
            for i,sim in enumerate((scores.text_iou,v3_ocr._iou)):
                meters[k][i].add(gold[i],preds[k][i],sim)
                groups[group][j,i] += samples.counts(gold[i],preds[k][i],sim)
    draws = samples.draws(np.stack([groups[g] for g in sorted(groups)]),np.random.default_rng(samples.SEED))
    mixture = .7*draws[...,0]+.3*draws[...,1]
    result = {}
    for j,k in enumerate(ARMS):
        t,i = [s.report() for s in meters[k]]
        value = .7*t["Q_active"]+.3*i["Q_active"]
        result[k] = dict(text=t,image=i,score=value,release_gain_pp=100*(result.get("release",{}).get("score",value)-value),
                         release_gain_interval_pp=intervals(mixture[:,0]-mixture[:,j]))
    np.testing.assert_allclose(result["release"]["score"],ref["arms"]["release"]["score"],atol=1e-12,rtol=0)
    print(folder.name,{k:round(v["score"]*100,3) for k,v in result.items()},flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("results",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    MODEL = rt.Detector()
    refs = load(args.results)["results"]
    with mp.get_context("fork").Pool(rt.available_cpus()) as workers:
        data = {n:score(args.work/n,workers,refs[n]) for n in ("rewrite","reviewed","unseen","cross")}
    save(args.out,dict(panels=data,seed=samples.SEED,replicates=samples.ITERATIONS,
                       results_sha256=digest(args.results),code_sha256=digest(Path(__file__))))
