"""Recompute contest scores and paired family intervals from frozen CPU predictions."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import cpu90_images as scores
import cpu90_public as public
import cpu90_resample as samples
import v3_ocr
from cpu90_external_overlap import rows, digest
from cpu90_fusion import project
from cpu90_fusion_cache import KNOWN
from cpu90_sol_audit import PANEL, load, save

TEN = "sha256:a18badde1833fbd14e48fd9e53c612f9e84a9db9a39d315d6f6aa92641e72459"
REF = "release"
ARMS = ("rules3","e8","lex","micro128","micro256","v6","v10",REF,
        "micro_union","micro_agree","all_union","vote2","vote3")


def encoded(entities, image):
    return [(e["type"],tuple(e["bbox"]) if image else (e["start"],e["end"])) for e in entities]


def intervals(delta):
    return (np.quantile(delta,[.025,.975])*100).tolist()


def collect(folder):
    paired = folder/"paired.jsonl"
    extra = folder/"predictions.jsonl"
    meta = load(folder/"meta.json")
    if meta["paired_sha256"] != digest(paired):
        raise ValueError("Cache changed")
    predictions = old = None
    if extra.exists():
        info = load(folder/"run.json")
        if info["input"] != meta or info["predictions"] != digest(extra):
            raise ValueError("Stale predictions")
        predictions = iter(rows(extra))
        files = [folder/"v10"/f"{k}_pred.jsonl" for k in ("text","img")]
        old = [public.rows(f) for f in files]
        info["v10"] = dict(image=TEN,sha256={p.name:digest(p) for p in files})
    else:
        info = dict(input=meta)
    keys = ARMS if predictions is not None else (REF,)
    meters = {k:[scores.Scores(),scores.Scores()] for k in keys}
    groups = defaultdict(lambda:np.zeros((len(keys),2,51,2)))
    times, identities = [],[]
    changes = {k:Counter() for k in keys}
    for r in rows(paired):
        c = r["capture"]
        uid = c["id"]
        identities.append((r["id"],r["family"],r["style"],[e["type"] for e in r["entities"]]))
        gold = [encoded(r["entities"],False),encoded(r["page"],True)]
        pred = {REF:[encoded(c["text_ref"],False),encoded(c["image_ref"],True)]}
        if predictions is not None:
            data = next(predictions)
            if r["id"] != data["id"] or set(data["text"]) != set(keys)-{"v10"}:
                raise ValueError("Row or variant mismatch")
            times.append(data["thread_ns"]["text"])
            pred["v10"] = [encoded(old[0][uid,None]["entities"],False),
                           encoded(old[1][uid,0]["entities"],True)]
            for k in data["text"]:
                a = [(label,(x,y)) for x,y,label in data["text"][k]]
                b = encoded(project(data["image"][k],c),True)
                if k == REF and [a,b] != pred[REF]:
                    raise ValueError("Replay failure")
                pred[k] = [a,b]
        before = set(pred[REF][0])
        truth = set(gold[0])
        for j,k in enumerate(keys):
            after = set(pred[k][0])
            changes[k].update(gained=len((after-before)&truth), lost=len((before-after)&truth),
                              new_inexact_or_wrong=len(after-before-truth))
            for axis,sim in enumerate((scores.text_iou,v3_ocr._iou)):
                meters[k][axis].add(gold[axis],pred[k][axis],sim)
                groups[r["family"]][j,axis] += samples.counts(gold[axis],pred[k][axis],sim)
    if predictions is not None and (next(predictions,None) is not None
                                    or any(len(m)!=len(identities) for m in old)):
        raise ValueError("Length mismatch")
    stats = {}
    raw = np.stack([groups[g] for g in sorted(groups)])
    check = samples.macro(raw.sum(axis=0))
    paired = samples.draws(raw,np.random.default_rng(samples.SEED))
    mix = .7*paired[...,0]+.3*paired[...,1]
    if not np.isfinite(mix).all():
        raise ValueError("Undefined replicate")
    draws = {}
    for j,k in enumerate(keys):
        t,i = (m.report(details=k in (REF,"v10")) for m in meters[k])
        np.testing.assert_allclose(check[j],[t["Q_active"],i["Q_active"]],rtol=0,atol=1e-12)
        draws[k] = mix[:,j]
        stats[k] = dict(text=t,image=i,score=.7*t["Q_active"]+.3*i["Q_active"],
                        text_exact_vs_11b=changes[k],
                        delta_vs_11b_pp_interval=intervals(mix[:,j]-mix[:,keys.index(REF)]))
    name = folder.name
    if name in KNOWN:
        previous = load(PANEL/f"{name}-11b.json")["score"]
        baseline = (load(PANEL.parent/"cpu90-16/cross-10.json")["score"] if name=="cross" else
                    load(PANEL/f"{name}-10-11.json")["arms"]["baseline"])
        for arm,report in ((REF,previous),("v10",baseline)):
            for axis in ("text","image"):
                np.testing.assert_allclose(stats[arm][axis]["Q_active"],report[axis]["Q_active"],rtol=0,atol=1e-12)
        if baseline["image_id"] != TEN or baseline["sha256"] != info["v10"]["sha256"]:
            raise ValueError("v10 checksum mismatch")
    timing = {}
    if times:
        ms = np.array(times,dtype=float)/1e6
        timing = {k:dict(median=float(np.median(v)),p95=float(np.quantile(v,.95)))
                  for k,v in (("11b",ms[:,0]),("both_micro_extra",ms[:,1]),
                              ("11b_plus_both_micro_and_two_merges",ms.sum(axis=1)))}
    result = dict(arms=stats, documents=len(identities), families=len(groups), frozen=info,
                  text_cpu_thread_ms_under_load=timing)
    print(name,len(identities),{k:round(s["score"]*100,3) for k,s in stats.items()},flush=True)
    return result,draws,identities,sorted(groups)


def main(root,out):
    summary,draws,ids,families = {},{},{},{}
    for name in ("reviewed","unseen","cross","rewrite","swap","rewrite_swap"):
        summary[name],draws[name],ids[name],families[name] = collect(root/name)
    def matching_key(record):
        return record[:3],sorted(record[3])
    for name in ("rewrite","swap","rewrite_swap"):
        assert families["unseen"] == families[name]
        assert list(map(matching_key,ids["unseen"])) == list(map(matching_key,ids[name]))
    effects = {}
    def compare(key,terms):
        change = sum(factor*summary[panel]["arms"][arm]["score"] for factor,panel,arm in terms)
        replicates = sum(factor*draws[panel][arm] for factor,panel,arm in terms)
        effects[key] = dict(delta_pp=100*change,interval_pp=intervals(replicates))
    for label,first,last in (("rephrase","unseen","rewrite"),("rephrase_after_swap","swap","rewrite_swap"),
                             ("swap","unseen","swap"),("swap_after_rephrase","rewrite","rewrite_swap")):
        compare(label,[(1,last,REF),(-1,first,REF)])
    for name in ("reviewed","unseen","cross","rewrite"):
        compare(f"11b_minus_10_{name}",[(1,name,REF),(-1,name,"v10")])
    compare("rephrase_10",[(1,"rewrite","v10"),(-1,"unseen","v10")])
    compare("change_of_11b_gain",[(1,"rewrite",REF),(-1,"rewrite","v10"),(-1,"unseen",REF),(1,"unseen","v10")])
    print(effects,flush=True)
    save(out,dict(results=summary,paired_effects=effects,seed=samples.SEED,replicates=samples.ITERATIONS,
                  unit="linked family; same family order across paired forms",code=digest(Path(__file__))))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("out",type=Path)
    args = p.parse_args()
    main(args.work,args.out)
