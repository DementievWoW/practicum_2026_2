"""Train and evaluate a CPU verifier with rules, counter-hints and dictionary candidates."""
import argparse
import json
import math
from pathlib import Path
import random
import statistics
import time
from collections import Counter

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
import torch
from transformers import AutoModel, AutoTokenizer

from corpus import LABELS
from cpu_hint_candidates import collect, morphology


def read(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def spans(row):
    return {(e["start"],e["end"],e["type"]) for e in row["entities"]}


def sample(text, span, evidence):
    a,b,kind=span
    left=text[max(0,a-64):a]
    right=text[b:b+64]
    middle=text[a:b]
    features={f"hint:{item}":1.0 for item in evidence}
    features.update({f"type:{kind}":1.0,"span_length":math.log1p(b-a),
                     "cuts_word":float((a>0 and a<len(text) and text[a-1].isalnum() and text[a].isalnum()) or
                                       (b<len(text) and b>0 and text[b-1].isalnum() and text[b].isalnum()))})
    return (kind, f"{left} ⟦{middle}⟧ {right}", features)


def infer_rows(rows, model_rows, morph):
    records=[]
    raw={}; all_spans={}; truth={}
    for row in rows:
        doc,text=row["id"],row["text"]
        truth[doc]=spans(row)
        proposals=collect(text,morph)
        raw[doc]=set(proposals)
        primary=spans(model_rows[doc])
        all_spans[doc]=primary|raw[doc]
        for span in primary:
            proposals.setdefault(span,set()).add("tcn")
        for span,hints in sorted(proposals.items()):
            if span[2] in LABELS:
                records.append((doc,span,sample(text,span,hints)))
    return raw,all_spans,truth,records


def training(rows,morph):
    rng=random.Random(42)
    picked=[]
    for row in rng.sample(rows,min(4000,len(rows))):
        text=row["text"]
        truth={s for s in spans(row) if s[2] in LABELS}
        hits=collect(text,morph)
        if truth:
            span=rng.choice(sorted(truth))
            a,b,k=span
            picked.append((sample(text,span,hits.get(span,{"tcn"})),1))
            if b-a>2:
                hits.setdefault((a+1,b,k),{"tcn","boundary.perturbed"})
        negatives=sorted(s for s in hits.keys()-truth if s[2] in LABELS)
        if negatives:
            span=rng.choice(negatives)
            picked.append((sample(text,span,hits[span]),0))
    rng.shuffle(picked)
    return picked


class Verifier:
    def __init__(self, checkpoint, threads):
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
        self.bert=AutoModel.from_pretrained(checkpoint,local_files_only=True).eval()
        self.features=DictVectorizer()
        self.head=LogisticRegression(max_iter=400)

    @torch.inference_mode()
    def embed(self, items):
        x=self.tokenizer([r[0] for r in items],[r[1] for r in items],padding=True,
                         truncation=True,max_length=128,return_tensors="pt")
        return self.bert(**x).last_hidden_state[:,0].numpy()

    def fit(self, rows):
        items=[sample for sample,_ in rows]
        extra=self.features.fit_transform([r[2] for r in items])
        embeddings=np.concatenate([self.embed(items[i:i+64]) for i in range(0,len(items),64)])
        self.head.fit(hstack((csr_matrix(embeddings),extra)).tocsr(),[label for _,label in rows])

    def score(self, items, batch):
        predictions=[]; timings=[]
        for i in range(0,len(items),batch):
            start=time.perf_counter()
            part=items[i:i+batch]
            x=hstack((csr_matrix(self.embed(part)),self.features.transform([r[2] for r in part]))).tocsr()
            predictions.extend(self.head.predict_proba(x)[:,1])
            timings.append(1000*(time.perf_counter()-start))
        return predictions,timings


def metrics(pools,truth,probabilities=None,threshold=0):
    counts=Counter()
    for doc,proposals in pools.items():
        selected=proposals if probabilities is None else {
            span for span in proposals if probabilities.get((doc,span),1)>=threshold}
        known=truth[doc]
        counts.update(tp=len(selected&known),fp=len(selected-known),fn=len(known-selected))
    t,f,m=(counts[k] for k in ("tp","fp","fn"))
    return dict(counts,span_f1=2*t/max(1,2*t+f+m),precision=t/max(1,t+f),recall=t/max(1,t+m))


def evaluate(verifier,data):
    raw,union,truth,records=data
    values,_=verifier.score([r[2] for r in records],32)
    scores={(doc,span):score for (doc,span,_),score in zip(records,values,strict=True)}
    return raw,union,truth,scores,records


def main():
    parser=argparse.ArgumentParser()
    for key in ("data","calibration","calibration_tcn","test_tcn","checkpoint","out"):
        parser.add_argument("--"+key.replace("_","-"),type=Path,required=True)
    parser.add_argument("--threads",type=int,default=4)
    args=parser.parse_args()
    morph=morphology()
    model=Verifier(args.checkpoint,args.threads)
    train=training(read(args.data/"train.jsonl"),morph)
    print(f"fit {len(train)} candidates",flush=True)
    model.fit(train)
    print("fit completed",flush=True)
    dev_rows=read(args.calibration); test_rows=read(args.data/"test.jsonl")
    mappings=[{r["id"]:r for r in read(x)} for x in (args.calibration_tcn,args.test_tcn)]
    results={"threads":args.threads,"test_documents":len(test_rows),"training_candidates":len(train)}
    begin=time.perf_counter()
    processed=[infer_rows(rows,mapping,morph) for rows,mapping in zip((dev_rows,test_rows),mappings,strict=True)]
    results["candidate_collection_seconds"]=time.perf_counter()-begin
    dev,test=(evaluate(model,data) for data in processed)
    rules,hybrid,truth,scores,records=test
    results.update(rules=metrics(rules,truth),hybrid_candidates=metrics(hybrid,truth))
    for index,key in enumerate(("rules_verifier","hybrid_verifier")):
        threshold=max((i/20 for i in range(21)),key=lambda c:metrics(dev[index],dev[2],dev[3],c)["span_f1"])
        results[key]={"threshold":threshold,**metrics(test[index],truth,scores,threshold)}
    items=[r[2] for r in records[:512]]
    _,_=model.score(items[:8],8)
    reference=None
    results["batch"]=[]
    for batch in (1,8,16,32,64):
        predictions,times=model.score(items,batch)
        if reference is None:
            reference=np.array(predictions)
        timings=sorted(times)
        shifted=np.array(predictions)
        results["batch"].append({
            "batch":batch,"candidates":len(items),"p50_ms":statistics.median(times),
            "p95_ms":timings[math.ceil(.95*len(times))-1],
            "candidates_per_second":len(items)*1000/sum(times),
            "changed_decisions_at_calibrated_threshold":int(((shifted>=results["hybrid_verifier"]["threshold"]) !=
                (reference>=results["hybrid_verifier"]["threshold"])).sum()),
        })
    args.out.write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(results,ensure_ascii=False),flush=True)


if __name__=="__main__":
    main()
