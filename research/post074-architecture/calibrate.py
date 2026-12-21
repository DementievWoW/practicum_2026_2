"""Calibrate edge scores against new false links on a held-out synthetic set."""
from pathlib import Path
import json, sys
from edge_model import pages, edges, fit, np, m
from metrics import connections, count

# Fixed before calibration. The baseline is always feasible.
THRESHOLDS = (0., .25, .5, .75, 1., 1.25, 1.5, 2., 2.5, 3., 4.)

def propose(page, weights, threshold):
    candidates=list(edges(*page.observation()))
    if not candidates:
        return []
    labels=sorted({(k,l) for (k,l,v),f in candidates},key=lambda x:x[1])
    values=sorted({v for (k,l,v),f in candidates})
    mat=[[0.]*len(values) for _ in labels]
    for (k,l,v),f in candidates:
        score=float(np.dot(weights,f))-threshold
        mat[labels.index((k,l))][values.index(v)]=max(0.,score)
    _,path=m.solve(tuple(map(tuple,mat)))
    return [(labels[i][0],labels[i][1],values[j]) for i,j in path]

def evaluate(dataset, weights, threshold):
    stats=dict(tp=0,fp=0,fn=0,new_fp=0,lost_tp=0,empty=0)
    for p in dataset:
        base=m.propose('46a',*p.observation())[0]
        pairs=base if threshold is None else propose(p,weights,threshold)
        bt,bf,_=connections(p,base)
        tp,fp,fn=connections(p,pairs)
        stats['tp']+=count(tp)
        stats['fp']+=count(fp)
        stats['fn']+=count(fn)
        stats['new_fp']+=count(fp-bf)
        stats['lost_tp']+=count(bt-tp)
        stats['empty']+=sum(l in p.empty for k,l,v in pairs)
    return stats

def run():
    data=[]
    for p in pages(4001,'train'):
        gold={(k,l,v) for _,k,l,v,_ in p.gold}
        data.extend((f,int(pair in gold)) for pair,f in edges(*p.observation()))
    w=fit(data)
    cal=list(pages(4002,'cal'))
    trials=[dict(threshold=t,**evaluate(cal,w,t)) for t in (None,*THRESHOLDS)]
    eligible=[r for r in trials if r['new_fp']==0 and r['empty']==0]
    # Prefer baseline on a tie, then the higher threshold.
    best=max(eligible,key=lambda r:(r['tp'],-r['fp'],r['threshold'] is None,
                                    r['threshold'] or 0))
    threshold=best['threshold']
    result=dict(seeds=dict(train=4001,cal=4002,check=4003,test=4004),
                train_edges=len(data),weights=w.tolist(),budget='0 new FP and 0 empty links on cal',
                trials=trials,selected=threshold)
    for split,seed in [('check',4003),('test',4004)]:
        dataset=list(pages(seed,split))
        result[split]={name:evaluate(dataset,w,t) for name,t in
                       [('46a',None),('unrestricted',0.),('selected',threshold)]}
    return result

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,ensure_ascii=False)+'\n')
