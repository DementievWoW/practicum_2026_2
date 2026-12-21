"""Conservative additions to 46a, calibrated on a separate synthetic split."""
from pathlib import Path
import json,sys
from calibrate import pages, edges, fit, propose, THRESHOLDS, m
from metrics import connections,count

def combine(page,w,threshold):
    base=m.propose('46a',*page.observation())[0]
    if threshold is None:
        return base
    extra=propose(page,w,threshold)
    used_l={l for k,l,v in base}
    used_v={v for k,l,v in base}
    out=list(base)
    for k,l,v in extra:
        if l not in used_l and v not in used_v:
            out.append((k,l,v))
            used_l.add(l)
            used_v.add(v)
    return out

def evaluate(data,w,t):
    s=dict(tp=0,fp=0,fn=0,new_fp=0,lost_tp=0,empty=0)
    for p in data:
        base=m.propose('46a',*p.observation())[0]
        bt,bf,_=connections(p,base)
        out=combine(p,w,t)
        tp,fp,fn=connections(p,out)
        for key,val in [('tp',tp),('fp',fp),('fn',fn),('new_fp',fp-bf),('lost_tp',bt-tp)]:
            s[key]+=count(val)
        s['empty']+=sum(l in p.empty for k,l,v in out)
    return s

def run():
    data=[]
    for p in pages(4101,'train'):
        gold={(k,l,v) for _,k,l,v,_ in p.gold}
        data.extend((f,int(pair in gold)) for pair,f in edges(*p.observation()))
    w=fit(data)
    cal=list(pages(4102,'cal'))
    trials=[dict(threshold=t,**evaluate(cal,w,t)) for t in (None,*THRESHOLDS)]
    best=max((r for r in trials if r['new_fp']==r['empty']==r['lost_tp']==0),
             key=lambda r:(r['tp'],-r['fp'],r['threshold'] is None,r['threshold'] or 0))
    t=best['threshold']
    result=dict(seeds=dict(train=4101,cal=4102,check=4103,test=4104),
                train_edges=len(data),weights=w.tolist(),trials=trials,selected=t)
    for split,seed in [('check',4103),('test',4104)]:
        pageset=list(pages(seed,split))
        result[split]={name:evaluate(pageset,w,threshold) for name,threshold in
                       [('46a',None),('hybrid',t),('hybrid_zero',0.)]}
    return result

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,ensure_ascii=False)+'\n')
