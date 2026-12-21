"""Test whether local score margins reduce false additions to the baseline."""
from pathlib import Path
import json,sys
from calibrate import pages, edges, fit, np, m
from metrics import connections,count

MARGINS=(0.,.1,.25,.5,1.,2.,4.)

def combine(p,w,margin):
    base=m.propose('46a',*p.observation())[0]
    if margin is None:
        return base
    candidates=[(pair,float(np.dot(w,f))) for pair,f in edges(*p.observation())]
    used_l={l for k,l,v in base}
    used_v={v for k,l,v in base}
    out=list(base)
    for (k,l,v),s in sorted(candidates,key=lambda x:(-x[1],x[0])):
        if l in used_l or v in used_v or s<=0:
            continue
        rival=max([0.]+[t for (kk,ll,vv),t in candidates
                        if (ll==l or vv==v) and (kk,ll,vv)!=(k,l,v)])
        if s-rival < margin:
            continue
        out.append((k,l,v))
        used_l.add(l)
        used_v.add(v)
    return out

def evaluate(data,w,margin):
    s=dict(tp=0,fp=0,fn=0,new_fp=0,lost_tp=0,empty=0)
    for p in data:
        base=m.propose('46a',*p.observation())[0]
        bt,bf,_=connections(p,base)
        out=combine(p,w,margin)
        tp,fp,fn=connections(p,out)
        for key,val in [('tp',tp),('fp',fp),('fn',fn),('new_fp',fp-bf),('lost_tp',bt-tp)]:
            s[key]+=count(val)
        s['empty']+=sum(l in p.empty for k,l,v in out)
    return s

def run():
    data=[]
    for p in pages(4201,'train'):
        gold={(k,l,v) for _,k,l,v,_ in p.gold}
        data.extend((f,int(pair in gold)) for pair,f in edges(*p.observation()))
    w=fit(data)
    cal=list(pages(4202,'cal'))
    trials=[dict(margin=t,**evaluate(cal,w,t)) for t in (None,*MARGINS)]
    best=max((r for r in trials if r['new_fp']==r['empty']==r['lost_tp']==0),
             key=lambda r:(r['tp'],-r['fp'],r['margin'] is None,r['margin'] or 0))
    t=best['margin']
    result=dict(seeds=dict(train=4201,cal=4202,check=4203,test=4204),
                train_edges=len(data),weights=w.tolist(),trials=trials,selected=t)
    for split,seed in [('check',4203),('test',4204)]:
        pageset=list(pages(seed,split))
        result[split]={name:evaluate(pageset,w,threshold) for name,threshold in
                       [('46a',None),('selected',t),('zero_margin',0.)]}
    return result

if __name__=='__main__':
    Path(sys.argv[1]).write_text(json.dumps(run(),indent=2,ensure_ascii=False)+'\n')
