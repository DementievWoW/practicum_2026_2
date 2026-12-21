"""Run frozen corpus, compare multisets, and replay accepted geometry observations."""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
from corpus import observation,generate
from experiment import infer
H=Path(__file__).resolve().parent
def dump(p,x): p.write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n')
def key(p): return (p[0],tuple(p[1]),tuple(p[2]))
def items(c): return [[list(k[:1])+[list(k[1]),list(k[2])],v] for k,v in sorted(c.items())]
def score(pred,gold,base):
    p=Counter(map(key,pred)); g=Counter(map(key,gold)); b=Counter(map(key,base))
    tp=p&g; fp=p-g; bt=b&g; bf=b-g
    return dict(tp=sum(tp.values()),fp=sum(fp.values()),fn=sum((g-p).values()),
                fp_list=items(fp),fn_list=items(g-p),new_fp=items(fp-bf),gone_fp=items(bf-fp),gained=items(tp-bt),lost=items(bt-tp),
                predictions=items(p))
def contamination(pred,physical,registry):
    assigned={tuple(b) for _,l,v,fr in registry['gold'] for b in [l,*fr]}
    assigned.update(tuple(b) for b in registry['empty'])
    unassigned=[(s,tuple(b)) for s,b in physical['words'] if tuple(b) not in assigned]
    events=[]
    for k,l,v in pred:
        for word,b in unassigned:
            area=max(0,min(v[2],b[2])-max(v[0],b[0]))*max(0,min(v[3],b[3])-max(v[1],b[1]))
            if area:
                events.append(dict(label=l,value=v,unassigned=b,kind='full' if area==(b[2]-b[0])*(b[3]-b[1]) else 'partial',area=area))
    return dict(empty=sum(tuple(l) in set(map(tuple,registry['empty'])) for _,l,v in pred),
                unassigned=events)

def evaluate(d):
    outputs=[]; traces=[]
    for p in d['physical']:
        out,trace=infer(*observation(p)); outputs.append(out); traces.append(trace)
    metrics=[]
    for r in d['registry']:
        out=outputs[r['input']]
        metrics.append(dict(case=r['case'],input=r['input'],
           methods={m:dict(**score(p,r['gold'],out['base']),**contamination(p,d['physical'][r['input']],r)) for m,p in out.items()}))
    return dict(metrics=metrics,traces=traces)
def main():
    d=json.loads((H/'inputs.json').read_text())
    assert d==generate()
    result=evaluate(d)
    if len(sys.argv)>1: dump(Path(sys.argv[1]),result)
    else: print(json.dumps({m:{k:sum(r['methods'][m][k] for r in result['metrics'])
         for k in ('tp','fp','fn')} for m in ('base','hybrid','supported')},ensure_ascii=False))
if __name__=='__main__': main()
