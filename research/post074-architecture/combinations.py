"""Pairwise perturbations of synthetic field ownership, using frozen methods."""
from itertools import combinations
from pathlib import Path
from collections import Counter
import json,sys
import methods as m
from forms import make,RU,union
from metrics import reference_rotate,count

FACTORS=('missing','shift','wrap','noise','rotation','overlap')
def run_case(factors):
    p=make('combo',0,'clean',4,2,20,10,RU)
    if 'missing' in factors:
        owner,k,l,v,frags=p.gold.pop(1)
        p.words=[(s,b) for s,b in p.words if b not in frags]
        p.empty.append(l)
    updated=[]
    for i,(owner,k,l,v,frags) in enumerate(p.gold):
        new=[]
        for box in frags:
            x,y,r,b=box
            dx=35 if 'shift' in factors else 0
            dy=4 if 'overlap' in factors else 0
            nb=(x+dx,y+dy,r+dx,b+dy)
            p.words=[(s,nb if z==box else z) for s,z in p.words]
            new.append(nb)
        if 'wrap' in factors and i==0:
            x,y,r,b=new[0]; extra=(x,y+30,x+32,b+30)
            p.words.append(('Vela',extra));new.append(extra)
        updated.append((owner,k,l,union(new),new))
    p.gold=updated
    if 'noise' in factors: p.words.append(('Draft',(2,200,42,220)))
    angle=90 if 'rotation' in factors else 0
    gt=Counter((k,reference_rotate(l,p.size,angle),reference_rotate(v,p.size,angle))
               for _,k,l,v,_ in p.gold)
    results={}
    for method in ('46a','mono','wide','graph','defer','layout','layout_join'):
        pred=Counter(m.run(method,*p.observation(),p.size,p.prior,angle)['pairs'])
        results[method]=dict(tp=count(pred & gt),fp=count(pred-gt),fn=count(gt-pred))
    return results

if __name__=='__main__':
    data=[dict(factors=pair,methods=run_case(pair)) for pair in combinations(FACTORS,2)]
    Path(sys.argv[1]).write_text(json.dumps(data,indent=2))
    print(len(data),'pairwise combinations')
