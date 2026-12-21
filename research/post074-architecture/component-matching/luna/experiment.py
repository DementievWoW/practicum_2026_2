"""Inference sees only observed text and character boxes."""
import sys
from pathlib import Path
BASE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BASE))
import methods
from source import columns
from solver import decomposed, mandatory

def graph(top,values,h):
    w=methods.weights(top,values,h,5.5,0)
    # h is the median pixel height; preserve exact half-pixel weights.
    w=[[int(2*v) for v in row] for row in w]
    total,forced,trace=decomposed(w,len(values))
    whole,allforced,_=mandatory(w,len(values))
    assert (total,forced)==(whole,allforced)
    pairs=[(columns.field(top[i].text),top[i].box,values[j].box) for i,j in forced]
    return pairs,dict(scale=2,labels=[(c.text,c.box) for c in top],values=[(c.text,c.box) for c in values],matrix=w,weight=total,forced=forced,components=trace)

def overlaps(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])

def combine(base,groups):
    # Same contract as ownership-cycle/luna/ownership.py.
    base=list(base); free=[]; blocked=[]
    for p in sorted(set(p for group in groups for p in group)):
        if p in base: continue
        if overlaps(p[1],p[2]) or any(conflict(p,b) for b in base):
            blocked.append(p)
        else: free.append(p)
    accepted=[]
    for p in free:
        if any(p!=q and conflict(p,q) for q in free): blocked.append(p)
        else: accepted.append(p)
    return base+accepted,len(blocked)

def conflict(a,b):
    return any(overlaps(x,y) for x in a[1:] for y in b[1:])

def infer(text,boxes):
    base=columns.parts(text,boxes)
    h,rows=methods.lines(text,boxes)
    groups=[]; top=[]; below=[]
    for row in rows:
        labels=[c for c in row if ':' not in c.text and columns.field(c.text)]
        if labels:
            if top and below: groups.append((top,below))
            top,below=labels,[]
        else: below.append(row)
    if top and below: groups.append((top,below))
    candidates=[]; traces=[]; raw_all=[]; merged_all=[]
    for top,below in groups:
        raw=sorted(c for row in below for c in row)
        fragments=[]
        joined=methods.merge_lines(top,below,h,fragments)
        a,ta=graph(top,raw,h); b,tb=graph(top,joined,h)
        common=[p for p in a if p in b]
        candidates.append(common)
        raw_all.extend(a); merged_all.extend(b)
        traces.append(dict(raw=ta,joined=tb,merge_fragments=fragments,common=common))
    supported=[group for i,group in enumerate(candidates)
               if len(groups[i][0])>1 or any(other for j,other in enumerate(candidates) if j!=i)]
    hybrid,c=combine(base,candidates); support,d=combine(base,supported)
    original={m:methods.propose(m,text,boxes)[0] for m in ('graph','layout_join')}
    return dict(base=base,**original,raw_forced=raw_all,merged_forced=merged_all,hybrid=hybrid,supported=support),dict(groups=traces,conflicts=[c,d])
