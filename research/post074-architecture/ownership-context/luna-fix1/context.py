"""Наблюдаемые строки и контекст. Эталон в выборе не используется."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[4]
GUARD=ROOT/'research/post074-architecture/ownership-guard/luna'
sys.path.insert(0,str(GUARD))
from guard import evaluate, overlap
from methods import lines, combine as join
from source import columns

def solve(text,boxes):
    old,variants,_=evaluate(text,boxes)
    full=variants['full']
    h,rows=lines(text,boxes)
    cells=[c for row in rows for c in row]
    labels=[(columns.field(c.text),c) for c in cells if columns.field(c.text)]
    values=[c for c in cells if not columns.field(c.text)]
    proposals={}
    def physical_row(y):
        return next((i for i,row in enumerate(rows) if any(c.box[1]==y for c in row)), None)
    def same_stream(a,l,v):
        return any(min(a.box[2],b[2])>max(a.box[0],b[0]) for b in (l.box,v.box))
    for k,l in labels:
        first=[v for v in values if abs(v.box[1]-l.box[1])<=h/2
               and abs(v.box[0]-l.box[0]-13*h)<=h/2 and columns.valid(k,v.text)]
        if len(first)!=1: continue
        v=first[0]
        tail=[c for c in values if h<c.box[1]-v.box[1]<=2*h
              and min(c.box[2],v.box[2])>max(c.box[0],v.box[0])
              and not any(abs(a.box[1]-c.box[1])<=h/2 and same_stream(a,l,v) for _,a in labels)]
        if len(tail)!=1: continue
        t=tail[0]
        # A visible label in this column terminates the current field.
        # The boundary is independent of evidence from distant repetitions.
        if any(a.box!=l.box and same_stream(a,l,v)
               and v.box[1]<a.box[1]<=t.box[1] for _,a in labels):
            continue
        merged=join([v,t])
        if not columns.valid(k,merged.text):continue
        short=(k,l.box,v.box)
        long=(k,l.box,merged.box)
        votes=[set(),set()]
        seen=set()
        for kk,a in labels:
            if kk!=k or a.box==l.box:continue
            opts=[c for c in values if abs(c.box[1]-a.box[1])<=h/2
                  and abs(c.box[0]-a.box[0]-13*h)<=h/2]
            if len(opts)!=1:continue
            c=opts[0]
            if c.box in (v.box,t.box) or c.box in seen:continue
            if any(h<c2.box[1]-c.box[1]<=2*h and min(c2.box[2],c.box[2])>max(c2.box[0],c.box[0]) for c2 in values):continue
            seen.add(c.box)
            norm=lambda s:' '.join(s.casefold().split())
            for j,s in enumerate((v.text,merged.text)):
                if norm(c.text)==norm(s):votes[j].add(physical_row(c.box[1]))
        proposals[l.box]=(short,long,votes)
    result={'46a':old['46a'],'full':full,'one':list(full),'two':list(full),'review':[]}
    trace=[]
    for l,(s,t,votes) in proposals.items():
        # Both alternatives reserve their source fragments for review and automation.
        rivals=[(ss,tt) for ll,(ss,tt,_) in proposals.items() if ll!=l]
        if any(overlap(a,b) for a in (s[2],t[2]) for pair in rivals for p in pair for b in (p[1],p[2])):continue
        if any(overlap(a,b) for a in (s[1],s[2],t[2]) for p in full for b in p[1:]):continue
        trace.append((s,t,[sorted(v) for v in votes]))
        result['review'].append((s,t))
        for name,n in [('one',1),('two',2)]:
            eligible=[p for p,v in zip((s,t),votes) if len(v)>=n]
            if len(eligible)==1 and not all(votes) and not any(eligible[0]==x for x in result[name]):
                if not any(overlap(a,b) for a in eligible[0][1:] for x in result[name] for b in x[1:]):
                    result[name].append(eligible[0])
    return result,trace
