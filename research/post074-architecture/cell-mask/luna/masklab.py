"""Inference sees only observed words, page size and binary separator pixels."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parents[1]/'component-matching'/'luna-fix2'
sys.path.insert(0,str(P))
import experiment as previous
from source import columns
import methods
from raster import decode,components
def union(bs):
    return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]

def region_evidence(words,rows,rooms):
    """Geometric membership is independent of semantic eligibility."""
    result=[]
    for i,(s,b) in enumerate(words):
        x,y,r,t=b; area=(r-x)*(t-y); hits=[]
        for j,c in enumerate(rooms):
            n=sum(max(0,min(r,rr)-max(x,xx))*max(0,min(t,tt)-max(y,yy))
                  for xx,yy,rr,tt in c['rects'])
            if n: hits.append([j,n,'full' if n==area else 'partial'])
        ink=sum((row & (((1<<(r-x))-1)<<x)).bit_count() for row in rows[y:t])
        assert sum(hit[1] for hit in hits)+ink==area
        result.append(dict(word=i,text=s,box=b,area=area,ink=ink,regions=hits,
                           full_region=next((j for j,n,k in hits if k=='full'),None)))
    return result

def intersects_box(a,b):
    return min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1])

def infer(words,size,encoded=None):
    w,h=size
    if not (type(w) is int and type(h) is int and w>0 and h>0):
        raise ValueError('invalid page')
    for s,b in words:
        if not s or len(b)!=4 or not all(type(v) is int for v in b):
            raise ValueError('invalid word')
        x,y,r,t=b
        if not (0<=x<r<=w and 0<=y<t<=h): raise ValueError('word outside page')
    text=''; boxes=[]
    for s,b in sorted(words,key=lambda a:(a[1][1],a[1][0],a[0])):
        if text: text+='\n'; boxes.append(None)
        text+=s
        x,y,r,t=b
        for i in range(len(s)):
            boxes.append([x+(r-x)*i//len(s),y,x+(r-x)*(i+1)//len(s),t])
    base=columns.parts(text,boxes)
    # Previous method sees only text and coordinates, never the mask.
    prev,_=previous.infer(text,boxes)
    direct=[]; trace=[]; stats={}; membership=[]
    if encoded is not None:
        rows=decode(encoded,w,h)
        rooms,stats=components(rows,w)
        membership=region_evidence(words,rows,rooms)
        for rid,room in enumerate(rooms):
            if room['edge']:
                trace.append(dict(id=rid,room=room,words=[],bad=[],labels=[],reason='edge',
                                  fragments=[],selected=None))
                continue
            x,y,r,t=room['box']
            def intersects(b):
                return any(max(a,b[0])<min(c,b[2]) and max(d,b[1])<min(e,b[3])
                           for a,d,c,e in room['rects'])
            inside=[]; bad=[]
            for s,b in words:
                a,d,c,e=b
                if not intersects(b):
                    # A word entirely on a separator can still touch this room.
                    # Mark only rooms adjacent to that ink; ordinary exterior
                    # words do not invalidate unrelated cells.
                    touches=any((max(x0-1,a)<min(x1+1,c) and max(y0,d)<min(y1,e)) or
                                (max(x0,a)<min(x1,c) and max(y0-1,d)<min(y1+1,e))
                                for x0,y0,x1,y1 in room['rects'])
                    ink=any(rows[yy] & (((1<<(c-a))-1)<<a)
                            for yy in range(max(0,d),min(h,e))) if 0<=a<c<=w else False
                    if touches and ink: bad.append([s,b])
                    continue
                if not (x<=a<c<=r and y<=d<e<=t) or not room['rectangle']:
                    bad.append([s,b]); continue
                if any(rows[yy] & (((1<<(c-a))-1)<<a) for yy in range(d,e)):
                    bad.append([s,b]); continue
                inside.append([s,b])
            labels=[(s,b) for s,b in inside if columns.field(s)]
            why=None; fragments=[]; selected=None
            conflict_pairs=[(a,b) for i,a in enumerate(inside) for b in inside[i+1:]
                            if intersects_box(a[1],b[1])]
            if not room['rectangle'] or bad: why='boundary'
            elif conflict_pairs: why='word-overlap'
            elif len(labels)!=1: why='label-count'
            else:
                s,l=labels[0]; k=columns.field(s)
                fr=sorted([(a,b) for a,b in inside if not columns.field(a)],key=lambda p:(p[1][1],p[1][0]))
                fragments=fr
                value=' '.join(a for a,b in fr)
                if not fr or any(b[1]<=l[3] for a,b in fr): why='no-lower-value'
                elif not columns.valid(k,value): why='invalid'
                else:
                    selected=(k,tuple(l),tuple(union([b for a,b in fr])))
                    direct.append(selected)
            trace.append(dict(id=rid,room=room,words=inside,bad=bad,labels=labels,reason=why,fragments=fragments,selected=selected,conflicts=conflict_pairs))
    common=[p for p in direct if p in prev['hybrid']]
    mh,mc=previous.combine(base,[direct])
    ch,cc=previous.combine(base,[common])
    return dict(base=base,component=prev['hybrid'],mask=direct,mask_hybrid=mh,common_hybrid=ch),dict(rooms=trace,word_regions=membership,operations=stats,conflicts=[mc,cc])
