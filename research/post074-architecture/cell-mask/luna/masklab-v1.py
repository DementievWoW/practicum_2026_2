"""Inference sees only observed words, page size and binary separator pixels."""
import sys
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parents[1]/'component-matching'/'luna'
sys.path.insert(0,str(P))
import experiment as previous
from source import columns
import methods
from raster import decode,components
from corpus import union

def infer(words,size,encoded=None):
    w,h=size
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
    direct=[]; trace=[]; stats={}
    if encoded is not None:
        rows=decode(encoded,w,h)
        rooms,stats=components(rows,w)
        for room in rooms:
            if room['edge']: continue
            x,y,r,t=room['box']
            def intersects(b):
                return any(max(a,b[0])<min(c,b[2]) and max(d,b[1])<min(e,b[3])
                           for a,d,c,e in room['rects'])
            inside=[]; bad=[]
            for s,b in words:
                if not intersects(b): continue
                a,d,c,e=b
                if not (x<=a<c<=r and y<=d<e<=t) or not room['rectangle']:
                    bad.append([s,b]); continue
                if any(rows[yy] & (((1<<(c-a))-1)<<a) for yy in range(d,e)):
                    bad.append([s,b]); continue
                inside.append([s,b])
            labels=[(s,b) for s,b in inside if columns.field(s)]
            why=None
            if not room['rectangle'] or bad: why='boundary'
            elif len(labels)!=1: why='label-count'
            else:
                s,l=labels[0]; k=columns.field(s)
                fr=sorted([(a,b) for a,b in inside if not columns.field(a)],key=lambda p:(p[1][1],p[1][0]))
                value=' '.join(a for a,b in fr)
                if not fr or any(b[1]<=l[3] for a,b in fr): why='no-lower-value'
                elif not columns.valid(k,value): why='invalid'
                else: direct.append((k,tuple(l),tuple(union([b for a,b in fr]))))
            trace.append(dict(room=room,words=inside,bad=bad,labels=labels,reason=why))
    common=[p for p in direct if p in prev['hybrid']]
    mh,mc=previous.combine(base,[direct])
    ch,cc=previous.combine(base,[common])
    return dict(base=base,component=prev['hybrid'],mask=direct,mask_hybrid=mh,common_hybrid=ch),dict(rooms=trace,operations=stats,conflicts=[mc,cc])
