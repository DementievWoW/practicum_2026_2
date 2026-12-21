"""Conservative filters on additions only. No reference labels enter inference."""
from pathlib import Path
import sys
CYCLE=Path(__file__).resolve().parents[2]/'ownership-cycle/luna'
sys.path.append(str(CYCLE))
from ownership import decide, combine, overlap
from methods import lines
from source import columns

FLAGS=('M','S','R','T')
REFUSALS={'not provided','none','нет','не указано','не сообщается','отказ'}

def causes(text, boxes, proposal):
    k,l,v=proposal
    h,rows=lines(text,boxes)
    cells=[c for row in rows for c in row]
    labels=[c for c in cells if columns.field(c.text)]
    values=[c for c in cells if c.box==v]
    value=values[0].text if values else ''
    result=[]
    # A grouped physical cell can contain two independently recognized labels.
    for c in cells:
        if c.box==l:
            words=c.text.split()
            if sum(bool(columns.field(w)) for w in words)>1:
                result.append('M')
    if len(labels)==1:
        result.append('S')
    if value.casefold().strip(' .:;') in REFUSALS:
        result.append('R')
    if values and h:
        for c in cells:
            dy=c.box[1]-v[1]
            horizontal=min(c.box[2],v[2])>max(c.box[0],v[0])
            if not (v[3]-v[1]<dy<=2*(v[3]-v[1]) and horizontal):
                continue
            if columns.field(c.text):
                continue
            if any(abs(a.box[1]-c.box[1])<=h/2 and
                   min(a.box[2],c.box[2])>max(a.box[0],c.box[0])
                   for a in labels):
                continue
            result.append('T')
            break
    return tuple(result)

def evaluate(text,boxes):
    old,blocked=decide(text,boxes)
    base=old['46a']
    # Preserve the old conflict policy before applying the new filters.
    candidates=old['base_shared'][len(base):]
    reasons=[(p,causes(text,boxes,p)) for p in candidates]
    variants={}
    for disabled in (None,*FLAGS):
        name='full' if disabled is None else 'without_'+disabled
        kept=[p for p,rs in reasons if not any(r!=disabled for r in rs)]
        variants[name]=base+kept
    return old,variants,reasons
