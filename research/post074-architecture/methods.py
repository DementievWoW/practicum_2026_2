"""Experimental alternatives, processing only text and per-character coordinates."""
import re
from statistics import median
from typing import NamedTuple
from functools import lru_cache

from source import columns, restore, CLASSES

METHODS = ('46a','mono','wide','graph','defer','layout','layout_join')


class Cell(NamedTuple):
    box: tuple
    text: str


def combine(cells):
    xs,ys,rs,bs=zip(*(c.box for c in cells))
    return Cell((min(xs),min(ys),max(rs),max(bs)), ' '.join(c.text for c in cells))


def lines(text,boxes):
    words=[]
    for m in re.finditer(r'\S+',text):
        cells=[Cell(c,'') for c in boxes[m.start():m.end()] if c]
        if cells:
            words.append(Cell(combine(cells).box,m[0]))
    if not words:
        return 0,[]
    h=median(c.box[3]-c.box[1] for c in words)
    rows=[]
    def ordinate(c):
        return c.box[1]+c.box[3]
    for word in sorted(words,key=ordinate):
        if not rows or ordinate(word)-ordinate(rows[-1][0])>1.35*h:
            rows.append([])
        rows[-1].append(word)
    result=[]
    for row in rows:
        groups=[]
        for word in sorted(row):
            if not groups or word.box[0]-groups[-1][-1].box[2]>2.5*h:
                groups.append([])
            groups[-1].append(word)
        result.append([combine(group) for group in groups])
    return h,result


def blocks(rows):
    top,below=[],[]
    for row in rows:
        labels=[c for c in row if ':' not in c.text and columns.field(c.text)]
        if labels:
            if len(top)>=2 and below:
                yield top,below
            top,below=labels,[]
        else:
            below.append(row)
    if len(top)>=2 and below:
        yield top,below


def reconstruct(groups,h):
    estimates=[]
    for top,below in groups:
        if len(below)==1 and len(top)==len(below[0]):
            shifts=[b.box[0]-a.box[0] for a,b in zip(top,below[0])]
            if max(shifts)-min(shifts)<=h and abs(median(shifts))<=7*h:
                estimates.append(median(shifts))
    return median(estimates) if estimates else 0


def merge_lines(top,below,h,trace):
    joined=[]
    for row in below:
        for c in row:
            near=[i for i,v in enumerate(joined) if abs(c.box[0]-v.box[0])<=h/2
                  and 0<=c.box[1]-v.box[3]<=h]
            if len(near)==1:
                i=near[0]
                both=combine([joined[i],c])
                if any(columns.valid(columns.field(a.text),both.text) for a in top):
                    trace.append((joined[i].box,c.box,both.box))
                    joined[i]=both
                    continue
            joined.append(c)
    return sorted(joined)


def weights(top,values,h,limit,offset):
    out=[]
    for a in top:
        k=columns.field(a.text)
        row=[]
        for b in values:
            dx=abs(b.box[0]-a.box[0]-offset)
            dy=b.box[1]-a.box[3]
            ok=(dx<=limit*h and .1*h<=dy<=5*h and
                columns.valid(k,b.text) and not columns.field(b.text))
            row.append(6*h-dx if ok else 0)
        out.append(tuple(row))
    return tuple(out)


def solve(matrix,ordered=False,ban=None):
    """Exact DP over candidate values and subsets of up to four labels."""
    n,m=len(matrix),len(matrix[0])
    @lru_cache(None)
    def visit(j,used):
        if j==m:
            return 0,()
        best=visit(j+1,used)
        for i in range(n):
            if used & (1<<i) or (ordered and used>>i):
                continue
            weight=matrix[i][j]
            if not weight or (i,j)==ban:
                continue
            val,path=visit(j+1,used | (1<<i))
            candidate=(val+weight, tuple(sorted(((i,j),)+path)))
            if candidate[0]>best[0] or (candidate[0]==best[0] and candidate[1]<best[1]):
                best=candidate
        return best
    return visit(0,0)


def propose(method,text,boxes):
    trace=dict(delayed=0,confirmed=0,removed=0)
    joined=[]
    if method=='46a':
        return columns.parts(text,boxes),trace,joined
    h,rows=lines(text,boxes)
    groups=list(blocks(rows))
    dx=reconstruct(groups,h) if method.startswith('layout') else 0
    base=set(columns.parts(text,boxes)) if method=='defer' else set()
    found=[]
    supported=False
    for top,below in groups:
        if len(top)>4:
            continue
        if method=='layout_join':
            values=merge_lines(top,below,h,joined)
        elif method=='mono':
            values=sorted(below[0])
        else:
            values=sorted(c for row in below for c in row)
        matrix=weights(top,values,h,1.5 if method=='mono' else 5.5,dx)
        weight,edges=solve(matrix,method in ('mono','wide'))
        row=[]
        for i,j in edges:
            pair=(columns.field(top[i].text),top[i].box,values[j].box)
            if method=='defer' and weight-solve(matrix,ban=(i,j))[0]<=h/2:
                trace['delayed']+=1
                if pair not in base:
                    trace['removed']+=1
                    continue
                trace['confirmed']+=1
            row.append(pair)
        supported |= len(row)>=2
        found.extend(row)
    return found if supported else [],trace,joined


def run(method,text,boxes,size,prior,angle=0):
    pairs,trace,joined=propose(method,text,boxes)
    w,h=size if angle%180==0 else size[::-1]
    pairs.sort(key=lambda t:(t[1][1],t[1][0],t[1][2:],t[2],t[0]))
    oriented=[(k,restore(l,angle,w,h),restore(v,angle,w,h)) for k,l,v in pairs]
    before=[dict(type=k,category=CLASSES[k],confidence=.95,bbox=list(restore(b,angle,w,h)))
            for k,b in prior]
    answers=columns.adjust(before,oriented,CLASSES,w,h)
    return dict(pairs=oriented,answers=answers,trace=trace,joined=joined)
