"""Synthetic role grammar. Inference receives observations only."""
from itertools import product
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'cell-mask'/'luna'))
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from raster import encode,decode,digest,transform_box,transform_rows
from collections import Counter
import json,hashlib
W,H=400,220
def dump(p,obj):
    Path(p).write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n')
def union(bs):
    return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
def valid(k,words):
    # Synthetic lexical grammar, shared by both competing classes.
    return k in ('ГОРОД','БАНК') and all(s.isalpha() for s in words) and bool(words)
def rows_for(w,h,gap):
    r=[0]*h
    for y in range(10,210):
        for x in range(10,390):
            if (x in (10,389) or y in (10,209)) and (x,y)!=((200,10) if gap else (-1,-1)):
                r[y]|=1<<x
    return r
def generate():
    pages=[]; gold=[]
    for lang,gap,c in product(range(2),range(2),'ABCDEFGHIJKL'):
        marks=('VAL','CONT','NOTE') if lang==0 else ('ЗНАЧ','ПРОД','ПРИМ')
        v,co,no=marks
        labels=['City','Bank'] if lang==0 else ['Город','Банк']
        vals=['Meloria','Farven'] if lang==0 else ['Мелвия','Фарвен']
        labs=[('ГОРОД',labels[0],'R1')]
        fr=[(v,'R1',vals[0])]
        if c=='B': fr=[(no,'R1',vals[0])]
        if c=='C': fr=[('', 'R1',vals[0])]
        if c in 'DEF':
            fr += [(co if c=='D' else no if c=='E' else '', 'R1',vals[1])]
        if c in 'GHIJ':
            labs += [('БАНК',labels[1],'R1' if c=='I' else 'R2')]
            if c=='H': fr=[(v,'',vals[0])]
            if c=='J': fr=[(v,'R2',vals[0]),(v,'R1',vals[1])]
        if c=='K': fr=[(co,'R1',vals[0])]
        if c=='L': fr=[(v,'R1',no)]
        words=[]
        def add(s,x,y):
            if s: words.append([s,[x,y,x+6*len(s),y+16]])
        for i,(_,s,code) in enumerate(labs):
            add(code,30,30+28*i); add(s,100,30+28*i)
        for i,(role,code,s) in enumerate(fr):
            y=100+30*i
            add(role,30,y); add(code,100,y); add(s,190,y)
        rows=rows_for(W,H,gap)
        pages.append(dict(size=[W,H],words=words,mask=encode(rows),pixel_sha256=digest(rows,W)))
        gold.append(dict(case=c,lang=lang,gap=gap,labels=labs,fragments=fr))
    return pages,gold
def parse(p):
    w,h=p['size']; rows=decode(p['mask'],w,h)
    # Locate supported template by observed ink, including outer translation.
    candidates=[]
    for gap in (0,1):
        for dx,dy in [(0,0),(7,11)]:
            if w < 390+dx or h < 210+dy: continue
            expect=[0]*h
            for y,r in enumerate(rows_for(W,H,gap)):
                expect[y+dy]=r<<dx
            if rows==expect: candidates.append((dx,dy))
    if len(candidates)!=1: raise ValueError('unsupported contour')
    dx,dy=candidates[0]; slots={}
    for s,b in p['words']:
        x,y,r,t=b
        if not (0<=x<r<=w and 0<=y<t<=h) or r-x!=6*len(s) or t-y!=16: raise ValueError('word box')
        if any(rows[yy] & (((1<<(r-x))-1)<<x) for yy in range(y,t)): raise ValueError('ink')
        x-=dx; y-=dy
        if x not in (30,100,190) or y not in (30,58,100,130,160) or (x,y) in slots:
            raise ValueError('slot')
        slots[x,y]=s
    labs=[]; fr=[]
    import re
    from source import columns
    for y in (30,58):
        code=slots.get((30,y),''); label=slots.get((100,y),'')
        k=columns.field(label)
        if code or label:
            if not re.fullmatch(r'R\d+',code) or not k: raise ValueError('label')
            labs.append((k,label,code,[dx+100,dy+y,dx+100+6*len(label),dy+y+16]))
    for y in (100,130,160):
        role=slots.get((30,y),''); code=slots.get((100,y),''); value=slots.get((190,y),'')
        if not (role or code or value): continue
        roles={'VAL':'V','CONT':'C','NOTE':'N','ЗНАЧ':'V','ПРОД':'C','ПРИМ':'N','':'?'}
        if role not in roles or code and not re.fullmatch(r'R\d+',code) or not value:
            raise ValueError('fragment')
        fr.append((roles[role],code,value,[dx+190,dy+y,dx+190+6*len(value),dy+y+16]))
    return labs,fr
def solve(p):
    try: labs,fr=parse(p)
    except ValueError as e: return dict(status='format',reason=str(e),worlds=[],required=[],possible=[],fragments=[],traces=[])
    worlds=[]; traces=[]
    for vec in product(range(len(labs)+1),repeat=len(fr)):
        assigned=[[] for _ in labs]; why=''
        for i,(owner,(role,code,s,box)) in enumerate(zip(vec,fr)):
            if owner==0:
                if role not in ('N','?'): why='required owner'; break
            else:
                k,_,lc,_=labs[owner-1]; prev=assigned[owner-1]
                if role=='N' or code and code!=lc or role=='V' and prev or role=='C' and not prev:
                    why='role/code/order'; break
                prev.append(i)
        if not why and any(ids and not valid(labs[j][0],[fr[i][2] for i in ids]) for j,ids in enumerate(assigned)):
            why='invalid value'
        traces.append([list(vec),why])
        if why: continue
        links=[]
        for j,ids in enumerate(assigned):
            if ids:
                k,_,_,box=labs[j]
                links.append([k,box,union([fr[i][3] for i in ids]),ids])
        worlds.append(dict(vector=list(vec),links=links))
    sets=[{json.dumps(l,ensure_ascii=False,sort_keys=True) for l in w['links']} for w in worlds]
    required=sorted(set.intersection(*sets)) if sets else []
    possible=sorted(set.union(*sets)) if sets else []
    fs=[{(i,o) for i,o in enumerate(w['vector']) if o} for w in worlds]
    return dict(status='ok' if worlds else 'contradiction',worlds=worlds,
                required=[json.loads(s) for s in required],possible=[json.loads(s) for s in possible],
                fragments=sorted(set.intersection(*fs)) if fs else [],traces=traces)
