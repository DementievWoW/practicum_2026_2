"""Локальное сравнение связей на синтетических координатах."""
from collections import Counter
from pathlib import Path
import sys
LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from layout_families import local, joined
from forms import Page, union
from source import columns

def overlap(a,b):
    return min(a[2],b[2]) > max(a[0],b[0]) and min(a[3],b[3]) > max(a[1],b[1])

def conflict(a,b):
    return any(overlap(x,y) for x in a[1:] for y in b[1:])

def combine(base, shared):
    """База неизменна. Конкурирующие добавки отклоняются вместе."""
    base=list(base)
    free=[]
    blocked=[]
    for p in sorted(set(shared)):
        if p in base:
            continue
        if any(conflict(p,b) for b in base) or overlap(p[1],p[2]):
            blocked.append(p)
        else:
            free.append(p)
    accepted=[]
    for p in free:
        if any(p!=q and conflict(p,q) for q in free):
            blocked.append(p)
        else:
            accepted.append(p)
    return base+accepted, sorted(blocked)

def decide(text, boxes):
    base=columns.parts(text,boxes)
    a=local(text,boxes)
    b=joined(text,boxes)
    shared=sorted(set(a)&set(b))
    safe,blocked=combine(base,shared)
    return {'46a':base,'local':a,'joined':b,'intersection':shared,'base_shared':safe}, blocked

def measure(page, outputs):
    gold=Counter((k,l,v) for _,k,l,v,_ in page.gold)
    base=Counter(outputs['46a'])
    bt=base & gold
    bf=base-gold
    out={}
    for name,pairs in outputs.items():
        p=Counter(pairs)
        tp=p&gold
        fp=p-gold
        out[name]={'tp':sum(tp.values()),'fp':sum(fp.values()),'fn':sum((gold-p).values()),
                   'new_fp':sum((fp-bf).values()),'removed_fp':sum((bf-fp).values()),
                   'gain_tp':sum((tp-bt).values()),'lost_tp':sum((bt-tp).values()),
                   'empty_fp':sum(n for (_,l,_),n in fp.items() if l in page.empty)}
    return out

def page(words, gold, empty=()):
    return Page('synthetic','probe',(1200,900),words,gold,list(empty),[])

def box(s,x,y):
    return (x,y,x+8*len(s),y+20)

def probes():
    fixtures=[
      ([('City',40,50),('Velar',40,105)],[],[0]),
      ([('City',40,50),('not provided',40,105)],[],[0]),
      ([('City',40,50),('Bank',100,50),('Orbella',100,105)],[('БАНК',1,[2])],[0]),
      ([('Город',40,50),('Мивар',40,85),('Велар',40,105),('Лумир',40,145),
        ('Банк',620,50),('Мивар',620,85),('Велар',620,105),('Зетфонд',620,145)],
       [('ГОРОД',0,[3]),('БАНК',4,[7])],[])]
    for words,truth,empty in fixtures:
        ws=[(s,box(s,x,y)) for s,x,y in words]
        gold=[]
        for k,l,vs in truth:
            parts=[ws[i][1] for i in vs]
            gold.append((str(l),k,ws[l][1],union(parts),parts))
        yield page(ws,gold,[ws[i][1] for i in empty])

def grid():
    for dy in (21,22,23,30,35,36,37):
        for dx in (-11,-10,-9,0,9,10,11):
            for wrap in (True,False):
                l=box('City',40,50)
                v=box('Orbella',40,105)
                t=box('Vela',40+dx,105+dy)
                l2=box('Bank',620,50)
                v2=box('Faycredit',620,105)
                parts=[v,t] if wrap else [v]
                yield page([('City',l),('Orbella',v),('Vela',t),('Bank',l2),('Faycredit',v2)],
                    [('a','ГОРОД',l,union(parts),parts),('b','БАНК',l2,v2,[v2])])


def inline_grid():
    for dy in (21,22,23,30,35,36,37):
        for dx in (-11,-10,-9,0,9,10,11):
            for wrap in (True,False):
                l=box('City',40,50)
                v=box('Orbella',300,50)
                t=box('Vela',300+dx,50+dy)
                l2=box('Bank',620,50)
                v2=box('Faycredit',880,50)
                parts=[v,t] if wrap else [v]
                yield page([('City',l),('Orbella',v),('Vela',t),('Bank',l2),('Faycredit',v2)],
                    [('a','ГОРОД',l,union(parts),parts),('b','БАНК',l2,v2,[v2])])
