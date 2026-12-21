"""Два чистых повтора: python -B run.py."""
import json, hashlib, sys, subprocess
from collections import Counter, defaultdict
from pathlib import Path
from context import ROOT, solve, columns
from guard import CYCLE
from ownership import Page, union, measure
from source import restore
from layout_families import turn
sys.path.insert(0,str(ROOT/'research/post074-architecture/ownership-guard/luna'))
# observation helper is loaded without importing a second run module
import importlib.util
spec=importlib.util.spec_from_file_location('guard_run',ROOT/'research/post074-architecture/ownership-guard/luna/run.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,ensure_ascii=False,separators=(',',':'),sort_keys=True).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate(lang,role,dy,ctx):
    words=[]
    def put(s,x,y):
        b=(x,y,x+8*len(s),y+20)
        words.append((s,b));return b
    labels=[('Город','Банк'),('City','Bank')][lang]
    types=('ГОРОД','БАНК')
    values=[(('Лумир','Велар'),('Зетфонд','Мирбанк')),
            (('Orbella','Vela'),('Faycredit','Noren'))][lang]
    label,other=labels[role],labels[1-role]
    short,tail=values[role]
    long=short+' '+tail
    other_value=values[1-role][0]
    dx=(-3,0,2)[(21,30,39).index(dy)]
    l=put(label,40,105);v=put(short,300,105);t=put(tail,300+dx,105+dy)
    l2=put(other,620,105);v2=put(other_value,880,105)
    contexts=[[],[(label,short)],[(label,long)],[(label,short)]*2,[(label,long)]*2,
              [(label,short),(label,long)],[(other,long)],[(label,other_value)]]
    repeats=[]
    for i,(k,val) in enumerate(contexts[ctx]):
        y=300+i*120
        a=put(k,40,y);b=put(val,300,y)
        repeats.append((types[labels.index(k)],a,b))
    # Gold changes only in the evaluator.
    golds=[]
    for wrap in (False,True):
        main=(types[role],l,union([v,t]) if wrap else v)
        golds.append([main,(types[1-role],l2,v2),*repeats])
    return words,golds,(l,l2),repeats

def main():
    rows=[];totals={};slices={};seen=set();pairs=0
    for lang in range(2):
      for role in range(2):
       for dy in (21,30,39):
        for ctx in range(8):
         words,golds,labels,repeats=generate(lang,role,dy,ctx)
         text,boxes=helper.observation(words)
         h=digest([text,boxes]);assert h not in seen;seen.add(h)
         out,trace=solve(text,boxes)
         for angle in (0,90,180,270):
            assert [restore(turn(b,angle,1200,900),angle,1200,900) for b in boxes]==boxes
         mainlabel=labels[0]
         for wrap,gold in enumerate(golds):
          p=Page('','',(1200,900),words,[(str(i),*g,[]) for i,g in enumerate(gold)],[],[])
          stats=measure(p,{k:v for k,v in out.items() if k!='review'})
          target=gold[0]
          for name,answers in out.items():
           key=name
           st=totals.setdefault(key,Counter())
           if name=='review':
            st['fields']+=len(answers)
            st['covered']+=sum(target in pair for pair in answers)
            st['absent']+=int(not answers)
            continue
           st.update(stats[name])
           for bucket in (f'context:{ctx}',f'dy:{dy}',f'slice:{wrap}'):
            sub=slices.setdefault(bucket,{}).setdefault(name,Counter())
            sub.update(stats[name])
            sub['main_tp']+=int(target in answers)
            sub['main_fp']+=sum(a[1]==mainlabel and a!=target for a in answers)

           mainpred=[a for a in answers if a[1]==mainlabel]
           st['main_tp']+=int(target in mainpred)
           st['main_fp']+=sum(a!=target for a in mainpred)
           st['main_none']+=int(not mainpred)
           st['neighbor_fp']+=sum(a[1]==labels[1] and a!=gold[1] for a in answers)
           st['repeat_fp']+=sum(a[1] in {r[1] for r in repeats} and a not in gold for a in answers)
          rows.append(dict(input_sha256=h,words=words,wrap=wrap,context=ctx,dy=dy,
                           gold=gold,outputs=out,trace=trace,stats=stats))
         pairs+=1
    assert pairs==len(seen)==96 and len(rows)==192
    # Frozen previous experiment, replay each real evaluate on 229 observations.
    frozen=helper.frozen();n=0;previous=[]
    from guard import evaluate
    saved={(r['group'],r['key']):r for r in json.loads((helper.HERE/'results.json').read_text())['rows']}
    from guard import evaluate
    saved={(r['group'],r['key']):r for r in json.loads((helper.HERE/'results.json').read_text())['rows']}
    for group,entries in frozen['pages'].items():
      for row in entries:
        t,b=helper.observation(row['words'])
        old,new,reasons=evaluate(t,b)
        result,_=solve(t,b)
        _,expected,_=evaluate(t,b)
        assert result['full']==expected['full']
        assert result['full']==[helper.tup(x) for x in saved[group,row['key']]['outputs']['full']]
        assert digest([t,b])==row['input_sha256']
        previous.append({'group':group,'key':row['key'],
            'full_equal':True,'one_diff':result['one']!=result['full'],
            'two_diff':result['two']!=result['full'],'review_fields':len(result['review'])})
        n+=1
    assert n==229,n
    return dict(observations=len(seen),annotations=len(rows),previous_replayed=n,
                totals=totals,slices=slices,rows=rows,previous=previous)

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
