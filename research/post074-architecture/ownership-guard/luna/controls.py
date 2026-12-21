"""Addressed paired controls through the actual evaluator."""
from guard import evaluate, causes, overlap
from run import observation, tup
from ownership import Page, measure, box
from collections import Counter
import json

def words(items):
    return [(s,box(s,x,y)) for s,x,y in items]
def main():
    cases=[]
    def add(key,items,truth,empty=(),focus=None):
        ws=words(items)
        gold=[(str(i),k,ws[l][1],ws[v][1],[ws[v][1]]) for i,(k,l,v) in enumerate(truth)]
        p=Page('','',(1200,900),ws,gold,[ws[i][1] for i in empty],[])
        t,b=observation(ws)
        old,new,rs=evaluate(t,b)
        out={**old,**new}
        row={'key':key,'words':ws,'text':t,'boxes':b,'gold':gold,'empty':p.empty,
             'outputs':out,'reasons':rs,'stats':measure(p,out)}
        if focus is not None:
            l,v=focus
            row['focus_causes']=causes(t,b,('ГОРОД',ws[l][1],ws[v][1]))
        cases.append(row)
    inline=[('City',40,50),('Orbella',300,50),('Bank',620,50),('Faycredit',880,50)]
    add('4.01/value',inline,[('ГОРОД',0,1),('БАНК',2,3)])
    add('4.01/note',inline,[('БАНК',2,3)],[0])
    add('4.02/three',[('City',40,50),('Bank',85,50),('Country',160,50),('Orbella',420,50)],[])
    add('4.02/multi',[('Job title',40,50),('Mistseer',300,50),('City',620,50),('Orbella',880,50)],
        [('ДОЛЖНОСТЬ',0,1),('ГОРОД',2,3)])
    add('4.03/refusal',[('City',40,50),('not provided',300,50),('Bank',620,50),('Faycredit',880,50)],
        [('БАНК',2,3)],[0],(0,1))
    add('4.03/name',[('City',40,50),('Not Provided Bank',300,50),('Bank',620,50),('Faycredit',880,50)],
        [('ГОРОД',0,1),('БАНК',2,3)],(),(0,1))
    for dx in (55,56,57):
        for dy in (20,21,30,40,41):
            items=[('City',40,50),('Orbella',300,50),('Vela',300+dx,50+dy),
                   ('Bank',620,50),('Faycredit',880,50)]
            add(f'4.04-05/{dx-56:+}/{dy}',items,[('ГОРОД',0,1),('БАНК',3,4)],(),(0,1))
    add('4.06/label-below',[('City',40,50),('Orbella',300,50),('Bank',300,80),('Faycredit',620,80)],
        [('ГОРОД',0,1),('БАНК',2,3)],(),(0,1))
    add('4.07/neighbor',[('City',40,50),('not provided',300,50),('Bank',620,50),('Faycredit',880,50)],
        [('БАНК',2,3)],[0],(0,1))
    add('M/isolated',[('City',40,50),('Bank',100,50),('Orbella',100,105),
        ('Country',620,310),('Ardovia',880,310)],[('СТРАНА',3,4)],(),(0,2))
    add('S/value',[('City',40,50),('Orbella',300,50)],[('ГОРОД',0,1)],(),(0,1))
    add('S/note',[('City',40,50),('Orbella',300,50)],[],[0],(0,1))
    first,second=cases[:2]
    assert first['text']==second['text'] and first['boxes']==second['boxes']
    assert first['outputs']==second['outputs'] and first['reasons']==second['reasons']
    checks={'4.09/same_observation_same_answer':True}
    checks['4.10/full_failures']=[r['key'] for r in cases
        if r['stats']['full']['new_fp'] or r['stats']['full']['lost_tp']]
    checks['unique_observations']=len({(r['text'],tuple(r['boxes'])) for r in cases})
    a=next(r for r in cases if r['key']=='4.03/refusal')
    b=next(r for r in cases if r['key']=='4.07/neighbor')
    checks['refusal_neighbor_duplicate']=a['text']==b['text'] and a['boxes']==b['boxes']
    return {'criteria':'PAIR-CRITERIA.md','cases':cases,'checks':checks}
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
