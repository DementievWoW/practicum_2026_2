"""Независимые входы границы Sol. Вывод наблюдаемых решений в JSON."""
import json
from test_fix import CORE, REPEAT, words
from run import helper, solve

def main():
    cases=[('positive',CORE+REPEAT,True),
           ('no-tail',CORE[:2]+CORE[3:]+REPEAT,False),
           ('touch-x',CORE[:2]+[('Teral',397,130)]+CORE[3:]+REPEAT,False),
           ('competitor',CORE+[('Brava',341,112)]+REPEAT,False),
           ('label-tail',CORE+[('City',81,130)]+REPEAT,False)]
    for n in (0,1,2):
        reps=[('City',81,331),('Vironia Teral',341,331),
              ('City',81,451),('Vironia Teral',341,451)][:2*n]
        for x in (81,92,341):
            cases.append((f'next-{n}-{x}',CORE+[('City',x,112)]+reps,False))
    for dy in (20,21,40,41):
        cases.append((f'dy-{dy}',CORE[:2]+[('Teral',339,91+dy)]+CORE[3:]+REPEAT,20<dy<=40))
    for y in (112,130):
        cases.append((f'other-column-{y}',CORE+[('City',700,y)]+REPEAT,True))
    result=[]
    for name,items,expected in cases:
        w=words(items)
        out,trace=solve(*helper.observation(w))
        own=[p for p in out['review'] if p[0][1]==w[0][1]]
        auto={k:[p for p in out[k] if p[1]==w[0][1] and p not in out['full']] for k in ('one','two')}
        assert bool(own)==expected,name
        if not expected:assert not any(auto.values()),name
        result.append(dict(name=name,words=w,expected_review=expected,review=own,automatic=auto,
                           trace=[p for p in trace if p[0][1]==w[0][1]]))
    return result

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
