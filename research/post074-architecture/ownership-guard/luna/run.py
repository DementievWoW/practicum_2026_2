"""Replay frozen observations; labels are read exclusively by the evaluator."""
from pathlib import Path
import hashlib,json,sys
from collections import Counter
from guard import evaluate, FLAGS, CYCLE
from ownership import Page, measure
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def frozen():
    for line in (CYCLE/'inputs.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert sha(ROOT/n)==h,n
    for line in (CYCLE/'manifest.sha256').read_text().splitlines():
        h,n=line.split('  ',1)
        assert sha(CYCLE/n)==h,n
    assert sha(CYCLE/'results.json')=='b31b6ef1aa5a43f3091c29bc4e4f1ba2a39ef2be62e4780a0bf63dc7e92f3bf3'
    return json.loads((CYCLE/'results.json').read_text())
def observation(words):
    text=''
    boxes=[]
    for s,(x,y,r,b) in sorted(words,key=lambda t:(t[1][1],t[1][0],t[0])):
        if text:
            text+='\n';boxes.append(None)
        text+=s
        for i,ch in enumerate(s):
            boxes.append((x+(r-x)*i//len(s),y,x+(r-x)*(i+1)//len(s),b) if ch!=' ' else None)
    return text,boxes
def tup(x):
    return (x[0],tuple(x[1]),tuple(x[2]))
def main():
    data=frozen()
    groups={}
    rows=[]
    for group,entries in data['pages'].items():
        totals={}
        for row in entries:
            text,boxes=observation(row['words'])
            digest=hashlib.sha256(json.dumps([text,boxes],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
            assert digest==row['input_sha256'], (group,row['key'])
            old,new,reasons=evaluate(text,boxes)
            for name,answers in old.items():
                assert answers==[tup(x) for x in row['outputs'][name]],(group,row['key'],name)
            gold=[tup(x) for x in row['gold']]
            # Original frozen gold triples; use exact multisets.
            p=Page('','',(0,0),row['words'],[(str(i),*x,[]) for i,x in enumerate(gold)],
                   [tuple(x) for x in row['empty']],[])
            outputs={**old,**new}
            stats=measure(p,outputs)
            for name,s in stats.items():
                totals.setdefault(name,Counter()).update(s)
            for name in new:
                assert new[name][:len(old['46a'])]==old['46a']
            rows.append({'group':group,'key':row['key'],'input_sha256':digest,
                         'reasons':reasons,'stats':stats,'outputs':outputs})
        groups[group]=totals
    return {'groups':groups,'rows':rows,'frozen_sha256':sha(CYCLE/'results.json'),
            'conditions_sha256':sha(HERE/'CONDITIONS.md')}
if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,separators=(',',':')))
