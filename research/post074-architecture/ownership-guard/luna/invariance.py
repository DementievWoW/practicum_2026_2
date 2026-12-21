"""Compare exact forward-mapped coordinates and causes, without rounding."""
from run import frozen, observation
from guard import evaluate
from collections import Counter
import json
def transform(v,scale,dx,dy):
    if v is None: return None
    x,y,r,b=v
    return (scale*x+dx,scale*y+dy,scale*r+dx,scale*b+dy)
def mapped(p,scale,dx,dy):
    k,l,v=p
    return k,transform(l,scale,dx,dy),transform(v,scale,dx,dy)
def equal_answers(expected, actual):
    return Counter(expected)==Counter(actual)
def main():
    report={}
    for scale,dx,dy in [(1,31,19),(2,17,31)]:
        failures=[]
        count=0
        for group,rows in frozen()['pages'].items():
            for row in rows:
                t,b=observation(row['words'])
                a,old,reasons=evaluate(t,b)
                c,new,other=evaluate(t,[transform(v,scale,dx,dy) for v in b])
                count+=1
                for name in old:
                    if not equal_answers([mapped(p,scale,dx,dy) for p in old[name]],new[name]):
                        failures.append([group,row['key'],name])
                for name in a:
                    if not equal_answers([mapped(p,scale,dx,dy) for p in a[name]],c[name]):
                        failures.append([group,row['key'],name])
                expected=Counter((mapped(p,scale,dx,dy),rs) for p,rs in reasons)
                if expected!=Counter(other):
                    failures.append([group,row['key'],'reasons'])
        report[str((scale,dx,dy))]={'pages':count,'differences':failures}
    return report
if __name__=='__main__': print(json.dumps(main(),sort_keys=True,separators=(',',':')))
