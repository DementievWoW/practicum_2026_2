import json,copy,re
from check import *

def check_graphs(p,t):
    words=p['words']; labelrows=sorted({b[1] for s,b in words if columns.field(s)})
    groups={g['raw']['labels'][0][1][1]:g for g in t['groups']}
    assert len(groups)==len(t['groups'])
    missing=[]
    for i,y in enumerate(labelrows):
        upper=labelrows[i+1] if i+1<len(labelrows) else p['size'][1]
        expected_labels=sorted([(s,b) for s,b in words if b[1]==y and columns.field(s)],key=lambda t:(t[1],t[0]))
        expected_values=sorted([(s,b) for s,b in words if y<b[1]<upper],key=lambda t:(t[1],t[0]))
        if y not in groups:
            missing.extend(norm(expected_labels)); continue
        g=groups[y]; raw=g['raw']; joined=g['joined']; assert norm(expected_labels)==raw['labels']==joined['labels']; assert norm(expected_values)==raw['values']
        # Every merge is between two observed cells whose bounding union is saved.
        # Independently reproduce the declared merge policy in reading-row order.
        merged=[]; merges=[]
        for s,b in sorted(expected_values,key=lambda v:(v[1][1],v[1],v[0])):
            near=[i for i,(t,a) in enumerate(merged) if 2*abs(b[0]-a[0])<=20 and 0<=b[1]-a[3]<=20]
            if len(near)==1:
                i=near[0]; t,a=merged[i]; word=t+' '+s
                if any(columns.valid(columns.field(label),word) for label,_ in expected_labels):
                    u=union([a,b]); merges.append([a,b,u]); merged[i]=(word,u); continue
            merged.append((s,b))
        assert norm(merges)==g['merge_fragments']
        assert norm(sorted(merged,key=lambda v:(v[1],v[0])))==joined['values']
        available={tuple(b):s for s,b in expected_values}
        for a,b,u in g['merge_fragments']:
            assert tuple(a) in available and tuple(b) in available
            sa=available.pop(tuple(a)); sb=available.pop(tuple(b)); assert u==union([a,b]); available[tuple(u)]=sa+' '+sb
        assert Counter((s,tuple(b)) for s,b in joined['values'])==Counter((s,b) for b,s in available.items())
        graph_check(raw,20); graph_check(joined,20)
    return missing

def main():
    data=load(L/'inputs.json'); result=load(L/'results.json'); plan=(N/'PLAN.md').read_text(); ids=re.findall(r'^- (\d\.\d\d)\.',plan,re.M); assert ids==[f'{i}.{j:02d}' for i in range(1,6) for j in range(1,11)]
    omissions=[]
    for i,(p,t) in enumerate(zip(data['physical'],result['traces'])):
        missing=check_graphs(p,t)
        if missing: omissions.append(dict(input=i,case=[r['case'] for r in data['registry'] if r['input']==i],missing=missing))
    assert not omissions
    def reject(f):
        try: f()
        except (AssertionError,KeyError,StopIteration,IndexError): return True
        return False
    p=data['physical'][0]; t=result['traces'][0]; rejected=[]
    for name in ('matrix','component','forced','alternative','value','label'):
        m=copy.deepcopy(t); raw=m['groups'][0]['raw']
        if name=='matrix': raw['matrix'][0][0]+=1
        elif name=='component': raw['components'].append(copy.deepcopy(raw['components'][0]))
        elif name=='forced': raw['forced']=[]
        elif name=='alternative': raw['components'][0]['detail']['removals'][0][1]+=1
        elif name=='value': raw['values'][0][1][2]+=1
        elif name=='label': raw['labels'][0][1][0]+=1
        if name=='component':
            # Set partition must preserve multiplicity too.
            assert len(raw['components'])!=len(components(raw['matrix'],len(raw['values'])))
            rejected.append(name); continue
        assert reject(lambda:check_graphs(p,m)),name; rejected.append(name)
    print(json.dumps(dict(plan_ids=ids,missing=omissions,rejected_mutations=rejected),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
