import sys,json,re,itertools,collections,functools,copy
from pathlib import Path
H=Path(__file__).resolve().parent; N=H.parent; R=N.parent; L=N/'luna-fix2'
sys.path[:0]=[str(L),str(R)]
from experiment import infer, combine
from solver import decomposed, mandatory
from source import columns, restore
from collections import Counter
from fractions import Fraction

def load(p): return json.loads(p.read_text())
def norm(x): return json.loads(json.dumps(x,ensure_ascii=False))
def box_at(words,x,y): return next(b for s,b in words if b[:2]==[x,y])
def union(bs): return [min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs)]
def key(t): return (t[0],tuple(t[1]),tuple(t[2]))
def items(c): return norm([[k,n] for k,n in sorted(c.items())])
def obs(words):
    ordered=sorted(words,key=lambda t:(t[1][1],t[1][0],t[0])); text='\n'.join(s for s,b in ordered); boxes=[]
    for i,(s,(x,y,r,b)) in enumerate(ordered):
        if i: boxes.append(None)
        boxes.extend((x+(r-x)*j//len(s),y,x+(r-x)*(j+1)//len(s),b) for j in range(len(s)))
    return text,boxes

def oracle(w,m):
    @functools.lru_cache(None)
    def visit(i,used):
        if i==len(w): return 0,frozenset()
        best,forced=visit(i+1,used)
        for j in range(m):
            if used>>j&1 or w[i][j]<=0: continue
            score,edges=visit(i+1,used|(1<<j)); score+=w[i][j]; edges=edges|{(i,j)}
            if score>best: best,forced=score,edges
            elif score==best: forced=forced&edges
        return best,forced
    total,forced=visit(0,0); return total,sorted(forced)

def components(w,m):
    sets=[{('L',i)} for i in range(len(w))]+[{('R',j)} for j in range(m)]
    for i,row in enumerate(w):
        for j,weight in enumerate(row):
            if weight<=0: continue
            a=next(s for s in sets if ('L',i) in s); b=next(s for s in sets if ('R',j) in s)
            if a is not b: sets.remove(a); sets.remove(b); sets.append(a|b)
    return {(tuple(sorted(i for side,i in s if side=='L')),tuple(sorted(i for side,i in s if side=='R'))) for s in sets}

def graph_check(g,h):
    assert g['scale']==2
    labels=g['labels']; values=g['values']; w=[]; zeros=[]
    for i,(s,a) in enumerate(labels):
        row=[]
        for j,(t,b) in enumerate(values):
            dx=abs(a[0]-b[0]); dy=b[1]-a[3]
            valid=bool(columns.valid(columns.field(s),t)); islabel=bool(columns.field(t))
            reasons=[]
            if 2*dx>11*h: reasons.append('dx')
            if h>10*dy or dy>5*h: reasons.append('dy')
            if not valid: reasons.append('invalid')
            if islabel: reasons.append('label_as_value')
            row.append(0 if reasons else int(12*h-2*dx))
            if reasons: zeros.append(dict(edge=[i,j],dx=dx,dy=dy,valid=valid,label_as_value=islabel,reasons=reasons))
        w.append(row)
    assert w==g['matrix'] and zeros==g['zeros']
    best,forced=oracle(w,len(values)); assert best==g['weight'] and norm(forced)==g['forced']
    assert len(g['components'])==len(components(w,len(values)))
    assert components(w,len(values))=={(tuple(c['left']),tuple(c['right'])) for c in g['components']}
    for c in g['components']:
        ls,rs=c['left'],c['right']; sub=[[w[i][j] for j in rs] for i in ls]; value,edges=oracle(sub,len(rs))
        assert value==c['weight'] and norm([(ls[i],rs[j]) for i,j in edges])==c['forced']
        chosen=c['detail']['chosen']; assert len({i for i,j in chosen})==len(chosen)==len({j for i,j in chosen}); assert sum(sub[i][j] for i,j in chosen)==value
        assert sorted(x[0] for x in c['detail']['removals'])==sorted(chosen)
        for (i,j),alt,path in c['detail']['removals']:
            changed=copy.deepcopy(sub); changed[i][j]=0
            assert alt==oracle(changed,len(rs))[0]
            assert all(changed[a][b]>0 for a,b in path) and sum(changed[a][b] for a,b in path)==alt
            assert len({a for a,b in path})==len(path)==len({b for a,b in path})
    return [(columns.field(labels[i][0]),labels[i][1],values[j][1]) for i,j in forced]

def measure(pred,gold,base,words=None,empty=()):
    p=Counter(map(key,pred)); g=Counter(map(key,gold)); b=Counter(map(key,base)); t=p&g; fp=p-g; bt=b&g; bf=b-g
    ans=dict(tp=sum(t.values()),fp=sum(fp.values()),fn=sum((g-p).values()),predictions=items(p),fp_list=items(fp),fn_list=items(g-p),new_fp=items(fp-bf),gone_fp=items(bf-fp),gained=items(t-bt),lost=items(bt-t))
    if words is not None:
        used={tuple(x) for k,l,v,fr in gold for x in [l,*fr]}|{tuple(b) for b in empty}; events=[]
        for k,l,v in pred:
            for s,b in words:
                if tuple(b) in used: continue
                area=max(0,min(v[2],b[2])-max(v[0],b[0]))*max(0,min(v[3],b[3])-max(v[1],b[1]))
                if area: events.append(dict(label=l,value=v,unassigned=b,kind='full' if area==(b[2]-b[0])*(b[3]-b[1]) else 'partial',area=area))
        ans.update(empty=sum(tuple(l) in set(map(tuple,empty)) for k,l,v in pred),unassigned=events)
    return norm(ans)

def truth(p,tag):
    words=p['words']; segments=tag.split('.'); result=[]; empty=[]; expected=set()
    if segments[0]=='chain':
        _,lang,n,status=segments; n=int(n); missing=int(status[0]); side=status[-1]; kinds=['ГОРОД']; labels=[]; vals=[]
        for i in range(n): labels.append(box_at(words,120+180*i,40))
        for i in range(n-missing): vals.append(box_at(words,210+180*i,76))
        expected={tuple(b) for b in labels+vals}; offset=int(missing and side=='r')
        for i,v in enumerate(vals): result.append(['ГОРОД',labels[i+offset],v,[v]])
        if missing: empty.append(labels[0 if offset else -1])
    else:
        lang,n,case=segments; n=int(n); kind=['ГОРОД','БАНК','ДОЛЖНОСТЬ','СТРАНА']; primary=case[0]
        for row,col in itertools.product(range(2),range(n)):
            x,y=120+220*col,40+160*row; l=box_at(words,x,y); expected.add(tuple(l)); k=kind[(row+col)%4]
            assert columns.field(next(s for s,b in words if b==l))==k
            special=row==0 and col==n//2
            if special and primary in 'BC':
                empty.append(l)
                if primary=='C': expected.add(tuple(box_at(words,x+70,y+36)))
                continue
            a=box_at(words,x+(31 if special and primary=='D' else 0),y+36); expected.add(tuple(a)); fr=[a]
            if special and primary in 'EF':
                b=box_at(words,x,y+(62 if primary=='E' else 58)); expected.add(tuple(b))
                if primary=='E' and case[-1]=='b': fr=[b]
                if primary=='F' and case[-1]=='a': fr=[a,b]
            result.append([k,l,union(fr),fr])
    assert expected=={tuple(b) for s,b in words}
    return result,empty

def rotated(b,size,angle):
    w,h=size;x,y,r,t=b
    return {0:(x,y,r,t),90:(h-t,x,h-y,r),180:(w-r,h-t,w-x,h-y),270:(y,w-r,t,w-x)}[angle%360]

def main():
    inputs=load(L/'inputs.json'); results=load(L/'results.json'); saved=results['metrics']; registry=inputs['registry']; physical=inputs['physical']; assert len({json.dumps(x,sort_keys=True) for x in physical})==112
    assert len(registry)==152 and len({r['case'] for r in registry})==152
    for p in physical:
        assert all(b[2]-b[0]==8*len(s) and b[3]-b[1]==20 and 0<=b[0]<b[2]<=p['size'][0] and 0<=b[1]<b[3]<=p['size'][1] for s,b in p['words'])
    computed=[]; graphs=0; chains=[]; zero_count=0; isolated_empty=0
    old=load(N/'luna'/'results.json'); assert old['metrics']==saved
    unchanged=['experiment.py','solver.py','run.py','corpus.py','inputs.json','results.json','replay.py','replay.json','summary.py','summary.json','test.py','tests.json','audit.py','audit.json','compare.py','compare.json']
    for name in unchanged: assert (L/name).read_bytes()==(N/'luna-fix1'/name).read_bytes(),name
    assert (L/'inputs.json').read_bytes()==(N/'luna'/'inputs.json').read_bytes()
    assert (L/'replay.json').read_bytes()==(N/'luna'/'replay.json').read_bytes()
    for i,p in enumerate(physical):
        o,t=infer(*obs(p['words'])); t=norm(t); assert t==results['traces'][i]; computed.append(o)
        for group in t['groups']:
            a=graph_check(group['raw'],20); b=graph_check(group['joined'],20); graphs+=2
            for mode in ('raw','joined'):
                g=group[mode]; zero_count+=len(g['zeros'])
                if not g['values']: isolated_empty+=len(g['labels'])
            assert list(map(key,group['common']))==[key(v) for v in a if key(v) in set(map(key,b))]
        if p['size'][1]==180:
            g=t['groups'][0]['raw']; n,m=len(g['labels']),len(g['values']); assert g['weight']==60*m and len(g['forced'])==(n if n==m else 0); chains.append([n,m,g['weight']//2,len(g['forced'])])
    totals=collections.defaultdict(Counter); annotation=0
    for r,savedrow in zip(registry,saved):
        p=physical[r['input']]; gold,empty=truth(p,r['case']); assert gold==r['gold'] and empty==r['empty']; annotation+=len(gold)
        assert (r['case'],r['input'])==(savedrow['case'],savedrow['input']); o=computed[r['input']]
        for m,pred in o.items():
            stat=measure(pred,gold,o['base'],p['words'],empty); assert stat==savedrow['methods'][m],(r['case'],m)
            totals[m].update({k:stat[k] for k in ('tp','fp','fn','empty')}); totals[m].update({k:sum(n for _,n in stat[k]) for k in ('new_fp','gone_fp','gained','lost')})
    assert annotation==1660 and zero_count==17656 and isolated_empty==4
    # Replay old exact physical gold with independently inverted boxes.
    G=R/'geometry-recheck'/'luna'; old=load(G/'metrics.json'); d=load(G/'inputs.json'); replay=load(L/'replay.json'); states=[]; misses=[]
    for i,s in enumerate(d['singles']): states.append((f'single.{i}',s['probe'],old['singles'][i],s['factor']=='columns'))
    for i,p in enumerate(d['pairs']):
        for j,s in enumerate(p['states']): states.append((f'pair.{i}.{j}',s,old['pairs'][i]['states'][j],False))
    assert len(states)==len(replay['records'])==110
    for (tag,p,oldmet,col),r in zip(states,replay['records']):
        angle=p['angle']; size=p['size']; physical_size=size[::-1] if angle%180 else size
        words=[[s,list(rotated(b,physical_size,-angle))] for s,b in p['physical']]; assert all(rotated(b,size,angle)==tuple(orig[1]) for (s,b),orig in zip(words,p['physical']))
        o,t=infer(*obs(words)); assert tag==r['tag']
        for m,pred in o.items():
            assert norm([(k,rotated(a,size,angle),rotated(b,size,angle)) for k,a,b in pred])==r['physical'][m]
            assert measure(pred,p['gold'],o['base'])==r['metrics'][m]
        phybase=[(k,rotated(a,size,angle),rotated(b,size,angle)) for k,a,b in o['base']]
        phygold=[(k,rotated(a,size,angle),rotated(b,size,angle)) for k,a,b,*_ in p['gold']]
        oldcheck=measure(phybase,phygold,phybase)
        for k in ('tp','fp','fn','fp_list','fn_list'): assert oldcheck[k]==oldmet['46a'][k]
        if col:
            common=functools.reduce(lambda a,b:a&b,[Counter({key(t):n for t,n in v['fn_list']}) for v in oldmet.values()]); observed=Counter(map(key,o['hybrid'])); misses.extend((int(tag.split('.')[1]),tr,n,min(n,observed[tr])) for tr,n in common.items())
    assert sorted(misses)==sorted((x['page'],key(x['triple']),x['count'],x['recovered']) for x in replay['prior_common_misses'])
    assert sum(x[2] for x in misses)==sum(x[3] for x in misses)==38
    prior_fp=[(r['tag'],r['metrics']['hybrid']['new_fp']) for r in replay['records'] if r['metrics']['hybrid']['new_fp']]
    assert prior_fp==[('pair.4.3',[[['БАНК',[340,40,404,60],[340,76,464,96]],1]])]
    cases=0
    for n,m,base in [(n,m,2) for n,m in itertools.product(range(4),repeat=2)]+[(2,3,3)]:
        for flat in itertools.product(range(base),repeat=n*m):
            w=[list(flat[i*m:(i+1)*m]) for i in range(n)]; a,b=oracle(w,m)
            assert (a,tuple(b))==decomposed(w,m)[:2]==mandatory(w,m)[:2]; cases+=1
    print(json.dumps(dict(observations=len(physical),annotations=len(registry),links=annotation,graphs=graphs,unchanged_from_fix1=unchanged,zero_edges=zero_count,empty_vertices_both_modes=isolated_empty,chains=chains,matrices=cases,metrics=totals,prior_states=len(states),prior_new_fp=prior_fp,prior_common_misses=sum(x[2] for x in misses)),ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
