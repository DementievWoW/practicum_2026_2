"""Independent row coverage and zero-edge audit on the frozen observations."""
import copy,json,re,statistics
from pathlib import Path
from corpus import observation
from experiment import infer,columns
H=Path(__file__).resolve().parent
def norm(x): return json.loads(json.dumps(x,ensure_ascii=False))
def union(bs): return (min(b[0] for b in bs),min(b[1] for b in bs),max(b[2] for b in bs),max(b[3] for b in bs))
def cells(text,boxes):
    words=[]
    for match in re.finditer(r'\S+',text):
        bs=[b for b in boxes[match.start():match.end()] if b]
        if bs: words.append((match[0],union(bs)))
    if not words: return 0,[]
    h=statistics.median(b[3]-b[1] for _,b in words)
    rows=[]
    for word in sorted(words,key=lambda a:a[1][1]+a[1][3]):
        if not rows or sum(word[1][i] for i in (1,3))-sum(rows[-1][0][1][i] for i in (1,3))>1.35*h: rows.append([])
        rows[-1].append(word)
    out=[]
    for row in rows:
        groups=[]
        for word in sorted(row,key=lambda a:(a[1],a[0])):
            if not groups or word[1][0]-groups[-1][-1][1][2]>2.5*h: groups.append([])
            groups[-1].append(word)
        out.append([(' '.join(s for s,b in g),union([b for s,b in g])) for g in groups])
    return h,out

def expected(text,boxes):
    h,rows=cells(text,boxes); labels=[]
    for i,row in enumerate(rows):
        if any(':' not in s and columns.field(s) for s,b in row): labels.append(i)
    groups=[]; outside=[]
    if not labels:
        return h,[],[dict(text=s,box=b,reason='no_label') for row in rows for s,b in row]
    for row in rows[:labels[0]]:
        outside.extend(dict(text=s,box=b,reason='before_first_label') for s,b in row)
    for k,i in enumerate(labels):
        top=[(s,b) for s,b in rows[i] if ':' not in s and columns.field(s)]
        outside.extend(dict(text=s,box=b,reason='nonlabel_on_header') for s,b in rows[i] if (s,b) not in top)
        end=labels[k+1] if k+1<len(labels) else len(rows)
        values=sorted((s,b) for row in rows[i+1:end] for s,b in row)
        # Production sorts Cell by box, then text.
        values=sorted(values,key=lambda a:(a[1],a[0]))
        groups.append((top,values))
    return h,groups,outside

from collections import Counter
from functools import lru_cache

@lru_cache(None)
def optimum(w,m,ban=None):
    """Independent partial-matching DP, retaining the intersection of all optima."""
    @lru_cache(None)
    def visit(i,used):
        if i==len(w): return 0,frozenset()
        best,common=visit(i+1,used)
        for j in range(m):
            if used>>j&1 or w[i][j]<=0 or (i,j)==ban: continue
            val,edges=visit(i+1,used|1<<j); val+=w[i][j]; edges=edges|{(i,j)}
            if val>best: best,common=val,edges
            elif val==best: common=common&edges
        return best,common
    return visit(0,0)

def partition(w,m):
    n=len(w); links=[set() for _ in range(n+m)]
    for i,row in enumerate(w):
        for j,v in enumerate(row):
            if v>0: links[i].add(n+j); links[n+j].add(i)
    unseen=set(range(n+m)); result=[]
    while unseen:
        todo=[min(unseen)]; group=set()
        while todo:
            i=todo.pop()
            if i in group: continue
            group.add(i); todo.extend(links[i]-group)
        unseen-=group
        result.append((tuple(sorted(i for i in group if i<n)),
                       tuple(sorted(i-n for i in group if i>=n))))
    return result

def feasible(edges,w,m,ban=None):
    pairs=[tuple(e) for e in edges]
    assert len({i for i,j in pairs})==len(pairs)==len({j for i,j in pairs})
    assert all(type(i) is int and type(j) is int and 0<=i<len(w) and 0<=j<m
               and w[i][j]>0 and (i,j)!=ban for i,j in pairs)
    return sum(w[i][j] for i,j in pairs)

def graph_check(graph,h):
    w=graph['matrix']; ls=graph['labels']; vs=graph['values']; zeros=[]
    assert graph['scale']==2 and len(w)==len(ls)
    for i,(s,a) in enumerate(ls):
        assert len(w[i])==len(vs)
        for j,(t,b) in enumerate(vs):
            dx=abs(a[0]-b[0]); dy=b[1]-a[3]
            valid=bool(columns.valid(columns.field(s),t)); islabel=bool(columns.field(t))
            reasons=[]
            if 2*dx>11*h: reasons.append('dx')
            if 10*dy<h or dy>5*h: reasons.append('dy')
            if not valid: reasons.append('invalid')
            if islabel: reasons.append('label_as_value')
            weight=0 if reasons else int(12*h-2*dx)
            assert w[i][j]==weight
            if not weight:
                zeros.append(dict(edge=[i,j],dx=dx,dy=dy,valid=valid,label_as_value=islabel,reasons=reasons))
    assert zeros==graph['zeros']
    wt=tuple(map(tuple,w)); m=len(vs)
    best,forced=optimum(wt,m)
    assert graph['weight']==best and Counter(map(tuple,graph['forced']))==Counter(forced)
    expected_parts=partition(w,m)
    actual=[]
    for c in graph['components']:
        left=c['left']; right=c['right']
        assert all(type(i) is int and 0<=i<len(ls) for i in left)
        assert all(type(j) is int and 0<=j<m for j in right)
        assert len(set(left))==len(left) and len(set(right))==len(right)
        actual.append((tuple(sorted(left)),tuple(sorted(right))))
    assert Counter(actual)==Counter(expected_parts)
    mapped=[]; summed=0
    for c in graph['components']:
        left=c['left']; right=c['right']
        sub=tuple(tuple(w[i][j] for j in right) for i in left)
        value,required=optimum(sub,len(right))
        assert c['weight']==value
        assert Counter(map(tuple,c['forced']))==Counter((left[i],right[j]) for i,j in required)
        mapped.extend((left[i],right[j]) for i,j in required); summed+=value
        detail=c['detail']; chosen=list(map(tuple,detail['chosen']))
        assert feasible(chosen,sub,len(right))==value
        removals=detail['removals']
        assert Counter(tuple(e) for e,_,_ in removals)==Counter(chosen)
        for edge,alt,path in removals:
            edge=tuple(edge)
            target=optimum(sub,len(right),edge)[0]
            assert alt==target and feasible(path,sub,len(right),edge)==target
        assert isinstance(detail['scans'],int) and detail['scans']>=0
    assert summed==best and Counter(mapped)==Counter(forced)
    return [(columns.field(ls[i][0]),ls[i][1],vs[j][1]) for i,j in sorted(forced)],len(zeros)

def merge_reference(top,rows,h):
    joined=[]; fragments=[]
    for row in rows:
        for text,box in row:
            near=[i for i,(_,b) in enumerate(joined)
                  if abs(box[0]-b[0])<=h/2 and 0<=box[1]-b[3]<=h]
            if len(near)==1:
                i=near[0]; old,prior=joined[i]
                combined=old+' '+text
                if any(columns.valid(columns.field(s),combined) for s,b in top):
                    u=union([prior,box]); fragments.append((prior,box,u))
                    joined[i]=(combined,u); continue
            joined.append((text,box))
    return sorted(joined,key=lambda a:(a[1],a[0])),fragments

def conflict(a,b):
    return any(min(x[2],y[2])>max(x[0],y[0]) and min(x[3],y[3])>max(x[1],y[1])
               for x in a[1:] for y in b[1:])

def conflict_count(base,groups):
    proposals=set(p for group in groups for p in group)-set(base)
    blocked={p for p in proposals if conflict((None,p[1],p[1]),(None,p[2],p[2]))
             or any(conflict(p,b) for b in base)}
    free=proposals-blocked
    blocked.update(p for p in free if any(p!=q and conflict(p,q) for q in free))
    return len(blocked)

def verify(text,boxes,trace):
    h,groups,outside=expected(text,boxes)
    assert norm(outside)==trace['outside']
    assert len(groups)==len(trace['groups'])
    _,rows=cells(text,boxes)
    indices=[i for i,row in enumerate(rows) if any(':' not in s and columns.field(s) for s,b in row)]
    zero_count=0; isolated=0; common_groups=[]
    for k,((labels,values),g) in enumerate(zip(groups,trace['groups'])):
        raw=g['raw']; joined=g['joined']
        assert norm(labels)==raw['labels']==joined['labels']
        assert norm(values)==raw['values']
        end=indices[k+1] if k+1<len(indices) else len(rows)
        merged,fragments=merge_reference(labels,rows[indices[k]+1:end],h)
        assert norm(fragments)==g['merge_fragments']
        assert norm(merged)==joined['values']
        a,z=graph_check(raw,h); b,zz=graph_check(joined,h); zero_count+=z+zz
        # Compare triples including type and complete physical frames.
        a=[(t,tuple(l),tuple(v)) for t,l,v in a]
        b=[(t,tuple(l),tuple(v)) for t,l,v in b]
        common=[p for p in a if p in b]
        assert norm(common)==g['common']; common_groups.append(common)
        if not values: isolated+=len(labels)
    base=columns.parts(text,boxes)
    supported=[group for i,group in enumerate(common_groups)
               if len(groups[i][0])>1 or any(other for j,other in enumerate(common_groups) if j!=i)]
    assert trace['conflicts']==[conflict_count(base,common_groups),conflict_count(base,supported)]
    return zero_count,isolated

def verify_all(physical,traces):
    assert len(physical)==len(traces)
    count=isolated=0
    for p,t in zip(physical,traces):
        z,i=verify(*observation(p),t); count+=z; isolated+=i
    return count,isolated

def main():
    data=json.loads((H/'inputs.json').read_text()); results=json.loads((H/'results.json').read_text())
    count,isolated=verify_all(data['physical'],results['traces'])
    for altered in (results['traces'][:-1],results['traces'][:-1]+results['traces'][-2:-1]):
        try: verify_all(data['physical'],altered)
        except (AssertionError,KeyError,IndexError,ValueError): pass
        else: raise AssertionError('missing or duplicated terminal trace accepted')
    def reject(t):
        try: verify(*observation(data['physical'][1]),t)
        except (AssertionError,KeyError,IndexError,ValueError): return
        raise AssertionError('mutation accepted')
    t=copy.deepcopy(results['traces'][1]); assert t['groups']; t['groups'].pop(); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['labels'][0][1][0]+=1; reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['components'].append(t['groups'][0]['raw']['components'][0]); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['groups'][0]['raw']['labels'].append(t['groups'][0]['raw']['labels'][0]); reject(t)
    t=copy.deepcopy(results['traces'][1]); t['outside'].append(dict(text='orphan',box=[1,2,3,4],reason='no_label')); reject(t)
    idx=next(i for i,t in enumerate(results['traces']) if any(g['raw']['zeros'] for g in t['groups']))
    t=copy.deepcopy(results['traces'][idx]); z=next(g['raw']['zeros'][0] for g in t['groups'] if g['raw']['zeros'])
    z['reasons']=['invented']
    try: verify(*observation(data['physical'][idx]),t)
    except AssertionError: pass
    else: raise AssertionError('false reason accepted')
    print(json.dumps(dict(physical=112,zero_edges_both_modes=count,isolated_empty_left_both_modes=isolated,mutations_rejected=8),sort_keys=True))
if __name__=='__main__': main()
