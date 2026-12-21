"""Addressed synthetic controls for assignment, geometry and accounting."""
import copy,itertools,json,random
from collections import Counter
from pathlib import Path
from solver import components,optimum,mandatory,decomposed,brute
from corpus import generate,observation
from experiment import infer,methods
from run import score,key
H=Path(__file__).resolve().parent

def verify_partition(w,m,parts):
    n=len(w); seen=set()
    for ls,rs in parts:
        vertices=set(ls)|{n+j for j in rs}
        assert vertices and not seen&vertices
        seen.update(vertices)
        reached={next(iter(vertices))}
        while True:
            expanded=reached|{n+j for i in ls if i in reached for j in rs if w[i][j]>0}|{i for i in ls if any(n+j in reached and w[i][j]>0 for j in rs)}
            if expanded==reached: break
            reached=expanded
        assert reached==vertices
    assert seen==set(range(n+m))
    owner={v:k for k,(ls,rs) in enumerate(parts) for v in ls+[n+j for j in rs]}
    assert all(owner[i]==owner[n+j] for i,row in enumerate(w) for j,v in enumerate(row) if v>0)

def rejects(fn):
    try: fn()
    except (AssertionError,ValueError): return
    raise AssertionError('mutation accepted')

def main():
    checks={}
    count=0
    for n,m,vals in [(n,m,range(2)) for n in range(1,4) for m in range(1,4)]+[(2,3,range(3))]:
      for flat in itertools.product(vals,repeat=n*m):
        w=[list(flat[i*m:(i+1)*m]) for i in range(n)]
        b=brute(w,m); t,f,tr=decomposed(w,m)
        assert (t,f)==b==mandatory(w,m)[:2]
        verify_partition(w,m,components(w,m)); count+=1
    checks['4.01 exhaustive matrices']=count
    for w,m in [([],0),([],3),([[],[]],0),([[0,0],[0,0]],2),([[0,3,0],[0,0,0]],3),([[4],[3],[0]],1)]:
        assert decomposed(w,m)[:2]==brute(w,m)
    checks['4.02 empty isolated rectangular']=6
    w=[[2,2,0],[2,2,0],[0,0,3]]; t,f=brute(w,3)
    for a in itertools.permutations(range(3)):
      for b in itertools.permutations(range(3)):
        permuted=[[w[i][j] for j in b] for i in a]
        u,g=decomposed(permuted,3)[:2]
        assert (u,g)==brute(permuted,3)
        assert u==t and set((a[i],b[j]) for i,j in g)==set(f)
    checks['4.03 permutations']=36
    parts=components(w,3); verify_partition(w,3,parts)
    rejects(lambda:verify_partition(w,3,parts+parts[:1]))
    rejects(lambda:verify_partition(w,3,[([0],[0]),([1],[1]),([2],[2])]))
    rejects(lambda:verify_partition(w,3,[([0,1,2],[0,1,2])]))
    checks['4.04 partition mutations']=3
    def feasible(w,edges,claimed):
        assert len({i for i,j in edges})==len(edges)==len({j for i,j in edges})
        assert all(w[i][j]>0 for i,j in edges)
        assert sum(w[i][j] for i,j in edges)==claimed
    rejects(lambda:feasible([[2],[2]],[(0,0),(1,0)],4))
    checks['4.05 repeated value']=1
    assert mandatory([[1,1]],2)[1]==()
    assert mandatory([[2,1]],2)[1]==((0,0),)
    assert mandatory([[1,1],[1,1]],2)[1]==()
    checks['4.06 tie and unit weight']=3
    d=generate()
    def registry_check(x): assert x==generate()
    for mutate in ('label','box','opposite','role','word'):
        bad=copy.deepcopy(d)
        if mutate=='label': bad['registry'][0]['gold'][0][0]='БАНК'
        if mutate=='box': bad['registry'][0]['gold'][0][2][0]+=1
        if mutate=='opposite': bad['registry'].pop()
        if mutate=='role': bad['registry'][0]['empty'].append([1,2,3,4])
        if mutate=='word': bad['physical'][0]['words'][0][0]+='x'
        rejects(lambda:registry_check(bad))
    checks['4.07 corpus mutations']=5
    from experiment import combine
    a=('K',(0,0,10,10),(0,20,10,30)); b=('K',(10,0,20,10),(10,20,20,30))
    c=('K',(9,0,19,10),(9,20,19,30))
    assert combine([a,a],[[a,b]])[0]==[a,a,b]
    assert combine([a],[[c]])[0]==[a]
    assert combine([],[[a,c,b]])[0]==[]
    assert combine([],[[a,b]])[0]==[a,b]
    assert combine([],[[a,a]])[0]==[a]
    assert combine([],[[('K',(0,0,10,10),(5,5,15,15))]])[0]==[]
    checks['4.08 duplicate and touching boxes']=1
    from metrics import reference_rotate
    for p in d['physical'][::17]:
        text,boxes=observation(p); orig,_=infer(text,boxes)
        trans=lambda b: tuple(2*v+(13 if i%2==0 else 17) for i,v in enumerate(b))
        scaled=[trans(b) if b else None for b in boxes]
        out,_=infer(text,scaled)
        for k in orig:
            assert Counter((t,trans(l),trans(v)) for t,l,v in orig[k])==Counter(out[k])
        p2=copy.deepcopy(p); p2['words'].reverse()
        assert observation(p2)==(text,boxes)
    checks['4.09 transformed pages']=len(d['physical'][::17])
    a=('K',(0,0,1,1),(0,2,1,3)); b=('K',(0,0,1,1),(1,2,2,3))
    s=score([b],[a],[a]); assert s['new_fp'] and s['lost']
    assert score([a,a],[a],[a])['fp']==1
    assert score([], [a],[a])['lost']
    # Opposite labels on identical physical input must be scored separately.
    dual=[r for r in d['registry'] if r['case'].startswith('chain.') and r['case'].endswith(('l','r'))]
    assert len(dual)==16
    checks['4.10 multiset and opposing owners']=4
    print(json.dumps(checks,ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
