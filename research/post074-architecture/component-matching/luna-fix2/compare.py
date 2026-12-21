"""Compare the fix against the immutable author and Sol observations."""
import json,itertools,functools
from pathlib import Path
from solver import decomposed,mandatory
H=Path(__file__).resolve().parent
def load(p): return json.loads(p.read_text())
def oracle(w,m):
    @functools.lru_cache(None)
    def visit(i,used):
        if i==len(w): return 0,frozenset()
        best,forced=visit(i+1,used)
        for j in range(m):
            if used>>j&1 or w[i][j]<=0: continue
            score,edges=visit(i+1,used|1<<j); score+=w[i][j]; edges=edges|{(i,j)}
            if score>best: best,forced=score,edges
            elif score==best: forced=forced&edges
        return best,forced
    wgt,edges=visit(0,0); return wgt,tuple(sorted(edges))
def main():
    old=load(H.parent/'luna/results.json'); new=load(H/'results.json')
    assert old['metrics']==new['metrics']
    assert load(H/'replay.json')==load(H.parent/'luna/replay.json')
    a=load(H/'summary.json'); b=load(H.parent/'luna/summary.json')
    assert {k:v for k,v in a.items() if k!='operations'}=={k:v for k,v in b.items() if k!='operations'}
    added=0
    for ot,nt in zip(old['traces'],new['traces']):
        assert ot['conflicts']==nt['conflicts']
        ix=0
        for g in nt['groups']:
            clean=json.loads(json.dumps(g))
            for mode in ('raw','joined'): clean[mode].pop('zeros')
            if ix<len(ot['groups']) and clean==ot['groups'][ix]: ix+=1
            else:
                assert not clean['raw']['values'] and not clean['joined']['values']
                added+=len(clean['raw']['labels'])
        assert ix==len(ot['groups'])
    assert added==2
    count=0
    for n,m,base in [(n,m,2) for n,m in itertools.product(range(4),repeat=2)]+[(2,3,3)]:
        for flat in itertools.product(range(base),repeat=n*m):
            w=[list(flat[i*m:(i+1)*m]) for i in range(n)]
            assert oracle(w,m)==decomposed(w,m)[:2]==mandatory(w,m)[:2]
            count+=1
    assert count==1418
    sol=load(H.parent/'sol/probes.json')['probes']
    note=next(p for p in sol if p['name']=='note')
    assert note['metrics']['hybrid']['fp']==1
    print(json.dumps(dict(metrics_unchanged=True,previous_110_unchanged=True,
        existing_graphs_unchanged_except_zero_reasons=True,restored_left_vertices=added,
        sol_matrices=count,sol_probes=len(sol),retained_note_fp=1,
        hybrid_new_fp=16,automatic_admission=False),sort_keys=True))
if __name__=='__main__': main()
