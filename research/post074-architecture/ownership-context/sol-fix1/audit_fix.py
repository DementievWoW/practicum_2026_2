"""Independent fix1 audit; original independent reconstruction reused unchanged."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
STAGE=HERE.parent
FIX=STAGE/'luna-fix1'
sys.path.insert(0,str(FIX))
import context
assert Path(context.__file__).resolve()==FIX/'context.py'
# The old audit reads the original immutable fixture, but context is already the fix1 module.
spec=importlib.util.spec_from_file_location('original_independent_audit',STAGE/'sol/audit.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
assert prior.solve is context.solve


def own(words):
    out,trace=context.solve(*prior.observe(words))
    l=words[0][1]
    review=[p for p in out['review'] if p[0][1]==l]
    tr=[p for p in trace if p[0][1]==l]
    additions={k:[p for p in prior.Counter(out[k])-prior.Counter(out['full']) if p[1]==l] for k in ('one','two')}
    return out,review,tr,additions


def author_probes():
    observed=[]
    for r in prior.read(FIX/'probes.json'):
        w=[(s,tuple(b)) for s,b in r['words']]
        _,review,tr,additions=own(w)
        assert prior.normalized(review)==r['review']
        assert prior.normalized(tr)==r['trace']
        assert prior.normalized(additions)==r['automatic']
        assert bool(review)==r['expected_review']
        if not review:assert not any(additions.values())
        observed.append(dict(name=r['name'],expected=r['expected_review'],actual=bool(review),pass_=True))
    return observed


def axis_controls():
    # The next label moves through both projections and their exact touching edges.
    # Different fictitious words from the main dataset and labels in two physical columns.
    p=[('City',81,91),('Vironia',341,91),('Teral',339,130),('Bank',700,91),('Novafund',960,91)]
    coordinates=[48,49,50,80,81,112,113,114,308,309,310,340,341,396,397,398,600,700]
    controls=[]
    for n in (0,1,2):
        repeats=[('City',81,331),('Vironia Teral',341,331),('City',81,451),('Vironia Teral',341,451)][:2*n]
        for x in coordinates:
            entries=p+repeats+[('City',x,112)]
            base=[(s,prior.rect(s,px,py)) for s,px,py in entries]
            # Independently calculate intersections of half-open x intervals.
            next_label=base[-1][1]
            overlap=lambda b: max(0,min(b[2],next_label[2])-max(b[0],next_label[0]))
            expect=(overlap(base[0][1])==0 and overlap(base[1][1])==0)
            for scale,dx,dy in ((1,0,0),(1,23,37),(2,67,49)):
                words=[(s,prior.move(b,scale,dx,dy)) for s,b in base]
                out,review,tr,additions=own(words)
                valid=bool(review)==expect and bool(tr)==expect
                if expect:
                    valid &= len(review)==1 and len(review[0])==2 and [len(v) for v in tr[0][2]]==[0,n]
                    exact=[('ГОРОД',words[0][1],words[1][1]),('ГОРОД',words[0][1],prior.hull(words[1][1],words[2][1]))]
                    valid &= list(review[0])==exact
                    valid &= additions['one']==(exact[1:] if n>=1 else []) and additions['two']==(exact[1:] if n>=2 else [])
                else:
                    valid &= not any(additions.values())
                controls.append(dict(x=x,votes=n,transform=[scale,dx,dy],expected_review=expect,actual_review=bool(review),words=words,review=review,trace=tr,additions=additions,pass_=bool(valid)))
    return controls


def main():
    reconstructed=prior.main()
    assert reconstructed['observations']==96 and reconstructed['annotations']==192
    # Includes the 3 exact counterexamples previously failing.
    for r in reconstructed['fresh']:
        if r['expect_review']:continue
        l=tuple(r['words'][0][1]);out=r['outputs']
        added={k:[q for q in out[k] if q[1]==l and q not in out['full']] for k in ('one','two')}
        r['automatic_additions']=added
        r['pass_'] &= not any(added.values())
    return dict(author_probes=author_probes(),reconstruction=reconstructed,axis_controls=axis_controls())

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
