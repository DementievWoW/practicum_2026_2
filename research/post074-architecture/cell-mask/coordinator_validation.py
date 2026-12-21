"""Check diagnostic counts and the semantic result under equivalent ordering."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
from coordinator_check import load,decode,main,ROOT


def operations_check(p,operations):
    w,h=p['size']; full=(1<<w)-1
    rows=decode(p['mask'],w,h)
    counts=[]
    for ink in rows:
        free=full^ink
        counts.append((free & ~(free<<1)).bit_count())
    # The current interval algorithm considers every pair of spans in consecutive rows.
    expected=dict(pixels=w*h,intervals=sum(counts),comparisons=sum(a*b for a,b in zip(counts,counts[1:])))
    assert operations==expected
    return expected


def dumps(data): return json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2)+'\n'


def validate():
    p=ROOT/'luna'; inputs=load(p/'inputs.json'); results=load(p/'results.json')
    checked=[]
    for physical,trace in zip(inputs['physical'],results['traces']):
        checked.append(operations_check(physical,trace['operations']))
    for t in results['transforms']:
        checked.append(operations_check(t,t['operations']))
    assert len(checked)==112
    negative=deepcopy(results['transforms'][0]['operations']); negative['comparisons']=-1
    try: operations_check(results['transforms'][0],negative)
    except AssertionError: pass
    else: raise AssertionError('negative operations accepted')
    order=deepcopy(results); changes=0
    for r in order['metrics']:
        for m in r['methods'].values():
            arrays=[m[k] for k in ('predictions','false','missed','unassigned_hits')]
            arrays.extend(m[b][k] for b in ('base','component') for k in ('gain','loss','new_fp','gone_fp'))
            for arr in arrays:
                before=arr[:]; arr.reverse(); changes+=before!=arr
    assert changes>0
    with tempfile.TemporaryDirectory(prefix='practicum-cell-mask-coordinator-') as name:
        root=Path(name); (root/'inputs.json').write_bytes((p/'inputs.json').read_bytes())
        (root/'results.json').write_text(dumps(order))
        expected=load(ROOT/'coordinator-summary.json')
        assert json.loads(dumps(main(root)))==expected
        # Same count but a different false triple, including a coordinated prediction change.
        bad=deepcopy(order)
        record=next(x for x in bad['metrics'] if x['methods']['mask']['fp'])
        m=record['methods']['mask']; original=deepcopy(m['false'][0])
        for a in ('false','predictions'):
            for v in m[a]:
                if v==original:
                    v[2][0]+=1
        (root/'results.json').write_text(dumps(bad))
        try: main(root)
        except AssertionError: pass
        else: raise AssertionError('false-triple substitution accepted')
    return dict(pages_with_diagnostic_operations=len(checked),sum_operations={k:sum(r[k] for r in checked) for k in checked[0]},
                reordered_lists=changes,semantically_equivalent_order_accepted=True,negative_operations_rejected=True,same_count_false_triple_rejected=True)


if __name__=='__main__': print(dumps(validate()),end='')
