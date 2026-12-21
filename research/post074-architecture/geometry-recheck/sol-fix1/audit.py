"""Independent injected-output checks of repaired note diagnostics."""
from collections import Counter
from copy import deepcopy
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import json
import sys

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
prior_spec=spec_from_file_location('prior_audit',BASE/'sol/audit.py')
prior=module_from_spec(prior_spec)
prior_spec.loader.exec_module(prior)

spec=spec_from_file_location('run',BASE/'luna-fix1/run.py')
fixed=module_from_spec(spec)
sys.modules['run']=fixed
spec.loader.exec_module(fixed)
spec=spec_from_file_location('fixed_check',BASE/'luna-fix1/check.py')
check=module_from_spec(spec)
spec.loader.exec_module(check)

def expected(p,pred):
    a=p['angle']; size=p['size']
    def turn(b):return prior.turn(b,size,a)
    truth=Counter((k,turn(l),turn(v)) for k,l,v,fr in p['gold'])
    empty={turn(l) for l in p['empty']}
    # Physical reference derived by subtracting registered owned word coordinates.
    owned={turn(l) for k,l,v,fr in p['gold']}|empty
    owned.update(turn(b) for k,l,v,fr in p['gold'] for b in fr)
    notes={tuple(b) for s,b in p['physical']} - owned
    physical=Counter((k,turn(l),turn(v)) for k,l,v in pred)
    includes=lambda v,n: prior.area(v,n)==(n[2]-n[0])*(n[3]-n[1])
    annotations=Counter({q:n for q,n in physical.items() if any(includes(q[2],b) for b in notes)})
    hit=physical&truth; wrong=physical-truth; missed=truth-physical
    return dict(note_assignments=prior.entries(annotations),tp=sum(hit.values()),fp=sum(wrong.values()),fn=sum(missed.values()),
                fp_list=prior.entries(wrong),fn_list=prior.entries(missed),new_fp=[],gone_fp=[],gained=[],lost=[],
                empty=sum(n for (k,l,v),n in physical.items() if l in empty))

def injected(p,pred):
    previous=fixed.methods.run
    try:
        # Fixed code calls twice with different angles; the mock obeys both.
        def produce(method,text,boxes,size,prior_boxes,angle):
            return dict(pairs=[(k,prior.turn(l,size,angle),prior.turn(v,size,angle)) for k,l,v in pred])
        fixed.methods.run=produce
        got=fixed.measure(p)
    finally:
        fixed.methods.run=previous
    want=expected(p,pred)
    assert all(value==want for value in got.values()), (p['factors'],pred,got,want)
    return want

def main():
    data=json.loads((BASE/'luna/inputs.json').read_text())
    saved=json.loads((BASE/'luna/metrics.json').read_text())
    cases=[x['probe'] for x in data['singles']]+[x['clean'] for x in data['singles']]
    cases.extend(q for pair in data['pairs'] for q in pair['states'])
    stats=Counter()
    for p in cases:
        owned={tuple(b) for b in p['empty']}
        for k,l,v,fr in p['gold']:
            owned.add(tuple(l));owned.update(map(tuple,fr))
        raw=prior.straight(p)
        notes={b for s,b in raw} - owned
        stats['pages']+=1
        # The complete accepted registry must not tag its normal values as notes.
        gold=[(k,tuple(l),tuple(v)) for k,l,v,fr in p['gold']]
        value=injected(p,gold)
        assert value['tp']==len(gold) and not value['fp'] and not value['note_assignments']
        stats['normal_registry_controls']+=1
        if p['empty']:
            label=tuple(p['empty'][0]); k=next(k for k,t,v in prior.ROLES if (t,label) in raw)
            value=injected(p,[(k,label,label)])
            assert value['empty']==1 and not value['note_assignments']
            stats['empty_label_controls']+=1
        k,l,_=gold[0]
        for x,y,r,t in notes:
            # Probe every unowned box, including duplicates. Partial and touch
            # boxes may nonetheless include another note, so the oracle checks
            # full geometry against the complete note set.
            shapes={'exact':(x,y,r,t),'repeat':(x,y,r,t),'cover':(x-1,y-1,r+1,t+1),
                    'left_touch':(x-5,y,x,t),'right_touch':(r,y,r+5,t),
                    'top_touch':(x,y-5,r,y),'bottom_touch':(x,t,r,t+5),
                    'partial':(x,y,r-1,t)}
            for name,b in shapes.items():
                pred=[(k,l,b)]*(2 if name=='repeat' else 1)
                injected(p,pred);stats[name]+=1
            if p['angle']:stats['rotated_unowned_boxes']+=1
            stats['unowned_boxes']+=1
    # Deliberately non-special text and role-label-looking note remain unowned.
    p=deepcopy(next(x['probe'] for x in data['singles'] if x['factor']=='duplicate' and x['index']==0))
    k,l,_=p['gold'][0][:3];l=tuple(l)
    note=(900,320,960,340)
    for literal in ('Постороннее','Город','Лумир'):
        q=deepcopy(p);q['physical'].append([literal,list(note)])
        value=injected(q,[(k,l,note)])
        assert value['note_assignments']==[[[k,list(l),list(note)],1]]
        stats['arbitrary_note_controls']+=1
    # Additional metric corruption checks beyond author's two cases.
    def must_reject(bad):
        try:check.check(bad,saved)
        except ValueError:stats['extra_metric_mutations_rejected']+=1
        else:raise AssertionError('mutated metric accepted')
    bad=deepcopy(saved);bad['singles'][0]=deepcopy(bad['singles'][4]);must_reject(bad)
    bad=deepcopy(saved);bad['pairs'][0]['states'][3]=deepcopy(bad['pairs'][0]['states'][0]);must_reject(bad)
    bad=deepcopy(saved);bad['pairs'][0]['interaction']['46a']+=1;must_reject(bad)
    # 15 AB totals only.
    joint={m:[sum(pair['states'][3][m][k] for pair in saved['pairs']) for k in ('tp','fp','fn')] for m in fixed.methods.METHODS}
    prior_results=json.loads((BASE/'sol/results.json').read_text())
    assert joint==prior_results['joint_AB_totals']
    print(json.dumps(dict(stats=stats,joint_AB=joint,prior_mutations=sum(prior_results['mutations'].values())),ensure_ascii=False,sort_keys=True,indent=2))

if __name__=='__main__':main()
