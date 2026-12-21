"""Recompute saved lists and address diagnostic counterexamples."""
import json,sys,copy
from pathlib import Path
from collections import Counter
import run

ROOT=Path(__file__).resolve().parents[1]/'luna'
def recompute(inputs):
    singles=inputs['singles']; pairs=inputs['pairs']
    out=dict(singles=[run.measure(s['probe']) for s in singles],
             clean=[run.measure(s['clean']) for s in singles],pairs=[])
    for p in pairs:
        states=[run.measure(q) for q in p['states']]
        interaction={m:sum(states[3][m][k]-states[1][m][k]-states[2][m][k]+states[0][m][k]
                      for k in ('fp','fn')) for m in run.methods.METHODS}
        out['pairs'].append(dict(states=states,interaction=interaction))
    return out

def check(saved,expected):
    if saved!=expected:
        raise ValueError('Saved records differ from recomputed records')

def must_reject(bad,expected):
    try: check(bad,expected)
    except ValueError: return
    raise AssertionError('mutated metrics accepted')

def main():
    inputs=json.loads((ROOT/'inputs.json').read_text())
    saved=json.loads((ROOT/'metrics.json').read_text())
    expected=recompute(inputs)
    check(saved,expected)
    bad=copy.deepcopy(saved)
    bad['singles'].append(copy.deepcopy(bad['singles'][0]))
    must_reject(bad,expected)
    bad=copy.deepcopy(saved)
    # Replace the same FP triple in every list for one method/page.
    for index,row in enumerate(bad['singles']):
        for method,rec in row.items():
            if rec['fp_list']:
                old=rec['fp_list'][0][0]
                new=copy.deepcopy(old)
                new[2][0]+=1
                new[2][2]+=1
                for key in ('fp_list','new_fp','gone_fp','gained','lost','note_assignments'):
                    for item in rec[key]:
                        if item[0]==old: item[0]=copy.deepcopy(new)
                break
        else: continue
        break
    else: raise AssertionError('no FP available')
    must_reject(bad,expected)
    q=next(s['probe'] for s in inputs['singles'] if s['factor']=='duplicate' and s['index']==0)
    label=(120,40,184,60); copybox=(120,152,184,172); value=(120,76,184,96)
    original=run.methods.run
    diagnostics={}
    try:
        cases={'copy':copybox,'correct':value,'partial':(120,140,184,160),
               'combined':(120,76,184,172),'repeated':copybox}
        for name,box in cases.items():
            pair=('ГОРОД',label,box)
            run.methods.run=lambda *args:dict(pairs=[pair]*(2 if name=='repeated' else 1))
            result=run.measure(q)['46a']
            diagnostics[name]={k:result[k] for k in ('tp','fp','fn','note_assignments')}
        assert diagnostics['copy']['fp']==1
        assert diagnostics['copy']['note_assignments']==[[['ГОРОД',list(label),list(copybox)],1]]
        assert diagnostics['correct']['tp']==1 and not diagnostics['correct']['note_assignments']
        assert diagnostics['partial']['fp']==1 and not diagnostics['partial']['note_assignments']
        assert diagnostics['combined']['note_assignments'][0][1]==1
        assert diagnostics['repeated']['fp']==2 and diagnostics['repeated']['note_assignments'][0][1]==2
    finally:
        run.methods.run=original
    diagnostics['metric_mutations_rejected']=['duplicate record','same-count FP substitution with consistent list edits']
    print(json.dumps(diagnostics,ensure_ascii=False,sort_keys=True,indent=2))
if __name__=='__main__': main()
