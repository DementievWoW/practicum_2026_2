"""Static corpus checks and independent replay validation of saved records."""
import copy,json,hashlib
from pathlib import Path
from collections import Counter
from corpus import generate
from run import evaluate,key
from solver import brute
H=Path(__file__).resolve().parent
FROZEN='20e33fe8b62ea6b032dff688a543d8723fc1943e3189e05478c3b9af93ec405a'
def validate_inputs(d):
    assert hashlib.sha256((H/'inputs.json').read_bytes()).hexdigest()==FROZEN
    assert len(d['physical'])==112 and len(d['registry'])==152
    fingerprints=set()
    for p in d['physical']:
        words=p['words']
        fp=(tuple(p['size']),tuple(sorted((s,tuple(b)) for s,b in words)))
        assert fp not in fingerprints; fingerprints.add(fp)
        for s,(x,y,r,b) in words:
            assert r-x==8*len(s) and b-y==20 and 0<=x<r<=p['size'][0] and 0<=y<b<=p['size'][1]
    by=Counter(r['input'] for r in d['registry'])
    for idx,p in enumerate(d['physical']):
        assert by[idx] in (1,2)
        words={tuple(b) for _,b in p['words']}
        for r in [r for r in d['registry'] if r['input']==idx]:
            for k,l,v,fr in r['gold']:
                assert tuple(l) in words and all(tuple(b) in words for b in fr)
                assert v==[min(b[0] for b in fr),min(b[1] for b in fr),max(b[2] for b in fr),max(b[3] for b in fr)]
            assert all(tuple(b) in words for b in r['empty'])
    assert sum(len(r['gold']) for r in d['registry'])==1660
    assert d==generate()
def validate_result(saved,expected):
    assert saved==expected

def reject(f):
    try: f()
    except AssertionError: return
    raise AssertionError('accepted substitution')

def main():
    d=json.loads((H/'inputs.json').read_text()); validate_inputs(d)
    expected=json.loads(json.dumps(evaluate(d),ensure_ascii=False))
    saved=json.loads((H/'results.json').read_text()); validate_result(saved,expected)
    tests=0
    bad=copy.deepcopy(saved); bad['metrics'].append(bad['metrics'][0])
    reject(lambda:validate_result(bad,expected)); tests+=1
    # A true tie has no mandatory edge; a forged edge must be rejected.
    from solver import mandatory
    assert mandatory([[1,1]],2)[1]==()
    bad=copy.deepcopy(saved)
    tr=next(g['raw'] for t in bad['traces'] for g in t['groups']
            if g['raw']['weight'] and not g['raw']['forced'])
    tr['forced']=[[0,0]]
    reject(lambda:validate_result(bad,expected)); tests+=1
    bad=copy.deepcopy(saved)
    tr=next(g['raw'] for t in bad['traces'] for g in t['groups'] if g['raw']['forced'])
    tr['forced']=[]; reject(lambda:validate_result(bad,expected)); tests+=1
    bad=copy.deepcopy(saved)
    row=next(r['methods']['hybrid'] for r in bad['metrics'] if r['methods']['hybrid']['new_fp'])
    old=row['new_fp'][0][0]
    new=copy.deepcopy(old); new[1][0]+=1
    for field in ('predictions','fp_list','new_fp','gone_fp','gained','lost'):
        for entry in row[field]:
            if entry[0]==old: entry[0]=copy.deepcopy(new)
    for event in row['unassigned']:
        if event['label']==old[1]: event['label']=new[1]
    reject(lambda:validate_result(bad,expected)); tests+=1
    bad=copy.deepcopy(saved)
    tr=next(g['raw'] for t in bad['traces'] for g in t['groups'] if g['raw']['matrix'])
    tr['matrix'][0][0]+=1
    reject(lambda:validate_result(bad,expected)); tests+=1
    bad=copy.deepcopy(d); bad['registry'][0]['gold'][0][0]='БАНК'
    reject(lambda:validate_inputs(bad)); tests+=1
    print(json.dumps(dict(frozen_sha256=FROZEN,physical=112,registries=152,links=1660,mutation_rejections=tests),sort_keys=True))
if __name__=='__main__': main()
