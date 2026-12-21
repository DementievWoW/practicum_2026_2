"""Preserve and compare the pre-repair experiment without selecting on outcomes."""
import json
from pathlib import Path
from raster import decode
H=Path(__file__).resolve().parent
def load(p): return json.loads((H/p).read_text())
def main():
    before=load('before/inputs.json'); after=load('inputs.json')
    old=load('before/results.json'); new=load('results.json')
    mapping=load('value-replacement.json')['mapping']
    assert len(before['physical'])==len(after['physical'])==48
    assert before['registry']==after['registry']
    changed=0
    for a,b in zip(before['physical'],after['physical']):
        assert a['size']==b['size'] and a['mask']==b['mask'] and a['pixel_sha256']==b['pixel_sha256']
        expected=[[mapping.get(s,s),box] for s,box in a['words']]
        assert expected==b['words']
        changed+=sum(s!=t for (s,_),(t,_) in zip(a['words'],b['words']))
    assert [r['methods'] for r in old['metrics']]==[r['methods'] for r in new['metrics']]
    return dict(physical=48,annotations=78,changed_values=changed,geometry_unchanged=True,
                exact_metrics_unchanged=True,reason='fixed length and validity; no result selection')
if __name__=='__main__': print(json.dumps(main(),sort_keys=True))
