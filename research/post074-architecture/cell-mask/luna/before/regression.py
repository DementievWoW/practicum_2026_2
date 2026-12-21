"""Recompute the accepted 112/152 predecessor corpus in a separate interpreter."""
import hashlib,json,subprocess,sys,os
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parents[1]/'component-matching/luna-fix2'
def main():
    code="""import sys,json
from pathlib import Path
p=Path(sys.argv[1]);sys.path.insert(0,str(p))
import run
d=json.loads((p/'inputs.json').read_text())
assert d==run.generate()
r=run.evaluate(d)
sys.stdout.write(json.dumps(r,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\\n')
"""
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    data=subprocess.check_output([sys.executable,'-B','-c',code,str(P)],env=env)
    assert data==(P/'results.json').read_bytes()
    d=json.loads(data)
    assert len(d['traces'])==112 and len(d['metrics'])==152
    assert sum(r['methods']['base']['tp']+r['methods']['base']['fn'] for r in d['metrics'])==1660
    return dict(physical=112,annotations=152,links=1660,exact_results_sha256=hashlib.sha256(data).hexdigest(),
                geometry_states=110,geometry_check='evaluate.replay compares base and hybrid exact triples')
if __name__=='__main__': print(json.dumps(main(),sort_keys=True))
