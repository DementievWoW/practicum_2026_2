"""Two clean CPU subprocess rounds, with frozen evidence and prior regression checks."""
import hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
L=H.parent/'luna'
ROOT=H.parents[3]
def digest(b): return hashlib.sha256(b).hexdigest()
def main():
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    def run(script,*args):
        return subprocess.check_output([sys.executable,'-B',str(script),*map(str,args)],cwd=ROOT,env=env)
    rounds=[]
    with tempfile.TemporaryDirectory(dir=H) as t:
      for i in range(2):
        out=Path(t)/f'results-{i}.json'
        run(L/'evaluate.py',out)
        assert out.read_bytes()==(L/'results.json').read_bytes()
        files={'frozen_results':digest(out.read_bytes())}
        for name in ('audit','controls','attacks','ids'):
            data=run(H/(name+'.py'))
            assert data==(H/(name+'.json')).read_bytes(),name
            files[name]=digest(data)
        for name in ('regression','compare_before','details','id_evidence'):
            data=run(L/(name+'.py'))
            target={'regression':'regression','compare_before':'compare-before',
                    'details':'summary','id_evidence':'id-evidence'}[name]
            assert data==(L/(target+'.json')).read_bytes(),name
            files['prior_'+name]=digest(data)
        rounds.append(files)
    assert rounds[0]==rounds[1]
    return dict(identical=True,clean_rounds=rounds)
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
