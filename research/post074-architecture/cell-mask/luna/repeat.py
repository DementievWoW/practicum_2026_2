"""Two clean CPU interpreter runs; compare bytes to the saved evidence."""
import hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
def main():
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
    rounds=[]
    with tempfile.TemporaryDirectory(dir=H) as t:
      for i in range(2):
        dest=Path(t)/f'results-{i}.json'
        subprocess.run([sys.executable,'-B',str(H/'evaluate.py'),str(dest)],env=env,check=True)
        outputs={'results.json':dest.read_bytes()}
        for name,script in [('controls.json','controls.py'),('audit.json','audit.py'),
                            ('regression.json','regression.py'),('summary.json','details.py'),
                            ('compare-before.json','compare_before.py'),('id-evidence.json','id_evidence.py')]:
            outputs[name]=subprocess.check_output([sys.executable,'-B',str(H/script)],env=env)
        for name,data in outputs.items():
            assert data==(H/name).read_bytes(),name
        rounds.append({k:hashlib.sha256(v).hexdigest() for k,v in outputs.items()})
    assert rounds[0]==rounds[1]
    return dict(identical=True,clean_rounds=rounds)
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
