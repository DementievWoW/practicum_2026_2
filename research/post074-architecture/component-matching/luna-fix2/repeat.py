"""Fresh interpreter repetitions; no bytecode or cached computations."""
import hashlib,json,os,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(data): return hashlib.sha256(data).hexdigest()
def main():
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    rounds=[]
    with tempfile.TemporaryDirectory() as tmp:
      for i in range(2):
        dest=Path(tmp)/f'result{i}.json'
        subprocess.run([sys.executable,'-B',str(H/'run.py'),str(dest)],env=env,check=True)
        outputs={'results.json':dest.read_bytes()}
        for name,script in [('replay.json','replay.py'),('tests.json','test.py'),('audit.json','audit.py'),('summary.json','summary.py'),('coverage.json','coverage.py'),('sol-controls.json','sol_controls.py'),('compare.json','compare.py'),('adversarial.json','adversarial.py')]:
            outputs[name]=subprocess.check_output([sys.executable,'-B',str(H/script)],env=env)
        for name,data in outputs.items():
            assert data==(H/name).read_bytes(),name
        rounds.append({name:sha(data) for name,data in outputs.items()})
    assert rounds[0]==rounds[1]
    print(json.dumps(dict(clean_rounds=rounds,identical=True),sort_keys=True,indent=2))
if __name__=='__main__': main()
