import hashlib,json,os,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent
scripts={'check.py':'independent.json','probes.py':'probes.json','trace_audit.py':'trace-audit.json','mutations.py':'mutations.json'}
records=[]
for i in range(2):
    row={}
    for script,result in scripts.items():
        data=subprocess.check_output([sys.executable,'-B',str(H/script)],env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
        assert data==(H/result).read_bytes(),result
        row[result]=hashlib.sha256(data).hexdigest()
    records.append(row)
assert records[0]==records[1]
print(json.dumps({'identical':True,'rounds':records},sort_keys=True,indent=2))
