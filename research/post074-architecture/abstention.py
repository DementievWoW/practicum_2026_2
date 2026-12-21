"""Compare a direct dictionary with a learned classifier and confidence rejection."""
from bilingual import *
from lab import train
from pathlib import Path
import numpy as np
import sys

def known(key):
    key=key.casefold()
    return [i for i,terms in enumerate(LEX)
            if any(re.search(r'(?<!\w)'+re.escape(w)+r'(?!\w)',key) for w in terms)]

def direct(row):
    if row['context'] or not row['value'] or row['value'] in ('не указано','not provided'):
        return 6
    hits=known(row['key'])
    return hits[0] if len(hits)==1 and hits[0]<6 else 6

def main():
    rows=dataset('train')
    mode='aligned'
    vocab={f:i for i,f in enumerate(sorted({f for r in rows for f in aligned(r,mode)}))}
    x,y=encode(rows,vocab,mode)
    w,b=train(x,y,96,47,epochs=8)
    report={}
    for split in ('dev','test','challenge'):
        data=dataset(split)
        xx,yy=encode(data,vocab,mode)
        z=np.maximum(xx@w[0]+b[0],0)@w[1]+b[1]
        prob=np.exp(z-z.max(axis=1,keepdims=True));prob/=prob.sum(axis=1,keepdims=True)
        predictions=prob.argmax(axis=1)
        baseline=np.array([direct(r) for r in data])
        methods={'dictionary':baseline,'model':predictions}
        for threshold in (.7,.9,.99):
            methods['threshold_'+str(threshold)]=np.where(prob.max(axis=1)>=threshold,predictions,6)
        report[split]={name:dict(n=len(yy),correct=int((p==yy).sum()),
            false_accept=int(((yy==6)&(p!=6)).sum()),
            missed=int(((yy!=6)&(p==6)).sum()),
            wrong_type=int(((yy!=6)&(p!=6)&(p!=yy)).sum()))
            for name,p in methods.items()}
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
