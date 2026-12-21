"""CPU-only synthetic field classifier. All weights start from random initialization."""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable]='1'
import argparse
import hashlib
import json
import math
import random
import re
import time
from pathlib import Path
import numpy as np

ROLES = ['ГОРОД','БАНК','ДОЛЖНОСТЬ','СТРАНА','ФАМИЛИЯ','EMAIL','NONE']
LEX = {
 'train': [('Город','Лумир'),('Банк','Зетфонд'),('Должность','Снежник'),('Гражданство','Мелия'),('Фамилия','Веморов'),('Почта','a@b.test')],
 'dev': [('Город доставки','Орвель'),('Название банка','Файкредит'),('Профессия','Облакоткач'),('Страна гражданства','Тестария'),('Фамилия сотрудника','Неворин'),('Email','x@y.test')],
 'test': [('Delivery town','Veloria'),('Credit institution','Fablefund'),('Occupation','Cloudseer'),('Citizenship','Noveria'),('Surname','Vemora'),('Reply email','z@q.test')],
}
# All variants and perturbations fixed before training.
SCENARIOS=('plain','reversed','neighbor','empty','refusal','same','shift','wrap','metadata','collision')
FEATURES=('key','shape','value','context','geometry','bigrams','suffix','length','status','position')

def dataset(split, seed):
    rng=random.Random(seed)
    rows=[]
    for repeat in range(12):
        for role,(key,value) in enumerate(LEX[split]):
            for scenario in SCENARIOS:
                k,v,y=key,value,role
                ctx=''; dx=0.; dy=1.
                if scenario=='reversed': ctx='answer' if split=='test' else 'ответ'
                if scenario=='neighbor': ctx=LEX[split][(role+1)%6][0]
                if scenario=='empty': v=''; y=6
                if scenario=='refusal': v='not provided' if split=='test' else 'не указано'; y=6
                if scenario=='same': v='Лумир' if split!='test' else 'Veloria'
                if scenario=='shift': dx=rng.choice((-4.,4.)); ctx='shift'
                if scenario=='wrap': v=v+' '+('Vale' if split=='test' else 'Север')
                if scenario=='metadata': ctx='display setting'; y=6
                if scenario=='collision': ctx=LEX[split][(role+2)%6][0]; dx=2.
                rows.append(dict(key=k,value=v,context=ctx,dx=dx,dy=dy,label=y,scenario=scenario))
        # Explicit non-fields.
        rows.append(dict(key='Сортировка' if split!='test' else 'Sort order',value='Alpha',
                         context='settings',dx=0.,dy=1.,label=6,scenario='metadata'))
    rng.shuffle(rows)
    return rows

def features(row, enabled):
    k=row['key'].casefold(); v=row['value']; ctx=row['context'].casefold()
    f=[]
    words=re.findall(r'[^\W\d_]+',k)
    if 'key' in enabled: f += ['k:'+w for w in words]
    if 'bigrams' in enabled:
        for w in words:
            f += ['g:'+w[i:i+2] for i in range(len(w)-1)]
    if 'suffix' in enabled: f += ['s:'+w[-3:] for w in words]
    if 'shape' in enabled:
        shape=re.sub(r'[^\W\d_]+','L',v)
        f += ['shape:'+re.sub(r'\d+','D',shape)]
    if 'value' in enabled: f += ['v:'+v.casefold()]
    if 'context' in enabled: f += ['ctx:'+w for w in ctx.split()]
    if 'geometry' in enabled: f += ['dx:'+str(int(row['dx']))]
    if 'position' in enabled: f += ['dy:'+str(int(row['dy']))]
    if 'length' in enabled: f += ['len:'+str(min(len(v)//3,8))]
    if 'status' in enabled and v.casefold() in ('','not provided','не указано'):
        f += ['refusal']
    return sorted(set(f))

def matrix(rows, vocab, enabled):
    x=np.zeros((len(rows),len(vocab)),dtype=np.float32)
    for i,r in enumerate(rows):
        ix=[vocab[f] for f in features(r,enabled) if f in vocab]
        if ix: x[i,ix]=1/math.sqrt(len(ix))
    return x,np.array([r['label'] for r in rows],dtype=np.int64)

def train(x,y,hidden,seed,epochs=15):
    rng=np.random.default_rng(seed)
    sizes=[x.shape[1],hidden,len(ROLES)] if hidden else [x.shape[1],len(ROLES)]
    w=[(rng.standard_normal((a,b))*math.sqrt(2/max(a,1))).astype('float32') for a,b in zip(sizes,sizes[1:])]
    b=[np.zeros(n,dtype='float32') for n in sizes[1:]]
    for epoch in range(epochs):
        for idx in np.array_split(rng.permutation(len(y)),max(1,math.ceil(len(y)/64))):
            a=x[idx]; z=a@w[0]+b[0]
            if hidden:
                h=np.maximum(z,0); logits=h@w[1]+b[1]
            else: logits=z
            exp=np.exp(logits-logits.max(axis=1,keepdims=True))
            d=exp/exp.sum(axis=1,keepdims=True)
            d[np.arange(len(idx)),y[idx]]-=1
            d/=len(idx)
            if hidden:
                dw1=h.T@d; db1=d.sum(axis=0)
                d=(d@w[1].T)*(z>0)
                dw0=a.T@d; db0=d.sum(axis=0)
                grads=[dw0,dw1]; bg=[db0,db1]
            else: grads=[a.T@d]; bg=[d.sum(axis=0)]
            for j in range(len(w)):
                w[j]-=.08*(grads[j]+.0001*w[j]); b[j]-=.08*bg[j]
    return w,b

def predict(x,w,b):
    z=x@w[0]+b[0]
    if len(w)>1: z=np.maximum(z,0)@w[1]+b[1]
    return z.argmax(axis=1)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',required=True)
    args=parser.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    trainrows=dataset('train',73); dev=dataset('dev',119); test=dataset('test',211)
    (out/'data.json').write_text(json.dumps(dict(train=trainrows,dev=dev,test=test),ensure_ascii=False,sort_keys=True))
    results=[]
    # Five architectures/regularization choices crossed with ten feature masks.
    architectures=[('linear',0),('relu16',16),('relu32',32),('relu64',64),('relu96',96)]
    for arch,h in architectures:
        for index in range(10):
            enabled=set(FEATURES) if index==0 else set(FEATURES)-{FEATURES[index-1]}
            vocab={s:i for i,s in enumerate(sorted({f for r in trainrows for f in features(r,enabled)}))}
            x,y=matrix(trainrows,vocab,enabled)
            start=time.process_time()
            w,b=train(x,y,h,47)
            row=dict(id=f'{arch}-{index:02}',architecture=arch,removed=sorted(set(FEATURES)-enabled),
                     features=len(vocab),parameters=sum(a.size for a in w+b),cpu_s=time.process_time()-start)
            for name,rows in [('dev',dev),('test',test)]:
                xx,yy=matrix(rows,vocab,enabled); pred=predict(xx,w,b)
                row[name]=dict(correct=int((pred==yy).sum()),n=len(yy),
                               false_accept=int(((yy==6)&(pred!=6)).sum()),
                               confusion=np.bincount(yy*len(ROLES)+pred,minlength=len(ROLES)**2).reshape(len(ROLES),-1).tolist())
            results.append(row)
    (out/'metrics.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print('Completed',len(results),'CPU training runs')
if __name__=='__main__': main()
