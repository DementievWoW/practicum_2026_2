"""Learn label/value edge scores from synthetic geometry; CPU logistic regression."""
from pathlib import Path
from itertools import permutations
import sys,json,random,math,time
from lab import np
import methods as m
from forms import make,RU,EN
from metrics import connections,count,summarize

def pages(seed,split):
    rng=random.Random(seed)
    roles=RU if split=='train' else EN
    for i in range(120):
        n=rng.choice((2,3,4))
        order=rng.sample(roles,n)
        case=rng.choice(('clean','hole','offset','offset_hole','drift','shift','stagger','typed_cross','extra','off_axis'))
        p=make(split,i,case,n,rng.choice((1,2,3)),rng.choice((16,20,24)),rng.choice((9,10,12)),order)
        yield p

def edges(text,boxes):
    h,rows=m.lines(text,boxes)
    groups=list(m.blocks(rows))
    dx=m.reconstruct(groups,h)
    for top,below in groups:
        if len(top)>4:continue
        vals=sorted(c for row in below for c in row)
        for a in top:
            k=m.columns.field(a.text)
            for b in vals:
                dy=(b.box[1]-a.box[3])/h
                if not .1<=dy<=5 or not m.columns.valid(k,b.text) or m.columns.field(b.text):continue
                delta=(b.box[0]-a.box[0])/h
                # Fixed features from observed geometry only.
                f=[1.,min(abs(delta),10)/5,min(abs(delta-dx/h),10)/5,
                   min(abs(dy-1),5)/5,float(abs(delta)<=1.5),
                   float(abs(delta-dx/h)<=.5),float(dx!=0),
                   min(len(b.text),30)/30]
                yield (k,a.box,b.box),f

def fit(data):
    x=np.array([f for f,y in data]);y=np.array([y for f,y in data])
    w=np.zeros(x.shape[1])
    for _ in range(150):
        z=np.clip(x@w,-30,30)
        p=1/(1+np.exp(-z))
        w-=.1*(x.T@(p-y)/len(y)+.001*w)
    return w

def predict(p,w):
    text,boxes=p.observation()
    candidates=list(edges(text,boxes))
    if not candidates:return []
    labels=sorted({(k,l) for (k,l,v),f in candidates},key=lambda x:x[1])
    values=sorted({v for (k,l,v),f in candidates})
    mat=[[0.]*len(values) for _ in labels]
    for (k,l,v),f in candidates:
        score=float(np.dot(w,f))
        mat[labels.index((k,l))][values.index(v)]=max(0.,score)
    _,path=m.solve(tuple(map(tuple,mat)))
    return [(labels[i][0],labels[i][1],values[j]) for i,j in path]

def main():
    train=list(pages(3001,'train'))
    examples=[]
    for p in train:
        gold={(k,l,v) for _,k,l,v,_ in p.gold}
        examples.extend((f,int(pair in gold)) for pair,f in edges(*p.observation()))
    w=fit(examples)
    report=dict(weights=w.tolist(),train_edges=len(examples))
    for split,seed in [('dev',3002),('test',3003)]:
        stats={k:[0,0,0] for k in ('46a','mono','graph','learned')}
        for p in pages(seed,split):
            for method in stats:
                pairs=predict(p,w) if method=='learned' else m.propose(method,*p.observation())[0]
                for i,c in enumerate(connections(p,pairs)):
                    stats[method][i]+=count(c)
        report[split]={k:dict(zip(('tp','fp','fn'),v)) for k,v in stats.items()}
    Path(sys.argv[1]).write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
