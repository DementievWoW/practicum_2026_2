"""50 paired synthetic layout probes, with fixed baselines and perturbations."""
from pathlib import Path
import sys,json,time
from dataclasses import replace
from collections import Counter
import methods as m
from forms import make,RU,union
from metrics import connections,count

# Independent factors. Each level changes the observed geometry or content.
FACTORS = ('missing','shift','rotation','wrap','overlap','duplicate','swap','noise','sections','columns')
LEVELS = {
 'missing':[0,1,2,3,4], 'shift':[-31,-30,0,30,31],
 'rotation':[0,90,180,270,360], 'wrap':[0,1,2,3,4],
 'overlap':[0,1,2,3,4], 'duplicate':[0,1,2,3,4],
 'swap':[0,1,2,3,4], 'noise':[0,1,2,3,4],
 'sections':[1,2,3,4,5], 'columns':[1,2,3,4,5],
}
def fixture(factor,level):
    n=level if factor=='columns' else 4
    rows=level if factor=='sections' else 2
    roles=(RU+[('ИМЯ','Имя','Вемира')])[:n]
    p=make('probe',0,'clean',n,rows,20,10,roles)
    if factor=='missing':
        gone={g[0] for g in p.gold[:level]}
        for owner,k,l,v,frags in p.gold:
            if owner in gone:
                p.words=[(s,b) for s,b in p.words if b not in frags]
                p.empty.append(l)
        p.gold=[g for g in p.gold if g[0] not in gone]
    elif factor in ('shift','wrap','overlap','swap','noise'):
        new=[]
        for i,(owner,k,l,v,frags) in enumerate(p.gold):
            if i>=abs(level) if factor=='shift' else i>=level:
                new.append((owner,k,l,v,frags));continue
            if factor=='swap':
                new.append((owner,k,l,v,frags));continue
            if factor=='noise':
                p.words.append(('Draft',(v[0],v[3]+3,v[0]+40,v[3]+23)))
                new.append((owner,k,l,v,frags));continue
            if factor=='shift':
                dx=level; nf=[(x+dx,y,r+dx,b) for x,y,r,b in frags]
            elif factor=='overlap':
                nf=[(x,y+level,r,b) for x,y,r,b in frags]
            else:
                x,y,r,b=v
                nf=[(x,y,r,b),(x,y+30,x+32,y+50)]
                p.words.append(('Vela',nf[1]))
                new.append((owner,k,l,union(nf),nf));continue
            p.words=[(s,nf[0] if b==frags[0] else b) for s,b in p.words]
            new.append((owner,k,l,union(nf),nf))
        p.gold=new
        if factor=='swap':
            for j in range(level):
                a,b=p.gold[j],p.gold[j+1]
                # Exchange the complete field content while retaining physical slots.
                p.gold[j]=(a[0],b[1],b[2],b[3],b[4])
                p.gold[j+1]=(b[0],a[1],a[2],a[3],a[4])
    elif factor=='duplicate':
        p.words+= [('Draft',(30+i*50,200,70+i*50,220)) for i in range(level)]
    return p

def main():
    result=[]
    for factor in FACTORS:
        for index,level in enumerate(LEVELS[factor]):
            p=fixture(factor,level)
            text,boxes=p.observation()
            methods={}
            for method in ('46a','mono','wide','graph','defer','layout','layout_join'):
                # Rotation probes test coordinate restoration against an independent oracle.
                angle=level%360 if factor=='rotation' else 0
                out=m.run(method,text,boxes,p.size,p.prior,angle)
                if angle:
                    from metrics import reference_rotate
                    gold=[(k,reference_rotate(l,p.size,angle),reference_rotate(v,p.size,angle))
                          for _,k,l,v,_ in p.gold]
                    pred=Counter(out['pairs']); gt=Counter(gold)
                    tp,fp,fn=count(pred&gt),count(pred-gt),count(gt-pred)
                else:
                    tp,fp,fn=map(count,connections(p,out['pairs']))
                methods[method]=dict(tp=tp,fp=fp,fn=fn)
            result.append(dict(factor=factor,level=level,methods=methods))
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2))
    print(len(result),'paired geometry probes')
if __name__=='__main__':main()
