"""Known-angle synthetic physical ownership experiment. Run with python -B."""
import sys,json,hashlib,itertools,copy
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
sys.path.insert(0,str(BASE))
import methods
from metrics import reference_rotate,count
from forms import RU,union

NAMES=('missing','shift','rotation','wrap','overlap','duplicate','swap','noise','sections','columns')
PAIR=('missing','shift','wrap','noise','rotation','overlap')
def dump(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n')
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def rot(b,size,a): return reference_rotate(b,size,a)
def inverse(b,size,a):
    return rot(b,size[::-1] if a%180 else size,(-a)%360)
def build(factors,level=1,shape=None,paired=False):
    f=set(factors); n=level if 'columns' in f else 4
    rows=level+1 if 'sections' in f else 2
    if 'sections' in f: n=3
    if shape: n,rows=shape
    size=(max(1600,220*n+300),rows*160+120); words=[]; gold=[]; empty=[]
    def add(s,b): words.append([s,list(b)]); return list(b)
    def box(x,y,w=64,h=20): return [x,y,x+w,y+h]
    for row in range(rows):
      for col in range(n):
        k,label,val=RU[(col+row)%4]
        x=120+220*col; y=40+160*row
        # Swap complete visible label/value pairs between physical slots.
        if 'swap' in f and row==0:
            a,b=list(itertools.combinations(range(4),2))[level-1]
            if col in (a,b): k,label,val=RU[(b if col==a else a)%4]
        lb=add(label,box(x,y))
        vx=x+((31 if paired else level) if 'shift' in f and col==0 and row==0 else 0); vy=y+36
        target=1 if paired else 0
        if 'missing' in f and ((paired and row==0 and col==3) or (not paired and ((level<=4 and row==0 and col==level-1) or (level==5 and row==0 and col<3)))):
            empty.append(lb); continue
        vb=add(val,box(vx,vy))
        fr=[vb]
        if 'wrap' in f and ((row==0 and (col==target if paired else col==level-1 if level<=4 else col==0)) or (len(f)==1 and level==5 and row==1 and col==1)):
            fr.append(add('Вела',box(vx,vy+22,32)))
        if 'overlap' in f and col==target and row==0:
            # independent note entering from right; full height intersection
            d=level if len(f)==1 else 4
            vx,vy=fr[0][0],fr[0][1]
            add('Заметка',box(vx+64-d,vy,64))
        if 'duplicate' in f and row==0 and (col==level-1 if level<=4 else col in (0,1)):
            add(val,box(vx,vy+76))
        if 'noise' in f and ((paired and row==1 and col==2 or not paired and row==0 and col==(level-1 if level<=4 else -1)) or (not paired and level==5 and row in (0,1) and col==0)):
            add('Шум',box(vx+100,vy))
        gold.append([k,lb,list(union(fr)),fr])
    angle=level if f=={'rotation'} and level in (90,180,270) else 90 if 'rotation' in f else 0
    size=list(size)
    physical=[[s,list(rot(b,size,angle))] for s,b in words]
    return dict(size=size,angle=angle,physical=physical,gold=gold,empty=empty,
                factors=list(factors),level=level)
def observation(p):
    size=p['size']; a=p['angle']
    words=[(s,inverse(b,size,a)) for s,b in p['physical']]
    text=''; boxes=[]
    for s,(x,y,r,b) in sorted(words,key=lambda z:(z[1][1],z[1][0],z[0])):
        if text: text+='\n'; boxes.append(None)
        text+=s
        for i in range(len(s)):
            boxes.append((x+(r-x)*i//len(s),y,x+(r-x)*(i+1)//len(s),b))
    return text,boxes
def validate(p):
    size=p['size']; a=p['angle']
    assert a in (0,90,180,270,360)
    w,h=size[::-1] if a%180 else size
    for s,b in p['physical']:
        x,y,r,t=b
        assert s and 0<=x<r<=w and 0<=y<t<=h
        assert list(rot(inverse(b,size,a),size,a))==b
    words={(s,tuple(inverse(b,size,a))) for s,b in p['physical']}
    boxes={b for s,b in words}
    labels={b:s for s,b in words}
    types={label:k for k,label,_ in RU}
    for k,l,v,fr in p['gold']:
        assert types[labels[tuple(l)]]==k
        assert tuple(l) in boxes and all(tuple(b) in boxes for b in fr)
        assert tuple(v)==union(fr)
    assert len({tuple(b) for _,b in words})==len(p['physical'])
    if 'overlap' in p['factors']:
        # Detect actual positive note/value intersection in restored space.
        notes=[b for s,b in words if s=='Заметка']
        assert len(notes)==1
        assert any(max(0,min(v[2],notes[0][2])-max(v[0],notes[0][0]))*
                   max(0,min(v[3],notes[0][3])-max(v[1],notes[0][1]))>0
                   for _,_,v,_ in p['gold'])
def measure(p):
    validate(p)
    text,boxes=observation(p)
    angle=p['angle']; size=p['size']
    from source import restore
    w,h=size[::-1] if angle%180 else size
    truth=Counter((k,rot(l,size,angle),rot(v,size,angle)) for k,l,v,_ in p['gold'])
    empty={rot(l,size,angle) for l in p['empty']}
    preds={}
    for m in methods.METHODS:
        upright=methods.run(m,text,boxes,size,[],0)['pairs']
        out=methods.run(m,text,boxes,size,[],angle%360)
        physical=out['pairs']
        assert Counter(physical)==Counter((k,rot(l,size,angle),rot(v,size,angle)) for k,l,v in upright)
        preds[m]=Counter(physical)
    base=preds['46a']; bt=base&truth; bf=base-truth
    def items(c): return [[[k,list(l),list(v)],n] for (k,l,v),n in sorted(c.items())]
    # Separate observed boxes not consumed by a label or value fragment.
    occupied=Counter(tuple(b) for b in p['empty'])
    for _,l,_,fr in p['gold']:
        occupied[tuple(l)]+=1
        occupied.update(map(tuple,fr))
    notes=[]
    for _,b in p['physical']:
        upright=tuple(inverse(b,size,angle))
        if occupied[upright]:
            occupied[upright]-=1
        else:
            notes.append(tuple(b))
    assert not +occupied
    def contains(v,n): return v[0]<=n[0] and v[1]<=n[1] and v[2]>=n[2] and v[3]>=n[3]
    return {m:dict(note_assignments=items(Counter({t:n for t,n in c.items() if any(contains(t[2],b) for b in notes)})),tp=count(c&truth),fp=count(c-truth),fn=count(truth-c),
        fp_list=items(c-truth),fn_list=items(truth-c),
        new_fp=items((c-truth)-bf),gone_fp=items(bf-(c-truth)),
        gained=items((c&truth)-bt),lost=items(bt-(c&truth)),
        empty=sum(n for (k,l,v),n in c.items() if l in empty))
        for m,c in preds.items()}

def main(out):
    out.mkdir(parents=True,exist_ok=False)
    levels={'shift':[-31,-30,29,30,31],'rotation':[90,180,270,90,270],
            'overlap':[1,2,4,8,12],'columns':[1,2,5,6,7]}
    singles=[]
    for f in NAMES:
        for i in range(5):
            lev=levels.get(f,[1,2,3,4,5])[i]
            # rotation last two use a distinct three-column, three-row sheet
            p=build([f],lev)
            if f=='rotation' and i>=3:
                p=build([],1,(3,3)); p['factors']=['rotation']; p['level']=lev
                p['physical']=[[s,list(rot(b,p['size'],lev))] for s,b in p['physical']]; p['angle']=lev
                # size remains unrotated
            shape=(3,1) if f=='sections' else (4,2) if f=='columns' else (3,3) if f=='rotation' and i>=3 else (4,2)
            clean=build([],1,shape)
            slots=[]
            if f=='swap':
                for col in list(itertools.combinations(range(4),2))[lev-1]:
                    l=(120+220*col,40,184+220*col,60)
                    old=next(g for g in clean['gold'] if tuple(g[1])==l)
                    new=next(g for g in p['gold'] if tuple(g[1])==l)
                    slots.append(dict(slot=[0,col],before=old[:3],after=new[:3]))
            singles.append(dict(factor=f,index=i,clean=clean,probe=p,swap_slots=slots))
    pairs=[]
    for a,b in itertools.combinations(PAIR,2):
        pairs.append(dict(factors=[a,b],states=[build([],paired=True),build([a],31 if a=='shift' else 4 if a=='overlap' else 1,paired=True),
          build([b],31 if b=='shift' else 4 if b=='overlap' else 1,paired=True),build([a,b],1,paired=True)]))
    dump(out/'inputs.json',dict(singles=singles,pairs=pairs))
    # Freeze observation and owner registry before any method call.
    results=dict(singles=[],pairs=[])
    for s in singles:
        results['singles'].append(measure(s['probe']))
        results.setdefault('clean',[]).append(measure(s['clean']))
    for pair in pairs:
        states=[measure(p) for p in pair['states']]
        interaction={m:(sum(states[3][m][k]-states[1][m][k]-states[2][m][k]+states[0][m][k]
                          for k in ('fp','fn'))) for m in methods.METHODS}
        results['pairs'].append(dict(states=states,interaction=interaction))
    dump(out/'metrics.json',results)
if __name__=='__main__': main(Path(sys.argv[1]))
