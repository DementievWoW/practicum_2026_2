"""Addressed physical controls, independent pixel BFS and paired truth."""
import json,sys
from pathlib import Path
from collections import Counter,deque
H=Path(__file__).resolve().parent
L=H.parent/'luna'
sys.path.insert(0,str(L))
from raster import encode,components,paint
from masklab import infer,region_evidence

def points(rects):
    return {(x,y) for a,b,c,d in rects for y in range(b,d) for x in range(a,c)}

def bfs(rows,w):
    h=len(rows); unseen={(x,y) for y in range(h) for x in range(w) if not rows[y]>>x&1}
    out=[]
    while unseen:
        p=unseen.pop(); found={p}; todo=[p]
        while todo:
            x,y=todo.pop()
            for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if q in unseen: unseen.remove(q); found.add(q); todo.append(q)
        out.append(frozenset(found))
    return out

def topology(rows,w):
    h=len(rows); expected=bfs(rows,w); rooms,_=components(rows,w)
    got=[frozenset(points(r['rects'])) for r in rooms]
    assert Counter(got)==Counter(expected)
    for r,p in zip(rooms,got):
        xs=[x for x,y in p]; ys=[y for x,y in p]
        b=[min(xs),min(ys),max(xs)+1,max(ys)+1]
        assert r['box']==b and r['area']==len(p)
        assert r['edge']==any(x in (0,w-1) or y in (0,h-1) for x,y in p)
        assert r['rectangle']==(len(p)==(b[2]-b[0])*(b[3]-b[1]))
    words=[['pixel',[x,y,x+1,y+1]] for y in range(h) for x in range(w)]
    membership=region_evidence(words,rows,rooms)
    for m,(_,b) in zip(membership,words):
        x,y=b[:2]; hits=[j for j,p in enumerate(got) if (x,y) in p]
        assert m['regions']==[[j,1,'full'] for j in hits]
        assert m['full_region']==(hits[0] if hits else None)
        assert m['ink']==int(bool(rows[y]>>x&1))
    return expected,rooms

def pair403():
    source=json.loads((H.parents[1]/'geometry-recheck/luna/inputs.json').read_text())['pairs'][4]['states'][3]
    assert source['angle']==0
    original=source['physical']
    words=[v for v in original if v[1][1] in (40,76) and v[1][0] in (120,340,780)]
    assert len(words)==5 and ['Гражданство',[780,40,844,60]] in words
    note=next(v for v in original if v[0]=='Заметка')
    assert note[1]==[400,76,464,96]
    city=['ГОРОД',[120,40,184,60],[120,76,184,96]]
    bank=['БАНК',[340,40,404,60],[340,76,404,96]]
    country=['СТРАНА',[780,40,844,60],[780,76,844,96]]
    rows=[0]*460; w=1800
    for a,c in ((110,210),(330,475),(770,920)):
        for b in ((a,30,c,31),(a,109,c,110),(a,30,a+1,110),(c-1,30,c,110)):
            paint(rows,*b)
    records=[]
    for filled in (False,True):
      for overlap in (False,True):
        observed=[*words]
        if filled: observed.append(['Эльвина',country[2]])
        # In the nonoverlap pair the note is moved outside the three rooms.
        observed.append(note if overlap else [note[0],[500,76,564,96]])
        area=max(0,min(bank[2][2],note[1][2])-max(bank[2][0],note[1][0]))*20 if overlap else 0
        assert area==(80 if overlap else 0)
        expected=[city]+([] if overlap else [bank])+([country] if filled else [])
        out,tr=infer(observed,[w,len(rows)],encode(rows))
        assert Counter((k,tuple(l),tuple(v)) for k,l,v in out['mask'])==Counter((k,tuple(l),tuple(v)) for k,l,v in expected)
        assert any(z['reason']=='word-overlap' for z in tr['rooms'])==overlap
        records.append(dict(filled=filled,overlap=overlap,overlap_pixels=area,words=observed,
                            expected=expected,observed=out['mask']))
    return dict(source='pair.4.3',size=[w,len(rows)],records=records)

def gap409():
    template=[127,65,127,65,127]
    initial,_=topology(template,7); assert len(initial)==2
    records=[]; histogram=Counter()
    for y,row in enumerate(template):
      for x in range(7):
       if row>>x&1:
        changed=template[:]; changed[y]^=1<<x
        groups,rooms=topology(changed,7)
        kind='internal' if y==2 and 1<=x<=5 else 'external'
        histogram[len(groups)]+=1
        subtype=('internal-divider' if kind=='internal' else
                 'corner' if x in (0,6) and y in (0,4) else
                 'junction' if x in (0,6) and y==2 else
                 'outer-horizontal' if y in (0,4) else 'outer-vertical')
        records.append(dict(pixel=[x,y],kind=kind,subtype=subtype,components=len(groups),
                            areas=sorted(map(len,groups)),edge=sorted(r['area'] for r in rooms if r['edge']),
                            regions=[dict(pixels=sorted(g),edge=any(a in (0,6) or b in (0,4) for a,b in g))
                                     for g in sorted(groups,key=lambda g:sorted(g))]))
    assert len(records)==25 and Counter(r['kind'] for r in records)=={'internal':5,'external':20}
    assert histogram=={1:5,2:14,3:6}
    assert Counter(r['subtype'] for r in records)=={'internal-divider':5,'corner':4,'junction':2,'outer-horizontal':10,'outer-vertical':4}
    return dict(template=template,initial=2,histogram=histogram,records=records)

def thickness():
    result=[]
    for t in (1,2,3):
        w,h=21,19; rows=[0]*h
        for b in ((3,2,18,2+t),(3,16-t,18,16),(3,2,3+t,16),
                  (18-t,2,18,16),(3,8,18,8+t)): paint(rows,*b)
        groups,rooms=topology(rows,w); interior=[r for r in rooms if not r['edge']]
        assert len(interior)==2 and sum(r['area'] for r in interior)==(15-2*t)*(14-3*t)
        gap=rows[:]; gap[8]^=1<<(3+t+1); topology(gap,w)
        result.append(dict(thickness=t,interior_areas=sorted(r['area'] for r in interior)))
    return result

def main():
    return dict(pair403=pair403(),gap409=gap409(),live_thickness=thickness())
if __name__=='__main__': print(json.dumps(main(),ensure_ascii=False,sort_keys=True,indent=2))
