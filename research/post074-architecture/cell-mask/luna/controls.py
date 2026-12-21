"""Addressed controls. No observed metrics are used to choose thresholds."""
import copy,itertools,json,hashlib
from collections import Counter
from pathlib import Path
from raster import decode,components,encode,digest,transform_box
from reference import small_bfs,verify,ref_rows,pixels_of_room
from masklab import infer,previous
from evaluate import key,scored
from corpus import generate
H=Path(__file__).resolve().parent

def reject(f):
    try: f()
    except (AssertionError,ValueError,TypeError,IndexError): return
    raise AssertionError('accepted invalid specimen')

def validate_registry(d):
    # Independently enumerate the layout from the plan, without corpus.generate.
    ru=[('ГОРОД','Город','Мелвия'),('БАНК','Банк','Неварий'),
        ('ДОЛЖНОСТЬ','Должность','Тирвек'),('СТРАНА','Гражданство','Эльвина')]
    en=[('ГОРОД','City','Meloria'),('БАНК','Bank','Nevrant'),
        ('ДОЛЖНОСТЬ','Occupation','Tirvelor'),('СТРАНА','Citizenship','Elvania')]
    exp=[]; idx=0
    def box(s,x,y): return [x,y,x+6*len(s),y+16]
    for lang in (ru,en):
      for n in (1,5,7):
       for case in 'ABCDEFGH':
        p=d['physical'][idx]; w=40+180*n
        assert p['size']==[w,144]
        words=[]; ordinary=[]; label=None; value=None; tail=None
        for col in range(n):
            x=32+180*col; k,l,v=lang[col%4]
            target=col==n//2
            if target and case=='H':
                k,l,v=lang[0]; k2,l2,_=lang[1]
                a=box(l,x,24); b=box(l2,x,44); value=box(v,x,76)
                words.extend([[l,a],[l2,b],[v,value]])
                label=a; other=(k2,b)
                continue
            lb=box(l,x,26); vb=box(v,x,64)
            words.extend([[l,lb],[v,vb]])
            if target:
                label,value=lb,vb; kind=k
                if case in 'CDF':
                    t='Фарвен' if lang is ru else 'Farven'
                    tail=box(t,x,96); words.append([t,tail])
            else: ordinary.append([k,lb,vb,[vb]])
        assert p['words']==words
        rows=decode(p['mask'],w,144)
        assert rows==ref_rows(n,case) and digest(rows,w)==p['pixel_sha256']
        if case=='H':
            exp.extend([dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}a',
                             gold=ordinary+[[lang[0][0],label,value,[value]]],empty=[other[1]]),
                        dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}b',
                             gold=ordinary+[[other[0],other[1],value,[value]]],empty=[label])])
        else:
            short=[kind,label,value,[value]]
            if case in 'BEG':
                gold=ordinary+[short]
                exp.extend([dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}a',gold=ordinary,empty=[label]),
                            dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}b',gold=gold,empty=[])])
            elif case=='F':
                u=[value[0],value[1],max(value[2],tail[2]),tail[3]]
                for suffix,g in [('a',short),('b',[kind,label,u,[value,tail]])]:
                    exp.append(dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}{suffix}',gold=ordinary+[g],empty=[]))
            else:
                gold=ordinary[:]
                if case=='C':
                    gold.append([kind,label,[value[0],value[1],max(value[2],tail[2]),tail[3]],[value,tail]])
                elif case!='A': gold.append(short)
                exp.append(dict(input=idx,case=f'{0 if lang is ru else 1}.{n}.{case}',gold=gold,empty=[label] if case=='A' else []))
        # Corpus order is physical column order except H's alternative appended last.
        if case!='H':
            for rec in exp:
                if rec['input']==idx: rec['gold'].sort(key=lambda g:g[1][0])
        idx+=1
    assert idx==len(d['physical'])==48 and exp==d['registry']
    assert len(exp)==78 and sum(len(r['gold']) for r in exp)==314

def roomsets(rows,w):
    rooms,_=components(rows,w)
    return {frozenset((x,y) for y,r in enumerate(pixels_of_room(c,len(rows)))
                      for x in range(w) if r>>x&1) for c in rooms}

def main():
    d=json.loads((H/'inputs.json').read_text()); counts={}
    validate_registry(d); counts['1.09 independent registry']=78
    # Exhaustive pixel sets including diagonal contact and edge-connected background.
    for pattern in range(512):
        rows=[(pattern>>(3*y))&7 for y in range(3)]
        assert roomsets(rows,3)==small_bfs(rows,3)
    counts['4.01 exhaustive 3x3']=512
    # A closed ring, single missing pixel, diagonal corner and interior obstacle.
    ring=[31,17,17,17,31]
    for rows in (ring,[27,17,17,17,31],[30,17,17,17,31],
                 [31,17,21,17,31],[0]*5,[31]*5):
        assert roomsets(rows,5)==small_bfs(rows,5)
    counts['4.02 topology']=6
    # Two actually filled independent rooms, one corrupted at a time.
    from raster import paint
    w,h=400,144; rows=[0]*h
    for x in (20,200):
        for rect in ((x,16,x+160,17),(x,127,x+160,128),
                     (x,16,x+1,128),(x+159,16,x+160,128)):
            paint(rows,*rect)
    mask=encode(rows)
    normal=[['Город',[32,26,62,42]],['Мелвия',[32,64,68,80]],
            ['Банк',[212,26,236,42]],['Неварий',[212,64,254,80]]]
    expected={('ГОРОД',(32,26,62,42),(32,64,68,80)),
              ('БАНК',(212,26,236,42),(212,64,254,80))}
    out,_=infer(normal,[w,h],mask)
    assert set(map(key,out['mask']))==expected
    for bad in ([20,30,21,35],[19,30,22,35],[30,16,40,17],[175,51,182,54]):
        out,tr=infer(normal+[['Шум',bad]],[w,h],mask)
        assert set(map(key,out['mask']))=={x for x in expected if x[0]=='БАНК'}
        assert any(t['bad'] for t in tr['rooms'])
    for b in ([0,0,0,1],[0,0,1,0],[-1,0,1,1],[0,0,w+1,1],[0,0,1,h+1]):
        reject(lambda:infer(normal+[['Шум',b]],[w,h],mask))
    # Half-open touching is valid; one shared pixel invalidates only its room.
    for side in (0,1):
        x=32 if side==0 else 212
        label=normal[0 if side==0 else 2]
        rest=normal[2:] if side==0 else normal[:2]
        for delta in (0,1):
            words=[label,['Мел', [x,64,x+18,80]],['вия',[x+18-delta,64,x+36-delta,80]],*rest]
            out,tr=infer(words,[w,h],mask)
            assert len(out['mask'])==(2 if delta==0 else 1)
            assert any(t['reason']=='word-overlap' for t in tr['rooms'])==bool(delta)
    # Pair.4.3's observed note overlaps a value by four pixels; a separate
    # empty field remains empty. Replay its actual boxes in a two-room mask.
    old=json.loads((H.parents[1]/'geometry-recheck/luna/inputs.json').read_text())['pairs'][4]['states'][3]
    assert old['angle']==0
    note=next(b for s,b in old['physical'] if s=='Заметка')
    assert note==[400,76,464,96]
    assert min(note[2],404)-max(note[0],340)==4
    rows=[0]*144
    for x,r in ((110,210),(330,475)):
        for rect in ((x,30,r,31),(x,109,r,110),(x,30,x+1,110),(r-1,30,r,110)):
            paint(rows,*rect)
    words=[[s,b] for s,b in old['physical'] if b[0] in (120,340) and b[1] in (40,76)]
    assert len(words)==4
    before,_=infer(words,[500,144],encode(rows))
    after,tr=infer(words+[['Заметка',note]],[500,144],encode(rows))
    assert len(before['mask'])==2 and len(after['mask'])==1
    assert after['mask'][0][1][0]==120 and any(r['reason']=='word-overlap' for r in tr['rooms'])
    counts['4.03 boundary words']=11
    counts['2.05 touching/overlap']=4
    for enc in ([[0,'0x0']],[[1,'0x8']],[[2,'0x0']],[[1,'-0x1']]):
        reject(lambda:decode(enc,3,1))
    counts['2.01 malformed masks']=4
    # Use one unsplit rectangle and direct validity controls.
    w,h=220,144
    normal=normal[:2]
    mask=d['physical'][1]['mask']
    for words,expected in [(normal,1),(normal[:1],0),(normal[1:],0),
       (normal+[['Банк',[32,44,56,60]]],0),
       (normal+[['Город',[32,44,62,60]]],0),
       (normal+[['Шум',[32,20,50,24]]],0),
       ([['Город',[32,26,62,42]],['123',[32,64,50,80]]],0)]:
        out,_=infer(words,[w,h],mask); assert len(out['mask'])==expected
    counts['4.04 label/value']=7
    # Coupled alterations cannot legitimize a changed specimen or registry.
    for attack in range(6):
        bad=copy.deepcopy(d)
        if attack==0: bad['physical'][0]['mask'][0][1]='0x1'
        if attack==1: bad['physical'][0]['words'][0][0]='Банк'
        if attack==2: bad['registry'][3]['gold'][0][0]='БАНК'
        if attack==3: bad['registry'].pop()
        if attack==4: bad['registry'][1]['empty']=[]
        if attack==5:
            bad['physical'][0]['words'][0][0]='Банк'
            bad['registry'][0]['empty'][0][2]+=1
        reject(lambda:validate_registry(bad))
    counts['4.05 coupled mutations']=6
    p=d['physical'][3]; w,h=p['size']; rows=decode(p['mask'],w,h); rr,_=components(rows,w)
    def validate_rooms(rs): verify(1,'D',rows,rs)
    for attack in range(4):
        bad=copy.deepcopy(rr); interior=next(c for c in bad if not c['edge'])
        if attack==0: bad.append(copy.deepcopy(interior))
        if attack==1: interior['rects'][0][0]+=1
        if attack==2: interior['area']+=1
        if attack==3: bad.remove(interior)
        reject(lambda:validate_rooms(bad))
    counts['4.06 pixel partition mutations']=4
    from metrics import reference_rotate
    b=[32,26,62,42]; a=transform_box(b,220,144,90,7,11)
    assert a==[109,43,125,73]
    def inverse_check(rect):
        r=[rect[0]-7,rect[1]-11,rect[2]-7,rect[3]-11]
        assert list(reference_rotate(r,(144,220),270))==b
    inverse_check(a); bad=a[:]; bad[0]+=1; reject(lambda:inverse_check(bad))
    counts['4.07 inverse']=2
    a=('X',(0,0,10,10),(0,20,10,30)); b=('Y',(10,0,20,10),(10,20,20,30))
    c=('Z',(9,0,19,10),(9,20,19,30))
    assert previous.combine([a,a],[[a,b]])[0]==[a,a,b]
    assert previous.combine([],[[a,c,b]])[0]==[]
    assert previous.combine([],[[a,a]])[0]==[a]
    assert previous.combine([a],[[c]])[0]==[a]
    # Same aggregate count, different exact FP must remain visible.
    reg=dict(gold=[[*a,[a[2]]]],empty=[])
    met,_=scored([b],reg,dict(base=[c],component=[c]))
    assert met['base']['new_fp'] and met['base']['gone_fp']
    counts['4.08 collision/multiset']=5
    # Live masks with 1/2/3 px borders and dividers. Check the exact
    # two-room areas and topology against an independent pixel traversal.
    for thick in (1,2,3):
        w,h=21,19; rows=[0]*h
        for rect in ((3,2,18,2+thick),(3,16-thick,18,16),
                     (3,2,3+thick,16),(18-thick,2,18,16),
                     (3,8,18,8+thick)):
            paint(rows,*rect)
        assert roomsets(rows,w)==small_bfs(rows,w)
        rs,_=components(rows,w)
        inside=[r for r in rs if not r['edge']]
        assert len(inside)==2
        assert sum(r['area'] for r in inside)==(15-2*thick)*(14-3*thick)
        gap=rows[:]; gap[8]^=1<<(3+thick+1)
        assert roomsets(gap,w)==small_bfs(gap,w)
    counts['3.08 live thickness']=3
    # Enumerate each single gap on inner and outer sides of a tiny divider.
    template=[127,65,65|28,65,127]
    unique=set(); topo=Counter()
    for y,row in enumerate(template):
      for x in range(7):
       if row>>x&1:
        v=template[:]; v[y]^=1<<x; unique.add(tuple(v))
        assert roomsets(v,7)==small_bfs(v,7)
        topo[len(small_bfs(v,7))]+=1
    assert len(unique)==sum(r.bit_count() for r in template)
    counts['4.09 gap positions']=len(unique); counts['gap component histogram']=dict(topo)
    return counts

if __name__=='__main__':
    print(json.dumps(main(),ensure_ascii=False,sort_keys=True))
