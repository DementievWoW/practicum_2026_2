"""Coordinator's direct reference for fixed cell-mask cards and stored evidence.

Does not import author generation, segmentation, transforms, or scoring code.
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent


def load(p): return json.loads(p.read_bytes())
def fill(rows,box):
    x,y,r,b=box
    bits=((1<<(r-x))-1)<<x
    for k in range(y,b): rows[k]|=bits


def decode(records,w,h):
    out=[]
    for c,encoded in records:
        assert type(c) is int and c>0 and len(out)+c<=h
        row=int(encoded,16); assert 0<=row<(1<<w)
        out.extend([row]*c)
    assert len(out)==h
    return tuple(out)


def digest(rows,w):
    return hashlib.sha256(b''.join(v.to_bytes((w+7)//8,'little') for v in rows)).hexdigest()


def mask_and_regions(n,case):
    w=40+180*n; h=144; target=n//2
    ink=[0]*h; inner=[]
    for i in range(n):
        x=20+180*i; r=x+160; special=i==target
        if special and case=='G': continue
        for box in ((x,16,r,17),(x,127,r,128),(x,17,x+1,127),(r-1,17,r,127)):
            fill(ink,box)
        if special and case in 'ADEF':
            at=52 if case in 'AE' else 90
            fill(ink,(x+1,at,r-1,at+1))
            a=[0]*h; b=[0]*h
            fill(a,(x+1,17,r-1,at)); fill(b,(x+1,at+1,r-1,127))
            if case in 'AD': inner.extend((tuple(a),tuple(b)))
            else:
                ink[at]^=1<<(x+80)
                merged=[p|q for p,q in zip(a,b)]; merged[at]|=1<<(x+80)
                inner.append(tuple(merged))
        else:
            a=[0]*h; fill(a,(x+1,17,r-1,127)); inner.append(tuple(a))
    background=[]
    for y,p in enumerate(ink):
        for a in inner:
            assert not (p&a[y]); p|=a[y]
        background.append(((1<<w)-1)^p)
    return (w,h),tuple(ink),[tuple(background),*inner]


def bbox(rows):
    ys=[i for i,v in enumerate(rows) if v]
    nonzero=[rows[i] for i in ys]
    return (min((r&-r).bit_length()-1 for r in nonzero),min(ys),max(r.bit_length() for r in nonzero),max(ys)+1)


def region_pixels(rec,w,h):
    rows=[0]*h
    for x,y,r,b in rec['rects']:
        assert 0<=x<r<=w and 0<=y<b<=h
        bits=((1<<(r-x))-1)<<x
        for k in range(y,b):
            assert not (rows[k]&bits)
            rows[k]|=bits
    box=bbox(rows); area=sum(v.bit_count() for v in rows)
    assert list(box)==rec['box'] and rec['area']==area
    assert rec['edge']==(box[0]==0 or box[1]==0 or box[2]==w or box[3]==h)
    assert rec['rectangle']==(area==(box[2]-box[0])*(box[3]-box[1]))
    return tuple(rows)


def compare_regions(recs,expect,w,h):
    actual=[region_pixels(v,w,h) for v in recs]
    assert Counter(actual)==Counter(expect)
    return actual


def membership(words,rows,reg,records):
    assert len(words)==len(records)
    for i,((word,b),r) in enumerate(zip(words,records)):
        x,y,a,t=b; mask=((1<<(a-x))-1)<<x
        area=(a-x)*(t-y)
        ink=sum((v&mask).bit_count() for v in rows[y:t])
        hits=[]
        for j,g in enumerate(reg):
            size=sum((v&mask).bit_count() for v in g[y:t])
            if size: hits.append([j,size,'full' if size==area else 'partial'])
        assert sum(v[1] for v in hits)+ink==area
        expected=dict(word=i,text=word,box=b,area=area,ink=ink,regions=hits,
                      full_region=next((v[0] for v in hits if v[2]=='full'),None))
        assert r==expected


def key(raw): return raw[0],tuple(raw[1]),tuple(raw[2])
def unpack(rows):
    data=[(key(t),t[3]) for t in rows]
    assert len({k for k,_ in data})==len(data) and all(type(n) is int and n>0 for _,n in data)
    return Counter(dict(data))


def area_intersection(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))


def expected_direct(words,n,case):
    # The plan fixes the nine fields' roles. No candidates or result imported.
    roles=['ГОРОД','БАНК','ДОЛЖНОСТЬ','СТРАНА']
    lookup=defaultdict(list)
    for s,b in words: lookup[b[0]].append(b)
    out=[]
    for i in range(n):
        boxes=sorted(lookup[32+180*i],key=lambda b:(b[1],b[0]))
        if i==n//2 and case in 'AEFGH': continue
        assert len(boxes)==(3 if i==n//2 and case in 'CD' else 2)
        label=boxes[0]; fr=boxes[1:3] if i==n//2 and case=='C' else boxes[1:2]
        value=(min(b[0] for b in fr),min(b[1] for b in fr),max(b[2] for b in fr),max(b[3] for b in fr))
        out.append((roles[i%4],tuple(label),value))
    return Counter(out)


def transformed_box(b,w,h,ang,dx,dy):
    x,y,r,t=b
    z={0:(x,y,r,t),90:(h-t,x,h-y,r),180:(w-r,h-t,w-x,h-y),270:(y,w-r,t,w-x)}[ang]
    return (z[0]+dx,z[1]+dy,z[2]+dx,z[3]+dy)


def transformed_pixels(rows,w,h,ang,dx,dy,ww,hh):
    out=[0]*hh
    for y,row in enumerate(rows):
        while row:
            # Enumerate maximal contiguous set bits.
            a=(row & -row).bit_length()-1
            b=a
            while row>>b&1: b+=1
            row^=((1<<(b-a))-1)<<a
            fill(out,transformed_box((a,y,b,y+1),w,h,ang,dx,dy))
    return tuple(out)


def main(directory):
    inputs=load(directory/'inputs.json'); result=load(directory/'results.json')
    pages=inputs['physical']; refs=inputs['registry']; traces=result['traces']
    assert len(pages)==len(traces)==48 and len(refs)==len(result['metrics'])==78
    assert sum(len(x['gold']) for x in refs)==314
    physical={}; aggregate=Counter(); group=defaultdict(Counter)
    direct={}; all_preds={}
    for i,(p,t) in enumerate(zip(pages,traces)):
        n=(1,5,7)[(i//8)%3]; case='ABCDEFGH'[i%8]
        (w,h),expected,reg=mask_and_regions(n,case)
        assert [w,h]==p['size']
        rows=decode(p['mask'],w,h); assert rows==expected and digest(rows,w)==p['pixel_sha256']
        rooms=t['rooms']; assert [c['id'] for c in rooms]==list(range(len(rooms)))
        actual=compare_regions([c['room'] for c in rooms],reg,w,h)
        membership(p['words'],rows,actual,t['word_regions'])
        for s,b in p['words']:
            assert b[2]-b[0]==6*len(s) and b[3]-b[1]==16
        assert all(m['ink']==0 for m in t['word_regions'])
        direct[i]=expected_direct(p['words'],n,case)
        assert Counter(key(c['selected']) for c in rooms if c['selected'] is not None)==direct[i]
        ident=(w,h,tuple((s,tuple(b)) for s,b in p['words']),rows)
        assert ident not in physical; physical[ident]=i
        aggregate.update(pages=1,mask_pixels=sum(v.bit_count() for v in rows),canvas=w*h,components=len(rooms),
                         closed_rects=sum(c['room']['rectangle'] and not c['room']['edge'] for c in rooms),
                         irregular=sum(not c['room']['rectangle'] and not c['room']['edge'] for c in rooms))
    assert aggregate==dict(pages=48,mask_pixels=112860,canvas=5667840,components=262,closed_rects=202,irregular=12)
    totals=defaultdict(Counter)
    for rec,truth in zip(result['metrics'],refs):
        assert rec['case']==truth['case'] and rec['input']==truth['input']
        i=truth['input']; p=pages[i]; gold=Counter(key(k) for k in truth['gold'])
        methods={m:unpack(r['predictions']) for m,r in rec['methods'].items()}
        if i in all_preds: assert methods==all_preds[i]
        all_preds[i]=methods
        assert methods['mask']==direct[i]
        no_owner=[(s,b) for s,b in p['words'] if tuple(b) not in {tuple(b) for k,l,v,fr in truth['gold'] for b in [l,*fr]}|set(map(tuple,truth['empty']))]
        # Persisted unowned registry is JSON [text, box].
        got=rec['unowned_registry']; assert got==[[s,b] for s,b in no_owner]
        for m,r in rec['methods'].items():
            pred=methods[m]; tp=pred&gold; fp=pred-gold; fn=gold-pred
            assert [r['tp'],r['fp'],r['fn']]==[tp.total(),fp.total(),fn.total()]
            assert unpack(r['false'])==fp and unpack(r['missed'])==fn
            cnt=Counter(tp=tp.total(),fp=fp.total(),fn=fn.total())
            for b in ('base','component'):
                base=methods[b]; bt=base&gold; bf=base-gold
                changes={'gain':tp-bt,'loss':bt-tp,'new_fp':fp-bf,'gone_fp':bf-fp}
                for name,val in changes.items():
                    assert unpack(r[b][name])==val
                    cnt[f'{b}_{name}']=val.total()
            expected=Counter()
            for (k,l,v),count in pred.items():
                for _,b in no_owner:
                    a=area_intersection(v,b)
                    if a: expected[l,v,tuple(b),a]+=count
            got=Counter((tuple(l),tuple(v),tuple(b),a) for l,v,b,a in r['unassigned_hits']); assert got==expected
            assert r['empty']==sum(count for (_,l,_),count in pred.items() if l in set(map(tuple,truth['empty'])))
            totals[m].update(cnt)
            group[rec['case'].split('.')[2][0]].update({f'{m}_{k}':v for k,v in cnt.items()})
    assert totals['mask']['tp']==278 and totals['mask']['fp']==6 and totals['mask']['fn']==36
    keys=set()
    for t in result['transforms']:
        i=t['input']; n=(1,5,7)[(i//8)%3]; case='ABCDEFGH'[i%8]; assert n==5
        ang=t['angle']; dx,dy=t['shift']; assert (ang,dx,dy) in ((90,0,0),(180,0,0),(270,0,0),(0,7,11))
        ident=i,ang,dx,dy; assert ident not in keys; keys.add(ident)
        (w,h),mask,reg=mask_and_regions(n,case)
        ww,hh=((h,w) if ang%180 else (w,h)); ww+=dx; hh+=dy
        assert t['size']==[ww,hh]
        def move(px): return transformed_pixels(px,w,h,ang,dx,dy,ww,hh)
        ink=decode(t['mask'],ww,hh); assert ink==move(mask) and digest(ink,ww)==t['pixel_sha256']
        expected=[move(x) for x in reg[1:]]
        # Extend the exterior component to all newly available canvas pixels.
        background=[]
        for y,b in enumerate(ink):
            for px in expected: assert not b&px[y]; b|=px[y]
            background.append(((1<<ww)-1)^b)
        expected.insert(0,tuple(background))
        got=compare_regions(t['rooms'],expected,ww,hh)
        assert t['words']==[[s,list(transformed_box(b,w,h,ang,dx,dy))] for s,b in pages[i]['words']]
        membership(t['words'],ink,got,t['word_regions'])
        for m,ts in t['physical'].items():
            want=Counter({(k,transformed_box(l,w,h,ang,dx,dy),transformed_box(v,w,h,ang,dx,dy)):count
                          for (k,l,v),count in all_preds[i][m].items()})
            assert Counter(key(x) for x in ts)==want
    assert len(keys)==64
    assert len(result['replay'])==110
    return dict(geometry=aggregate,annotations=len(refs),links=314,transforms=len(keys),totals=totals,groups=group)


if __name__=='__main__':
    print(json.dumps(main(ROOT/(sys.argv[1] if len(sys.argv)>1 else 'luna')),ensure_ascii=False,indent=2,sort_keys=True))
