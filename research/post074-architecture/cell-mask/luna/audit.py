"""Audit saved evidence by pixel content, ownership, multisets and inverse geometry."""
import hashlib,json
from collections import Counter
from pathlib import Path
from raster import decode
from evaluate import key
from controls import validate_registry,reject
from masklab import columns
H=Path(__file__).resolve().parent

def area(b): return (b[2]-b[0])*(b[3]-b[1])
def overlap(a,b):
    return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
def room_pixels(c,w,h):
    rows=[0]*h
    for x,y,r,t in c['rects']:
        assert 0<=x<r<=w and 0<=y<t<=h
        for yy in range(y,t):
            bits=((1<<(r-x))-1)<<x
            assert not rows[yy]&bits
            rows[yy]|=bits
    return rows
def sha(rows,w):
    return hashlib.sha256(b''.join(r.to_bytes((w+7)//8,'little') for r in rows)).hexdigest()
def evidence(words,rows,w,rooms,membership):
    h=len(rows); occupied=[0]*h; pixels=[]
    for c in rooms:
        rs=room_pixels(c,w,h); pixels.append(rs)
        assert sum(v.bit_count() for v in rs)==c['area']
        xs=[(v&-v).bit_length()-1 for v in rs if v]
        ys=[y for y,v in enumerate(rs) if v]
        bb=[min(xs),min(ys),max(v.bit_length() for v in rs),max(ys)+1]
        assert bb==c['box'] and c['rectangle']==(c['area']==area(bb))
        assert c['edge']==(bb[0]==0 or bb[1]==0 or bb[2]==w or bb[3]==h)
        for y,v in enumerate(rs):
            assert not v&(occupied[y]|rows[y]); occupied[y]|=v
    assert all((a|b)==(1<<w)-1 for a,b in zip(occupied,rows))
    assert len(words)==len(membership)
    for i,((s,b),m) in enumerate(zip(words,membership)):
        x,y,r,t=b; mask=((1<<(r-x))-1)<<x
        hits=[]
        for j,rs in enumerate(pixels):
            n=sum((rs[yy]&mask).bit_count() for yy in range(y,t))
            if n: hits.append([j,n,'full' if n==area(b) else 'partial'])
        ink=sum((rows[yy]&mask).bit_count() for yy in range(y,t))
        assert m==dict(word=i,text=s,box=b,area=area(b),ink=ink,regions=hits,
                       full_region=next((j for j,n,k in hits if k=='full'),None))
    return pixels

def merge(base,groups):
    def clash(a,b): return any(overlap(x,y)>0 for x in a[1:] for y in b[1:])
    candidates=set(p for group in groups for p in group)-set(base)
    free={p for p in candidates if not overlap(p[1],p[2]) and not any(clash(p,b) for b in base)}
    return base+sorted(p for p in free if not any(p!=q and clash(p,q) for q in free))

def rotate(b,w,h,a,dx=0,dy=0):
    x,y,r,t=b
    if a==0: z=[x,y,r,t]
    elif a==90: z=[h-t,x,h-y,r]
    elif a==180: z=[w-r,h-t,w-x,h-y]
    else: z=[y,w-r,t,w-x]
    return [z[0]+dx,z[1]+dy,z[2]+dx,z[3]+dy]
def inverse(b,w,h,a,dx,dy):
    z=[b[0]-dx,b[1]-dy,b[2]-dx,b[3]-dy]
    ww,hh=(h,w) if a%180 else (w,h)
    return rotate(z,ww,hh,(-a)%360)

def main():
    d=json.loads((H/'inputs.json').read_text()); res=json.loads((H/'results.json').read_text())
    validate_registry(d); assert len(res['traces'])==48 and len(res['metrics'])==78
    predictions=[]; all_pixels=[]
    for p,tr in zip(d['physical'],res['traces']):
        w,h=p['size']; rows=decode(p['mask'],w,h)
        assert sha(rows,w)==p['pixel_sha256']
        rooms=tr['rooms']; assert [r['id'] for r in rooms]==list(range(len(rooms)))
        px=evidence(p['words'],rows,w,[r['room'] for r in rooms],tr['word_regions'])
        all_pixels.append(px); direct=[]
        for j,r in enumerate(rooms):
            c=r['room']
            if c['edge']:
                assert r['reason']=='edge' and r['selected'] is None; continue
            full=[(s,b) for (s,b),m in zip(p['words'],tr['word_regions']) if m['full_region']==j]
            partial=[(s,b) for (s,b),m in zip(p['words'],tr['word_regions'])
                     if any(q==j and k=='partial' for q,n,k in m['regions'])]
            if not c['rectangle']:
                assert r['reason']=='boundary' and r['selected'] is None; continue
            assert not partial # corpus words do not cross a separator
            assert sorted(r['words'])==sorted(map(list,full))
            labels=[(s,b) for s,b in full if columns.field(s)]
            assert sorted(r['labels'])==sorted(map(list,labels))
            conflict=any(overlap(a,b)>0 for i,(_,a) in enumerate(full) for _,b in full[i+1:])
            if conflict: assert r['reason']=='word-overlap' and r['selected'] is None; continue
            if len(labels)!=1: assert r['reason']=='label-count' and r['selected'] is None; continue
            s,l=labels[0]; k=columns.field(s)
            fr=sorted([(t,b) for t,b in full if not columns.field(t)],key=lambda z:(z[1][1],z[1][0]))
            assert list(map(list,fr))==r['fragments']
            if not fr or any(b[1]<=l[3] for t,b in fr):
                assert r['reason']=='no-lower-value' and r['selected'] is None; continue
            if not columns.valid(k,' '.join(t for t,b in fr)):
                assert r['reason']=='invalid' and r['selected'] is None; continue
            v=[min(b[0] for t,b in fr),min(b[1] for t,b in fr),max(b[2] for t,b in fr),max(b[3] for t,b in fr)]
            assert r['selected']==[k,l,v] and r['reason'] is None
            direct.append((k,tuple(l),tuple(v)))
        predictions.append(direct)
    for r,metric in zip(d['registry'],res['metrics']):
        assert r['case']==metric['case'] and r['input']==metric['input']
        methods=metric['methods']; counters={}
        for m,v in methods.items():
            counters[m]=Counter({(k,tuple(l),tuple(b)):n for k,l,b,n in v['predictions']})
            assert sum(counters[m].values())==sum(x[-1] for x in v['predictions'])
        assert counters['mask']==Counter(predictions[r['input']])
        base=list(counters['base'].elements()); comp=list(counters['component'].elements())
        common=list((counters['mask']&counters['component']).elements())
        assert counters['mask_hybrid']==Counter(merge(base,[predictions[r['input']]]))
        assert counters['common_hybrid']==Counter(merge(base,[common]))
        g=Counter(map(key,r['gold']))
        def unpack(es): return Counter({(k,tuple(l),tuple(v)):n for k,l,v,n in es})
        for m,v in methods.items():
            p=counters[m]; tp=p&g; fp=p-g
            assert [v[k] for k in ('tp','fp','fn')]==[sum(c.values()) for c in (tp,fp,g-p)]
            assert unpack(v['false'])==fp and unpack(v['missed'])==g-p
            assert v['empty']==sum(n for (k,l,b),n in p.items() if l in set(map(tuple,r['empty'])))
            for base_name in ('base','component'):
                bp=counters[base_name]; bt=bp&g; bf=bp-g
                for field,expected in [('gain',tp-bt),('loss',bt-tp),('new_fp',fp-bf),('gone_fp',bf-fp)]:
                    assert unpack(v[base_name][field])==expected
            assigned={tuple(b) for k,l,v,fr in r['gold'] for b in [l,*fr]}|set(map(tuple,r['empty']))
            words=d['physical'][r['input']]['words']
            unowned=[[s,b] for s,b in words if tuple(b) not in assigned]
            assert unowned==metric['unowned_registry']
            hits=[[list(l),list(b),word,overlap(b,word)] for k,l,b in p.elements()
                  for s,word in unowned if overlap(b,word)]
            assert sorted(hits)==sorted(v['unassigned_hits'])
    assert len(res['transforms'])==64
    for tr in res['transforms']:
        p=d['physical'][tr['input']]; w,h=p['size']; a=tr['angle']; dx,dy=tr['shift']
        ww,hh=tr['size']; src=decode(p['mask'],w,h); actual=decode(tr['mask'],ww,hh)
        expected=[0]*hh
        for y,row in enumerate(src):
            while row:
                x=(row&-row).bit_length()-1; row &= row-1
                b=rotate([x,y,x+1,y+1],w,h,a,dx,dy)
                expected[b[1]]|=1<<b[0]
        assert expected==actual and sha(actual,ww)==tr['pixel_sha256']
        evidence(tr['words'],actual,ww,tr['rooms'],tr['word_regions'])
        assert tr['words']==[[s,rotate(b,w,h,a,dx,dy)] for s,b in p['words']]
        for name,triples in tr['physical'].items():
            reg=next(r for r in res['metrics'] if r['input']==tr['input'])
            expected=Counter({(k,tuple(l),tuple(v)):n for k,l,v,n in reg['methods'][name]['predictions']})
            actual=Counter((k,tuple(inverse(l,w,h,a,dx,dy)),tuple(inverse(v,w,h,a,dx,dy))) for k,l,v in triples)
            assert actual==expected
        # Compare the complete region multiset after clipping the added padding.
        ow,oh=(h,w) if a%180 else (w,h)
        restored=[]
        for c in tr['rooms']:
            rows=[0]*h
            for b in c['rects']:
                clip=[max(dx,b[0]),max(dy,b[1]),min(dx+ow,b[2]),min(dy+oh,b[3])]
                if clip[0]>=clip[2] or clip[1]>=clip[3]: continue
                x,y,r,t=inverse(clip,w,h,a,dx,dy)
                for yy in range(y,t): rows[yy]|=((1<<(r-x))-1)<<x
            if any(rows): restored.append(tuple(rows))
        assert Counter(restored)==Counter(map(tuple,all_pixels[tr['input']]))
    # Negative evidence mutations exercise the saved-content checks directly.
    p=d['physical'][0]; tr=res['traces'][0]; w,h=p['size']; rows=decode(p['mask'],w,h)
    rooms=[r['room'] for r in tr['rooms']]
    import copy
    bad=copy.deepcopy(rooms); bad[0]['area']+=1
    reject(lambda:evidence(p['words'],rows,w,bad,tr['word_regions']))
    bad=copy.deepcopy(tr['word_regions']); bad[0]['full_region']=999
    reject(lambda:evidence(p['words'],rows,w,rooms,bad))
    bad=copy.deepcopy(rooms); bad.append(copy.deepcopy(bad[-1]))
    reject(lambda:evidence(p['words'],rows,w,bad,tr['word_regions']))
    return dict(observations=48,annotations=78,physical_transforms=64,
                exact_regions_and_membership=True,all_metrics_and_unowned=True,
                inverse_full_partition_and_triples=True,negative_saved_mutations=3)
if __name__=='__main__': print(json.dumps(main(),sort_keys=True))
