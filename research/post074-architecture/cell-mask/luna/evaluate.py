"""Metrics over exact triples, retaining changes relative to both baselines."""
import json,sys,importlib.util
from pathlib import Path
from collections import Counter
from corpus import generate
from raster import decode,components,transform_rows,transform_box
from reference import verify,pixels_of_room
from masklab import infer,H,region_evidence
from reference import expected_rooms
from metrics import reference_rotate

def key(p): return p[0],tuple(p[1]),tuple(p[2])
def entries(c):
    return [[k[0],list(k[1]),list(k[2]),v] for k,v in sorted(c.items())]
def scored(pred,r,outputs):
    p=Counter(map(key,pred)); g=Counter(map(key,r['gold']))
    t=p&g; f=p-g
    out=dict(tp=sum(t.values()),fp=sum(f.values()),fn=sum((g-p).values()),
             predictions=entries(p),false=entries(f),missed=entries(g-p),
             empty=sum(tuple(l) in set(map(tuple,r['empty'])) for _,l,v in pred))
    for name in ('base','component'):
        b=Counter(map(key,outputs[name])); bt=b&g; bf=b-g
        out[name]=dict(gain=entries(t-bt),loss=entries(bt-t),new_fp=entries(f-bf),gone_fp=entries(bf-f))
    assigned={tuple(b) for k,l,v,fr in r['gold'] for b in [l,*fr]}|set(map(tuple,r['empty']))
    return out,assigned

def run(d):
    assert d==generate()
    outputs=[]; traces=[]
    for i,p in enumerate(d['physical']):
        w,h=p['size']; rows=decode(p['mask'],w,h)
        from raster import digest
        assert digest(rows,w)==p['pixel_sha256']
        rooms,_=components(rows,w)
        li=i//24; n=(1,5,7)[(i//8)%3]; case='ABCDEFGH'[i%8]
        verify(n,case,rows,rooms)
        out,tr=infer(p['words'],p['size'],p['mask'])
        outputs.append(out); traces.append(tr)
    metrics=[]
    for r in d['registry']:
        i=r['input']; p=d['physical'][i]; out=outputs[i]
        assigned={tuple(b) for k,l,v,fr in r['gold'] for b in [l,*fr]}|set(map(tuple,r['empty']))
        unowned=[[s,b] for s,b in p['words'] if tuple(b) not in assigned]
        rec=dict(case=r['case'],input=i,unowned_registry=unowned,methods={})
        for name,pred in out.items():
            met,assigned=scored(pred,r,out)
            unassigned=[b for s,b in p['words'] if tuple(b) not in assigned]
            events=[]
            for k,l,v in pred:
                for b in unassigned:
                    area=max(0,min(v[2],b[2])-max(v[0],b[0]))*max(0,min(v[3],b[3])-max(v[1],b[1]))
                    if area: events.append([list(l),list(v),b,area])
            met['unassigned_hits']=events
            rec['methods'][name]=met
        metrics.append(rec)
    return dict(metrics=metrics,traces=traces)

def transforms(d):
    out=[]
    for i in [8+j+li*24 for li in range(2) for j in range(8)]:
      p=d['physical'][i]; w,h=p['size']; orig=decode(p['mask'],w,h)
      rooms,_=components(orig,w)
      expected=[pixels_of_room(c,h) for c in rooms if not c['edge']]
      for angle,dx,dy in [(90,0,0),(180,0,0),(270,0,0),(0,7,11)]:
        rows,ww=transform_rows(orig,w,angle,dx,dy)
        rr,stats=components(rows,ww)
        normalized=[]
        ow,oh=(h,w) if angle%180 else (w,h)
        for c in rr:
            back=[0]*h
            for b in c['rects']:
                a=[max(0,b[0]-dx),max(0,b[1]-dy),min(ow,b[2]-dx),min(oh,b[3]-dy)]
                if a[0]>=a[2] or a[1]>=a[3]: continue
                assert 0<=a[0]<a[2]<=ow and 0<=a[1]<a[3]<=oh
                # Independent inverse via corner rotation in existing geometry oracle.
                bb=reference_rotate(a,(ow,oh),(-angle)%360)
                x,y,r,t=bb
                for yy in range(y,t): back[yy]|=((1<<(r-x))-1)<<x
            if any(back): normalized.append(back)
        all_expected=[pixels_of_room(c,h) for c in rooms]
        assert Counter(map(tuple,normalized))==Counter(map(tuple,all_expected))
        normalized_words=[]; physical_words=[]
        for s,b in p['words']:
            a=transform_box(b,w,h,angle,dx,dy)
            physical_words.append([s,a])
            a=[a[0]-dx,a[1]-dy,a[2]-dx,a[3]-dy]
            back=list(reference_rotate(a,(ow,oh),(-angle)%360))
            assert back==b
            normalized_words.append([s,back])
        cropped=[r>>dx for r in rows[dy:]]
        restored,rw=transform_rows(cropped,ow,(-angle)%360)
        assert rw==w and restored==orig
        from raster import encode
        raw_out,_=infer(p['words'],p['size'],p['mask'])
        norm_out,_=infer(normalized_words,p['size'],encode(restored))
        assert norm_out==raw_out
        physical={}
        for name,triples in norm_out.items():
            physical[name]=[]
            for k,l,v in triples:
                a=list(reference_rotate(l,(w,h),angle)); b=list(reference_rotate(v,(w,h),angle))
                a=[a[0]+dx,a[1]+dy,a[2]+dx,a[3]+dy]
                b=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy]
                def inv(z):
                    z=[z[0]-dx,z[1]-dy,z[2]-dx,z[3]-dy]
                    return list(reference_rotate(z,(ow,oh),(-angle)%360))
                assert inv(a)==list(l) and inv(b)==list(v)
                physical[name].append([k,a,b])
        from raster import encode,digest
        out.append(dict(input=i,angle=angle,shift=[dx,dy],size=[ww,len(rows)],
                        mask=encode(rows),pixel_sha256=digest(rows,ww),words=physical_words,
                        rooms=rr,word_regions=region_evidence(physical_words,rows,rr),
                        normalized_regions=len(normalized),operations=stats,physical=physical))
    return out

def replay():
    G=H.parents[1]/'geometry-recheck'/'luna'
    spec=importlib.util.spec_from_file_location('geometry_source',G/'run.py')
    mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    d=json.loads((G/'inputs.json').read_text())
    old=json.loads((G/'metrics.json').read_text())
    rec=[]
    prior_component=json.loads((H.parents[1]/'component-matching/luna-fix2/replay.json').read_text())['records']
    def one(p,prior,tag):
        # Mask is absent on historic inputs. Both mask hybrids must equal 46a.
        words=[(s,list(mod.inverse(b,p['size'],p['angle']))) for s,b in p['physical']]
        size=p['size']
        out,_=infer(words,size)
        assert out['mask']==[] and out['mask_hybrid']==out['base'] and out['common_hybrid']==out['base']
        gold=[g[:3] for g in p['gold']]
        met={}
        for name,prevname in [('base','46a'),('component','hybrid')]:
            m,_=scored(out[name],dict(gold=[g for g in p['gold']],empty=p['empty']),out)
            if name=='base':
                assert all(m[k]==prior['46a'][k] for k in ('tp','fp','fn'))
            met[name]=[m[k] for k in ('tp','fp','fn')]
        previous_record=prior_component[len(rec)]
        assert previous_record['tag']==tag
        for name,oldname in [('base','base'),('component','hybrid')]:
            expected=Counter({key(t):n for t,n in previous_record['metrics'][oldname]['predictions']})
            assert Counter(map(key,out[name]))==expected
            assert met[name]==[previous_record['metrics'][oldname][k] for k in ('tp','fp','fn')]
        rec.append([tag,met])
    for i,s in enumerate(d['singles']): one(s['probe'],old['singles'][i],f'single.{i}')
    for i,p in enumerate(d['pairs']):
        for j,s in enumerate(p['states']): one(s,old['pairs'][i]['states'][j],f'pair.{i}.{j}')
    return rec

def dump(p,obj): p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'))+'\n')
def main():
    d=json.loads((H/'inputs.json').read_text())
    result=run(d); result['transforms']=transforms(d); result['replay']=replay()
    dump(Path(sys.argv[1]) if len(sys.argv)>1 else H/'results.json',result)
if __name__=='__main__': main()
